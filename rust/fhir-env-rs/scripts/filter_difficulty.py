#!/usr/bin/env python3
"""Difficulty-band curriculum filter for Phase B RL training tasks.

Filters training tasks using empirical multi-sample pass rates from base-model rollouts
(`eval_v1.py --n-samples 8`) to a target informative pass-rate band (default `[0.125, 0.75]`,
configurable e.g. `[0.25, 0.50]`), while preserving matched `twin_id` groups and balancing
task families cleanly for GRPO/RL training.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import atomic_write_json, read_jsonl, write_jsonl

DR_TULU2_MIN_PASS_RATE = 0.125  # 1/8
DR_TULU2_MAX_PASS_RATE = 0.875  # 7/8


def compute_task_pass_rates(
    trajectories: Sequence[dict[str, Any]],
    *,
    success_field: str = "strict_success",
) -> dict[str, dict[str, Any]]:
    """Aggregate multi-sample rollout outcomes by `task_id`."""
    outcomes: dict[str, list[bool]] = defaultdict(list)
    for rec in trajectories:
        tid = str(rec.get("task_id") or "")
        if not tid:
            continue
        outcomes[tid].append(bool(rec.get(success_field, False)))
    stats: dict[str, dict[str, Any]] = {}
    for tid, vals in outcomes.items():
        n = len(vals)
        c = sum(1 for v in vals if v)
        stats[tid] = {"n_samples": n, "n_success": c, "pass_rate": (c / n) if n else 0.0}
    return stats


def filter_tasks_by_difficulty(
    tasks: Sequence[dict[str, Any]],
    trajectories: Sequence[dict[str, Any]],
    *,
    min_pass_rate: float = 0.125,
    max_pass_rate: float = 0.75,
    min_samples: int = 1,
    success_field: str = "strict_success",
    preserve_twins: bool = True,
    twin_policy: str = "any_in_band",
    max_family_share: float | None = None,
    exclude_eval_only: bool = True,
    closed_book_trajectories: Sequence[dict[str, Any]] | None = None,
    seed: int = 20261201,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter tasks to `[min_pass_rate, max_pass_rate]` while preserving twin & family balance."""
    pass_rates = compute_task_pass_rates(trajectories, success_field=success_field)
    closed_book_solved_ids: set[str] = set()
    if closed_book_trajectories:
        for rec in closed_book_trajectories:
            tid = str(rec.get("task_id") or "")
            if tid and bool(rec.get("answer_success", False)):
                closed_book_solved_ids.add(tid)

    eligible_tasks: list[dict[str, Any]] = []
    skipped_eval_only = 0
    dropped_closed_book_solved = 0
    skipped_unscored = 0
    for t in tasks:
        if exclude_eval_only and t.get("eval_only", False):
            skipped_eval_only += 1
            continue
        tid = str(t.get("id") or "")
        if tid in closed_book_solved_ids:
            dropped_closed_book_solved += 1
            continue
        st = pass_rates.get(tid)
        if st is None or st["n_samples"] < min_samples:
            skipped_unscored += 1
            continue
        eligible_tasks.append(t)

    def _in_band(rate: float) -> bool:
        return (min_pass_rate - 1e-12) <= rate <= (max_pass_rate + 1e-12)

    # Group tasks into atomic selection units: twin_id groups (if preserve_twins) or singleton tasks.
    units: list[tuple[str, list[dict[str, Any]]]] = []
    if preserve_twins:
        by_twin: dict[str, list[dict[str, Any]]] = defaultdict(list)
        singletons: list[dict[str, Any]] = []
        for t in eligible_tasks:
            tw = str(t.get("twin_id") or "").strip()
            if tw:
                by_twin[tw].append(t)
            else:
                singletons.append(t)
        for tw in sorted(by_twin.keys()):
            units.append((f"twin:{tw}", by_twin[tw]))
        for t in singletons:
            units.append((f"task:{t.get('id', '')}", [t]))
    else:
        for t in eligible_tasks:
            units.append((f"task:{t.get('id', '')}", [t]))

    kept_units: list[tuple[str, list[dict[str, Any]]]] = []
    dropped_too_hard = 0
    dropped_too_easy = 0
    kept_via_twin_preservation = 0

    for unit_key, members in units:
        rates = [pass_rates[str(m["id"])]["pass_rate"] for m in members]
        mean_r = sum(rates) / len(rates)
        in_band_flags = [_in_band(r) for r in rates]

        if len(members) == 1 or not preserve_twins:
            keep = in_band_flags[0]
        elif twin_policy == "group_mean":
            keep = _in_band(mean_r)
        elif twin_policy == "all_in_band":
            keep = all(in_band_flags)
        else:
            # Default `any_in_band`: keep full matched twin group if any member is in band
            # OR the twin group spans the band (e.g., clean twin 1.0 + messy twin 0.0 -> strong contrast!).
            keep = any(in_band_flags) or (min(rates) < min_pass_rate and max(rates) > max_pass_rate)

        if keep:
            kept_units.append((unit_key, members))
            kept_via_twin_preservation += sum(1 for ok in in_band_flags if not ok)
        else:
            if mean_r < min_pass_rate:
                dropped_too_hard += len(members)
            else:
                dropped_too_easy += len(members)

    # Optional family-share cap applied at the unit level so twins stay intact
    dropped_family_cap = 0
    if max_family_share is not None and 0.0 < max_family_share < 1.0 and kept_units:
        rng = random.Random(seed)
        by_fam: dict[str, list[tuple[str, list[dict[str, Any]]]]] = defaultdict(list)
        for u in kept_units:
            fam = str(u[1][0].get("family") or "unknown")
            by_fam[fam].append(u)

        # Iterative cap: ensure no single family exceeds `max_family_share` of total tasks
        # (only when >= ceil(1 / max_family_share) families exist to make the cap feasible).
        if len(by_fam) >= int(1.0 / max_family_share) + (1 if (1.0 / max_family_share) % 1 > 1e-9 else 0):
            for fam in sorted(by_fam.keys()):
                rng.shuffle(by_fam[fam])
            while True:
                fam_counts = {fam: sum(len(m) for _, m in ulist) for fam, ulist in by_fam.items()}
                total = sum(fam_counts.values())
                if total == 0:
                    break
                max_fam = max(fam_counts, key=lambda f: fam_counts[f])
                if fam_counts[max_fam] / total <= max_family_share + 1e-9 or len(by_fam[max_fam]) <= 1:
                    break
                _, removed = by_fam[max_fam].pop()
                dropped_family_cap += len(removed)
            kept_units = [u for fam in sorted(by_fam.keys()) for u in by_fam[fam]]

    # Restore original task order
    kept_ids = {str(m["id"]) for _, members in kept_units for m in members}
    filtered_tasks = [t for t in eligible_tasks if str(t.get("id") or "") in kept_ids]

    def _dist_summary(tlist: Sequence[dict[str, Any]]) -> dict[str, Any]:
        n = len(tlist)
        fams = Counter(str(t.get("family") or "unknown") for t in tlist)
        twins = Counter(str(t.get("twin_id") or "") for t in tlist if t.get("twin_id"))
        return {
            "count": n,
            "patients": len({str(t.get("patient_id") or "") for t in tlist if t.get("patient_id")}),
            "families": dict(sorted(fams.items())),
            "unique_twins": len(twins),
            "paired_twins": sum(1 for c in twins.values() if c >= 2),
            "negative_rate": (sum(1 for t in tlist if t.get("negative")) / n) if n else 0.0,
            "needs_note_rate": (sum(1 for t in tlist if t.get("needs_note")) / n) if n else 0.0,
            "mess_dependent_rate": (sum(1 for t in tlist if t.get("mess_dependent")) / n) if n else 0.0,
        }

    # Build empirical pass-rate histogram across eligible tasks
    hist: Counter[str] = Counter()
    for t in eligible_tasks:
        r = pass_rates[str(t["id"])]["pass_rate"]
        if r <= 0.0:
            hist["0.00 (all_fail)"] += 1
        elif r >= 1.0:
            hist["1.00 (all_pass)"] += 1
        elif _in_band(r):
            hist[f"in_band [{min_pass_rate:.3f}, {max_pass_rate:.3f}]"] += 1
        elif r < min_pass_rate:
            hist[f"(0, {min_pass_rate:.3f})"] += 1
        else:
            hist[f"({max_pass_rate:.3f}, 1)"] += 1

    report = {
        "band": {"min_pass_rate": min_pass_rate, "max_pass_rate": max_pass_rate},
        "preserve_twins": preserve_twins,
        "twin_policy": twin_policy,
        "max_family_share": max_family_share,
        "input_tasks": len(tasks),
        "skipped_eval_only": skipped_eval_only,
        "dropped_closed_book_solved": dropped_closed_book_solved,
        "closed_book_filtered": bool(closed_book_trajectories),
        "skipped_unscored": skipped_unscored,
        "eligible_scored_tasks": len(eligible_tasks),
        "kept_tasks": len(filtered_tasks),
        "kept_via_twin_preservation": kept_via_twin_preservation,
        "dropped_too_hard": dropped_too_hard,
        "dropped_too_easy": dropped_too_easy,
        "dropped_family_cap": dropped_family_cap,
        "pass_rate_histogram": dict(sorted(hist.items())),
        "before": _dist_summary(eligible_tasks),
        "after": _dist_summary(filtered_tasks),
    }
    return filtered_tasks, report


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Filter RL training tasks to target difficulty band preserving twins/families")
    p.add_argument("--tasks", required=True, help="Source training tasks JSONL")
    p.add_argument("--trajectories", required=True, help="Multi-sample base-model eval trajectories.jsonl")
    p.add_argument("--output-tasks", required=True, help="Output filtered tasks JSONL")
    p.add_argument("--report-out", default=None, help="Output JSON report path")
    p.add_argument("--min-pass-rate", type=float, default=0.125)
    p.add_argument("--max-pass-rate", type=float, default=0.75)
    p.add_argument(
        "--dr-tulu2-band",
        action="store_true",
        default=False,
        help="Apply DR Tulu 2 informative pass-rate band [0.125, 0.875] (1-7/8)",
    )
    p.add_argument(
        "--closed-book-trajectories",
        default=None,
        help="Optional eval_v1.py --closed-book trajectories.jsonl; drops tasks solved without tools (answer_success=true)",
    )
    p.add_argument("--min-samples", type=int, default=1)
    p.add_argument("--success-field", default="strict_success")
    p.add_argument("--no-preserve-twins", action="store_true", help="Filter strictly per task instead of preserving twins")
    p.add_argument("--twin-policy", choices=("any_in_band", "group_mean", "all_in_band"), default="any_in_band")
    p.add_argument("--max-family-share", type=float, default=None, help="Optional cap on any single family share (e.g. 0.25)")
    p.add_argument("--allow-eval-only", action="store_true", help="Include eval_only tasks (disabled by default!)")
    p.add_argument("--seed", type=int, default=20261201)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    min_rate = DR_TULU2_MIN_PASS_RATE if args.dr_tulu2_band else float(args.min_pass_rate)
    max_rate = DR_TULU2_MAX_PASS_RATE if args.dr_tulu2_band else float(args.max_pass_rate)
    tasks = read_jsonl(args.tasks)
    trajs = read_jsonl(args.trajectories)
    closed_book_trajs = read_jsonl(args.closed_book_trajectories) if args.closed_book_trajectories else None
    filtered, report = filter_tasks_by_difficulty(
        tasks,
        trajs,
        min_pass_rate=min_rate,
        max_pass_rate=max_rate,
        min_samples=int(args.min_samples),
        success_field=args.success_field,
        preserve_twins=not args.no_preserve_twins,
        twin_policy=args.twin_policy,
        max_family_share=args.max_family_share,
        exclude_eval_only=not args.allow_eval_only,
        closed_book_trajectories=closed_book_trajs,
        seed=int(args.seed),
    )
    write_jsonl(args.output_tasks, filtered)
    if args.report_out:
        atomic_write_json(args.report_out, report)
    print(
        f"[filter_difficulty] band=[{min_rate}, {max_rate}] "
        f"kept={report['kept_tasks']}/{report['eligible_scored_tasks']} "
        f"(cb_drop={report['dropped_closed_book_solved']}, "
        f"hard_drop={report['dropped_too_hard']}, easy_drop={report['dropped_too_easy']}, "
        f"twin_preserved={report['kept_via_twin_preservation']}, paired_twins={report['after']['paired_twins']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
