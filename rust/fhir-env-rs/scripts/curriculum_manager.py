#!/usr/bin/env python3
"""Online Policy-Conditioned Difficulty Curriculum & Mastered-Task Retirement Manager.

Synthesizes four proven clinical RL stability/curriculum lessons:
  1. DR Tulu 2: active difficulty band [0.125, 0.875] + closed-book shortcut filtering
  2. Alterra Labs: mastered-task retirement (retire tasks solved >= 87.5% across
     >= K consecutive checkpoints, retaining a lightweight 5% anchor) + FP32 trainable
     RL weights for numerical stability
  3. Sage-Med-Preview: policy-conditioned online difficulty re-sampling + isolating
     stalled 0/8 tasks for targeted decomposition instead of zero-gradient rollouts
  4. Grata House 1.0 & KMed-31B: 80/20 clinical-vs-general replay mix to prevent
     catastrophic forgetting on general reasoning/tool benchmarks
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import atomic_write_json, atomic_write_text, iter_jsonl, read_jsonl, write_jsonl


def _stable_unit_float(key: str) -> float:
    h = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
    return h / float(0xFFFFFFFF)


def build_online_curriculum(
    *,
    tasks: list[dict[str, Any]],
    checkpoint_trajectory_paths: list[Path],
    min_pass_rate: float = 0.125,
    max_pass_rate: float = 0.875,
    mastered_threshold: float = 0.875,
    mastered_streak_required: int = 2,
    retention_anchor_frac: float = 0.05,
    preserve_twins: bool = True,
    closed_book_paths: list[Path] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Compute active curriculum, retired-mastered set, and stalled-zero diagnostic set."""
    # Per-checkpoint pass rates per task_id
    ckpt_rates: list[dict[str, tuple[int, int]]] = []
    for p in checkpoint_trajectory_paths:
        counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for rec in iter_jsonl(p):
            tid = str(rec.get("task_id") or "")
            if not tid:
                continue
            counts[tid][1] += 1
            if rec.get("strict_success"):
                counts[tid][0] += 1
        ckpt_rates.append({tid: (w, n) for tid, (w, n) in counts.items()})

    # Closed-book solved set (DR Tulu 2 shortcut exclusion)
    cb_solved: set[str] = set()
    for p in closed_book_paths or []:
        if not p.is_file():
            continue
        for rec in iter_jsonl(p):
            if rec.get("closed_book", True) and rec.get("answer_success"):
                cb_solved.add(str(rec.get("task_id") or ""))

    # Compute latest pass rate + trailing mastered streak + cumulative stalled-zero flag
    latest_rate: dict[str, float] = {}
    mastered_streak: dict[str, int] = {}
    stalled_zero: set[str] = set()
    observed_any: set[str] = set()

    for tid in {str(t.get("id") or "") for t in tasks}:
        hist: list[float] = []
        for cmap in ckpt_rates:
            if tid in cmap:
                w, n = cmap[tid]
                if n > 0:
                    hist.append(w / float(n))
        if not hist:
            continue
        observed_any.add(tid)
        latest_rate[tid] = hist[-1]
        streak = 0
        for r in reversed(hist):
            if r >= mastered_threshold - 1e-9:
                streak += 1
            else:
                break
        mastered_streak[tid] = streak
        if all(r <= 1e-9 for r in hist):
            stalled_zero.add(tid)

    # First pass: classify each task
    active_ids: set[str] = set()
    retired_ids: set[str] = set()
    stalled_ids: set[str] = set()
    dropped_cb: set[str] = set()

    for t in tasks:
        tid = str(t.get("id") or "")
        if tid in cb_solved:
            dropped_cb.add(tid)
            continue
        if tid not in observed_any:
            # Unobserved tasks (e.g., newly added Wave-2 Family 8 actions!) enter active curriculum immediately!
            active_ids.add(tid)
            continue
        rate = latest_rate[tid]
        streak = mastered_streak.get(tid, 0)
        if streak >= mastered_streak_required or (len(ckpt_rates) == 1 and rate > max_pass_rate + 1e-9):
            if _stable_unit_float(f"anchor:{tid}") < retention_anchor_frac:
                active_ids.add(tid)
            else:
                retired_ids.add(tid)
        elif tid in stalled_zero or rate < min_pass_rate - 1e-9:
            stalled_ids.add(tid)
        else:
            active_ids.add(tid)

    # Preserve paired clean/messy twins (unless closed-book solved)
    if preserve_twins:
        twin_groups: dict[str, list[str]] = defaultdict(list)
        for t in tasks:
            tw = str(t.get("twin_id") or "")
            if tw:
                twin_groups[tw].append(str(t.get("id") or ""))
        for members in twin_groups.values():
            if any(m in active_ids for m in members):
                for m in members:
                    if m not in dropped_cb:
                        active_ids.add(m)
                        retired_ids.discard(m)
                        stalled_ids.discard(m)

    active_tasks = [t for t in tasks if str(t.get("id") or "") in active_ids]
    retired_tasks = [t for t in tasks if str(t.get("id") or "") in retired_ids]
    stalled_tasks = [t for t in tasks if str(t.get("id") or "") in stalled_ids]

    report = {
        "n_input_tasks": len(tasks),
        "n_checkpoints": len(ckpt_rates),
        "n_active": len(active_tasks),
        "n_retired_mastered": len(retired_tasks),
        "n_stalled_zero": len(stalled_tasks),
        "n_dropped_closed_book": len(dropped_cb),
        "active_by_family": dict(sorted(Counter(str(t.get("family") or "") for t in active_tasks).items())),
        "stalled_by_subtype": dict(sorted(Counter(str(t.get("subtype") or "") for t in stalled_tasks).items())),
        "retired_by_subtype": dict(sorted(Counter(str(t.get("subtype") or "") for t in retired_tasks).items())),
        "params": {
            "min_pass_rate": min_pass_rate,
            "max_pass_rate": max_pass_rate,
            "mastered_threshold": mastered_threshold,
            "mastered_streak_required": mastered_streak_required,
            "retention_anchor_frac": retention_anchor_frac,
            "preserve_twins": preserve_twins,
        },
    }
    return active_tasks, retired_tasks, stalled_tasks, report


def render_multi_env_rl_config_toml(
    *,
    fhir_tasks_path: str,
    fhir_data_dir: str,
    fhir_actions_tasks_path: str | None = None,
    general_replay_env: str = "gsm8k",
    general_replay_weight: float = 0.20,
    actions_weight: float = 0.20,
) -> str:
    """Emit a prime-rl multi-env TOML overlay mixing FHIR search + Wave-2 actions +
    20% general non-healthcare replay (Grata/KMed-31B anti-forgetting) + FP32 LoRA weights (Alterra)."""
    fhir_search_weight = round(
        max(0.1, 1.0 - general_replay_weight - (actions_weight if fhir_actions_tasks_path else 0.0)),
        3,
    )
    lines = [
        "# Wave-2 Anti-Forgetting Multi-Env RL Mix (DR Tulu 2 + Alterra + Grata 80/20 + KMed-31B)",
        "# - Trainable LoRA weights kept in FP32 for RL numerical stability (Alterra Labs)",
        "# - 20% general non-healthcare replay prevents catastrophic forgetting on general benchmarks",
        "",
        "[trainer.model.lora]",
        "dtype = \"float32\"",
        "",
        "[[orchestrator.env]]",
        "id = \"fhir-env-v1\"",
        "name = \"fhir-search-curriculum\"",
        f"weight = {fhir_search_weight}",
        "args = { tasks_path = "
        + json.dumps(fhir_tasks_path)
        + ", data_dir = "
        + json.dumps(fhir_data_dir)
        + ", split = \"train\", allow_writes = false }",
        "",
    ]
    if fhir_actions_tasks_path:
        lines.extend(
            [
                "[[orchestrator.env]]",
                "id = \"fhir-env-v1\"",
                "name = \"fhir-wave2-actions\"",
                f"weight = {actions_weight}",
                "args = { tasks_path = "
                + json.dumps(fhir_actions_tasks_path)
                + ", data_dir = "
                + json.dumps(fhir_data_dir)
                + ", split = \"train\", allow_writes = true }",
                "",
            ]
        )
    lines.extend(
        [
            "[[orchestrator.env]]",
            f"id = {json.dumps(general_replay_env)}",
            "name = \"general-anti-forgetting-replay\"",
            f"weight = {general_replay_weight}",
            "",
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Online policy-conditioned difficulty curriculum & mastered-task retirement")
    p.add_argument("--tasks", type=Path, required=True, help="Input tasks JSONL (repeatable via --extra-tasks)")
    p.add_argument("--extra-tasks", type=Path, action="append", default=[], help="Additional task JSONLs (e.g., Wave-2 actions)")
    p.add_argument("--trajectories", type=Path, action="append", required=True, help="Chronological checkpoint trajectories.jsonl files")
    p.add_argument("--closed-book", type=Path, action="append", default=[], help="Optional closed-book trajectories.jsonl files")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--min-pass-rate", type=float, default=0.125)
    p.add_argument("--max-pass-rate", type=float, default=0.875)
    p.add_argument("--mastered-threshold", type=float, default=0.875)
    p.add_argument("--mastered-streak", type=int, default=2)
    p.add_argument("--retention-anchor-frac", type=float, default=0.05)
    p.add_argument("--data-dir", type=str, default="")
    p.add_argument("--actions-tasks", type=str, default=None)
    args = p.parse_args(argv)

    tasks = read_jsonl(args.tasks)
    for ep in args.extra_tasks:
        tasks.extend(read_jsonl(ep))

    active, retired, stalled, rep = build_online_curriculum(
        tasks=tasks,
        checkpoint_trajectory_paths=args.trajectories,
        min_pass_rate=args.min_pass_rate,
        max_pass_rate=args.max_pass_rate,
        mastered_threshold=args.mastered_threshold,
        mastered_streak_required=args.mastered_streak,
        retention_anchor_frac=args.retention_anchor_frac,
        closed_book_paths=args.closed_book,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    active_p = args.output_dir / "active_curriculum.jsonl"
    write_jsonl(active_p, active)
    write_jsonl(args.output_dir / "retired_mastered.jsonl", retired)
    write_jsonl(args.output_dir / "stalled_zero_tasks.jsonl", stalled)
    atomic_write_json(args.output_dir / "curriculum_report.json", rep)
    if args.data_dir:
        toml_txt = render_multi_env_rl_config_toml(
            fhir_tasks_path=str(active_p),
            fhir_data_dir=args.data_dir,
            fhir_actions_tasks_path=args.actions_tasks,
        )
        atomic_write_text(args.output_dir / "wave2_multi_env_rl_overlay.toml", toml_txt)
    print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
