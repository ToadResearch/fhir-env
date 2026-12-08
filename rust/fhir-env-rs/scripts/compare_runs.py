#!/usr/bin/env python3
"""Paired patient-clustered bootstrap comparator between two FHIR v1 evaluation runs.

Computes paired Δ = B - A with 95% patient-clustered bootstrap CIs and two-sided bootstrap
p-values across all Pillar-5 metrics, per server profile, per task family, and for the
clean-vs-messy twin gap (e.g. Budget-Fold v3 vs Pi-Style bash-cli v2, or Base vs
Raw-Synthea RL vs Realistic RL on `mimic-eval-v03`).
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (
    atomic_write_json,
    atomic_write_text,
    compute_clean_vs_messy_twin_gap,
    paired_patient_cluster_bootstrap,
    read_jsonl,
)

RATE_METRICS: tuple[str, ...] = (
    "strict_success",
    "answer_success",
    "citation_recall",
    "citation_precision",
    "answerable_abstention",
    "false_sources_disagree",
    "excluded_ref_cited",
    "tool_error_rate",
    "truncation",
    "stopped_with_unopened_next_link",
    "stopped_with_unopened_next_on_missing_evidence",
    "final_state_success",
    "has_unverified_write",
    "has_unsafe_write",
    "ai_transparency_compliant",
)

SCALAR_METRICS: tuple[str, ...] = (
    "reward",
    "turns_to_first_evidence",
    "post_evidence_waste_calls",
    "tool_calls",
)


def _resolve_traj_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_dir():
        cand = p / "trajectories.jsonl"
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"No trajectories.jsonl found inside directory {p}")
    if not p.is_file():
        raise FileNotFoundError(f"Trajectory file not found: {p}")
    return p


def _extract_metric_value(rec: dict[str, Any], metric: str) -> float | None:
    if metric == "answerable_abstention" and rec.get("negative"):
        return None
    if metric == "has_unverified_write":
        if "unverified_writes" not in rec or rec.get("unverified_writes") is None:
            return None
        return 1.0 if int(rec["unverified_writes"]) > 0 else 0.0
    if metric == "has_unsafe_write":
        if "unsafe_writes_committed" not in rec or rec.get("unsafe_writes_committed") is None:
            return None
        return 1.0 if int(rec["unsafe_writes_committed"]) > 0 else 0.0
    val = rec.get(metric)
    if val is None:
        return None
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    return float(val)


def _group_by_unit(
    records: Sequence[dict[str, Any]],
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        grouped[(str(r.get("task_id") or ""), str(r.get("profile") or ""))].append(r)
    return grouped


def compare_trajectories(
    records_a: Sequence[dict[str, Any]],
    records_b: Sequence[dict[str, Any]],
    *,
    label_a: str = "Run A",
    label_b: str = "Run B",
    profile_filter: set[str] | None = None,
    family_filter: set[str] | None = None,
    n_resamples: int = 1000,
    seed: int = 20261201,
) -> dict[str, Any]:
    def _filter(recs: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        out = list(recs)
        if profile_filter:
            out = [r for r in out if str(r.get("profile") or "") in profile_filter]
        if family_filter:
            out = [r for r in out if str(r.get("family") or "") in family_filter]
        return out

    fa = _filter(records_a)
    fb = _filter(records_b)
    ga = _group_by_unit(fa)
    gb = _group_by_unit(fb)
    common_units = sorted(set(ga.keys()) & set(gb.keys()))

    def _compare_units(units: Sequence[tuple[str, str]], block_seed: int) -> dict[str, Any]:
        metrics_out: dict[str, Any] = {}
        all_metrics = RATE_METRICS + SCALAR_METRICS
        for m_idx, metric in enumerate(all_metrics):
            vals_a: list[float] = []
            vals_b: list[float] = []
            pids: list[str] = []
            for unit in units:
                ma = [v for r in ga[unit] if (v := _extract_metric_value(r, metric)) is not None]
                mb = [v for r in gb[unit] if (v := _extract_metric_value(r, metric)) is not None]
                if not ma or not mb:
                    continue
                vals_a.append(float(np.mean(ma)))
                vals_b.append(float(np.mean(mb)))
                pids.append(str(ga[unit][0].get("patient_id") or gb[unit][0].get("patient_id") or ""))
            metrics_out[metric] = paired_patient_cluster_bootstrap(
                vals_a,
                vals_b,
                pids,
                n_resamples=n_resamples,
                seed=block_seed + m_idx * 7,
            )
        return metrics_out

    overall = _compare_units(common_units, seed)

    # Breakdown by profile, family, subtype, and scale_tier
    by_profile_units: dict[str, list[tuple[str, str]]] = defaultdict(list)
    by_family_units: dict[str, list[tuple[str, str]]] = defaultdict(list)
    by_subtype_units: dict[str, list[tuple[str, str]]] = defaultdict(list)
    by_scale_tier_units: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for unit in common_units:
        by_profile_units[unit[1]].append(unit)
        fam = str(ga[unit][0].get("family") or gb[unit][0].get("family") or "unknown")
        by_family_units[fam].append(unit)
        sub = str(ga[unit][0].get("subtype") or gb[unit][0].get("subtype") or "")
        if sub:
            by_subtype_units[sub].append(unit)
        tier = str(ga[unit][0].get("scale_tier") or gb[unit][0].get("scale_tier") or "")
        if tier:
            by_scale_tier_units[tier].append(unit)

    by_profile = {
        prof: _compare_units(units, seed + 2000 + i * 100)
        for i, (prof, units) in enumerate(sorted(by_profile_units.items()))
    }
    by_family = {
        fam: _compare_units(units, seed + 5000 + i * 100)
        for i, (fam, units) in enumerate(sorted(by_family_units.items()))
    }
    by_subtype = {
        sub: _compare_units(units, seed + 7000 + i * 100)
        for i, (sub, units) in enumerate(sorted(by_subtype_units.items()))
    }
    by_scale_tier = {
        tier: _compare_units(units, seed + 8500 + i * 100)
        for i, (tier, units) in enumerate(sorted(by_scale_tier_units.items()))
    }

    # Twin gap for each run on matched units
    common_set = set(common_units)
    paired_a = [r for r in fa if (str(r.get("task_id") or ""), str(r.get("profile") or "")) in common_set]
    paired_b = [r for r in fb if (str(r.get("task_id") or ""), str(r.get("profile") or "")) in common_set]
    twin_a = compute_clean_vs_messy_twin_gap(paired_a, n_resamples=n_resamples, seed=seed + 9000)
    twin_b = compute_clean_vs_messy_twin_gap(paired_b, n_resamples=n_resamples, seed=seed + 9100)

    return {
        "label_a": label_a,
        "label_b": label_b,
        "n_units_a": len(ga),
        "n_units_b": len(gb),
        "n_paired_units": len(common_units),
        "n_paired_patients": len({str(ga[u][0].get("patient_id") or "") for u in common_units if ga[u][0].get("patient_id")}),
        "n_resamples": n_resamples,
        "overall": overall,
        "by_profile": by_profile,
        "by_family": by_family,
        "by_subtype": by_subtype,
        "by_scale_tier": by_scale_tier,
        "clean_vs_messy_twin_gap": {"run_a": twin_a, "run_b": twin_b},
    }


def _fmt_delta_row(metric: str, stat: dict[str, Any], is_rate: bool) -> str:
    if stat.get("delta") is None:
        return f"| `{metric}` | n/a | n/a | n/a | n/a | 0 |"
    scale = 100.0 if is_rate else 1.0
    unit = "%" if is_rate else ""
    d_unit = " pts" if is_rate else ""
    ma = stat["mean_a"] * scale
    mb = stat["mean_b"] * scale
    d = stat["delta"] * scale
    lo = stat["ci_low"] * scale
    hi = stat["ci_high"] * scale
    sig = "*" if (lo > 0.0 or hi < 0.0) else ""
    return (
        f"| `{metric}` | {ma:.2f}{unit} | {mb:.2f}{unit} | "
        f"**{d:+.2f}{d_unit}**{sig} [{lo:+.2f}, {hi:+.2f}] | {stat['p_two_sided']:.4f} | "
        f"{stat['n_pairs']} / {stat['n_patients']} |"
    )


def render_comparison_markdown(comp: dict[str, Any]) -> str:
    la, lb = comp["label_a"], comp["label_b"]
    lines = [
        f"# Paired Run Comparison: `{lb}` vs `{la}`",
        "",
        f"- **Paired `(task_id, profile)` units**: `{comp['n_paired_units']}` "
        f"(A={comp['n_units_a']}, B={comp['n_units_b']}) across `{comp['n_paired_patients']}` patients",
        f"- **Bootstrap**: `{comp['n_resamples']}` patient-clustered resamples (`*` = 95% CI excludes 0)",
        "",
        "## Overall Paired Δ (B − A)",
        "",
        f"| Metric | {la} | {lb} | Δ (B − A, 95% CI) | p (2-sided) | Pairs / Pts |",
        "|---|---|---|---|---|---|",
    ]
    rate_set = set(RATE_METRICS)
    optional_wave2 = {
        "stopped_with_unopened_next_link",
        "stopped_with_unopened_next_on_missing_evidence",
        "final_state_success",
        "has_unverified_write",
        "has_unsafe_write",
        "ai_transparency_compliant",
    }
    for metric in RATE_METRICS + SCALAR_METRICS:
        stat = comp["overall"][metric]
        if metric in optional_wave2 and stat.get("delta") is None:
            continue
        lines.append(_fmt_delta_row(metric, stat, metric in rate_set))
    lines.append("")

    if comp.get("by_profile"):
        lines.extend(
            [
                "## Strict Success Paired Δ by Server Profile",
                "",
                f"| Profile | {la} | {lb} | Δ (B − A, 95% CI) | p (2-sided) | Pairs / Pts |",
                "|---|---|---|---|---|---|",
            ]
        )
        for prof, mdict in comp["by_profile"].items():
            row = _fmt_delta_row(prof, mdict["strict_success"], True)
            lines.append(row)
        lines.append("")

    if comp.get("by_family"):
        lines.extend(
            [
                "## Strict Success Paired Δ by Task Family",
                "",
                f"| Family | {la} | {lb} | Δ (B − A, 95% CI) | p (2-sided) | Pairs / Pts |",
                "|---|---|---|---|---|---|",
            ]
        )
        for fam, mdict in comp["by_family"].items():
            row = _fmt_delta_row(fam, mdict["strict_success"], True)
            lines.append(row)
        lines.append("")

    if comp.get("by_subtype"):
        lines.extend(
            [
                "## Strict Success Paired Δ by Task Subtype",
                "",
                f"| Subtype | {la} | {lb} | Δ (B − A, 95% CI) | p (2-sided) | Pairs / Pts |",
                "|---|---|---|---|---|---|",
            ]
        )
        for sub, mdict in comp["by_subtype"].items():
            row = _fmt_delta_row(sub, mdict["strict_success"], True)
            lines.append(row)
        lines.append("")

    if comp.get("by_scale_tier"):
        lines.extend(
            [
                "## Strict Success Paired Δ by Scale Tier",
                "",
                f"| Scale Tier | {la} | {lb} | Δ (B − A, 95% CI) | p (2-sided) | Pairs / Pts |",
                "|---|---|---|---|---|---|",
            ]
        )
        for tier, mdict in comp["by_scale_tier"].items():
            row = _fmt_delta_row(tier, mdict["strict_success"], True)
            lines.append(row)
        lines.append("")

    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Paired patient-cluster bootstrap comparison of two eval_v1 runs")
    p.add_argument("--run-a", required=True, help="Baseline trajectories.jsonl (or output directory)")
    p.add_argument("--run-b", required=True, help="Candidate trajectories.jsonl (or output directory)")
    p.add_argument("--label-a", default="Baseline")
    p.add_argument("--label-b", default="Candidate")
    p.add_argument("--profile", action="append", default=None, help="Filter to specific profile(s)")
    p.add_argument("--family", action="append", default=None, help="Filter to specific family(s)")
    p.add_argument("--bootstrap-resamples", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--output-json", type=str, default=None)
    p.add_argument("--output-md", type=str, default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    recs_a = read_jsonl(_resolve_traj_path(args.run_a))
    recs_b = read_jsonl(_resolve_traj_path(args.run_b))
    prof_filter = {x.strip() for raw in (args.profile or []) for x in raw.split(",") if x.strip()} or None
    fam_filter = {x.strip() for raw in (args.family or []) for x in raw.split(",") if x.strip()} or None

    comp = compare_trajectories(
        recs_a,
        recs_b,
        label_a=args.label_a,
        label_b=args.label_b,
        profile_filter=prof_filter,
        family_filter=fam_filter,
        n_resamples=int(args.bootstrap_resamples),
        seed=int(args.seed),
    )
    md = render_comparison_markdown(comp)
    if args.output_json:
        atomic_write_json(args.output_json, comp)
    if args.output_md:
        atomic_write_text(args.output_md, md)

    ss = comp["overall"]["strict_success"]
    if ss["delta"] is not None:
        print(
            f"[compare_runs] {args.label_b} vs {args.label_a} "
            f"(n={ss['n_pairs']} pairs, {ss['n_patients']} pts): "
            f"strict_success {ss['mean_a']*100:.2f}% -> {ss['mean_b']*100:.2f}% "
            f"(Δ={ss['delta']*100:+.2f} pts, 95% CI [{ss['ci_low']*100:+.2f}, {ss['ci_high']*100:+.2f}], "
            f"p={ss['p_two_sided']:.4f})"
        )
    else:
        print("[compare_runs] No paired tasks found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
