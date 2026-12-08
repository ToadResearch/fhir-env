#!/usr/bin/env python3
"""Stratified Grader False-Negative (FN) Audit Packet Exporter & Pillar-5 Gate Scorer.

Exports a clean 200-episode stratified failure packet (JSONL + human/clinician Markdown)
ready for Claude API or clinician Grader FN auditing, AND scores completed audit JSONLs
against the Pillar-5 pre-RL gate (`Grader FN gap < 2.0 pts`).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (
    atomic_write_json,
    atomic_write_text,
    patient_cluster_bootstrap,
    read_jsonl,
    write_jsonl,
)

# Failure categories ordered by FN audit priority (suspect grader FNs first!)
_FN_SUSPECT_PRIORITY = {
    "answer_mismatch": 0,
    "evidence_precision_imperfect": 1,
    "answerable_abstention": 2,
    "false_sources_disagree": 3,
    "evidence_recall_incomplete": 4,
    "absence_unproven": 5,
    "answer_schema_invalid": 6,
    "excluded_ref_cited": 7,
    "hallucinated_citation": 8,
    "unexposed_citation": 9,
}


def _primary_failure_reason(rec: dict[str, Any]) -> str:
    reasons = list(rec.get("failure_reasons") or [])
    if rec.get("answerable_abstention"):
        reasons.append("answerable_abstention")
    if rec.get("false_sources_disagree"):
        reasons.append("false_sources_disagree")
    if rec.get("excluded_ref_cited"):
        reasons.append("excluded_ref_cited")
    if not reasons:
        return "other_failure"
    reasons.sort(key=lambda r: (_FN_SUSPECT_PRIORITY.get(r, 99), r))
    return reasons[0]


def _compact_tool_trace(messages: Sequence[dict[str, Any]], max_chars_per_msg: int = 320) -> list[dict[str, Any]]:
    trace: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role") or "")
        if role == "system":
            continue
        if role == "assistant":
            calls = []
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                calls.append({"name": fn.get("name"), "arguments": str(fn.get("arguments") or "")[:max_chars_per_msg]})
            entry: dict[str, Any] = {"role": "assistant"}
            if calls:
                entry["tool_calls"] = calls
            content = str(msg.get("content") or "")
            if content:
                entry["content"] = content[:max_chars_per_msg]
            trace.append(entry)
        elif role == "tool":
            trace.append(
                {
                    "role": "tool",
                    "name": msg.get("name"),
                    "content_preview": str(msg.get("content") or "")[:max_chars_per_msg],
                }
            )
    return trace


def build_fn_audit_packet(
    trajectories: Sequence[dict[str, Any]],
    *,
    target_count: int = 200,
    max_per_patient: int = 4,
    seed: int = 20261201,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select up to `target_count` stratified failed episodes for Grader FN auditing."""
    failures = [r for r in trajectories if not r.get("strict_success")]
    rng = random.Random(seed)

    # Stratify by (family, primary_failure_reason, profile, negative)
    strata: dict[tuple[str, str, str, bool], list[dict[str, Any]]] = defaultdict(list)
    for r in failures:
        key = (
            str(r.get("family") or "unknown"),
            _primary_failure_reason(r),
            str(r.get("profile") or "unknown"),
            bool(r.get("negative")),
        )
        strata[key].append(r)

    # Within each stratum, prioritize high-recall answer mismatches (highest FN probability)
    for key, items in strata.items():
        rng.shuffle(items)
        items.sort(
            key=lambda r: (
                0 if (r.get("citation_recall", 0.0) >= 0.99 and not r.get("answer_success")) else 1,
                _FN_SUSPECT_PRIORITY.get(_primary_failure_reason(r), 99),
            )
        )

    # Round-robin across strata respecting per-patient cluster cap first, then relaxing cap if needed
    selected: list[dict[str, Any]] = []
    selected_keys: set[tuple[str, str, int]] = set()
    patient_counts: Counter[str] = Counter()
    stratum_keys = sorted(strata.keys(), key=lambda k: (_FN_SUSPECT_PRIORITY.get(k[1], 99), k[0], k[2], k[3]))

    for relax_patient_cap in (False, True):
        if len(selected) >= target_count:
            break
        made_progress = True
        while made_progress and len(selected) < target_count:
            made_progress = False
            for sk in stratum_keys:
                if len(selected) >= target_count:
                    break
                bucket = strata[sk]
                picked_idx: int | None = None
                for idx, cand in enumerate(bucket):
                    ek = (str(cand.get("task_id")), str(cand.get("profile")), int(cand.get("sample_idx", 0)))
                    if ek in selected_keys:
                        continue
                    pid = str(cand.get("patient_id") or "")
                    if not relax_patient_cap and pid and patient_counts[pid] >= max_per_patient:
                        continue
                    picked_idx = idx
                    break
                if picked_idx is not None:
                    cand = bucket.pop(picked_idx)
                    ek = (str(cand.get("task_id")), str(cand.get("profile")), int(cand.get("sample_idx", 0)))
                    selected_keys.add(ek)
                    pid = str(cand.get("patient_id") or "")
                    if pid:
                        patient_counts[pid] += 1
                    selected.append(cand)
                    made_progress = True

    packet: list[dict[str, Any]] = []
    for audit_idx, rec in enumerate(selected, start=1):
        snap = rec.get("task_snapshot") or {}
        packet.append(
            {
                "audit_id": f"fn-{audit_idx:04d}",
                "task_id": rec.get("task_id"),
                "patient_id": rec.get("patient_id"),
                "family": rec.get("family"),
                "subtype": rec.get("subtype"),
                "profile": rec.get("profile"),
                "harness": rec.get("harness"),
                "sample_idx": rec.get("sample_idx", 0),
                "negative": bool(rec.get("negative")),
                "needs_note": bool(rec.get("needs_note")),
                "mess_dependent": bool(rec.get("mess_dependent")),
                "primary_failure_reason": _primary_failure_reason(rec),
                "failure_reasons": rec.get("failure_reasons") or [],
                "prompt": snap.get("prompt", ""),
                "answer_contract": snap.get("answer_contract", ""),
                "as_of": snap.get("as_of"),
                "gold": snap.get("gold") or {},
                "model_final_text": rec.get("final_text", ""),
                "grade": rec.get("grade") or {},
                "tool_trace": _compact_tool_trace(rec.get("messages") or []),
                # Blank clinician / Claude audit rubric fields (filled during audit, never used for training!)
                "audit_rubric": {
                    "is_grader_false_negative": None,
                    "fn_category": None,  # equivalence_miss | unit_conversion | citation_alias | contract_ambiguity | true_model_error
                    "auditor": None,
                    "rationale": "",
                },
            }
        )

    meta = {
        "total_trajectories": len(trajectories),
        "total_failures": len(failures),
        "failure_rate": (len(failures) / len(trajectories)) if trajectories else 0.0,
        "exported_count": len(packet),
        "target_count": target_count,
        "unique_patients": len({str(p.get("patient_id") or "") for p in packet if p.get("patient_id")}),
        "by_family": dict(sorted(Counter(str(p.get("family") or "unknown") for p in packet).items())),
        "by_primary_failure_reason": dict(
            sorted(Counter(str(p.get("primary_failure_reason") or "unknown") for p in packet).items())
        ),
        "by_profile": dict(sorted(Counter(str(p.get("profile") or "unknown") for p in packet).items())),
    }
    return packet, meta


def render_fn_audit_markdown(packet: Sequence[dict[str, Any]], meta: dict[str, Any]) -> str:
    lines = [
        "# Pillar-5 Grader False-Negative (FN) Audit Packet",
        "",
        "> **Provenance Note:** Audit judgments (clinician or Claude API) are STRICTLY for verifier calibration & bug-fixing (`FN gap < 2.0 pts`). NEVER feed commercial API outputs into training data or RL reward signals.",
        "",
        "## Packet Summary",
        "",
        f"- **Evaluated episodes**: `{meta['total_trajectories']}` (`{meta['total_failures']}` failures, `{meta['failure_rate']*100:.1f}%` failure rate)",
        f"- **Exported stratified failures**: `{meta['exported_count']}` across `{meta['unique_patients']}` unique patients",
        f"- **By failure reason**: `{json.dumps(meta['by_primary_failure_reason'])}`",
        f"- **By family**: `{json.dumps(meta['by_family'])}`",
        "",
        "## Audit Cases",
        "",
    ]
    for item in packet:
        gold_str = json.dumps(item.get("gold", {}), ensure_ascii=False)
        grade = item.get("grade") or {}
        lines.extend(
            [
                f"### `{item['audit_id']}` — `{item['task_id']}` (`{item['family']}` / `{item['profile']}`)",
                "",
                f"- **Patient**: `{item['patient_id']}` | **Negative**: `{item['negative']}` | **Needs note**: `{item['needs_note']}` | **Messy**: `{item['mess_dependent']}`",
                f"- **Primary failure**: `{item['primary_failure_reason']}` | **All reasons**: `{item['failure_reasons']}`",
                f"- **Scores**: `answer_success={grade.get('answer_success')}`, `cite_recall={grade.get('citation_recall')}`, `cite_prec={grade.get('evidence_precision')}`, `reward={grade.get('reward')}`",
                f"- **Prompt**: {item['prompt']}",
                f"- **Gold**: `{gold_str[:500]}`",
                f"- **Model final reply**: `{str(item['model_final_text'])[:500]}`",
                f"- **Tool calls**: `{len(item['tool_trace'])}` steps",
                "- **Auditor verdict**: `[ ] True Model Error  [ ] Grader False Negative` — Notes: _______________",
                "",
            ]
        )
    return "\n".join(lines)


def summarize_completed_fn_audit(
    audited_rows: Sequence[dict[str, Any]],
    *,
    overall_failure_rate: float | None = None,
    max_fn_gap_pts: float = 2.0,
    n_resamples: int = 1000,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Score completed audit rows and evaluate the Pillar-5 `< 2.0 pts` Grader FN gate."""
    labeled = [
        r
        for r in audited_rows
        if isinstance(r.get("audit_rubric"), dict)
        and r["audit_rubric"].get("is_grader_false_negative") is not None
    ]
    if not labeled:
        return {
            "n_labeled": 0,
            "fn_rate_among_failures": None,
            "estimated_fn_gap_pts": None,
            "gate_passed": False,
            "reason": "no_labeled_audit_rows",
        }
    vals = [1.0 if bool(r["audit_rubric"]["is_grader_false_negative"]) else 0.0 for r in labeled]
    pids = [str(r.get("patient_id") or "") for r in labeled]
    boot = patient_cluster_bootstrap(vals, pids, n_resamples=n_resamples, seed=seed)
    fail_rate = 1.0 if overall_failure_rate is None else float(overall_failure_rate)
    fn_gap_pts = boot["mean"] * fail_rate * 100.0
    fn_gap_ci_hi_pts = boot["ci_high"] * fail_rate * 100.0
    fn_gap_ci_lo_pts = boot["ci_low"] * fail_rate * 100.0
    by_cat = Counter(str(r["audit_rubric"].get("fn_category") or "unspecified") for r in labeled if r["audit_rubric"].get("is_grader_false_negative"))
    return {
        "n_labeled": len(labeled),
        "n_patients": boot["n_patients"],
        "n_grader_fn": int(sum(vals)),
        "fn_rate_among_failures": boot,
        "overall_failure_rate": fail_rate,
        "estimated_fn_gap_pts": fn_gap_pts,
        "estimated_fn_gap_ci_pts": [fn_gap_ci_lo_pts, fn_gap_ci_hi_pts],
        "max_fn_gap_pts": max_fn_gap_pts,
        "gate_passed": fn_gap_pts < max_fn_gap_pts,
        "fn_categories": dict(sorted(by_cat.items())),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export 200-episode stratified Grader FN audit packet & score Pillar-5 FN gate")
    p.add_argument("--trajectories", default=None, help="Input trajectories.jsonl from eval_v1.py")
    p.add_argument("--output-dir", default=None, help="Directory for fn_audit_packet.{jsonl,md} and summary")
    p.add_argument("--target-count", type=int, default=200)
    p.add_argument("--max-per-patient", type=int, default=4)
    p.add_argument("--seed", type=int, default=20261201)
    p.add_argument("--summarize-audits", default=None, help="Score a completed audited JSONL against the <2.0 pts gate")
    p.add_argument("--overall-failure-rate", type=float, default=None, help="Overall failure rate for FN gap projection")
    p.add_argument("--max-fn-gap-pts", type=float, default=2.0)
    p.add_argument("--report-out", default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.summarize_audits:
        rows = read_jsonl(args.summarize_audits)
        res = summarize_completed_fn_audit(
            rows,
            overall_failure_rate=args.overall_failure_rate,
            max_fn_gap_pts=float(args.max_fn_gap_pts),
            seed=int(args.seed),
        )
        if args.report_out:
            atomic_write_json(args.report_out, res)
        print(
            f"[export_fn_audit_packet] labeled={res['n_labeled']} fn_gap={res.get('estimated_fn_gap_pts')} pts "
            f"gate_passed={res['gate_passed']}"
        )
        return 0 if res["gate_passed"] else 2

    if not args.trajectories or not args.output_dir:
        raise SystemExit("--trajectories and --output-dir are required unless --summarize-audits is set")
    trajs = read_jsonl(args.trajectories)
    packet, meta = build_fn_audit_packet(
        trajs,
        target_count=int(args.target_count),
        max_per_patient=int(args.max_per_patient),
        seed=int(args.seed),
    )
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "fn_audit_packet.jsonl", packet)
    atomic_write_text(out_dir / "fn_audit_packet.md", render_fn_audit_markdown(packet, meta))
    atomic_write_json(out_dir / "fn_audit_meta.json", meta)
    print(
        f"[export_fn_audit_packet] exported={meta['exported_count']}/{meta['total_failures']} failures "
        f"({meta['unique_patients']} patients) -> {out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
