#!/usr/bin/env python3
"""Pillar-5 Online RL Watchdog for live `prime-rl` training runs.

Parses live `prime-rl` FileMonitor JSONL metrics (`metrics.jsonl`) and optional periodic
eval/episode JSONLs, triggering structured JSON alerts (`watchdog_alerts.jsonl`) and a
clean atomic stop-file marker (`WATCHDOG_STOP`) whenever any Pillar-5 safety gate trips:
  1. `answerable_abstention_rate` spikes > +5.0% (+0.05) over baseline
  2. `clean_twin` strict accuracy drops > 2.0 pts (-0.02) below baseline
  3. `mismatch_kl/all/mean` exceeds 0.015 (for `kl_patience` consecutive steps)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import signal
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import atomic_write_json, read_jsonl

# Metric key aliases emitted by prime-rl FileMonitor / orchestrator / custom evaluators
_KL_KEYS = (
    "mismatch_kl/all/mean",
    "mismatch_kl/mean",
    "trainer/mismatch_kl/all/mean",
    "mismatch_kl",
)
_ABSTENTION_POS_KEYS = (
    "answerable_abstention_rate",
    "answerable_abstention_pos",
    "train/metrics/answerable_abstention_pos/mean",
    "eval/metrics/answerable_abstention_pos/mean",
    "metrics/answerable_abstention_pos/mean",
    "workflow_metrics/answerable_abstention_pos/mean",
)
_ABSTENTION_RAW_KEYS = (
    "train/metrics/answerable_abstention/mean",
    "eval/metrics/answerable_abstention/mean",
    "metrics/answerable_abstention/mean",
    "workflow_metrics/answerable_abstention/mean",
    "answerable_abstention",
)
_POSITIVE_FRAC_KEYS = (
    "train/metrics/is_positive_task/mean",
    "eval/metrics/is_positive_task/mean",
    "metrics/is_positive_task/mean",
    "workflow_metrics/is_positive_task/mean",
    "is_positive_task",
)
_CLEAN_TWIN_KEYS = (
    "clean_twin_strict_success",
    "clean_twin_accuracy",
    "eval/clean_twin/strict_success",
    "train/metrics/clean_twin_strict_success/mean",
    "eval/metrics/clean_twin_strict_success/mean",
    "metrics/clean_twin_strict_success/mean",
    "workflow_metrics/clean_twin_strict_success/mean",
    "clean_twin/strict_success",
)


def _extract_first_float(
    row: dict[str, Any],
    candidates: Sequence[str],
    suffix_fallbacks: Sequence[str] = (),
) -> float | None:
    for key in candidates:
        val = row.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    for suffix in suffix_fallbacks:
        for k, v in row.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool) and k.endswith(suffix):
                return float(v)
    return None


def _extract_abstention_rate(row: dict[str, Any]) -> float | None:
    """Extract undiluted positive-task answerable abstention rate.

    Prefers explicit positive-only `answerable_abstention_pos` / `answerable_abstention_rate`.
    Falls back to raw `answerable_abstention`, de-diluting by `is_positive_task` when present.
    """
    pos_only = _extract_first_float(
        row,
        _ABSTENTION_POS_KEYS,
        suffix_fallbacks=("answerable_abstention_pos/mean", "answerable_abstention_pos"),
    )
    if pos_only is not None:
        return pos_only

    raw = _extract_first_float(
        row,
        _ABSTENTION_RAW_KEYS,
        suffix_fallbacks=("answerable_abstention/mean", "answerable_abstention"),
    )
    if raw is None:
        return None
    pos_frac = _extract_first_float(
        row,
        _POSITIVE_FRAC_KEYS,
        suffix_fallbacks=("is_positive_task/mean", "is_positive_task"),
    )
    if pos_frac is not None and pos_frac > 1e-9:
        return min(1.0, raw / pos_frac)
    return raw


def _discover_metrics_files(run_dir: Path) -> list[Path]:
    candidates = [
        run_dir / "metrics.jsonl",
        run_dir / "monitor" / "metrics.jsonl",
        run_dir / "monitors" / "metrics.jsonl",
        run_dir / "file_monitor" / "metrics.jsonl",
    ]
    found = [p for p in candidates if p.is_file()]
    if not found and run_dir.is_dir():
        found = sorted(run_dir.rglob("metrics.jsonl"))
    return found


def _compute_episode_clean_twin_and_abstention(episodes: Sequence[dict[str, Any]]) -> dict[int, dict[str, float]]:
    """Aggregate `clean_twin_strict_success` and `answerable_abstention_rate` per step from episode JSONLs."""
    by_step: dict[int, list[dict[str, Any]]] = {}
    for ep in episodes:
        step = int(ep.get("step", 0))
        by_step.setdefault(step, []).append(ep)
    out: dict[int, dict[str, float]] = {}
    for step, rows in sorted(by_step.items()):
        entry: dict[str, float] = {}
        clean = [r for r in rows if not r.get("mess_dependent")]
        if clean:
            entry["clean_twin_strict_success"] = sum(1.0 for r in clean if r.get("strict_success")) / len(clean)
        pos = [r for r in rows if not r.get("negative")]
        if pos:
            entry["answerable_abstention_rate"] = sum(1.0 for r in pos if r.get("answerable_abstention")) / len(pos)
        out[step] = entry
    return out


def evaluate_watchdog_logs(
    metric_rows: Sequence[dict[str, Any]],
    *,
    episode_rows: Sequence[dict[str, Any]] = (),
    baseline_abstention: float | None = None,
    baseline_clean_twin: float | None = None,
    max_abstention_spike: float = 0.05,
    max_clean_twin_drop: float = 0.02,
    max_mismatch_kl: float = 0.015,
    kl_patience: int = 2,
    rolling_window: int = 10,
    metric_patience: int = 3,
    min_step: int = 1,
    behavioral_min_step: int | None = None,
) -> dict[str, Any]:
    """Evaluate all Pillar-5 online RL gates across chronological metric & episode rows.

    - `mismatch_kl_spike` is checked directly on every step (with `kl_patience` consecutive steps).
    - `answerable_abstention_spike` and `clean_twin_regression` are gated against either:
        (a) fixed `eval/*` rows directly (low variance), OR
        (b) a rolling window (`rolling_window`, default 10) of `train/*` steps with `metric_patience`
            (default 3) consecutive window breaches after `behavioral_min_step`, preventing single-batch
            stochastic variance from falsely sending SIGTERM!
    """
    # Merge step-indexed rows cleanly, skipping wall-time monitor rows with `step: null`.
    merged_by_step: dict[int, dict[str, Any]] = {}
    for row in metric_rows:
        raw_step = row.get("step")
        if raw_step is None or isinstance(raw_step, bool):
            continue
        try:
            step = int(raw_step)
        except (TypeError, ValueError):
            continue
        dst = merged_by_step.setdefault(step, {"step": step})
        dst.update(row)

    for step, ep_metrics in _compute_episode_clean_twin_and_abstention(episode_rows).items():
        dst = merged_by_step.setdefault(step, {"step": step})
        for k, v in ep_metrics.items():
            dst.setdefault(k, v)

    ordered_steps = sorted(merged_by_step.keys())
    win = max(1, int(rolling_window))
    beh_patience = max(1, int(metric_patience))
    beh_min_step = behavioral_min_step if behavioral_min_step is not None else max(min_step, win)

    base_abst = baseline_abstention
    base_clean = baseline_clean_twin
    kl_streak = 0
    abst_streak = 0
    clean_streak = 0
    train_abst_hist: list[float] = []
    train_clean_hist: list[float] = []
    alerts: list[dict[str, Any]] = []
    latest_snapshot: dict[str, Any] = {}

    for step in ordered_steps:
        row = merged_by_step[step]
        kl = _extract_first_float(row, _KL_KEYS, suffix_fallbacks=("mismatch_kl/all/mean",))

        # Distinguish low-variance fixed eval rows from noisy single-batch train rows!
        eval_clean = _extract_first_float(
            row,
            ("eval/clean_twin/strict_success", "eval/metrics/clean_twin_strict_success/mean"),
        )
        eval_abst = _extract_first_float(
            row,
            ("eval/metrics/answerable_abstention_pos/mean", "eval/metrics/answerable_abstention/mean"),
        )
        abst = _extract_abstention_rate(row)
        clean = _extract_first_float(
            row,
            _CLEAN_TWIN_KEYS,
            suffix_fallbacks=("clean_twin_strict_success/mean", "clean_twin_strict_success"),
        )

        is_eval_clean = eval_clean is not None or (clean is not None and any(k in row for k in ("clean_twin_strict_success", "clean_twin_accuracy")))
        is_eval_abst = eval_abst is not None or (abst is not None and "answerable_abstention_rate" in row)

        if not is_eval_abst and abst is not None:
            train_abst_hist.append(abst)
        if not is_eval_clean and clean is not None:
            train_clean_hist.append(clean)

        # Initialize baseline cleanly: prefer explicit baseline or eval baseline, else average of first `win` train steps!
        if base_abst is None:
            if is_eval_abst and abst is not None:
                base_abst = abst
            elif len(train_abst_hist) >= win:
                base_abst = sum(train_abst_hist[:win]) / len(train_abst_hist[:win])
        if base_clean is None:
            if is_eval_clean and clean is not None:
                base_clean = clean
            elif len(train_clean_hist) >= win:
                base_clean = sum(train_clean_hist[:win]) / len(train_clean_hist[:win])

        eff_abst = abst if is_eval_abst else (
            sum(train_abst_hist[-win:]) / len(train_abst_hist[-win:]) if len(train_abst_hist) >= win else None
        )
        eff_clean = clean if is_eval_clean else (
            sum(train_clean_hist[-win:]) / len(train_clean_hist[-win:]) if len(train_clean_hist) >= win else None
        )

        latest_snapshot = {
            "step": step,
            "mismatch_kl": kl,
            "answerable_abstention_rate": eff_abst if eff_abst is not None else abst,
            "clean_twin_strict_success": eff_clean if eff_clean is not None else clean,
        }

        if step < min_step:
            continue

        # Gate 1: answerable_abstention_rate spike > +5% over baseline
        if eff_abst is not None and base_abst is not None and (is_eval_abst or step >= beh_min_step):
            delta_abst = eff_abst - base_abst
            if delta_abst > max_abstention_spike + 1e-12:
                abst_streak += 1
                needed = 1 if is_eval_abst else beh_patience
                if abst_streak >= needed:
                    alerts.append(
                        {
                            "rule": "answerable_abstention_spike",
                            "severity": "critical",
                            "step": step,
                            "source": "eval" if is_eval_abst else f"train_rolling_{win}",
                            "baseline": base_abst,
                            "observed": eff_abst,
                            "delta": delta_abst,
                            "threshold": max_abstention_spike,
                            "consecutive_steps": abst_streak,
                            "message": (
                                f"step={step}: answerable_abstention_rate spiked +{delta_abst*100:.2f} pts "
                                f"({base_abst*100:.2f}% -> {eff_abst*100:.2f}%, limit +{max_abstention_spike*100:.2f} pts)"
                            ),
                        }
                    )
            else:
                abst_streak = 0

        # Gate 2: clean_twin accuracy drop > 2 pts below baseline
        if eff_clean is not None and base_clean is not None and (is_eval_clean or step >= beh_min_step):
            drop_clean = base_clean - eff_clean
            if drop_clean > max_clean_twin_drop + 1e-12:
                clean_streak += 1
                needed = 1 if is_eval_clean else beh_patience
                if clean_streak >= needed:
                    alerts.append(
                        {
                            "rule": "clean_twin_regression",
                            "severity": "critical",
                            "step": step,
                            "source": "eval" if is_eval_clean else f"train_rolling_{win}",
                            "baseline": base_clean,
                            "observed": eff_clean,
                            "drop": drop_clean,
                            "threshold": max_clean_twin_drop,
                            "consecutive_steps": clean_streak,
                            "message": (
                                f"step={step}: clean_twin accuracy dropped -{drop_clean*100:.2f} pts "
                                f"({base_clean*100:.2f}% -> {eff_clean*100:.2f}%, limit -{max_clean_twin_drop*100:.2f} pts)"
                            ),
                        }
                    )
            else:
                clean_streak = 0

        # Gate 3: mismatch_kl/all/mean > 0.015 (checked immediately on every step!)
        if kl is not None:
            if kl > max_mismatch_kl + 1e-12:
                kl_streak += 1
                if kl_streak >= max(1, kl_patience):
                    alerts.append(
                        {
                            "rule": "mismatch_kl_spike",
                            "severity": "critical",
                            "step": step,
                            "observed": kl,
                            "threshold": max_mismatch_kl,
                            "consecutive_steps": kl_streak,
                            "message": (
                                f"step={step}: mismatch_kl/all/mean={kl:.5f} exceeded limit {max_mismatch_kl:.5f} "
                                f"({kl_streak} consecutive step(s))"
                            ),
                        }
                    )
            else:
                kl_streak = 0

    return {
        "triggered": len(alerts) > 0,
        "triggered_rules": sorted({a["rule"] for a in alerts}),
        "n_steps_evaluated": len(ordered_steps),
        "baselines": {
            "answerable_abstention_rate": base_abst,
            "clean_twin_strict_success": base_clean,
        },
        "thresholds": {
            "max_abstention_spike": max_abstention_spike,
            "max_clean_twin_drop": max_clean_twin_drop,
            "max_mismatch_kl": max_mismatch_kl,
            "kl_patience": kl_patience,
            "rolling_window": win,
            "metric_patience": beh_patience,
            "behavioral_min_step": beh_min_step,
        },
        "latest": latest_snapshot,
        "alerts": alerts,
    }


def _write_watchdog_outputs(
    *,
    output_dir: Path,
    result: dict[str, Any],
    stop_file_name: str = "WATCHDOG_STOP",
    signal_pid: int | None = None,
) -> Path | None:
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now(dt.timezone.utc).isoformat()
    atomic_write_json(output_dir / "watchdog_status.json", {"timestamp": ts, **result})

    if not result["triggered"]:
        return None

    alerts_path = output_dir / "watchdog_alerts.jsonl"
    with alerts_path.open("a", encoding="utf-8") as fh:
        for alert in result["alerts"]:
            fh.write(json.dumps({"timestamp": ts, **alert}, ensure_ascii=False) + "\n")

    stop_path = output_dir / stop_file_name
    atomic_write_json(
        stop_path,
        {
            "timestamp": ts,
            "action": "STOP_RL_RUN",
            "triggered_rules": result["triggered_rules"],
            "baselines": result["baselines"],
            "latest": result["latest"],
            "alerts": result["alerts"],
        },
    )

    if signal_pid is not None and signal_pid > 1:
        try:
            os.kill(signal_pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    return stop_path


def _load_current_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metric_rows: list[dict[str, Any]] = []
    files: list[Path] = []
    if args.metrics_jsonl:
        for p in args.metrics_jsonl:
            pp = Path(p)
            if pp.is_file():
                files.append(pp)
    if args.run_dir:
        for pp in _discover_metrics_files(Path(args.run_dir)):
            if pp not in files:
                files.append(pp)
    for fp in files:
        try:
            metric_rows.extend(read_jsonl(fp))
        except json.JSONDecodeError:
            # Handle partially flushed line during live tailing
            with fp.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        metric_rows.append(json.loads(s))
                    except json.JSONDecodeError:
                        continue

    ep_rows: list[dict[str, Any]] = []
    if args.episodes_jsonl and Path(args.episodes_jsonl).is_file():
        ep_rows = read_jsonl(args.episodes_jsonl)
    return metric_rows, ep_rows


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pillar-5 Online RL Watchdog for prime-rl runs")
    p.add_argument("--run-dir", default=None, help="prime-rl output_dir to monitor for metrics.jsonl")
    p.add_argument("--metrics-jsonl", action="append", default=None, help="Explicit metrics.jsonl file(s)")
    p.add_argument("--episodes-jsonl", default=None, help="Optional eval/episode JSONL for clean_twin/abstention")
    p.add_argument("--output-dir", required=True, help="Directory for watchdog_status.json, alerts, and WATCHDOG_STOP")
    p.add_argument("--baseline-abstention", type=float, default=None, help="Baseline step-0 answerable abstention rate")
    p.add_argument("--baseline-clean-twin", type=float, default=None, help="Baseline step-0 clean_twin strict accuracy")
    p.add_argument("--max-abstention-spike", type=float, default=0.05, help="Max allowed +abstention spike (default 0.05)")
    p.add_argument("--max-clean-twin-drop", type=float, default=0.02, help="Max allowed clean_twin drop (default 0.02)")
    p.add_argument("--max-mismatch-kl", type=float, default=0.015, help="Max allowed mismatch_kl/all/mean (default 0.015)")
    p.add_argument("--kl-patience", type=int, default=2, help="Consecutive steps above KL cap before stopping")
    p.add_argument("--rolling-window", type=int, default=10, help="Rolling window of train steps for behavioral gates")
    p.add_argument("--metric-patience", type=int, default=3, help="Consecutive rolling-window breaches before stopping")
    p.add_argument("--min-step", type=int, default=1, help="First step eligible to trigger KL stop alerts")
    p.add_argument("--behavioral-min-step", type=int, default=None, help="First step eligible for train behavioral gates (default: max(min_step, rolling_window))")
    p.add_argument("--stop-file-name", default="WATCHDOG_STOP")
    p.add_argument("--watch", action="store_true", help="Continuously poll logs until triggered or parent exits")
    p.add_argument("--poll-interval", type=float, default=30.0)
    p.add_argument("--watch-pid", type=int, default=None, help="Exit --watch loop when this PID terminates")
    p.add_argument("--signal-pid", type=int, default=None, help="Optional PID to send SIGTERM when stop triggers")
    p.add_argument("--fail-on-trigger", action="store_true", help="Return exit code 2 when any gate triggers")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.output_dir)

    while True:
        metric_rows, ep_rows = _load_current_rows(args)
        result = evaluate_watchdog_logs(
            metric_rows,
            episode_rows=ep_rows,
            baseline_abstention=args.baseline_abstention,
            baseline_clean_twin=args.baseline_clean_twin,
            max_abstention_spike=float(args.max_abstention_spike),
            max_clean_twin_drop=float(args.max_clean_twin_drop),
            max_mismatch_kl=float(args.max_mismatch_kl),
            kl_patience=int(args.kl_patience),
            rolling_window=int(args.rolling_window),
            metric_patience=int(args.metric_patience),
            min_step=int(args.min_step),
            behavioral_min_step=args.behavioral_min_step,
        )
        stop_path = _write_watchdog_outputs(
            output_dir=out_dir,
            result=result,
            stop_file_name=args.stop_file_name,
            signal_pid=args.signal_pid,
        )
        if result["triggered"]:
            print(
                f"[rl_watchdog] TRIGGERED rules={result['triggered_rules']} "
                f"stop_file={stop_path} alerts={len(result['alerts'])}"
            )
            return 2 if args.fail_on_trigger else 0

        if not args.watch:
            print(
                f"[rl_watchdog] HEALTHY steps={result['n_steps_evaluated']} "
                f"latest={json.dumps(result['latest'])}"
            )
            return 0

        if args.watch_pid is not None:
            try:
                os.kill(args.watch_pid, 0)
            except ProcessLookupError:
                print(f"[rl_watchdog] Watched PID {args.watch_pid} exited; watchdog shutting down cleanly.")
                return 0
        time.sleep(max(1.0, float(args.poll_interval)))


if __name__ == "__main__":
    raise SystemExit(main())
