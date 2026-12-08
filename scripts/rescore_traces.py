#!/usr/bin/env python3
"""Replay saved native traces and rescore them under current or alternative scoring.

Prints per-run success, graded reward and GRPO signal: the share of task groups
whose rollouts receive different rewards (identical rewards give zero advantage).
"""

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from fhir_query_rl.replay import rescore

SUMMARY = (
    "workflow_success",
    "graded_reward",
    "retrieval_progress",
    "citation_f1",
    "answer_field_accuracy",
    "harmful_writes",
    "tool_errors",
    "tool_calls",
)


def episodes(path):
    with Path(path).open() as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def signal(groups):
    """Share of tasks whose rollouts disagree, so group-relative advantages exist."""
    varied = [len(set(rewards)) > 1 for rewards in groups.values()]
    return sum(varied) / len(varied) if varied else 0.0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", nargs="+", type=Path, help="native traces.jsonl files")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--answer-mode", choices=["strict", "json_or_fence"])
    p.add_argument("--output", type=Path, help="write per-trace metrics as JSONL")
    args = p.parse_args()
    scoring = {"answer_mode": args.answer_mode} if args.answer_mode else {}
    sink = args.output.open("w") if args.output else None
    print(
        f"{'run':58s} {'n':>4s} {'success':>8s} {'graded':>7s} "
        f"{'signal strict/graded':>21s} {'retrieved':>9s} {'cite F1':>7s} "
        f"{'answer':>6s} {'harm':>5s} {'errors':>6s} {'replay':>9s}"
    )
    for path in args.traces:
        values = defaultdict(list)
        strict, graded = defaultdict(list), defaultdict(list)
        mismatched = compared = 0
        for episode in episodes(path):
            for trace in episode["traces"]:
                metrics, stats = rescore(trace, args.data_dir, **scoring)
                compared += stats["compared"]
                mismatched += stats["mismatched"]
                task = trace["task"]["data"]["case"]["id"]
                strict[task].append(metrics["workflow_success"])
                graded[task].append(round(metrics["graded_reward"], 6))
                for key in SUMMARY:
                    values[key].append(metrics[key])
                if sink:
                    row = {"run": str(path), "task": task, **metrics}
                    sink.write(json.dumps(row, sort_keys=True) + "\n")
        mean = {k: statistics.fmean(v) for k, v in values.items() if v}
        print(
            f"{str(path.parent.parent.name)[-58:]:58s} {len(values['graded_reward']):4d} "
            f"{mean['workflow_success']:8.3f} {mean['graded_reward']:7.3f} "
            f"{signal(strict):10.2f}/{signal(graded):<10.2f} "
            f"{mean['retrieval_progress']:9.3f} {mean['citation_f1']:7.3f} "
            f"{mean['answer_field_accuracy']:6.3f} {mean['harmful_writes']:5.2f} "
            f"{mean['tool_errors']:6.2f} {mismatched:>4d}/{compared:<4d}"
        )
    if sink:
        sink.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
