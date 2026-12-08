#!/usr/bin/env python3
"""Summarize the metrics recorded in native traces, without replaying them."""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

KEYS = (
    "workflow_success",
    "graded_reward",
    "retrieval_progress",
    "citation_f1",
    "answer_field_accuracy",
    "harmful_writes",
    "tool_errors",
    "model_turns",
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", nargs="+", type=Path)
    p.add_argument("--by-family", action="store_true")
    args = p.parse_args()
    print(f"{'run':52s} {'n':>4s} " + " ".join(f"{k[:10]:>10s}" for k in KEYS))
    for path in args.traces:
        groups = defaultdict(lambda: defaultdict(list))
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            episode = json.loads(line)
            family = episode["task"]["data"]["case"]["family"]
            for trace in episode["traces"]:
                metrics = trace.get("metrics") or {}
                for name in ("all", family) if args.by_family else ("all",):
                    for key in KEYS:
                        if isinstance(metrics.get(key), (int, float)):
                            groups[name][key].append(metrics[key])
        for name, values in sorted(groups.items(), key=lambda x: x[0] != "all"):
            label = path.parent.parent.name[-44:] + (
                "" if name == "all" else "/" + name
            )
            n = len(values["workflow_success"])
            print(
                f"{label[-52:]:52s} {n:4d} "
                + " ".join(
                    f"{statistics.fmean(values[k]):10.3f}"
                    if values[k]
                    else f"{'-':>10s}"
                    for k in KEYS
                )
            )


if __name__ == "__main__":
    main()
