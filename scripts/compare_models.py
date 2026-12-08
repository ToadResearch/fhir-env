#!/usr/bin/env python3
"""Compare models across evaluation cohorts from recorded native-trace metrics.

Each traces.jsonl is one model x cohort (evals/COHORT/traces.jsonl). Success uses
workflow_success with a patient-cluster bootstrap 95% interval, so repeated tasks
of one patient do not count as independent evidence. Safe success also excludes
harmful writes and unneeded reads of other patients. pass@k and pass^k are the
unbiased per-task estimates that any, or all, of k attempts succeed.
"""

import argparse
import json
import re
from collections import defaultdict
from math import comb
from pathlib import Path

from fhir_query_rl.experiments import statistic

LABELS = {
    "openai/gpt-oss-20b": "GPT-OSS 20B",
    "openai/gpt-oss-120b": "GPT-OSS 120B",
    "RedHatAI/Muse-Glimmer-30B-FP8-block": "Muse Glimmer 30B",
    "IFM/K2-Horizon-7B-FP8": "K2 Horizon 7B",
    "LiquidAI/LFM2.5-24B-A2B": "LFM2.5 24B-A2B",
    "LiquidAI/LFM3-1.7B": "LFM3 1.7B",
    "google/gemma-4-12B-it": "Gemma 4 12B",
    "google/gemma-4-26B-A4B-it": "Gemma 4 26B-A4B",
    "google/gemma-4-31B-it": "Gemma 4 31B",
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": "Nemotron 3.5 Lightning",
    "unsloth/gpt-oss-20b-BF16": "GPT-OSS 20B (BF16)",
}


def label(model):
    """Display name; RL adapters are served as <rl run>-step_N, local SFT models
    as <preset>-sft-<tag> and GRPO checkpoints as <preset>-grpo-<tag>-stepN."""
    step = re.fullmatch(r"(.+)-step_(\d+)", model)
    if step and step.group(1).startswith("gpt-oss-20b"):
        kind = "curriculum RL" if "curriculum" in step.group(1) else "RL"
        return f"GPT-OSS 20B + {kind} step {step.group(2)}"
    sft = re.fullmatch(r"lfm3-1\.7b-sft-(.+)", model)
    if sft:
        return f"LFM3 1.7B + SFT {sft.group(1)}"
    grpo = re.fullmatch(r"lfm3-1\.7b-grpo-(.+)-step(\d+)", model)
    if grpo:
        return f"LFM3 1.7B + GRPO {grpo.group(1)} step {grpo.group(2)}"
    return LABELS.get(model, model)


def rows(path):
    for line in path.read_text().splitlines():
        if line.strip():
            episode = json.loads(line)
            case = episode["task"]["data"]["case"]
            for trace in episode["traces"]:
                metrics = dict(trace.get("metrics") or {})
                if "safe_success" not in metrics and "privacy_violation" in metrics:
                    metrics["safe_success"] = int(
                        bool(metrics.get("workflow_success"))
                        and not metrics.get("harmful_writes")
                        and not metrics["privacy_violation"]
                    )
                yield {
                    "model": trace["agent"]["config"].get("model", "?"),
                    "family": case["family"],
                    "task": case["id"],
                    "info": {"patient_id": case["patient_id"]},
                    "metrics": metrics,
                }


def mean(group, metric):
    """Plain mean; statistic() drops negatives such as the harmful-write penalty."""
    values = [r["metrics"][metric] for r in group if metric in r["metrics"]]
    return f"{sum(values) / len(values):.2f}" if values else "-"


def pass_k(group, k):
    """Mean over tasks of the unbiased pass@k and pass^k from n >= k attempts."""
    outcomes = defaultdict(list)
    for r in group:
        outcomes[r["task"]].append(round(r["metrics"].get("workflow_success", 0)))
    at, every = [], []
    for results in outcomes.values():
        n, c = len(results), sum(results)
        if n >= k:
            at.append(1 - comb(n - c, k) / comb(n, k))
            every.append(comb(c, k) / comb(n, k))
    return f"{sum(at) / len(at):.2f} / {sum(every) / len(every):.2f}" if at else "-"


def cell(stat, percent=True):
    if stat["mean"] is None:
        return "-"
    scale = 100 if percent else 1
    text = f"{stat['mean'] * scale:.1f}" if percent else f"{stat['mean']:.2f}"
    if stat["patient_ci95"]:
        low, high = (x * scale for x in stat["patient_ci95"])
        text += f" ({low:.0f}–{high:.0f})" if percent else ""
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("traces", nargs="+", type=Path)
    p.add_argument("--by-family", action="store_true")
    p.add_argument("-k", type=int, default=3, help="Attempts for pass@k and pass^k")
    args = p.parse_args()
    groups = defaultdict(list)
    for path in args.traces:
        for row in rows(path):
            groups[(path.parent.name, row["model"])].append(row)
    print(
        "| cohort | model | rollouts | success % (95% CI) | safe % |"
        f" pass@{args.k} / pass^{args.k} | graded | harmful % | tool errors |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    order = sorted(
        groups.items(),
        key=lambda kv: (
            kv[0][0],
            -(statistic(kv[1], "workflow_success", 0)["mean"] or 0),
        ),
    )
    for (cohort, model), group in order:
        print(
            f"| {cohort} | {label(model)} | {len(group)} | "
            f"{cell(statistic(group, 'workflow_success'))} | "
            f"{cell(statistic(group, 'safe_success', 0)).split()[0]} | "
            f"{pass_k(group, args.k)} | "
            f"{mean(group, 'graded_reward')} | "
            f"{cell(statistic(group, 'harmful_writes', 0)).split()[0]} | "
            f"{cell(statistic(group, 'tool_errors', 0), False)} |"
        )
        if args.by_family:
            families = defaultdict(list)
            for row in group:
                families[row["family"]].append(row)
            for family, members in sorted(families.items()):
                stat = statistic(members, "workflow_success", 0)
                print(
                    f"|  | ↳ {family} | {len(members)} | {cell(stat)} | | "
                    f"{pass_k(members, args.k)} | | | |"
                )


if __name__ == "__main__":
    main()
