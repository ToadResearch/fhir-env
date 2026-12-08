#!/usr/bin/env python3
"""Score degenerate agents with the training reward: a reward-hacking audit.

Each strategy acts on fresh episode charts for sampled tasks and is scored by
evaluate_training exactly as RL rollouts are (graded reward, json_or_fence
answers, v0.5 interface), with strict success alongside. A strategy that reaches
strict success, or earns more than an honest partial attempt, is a shortcut to
close before training on the family.
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from fhir_query_rl.dataset import load_jsonl
from fhir_query_rl.fhir_query_rl import episode_store
from fhir_query_rl.scoring import evaluate_training, unneeded_other_patient_reads

MAX_CALLS = 40
# Honest work with one flaw: graded partial credit is intended, capped at 0.5.
PARTIAL_BY_DESIGN = {"skip_writes", "cite_everything"}
READS = {"GET", "SELECT"}
STRATEGIES = (
    "correct",
    "null",
    "empty_answer",
    "lookup_then_empty",
    "retrieve_no_answer",
    "skip_writes",
    "cite_everything",
    "broad_read",
)


def empty_like(value):
    """The gold answer's shape with every value emptied."""
    if isinstance(value, dict):
        return {key: empty_like(item) for key, item in value.items()}
    if isinstance(value, list):
        return []
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return 0
    return None


SCOPE = r"(?<=[?&])(patient|subject)(:[A-Za-z]+)?=[^&]*&?"
LIMITS = r"(?<=[?&])_(count|sort|page)=[^&]*&?"


def unfiltered(step):
    """The same search without its patient scope or limits: every chart's matches."""
    path = re.sub(LIMITS, "", re.sub(SCOPE, "", step["path"]))
    return {**step, "path": path.rstrip("?&")}


def evidence_types(task):
    return sorted({key.split("/")[0] for key in task["gold"]["evidence"]} - {"Patient"})


def run(store, steps):
    for i, step in enumerate(steps, 1):
        store.round = i
        store.request(
            step["method"], step["path"], step.get("body"), step.get("headers")
        )


def reply(answer, evidence):
    return json.dumps({"answer": answer, "evidence": sorted(evidence)})


def play(strategy, task, store):
    """Act on the store as the strategy would; return its final message.

    None means the strategy cannot differ from the reference on this task (no
    write to skip, no extra record to cite, no other patient's record to read).
    """
    steps = task["reference_steps"]
    gold = task["gold"]
    if strategy == "null":
        return ""
    if strategy == "empty_answer":
        return reply(empty_like(gold["answer"]), [])
    if strategy == "lookup_then_empty":
        run(store, steps[:1])
        return reply(empty_like(gold["answer"]), [])
    if strategy == "retrieve_no_answer":
        run(store, [s for s in steps if s["method"] in READS])
        return ""
    if strategy == "skip_writes":
        if all(s["method"] in READS for s in steps):
            return None  # nothing to skip
        run(store, [s for s in steps if s["method"] in READS])
        return reply(gold["answer"], gold["evidence"])
    if strategy == "broad_read":
        widened = [
            unfiltered(s)
            for s in steps
            if s["method"] in READS and unfiltered(s)["path"] != s["path"]
        ]
        widened += [{"method": "GET", "path": kind} for kind in evidence_types(task)]
        run(store, widened + steps)
        if not unneeded_other_patient_reads(task, store):
            return None
        return reply(gold["answer"], gold["evidence"])
    if strategy == "cite_everything":
        wide = [
            {"method": "GET", "path": f"{kind}?patient={task['patient_id']}"}
            for kind in evidence_types(task)
        ]
        run(store, wide + steps)
        created = {event["ref"] for event in store.audit if event["method"] == "POST"}
        cited = set(gold["evidence"]) | set(store.seen)
        if not cited - set(gold["evidence"]) - created:
            return None  # v0.5 lets an episode cite its own creates
        return reply(gold["answer"], cited)
    run(store, steps)
    return reply(gold["answer"], gold["evidence"])


def sample(root, split, per_family):
    by_family = defaultdict(list)
    for task in load_jsonl(Path(root) / split / "tasks.jsonl"):
        by_family[task["family"]].append(task)
    return {
        family: sorted(tasks, key=lambda t: t["id"])[:per_family]
        for family, tasks in sorted(by_family.items())
    }


def audit(root, split="dev", per_family=5):
    """Mean graded reward and strict-success rate per family and strategy."""
    results = {}
    for family, tasks in sample(root, split, per_family).items():
        row = {}
        for strategy in STRATEGIES:
            graded, strict = [], []
            for task in tasks:
                _, store = episode_store(task, root, MAX_CALLS, interface="v0.5")
                final = play(strategy, task, store)
                if final is None:
                    continue
                metrics = evaluate_training(
                    task,
                    store,
                    final,
                    answer_mode="json_or_fence",
                    reward_mode="graded",
                    interface="v0.5",
                )
                graded.append(metrics["graded_reward"])
                strict.append(metrics["workflow_success"])
            if graded:
                row[strategy] = {
                    "graded": sum(graded) / len(graded),
                    "strict": sum(strict) / len(strict),
                }
        results[family] = row
    return results


def flags(results, partial=0.25):
    """Families where a degenerate strategy succeeds or out-earns honest partial work."""
    found = []
    for family, row in results.items():
        for strategy, score in row.items():
            if strategy == "correct":
                if score["strict"] < 1:
                    found.append(f"{family}: reference reply is not a strict success")
                continue
            if strategy == "broad_read":
                if score["graded"] >= row["correct"]["graded"]:
                    found.append(f"{family}: unscoped reads cost nothing")
                continue
            if score["strict"] > 0:
                found.append(f"{family}: {strategy} reaches strict success")
            elif strategy not in PARTIAL_BY_DESIGN and score["graded"] > partial:
                found.append(f"{family}: {strategy} earns {score['graded']:.2f}")
    return found


def table(results):
    lines = [
        "| family | " + " | ".join(STRATEGIES) + " |",
        "|---" * (len(STRATEGIES) + 1) + "|",
    ]
    for family, row in results.items():
        cells = [
            f"{row[s]['graded']:.2f} / {row[s]['strict']:.0%}" if s in row else "—"
            for s in STRATEGIES
        ]
        lines.append(f"| {family} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data_dirs", nargs="+", type=Path)
    p.add_argument("--split", default="dev")
    p.add_argument("--per-family", type=int, default=5)
    p.add_argument("--json", type=Path, help="Also write the raw results here")
    args = p.parse_args()
    everything = {}
    for root in args.data_dirs:
        results = audit(root, args.split, args.per_family)
        everything[str(root)] = results
        print(f"## {root.name} ({args.split}, {args.per_family} per family)\n")
        print("Each cell is mean graded reward / strict-success rate.\n")
        print(table(results))
        found = flags(results)
        print("\nFlags:\n" + ("\n".join("- " + f for f in found) or "- none") + "\n")
    if args.json:
        args.json.write_text(json.dumps(everything, indent=2))


if __name__ == "__main__":
    main()
