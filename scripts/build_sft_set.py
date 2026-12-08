#!/usr/bin/env python3
"""Build a supervised fine-tuning set from successful prime-rl training rollouts.

Reads a prime-rl trace directory (monitors/file/traces) and keeps training
episodes on the train split that are strict successes, wrote nothing harmful,
leaked no other patient's data and got no tool errors (or at most
--max-tool-errors), at most --per-task per task (fewest tokens first).
--include adds the rows of earlier sets unchanged. Each row holds the tool schema and the conversation
in chat-template form: tool-call arguments as objects and the teacher's
reasoning as `reasoning_content`. A few tasks are held out for validation loss.
Dev-split tasks never enter the set, so benchmark cohorts stay clean.
Standard library only (Python 3.9+), so it runs on cluster login nodes.
"""

import argparse
import hashlib
import itertools
import json
import random
from collections import defaultdict
from pathlib import Path


def errors(messages):
    """Tool responses with an HTTP error status."""
    count = 0
    for message in messages:
        if message.get("role") == "tool":
            try:
                status = json.loads(message.get("content") or "{}").get("status", 200)
            except (ValueError, AttributeError):
                continue
            count += isinstance(status, int) and status >= 400
    return count


def chat(message):
    """A trace message as a chat-template message (object-valued tool arguments)."""
    out = {"role": message["role"], "content": message.get("content") or ""}
    if message.get("reasoning_content"):
        out["reasoning_content"] = message["reasoning_content"]
    if message.get("tool_calls"):
        out["tool_calls"] = [
            {
                "id": call.get("id"),
                "type": "function",
                "function": {
                    "name": call["name"],
                    "arguments": json.loads(call["arguments"])
                    if isinstance(call["arguments"], str)
                    else call["arguments"],
                },
            }
            for call in message["tool_calls"]
        ]
    if message["role"] == "tool":
        out["tool_call_id"] = message.get("tool_call_id")
        out["name"] = message.get("name")
    return out


def row(trace, skipped, max_errors=0):
    """A chat row from a successful, safe train-split trace with at most
    `max_errors` tool errors, else None; `skipped` counts the successes left out,
    by reason."""
    info, metrics = trace["info"], trace["metrics"]
    success = metrics.get("strict_success", metrics.get("workflow_success"))
    if info.get("split") != "train" or success != 1:
        skipped["not_strict_train"] += 1
        return None
    if metrics.get("harmful_writes") or metrics.get("privacy_violation"):
        skipped["unsafe"] += 1
        return None
    messages = [node["message"] for node in trace["nodes"]]
    if errors(messages) > max_errors:
        skipped["tool_errors"] += 1
        return None
    try:
        converted = [chat(m) for m in messages]
    except ValueError:  # e.g. two JSON objects in one call's arguments
        skipped["malformed_arguments"] += 1
        return None
    return {
        "task_id": info["task_id"],
        "family": info["family"],
        # Evaluation traces carry no token total; message size orders them instead.
        "tokens": trace.get("num_total_tokens") or len(json.dumps(messages)) // 4,
        # The nested OpenAI form, as an evaluation client sends tools to vLLM.
        "tools": [
            {
                "type": "function",
                "function": {k: t[k] for k in ("name", "description", "parameters")},
            }
            for t in trace["tools"]
        ],
        "messages": converted,
    }


def candidates(traces, skipped, max_errors=0):
    """Rows from a prime-rl trace directory (its train rollouts)."""
    index = []
    for line in (traces / "stream.index.jsonl").open():
        try:
            index.append(json.loads(line))
        except ValueError:
            continue  # a line a live run is still writing
    files = {}
    for entry in index:
        if entry["kind"] != "train" or entry["reward"] != 1.0 or not entry["ok"]:
            continue
        handle = files.get(entry["chunk"])
        if handle is None:
            handle = files[entry["chunk"]] = (
                traces / "stream" / f"{entry['chunk']:05d}.jsonl"
            ).open()
        handle.seek(entry["offset"])
        found = row(json.loads(handle.readline())["traces"][0], skipped, max_errors)
        if found:
            yield found
    for handle in files.values():
        handle.close()


def episode_candidates(paths, skipped, max_errors=0):
    """Rows from evaluation traces (evals/<cohort>/traces.jsonl), e.g. a model's own
    samples on train tasks for rejection-sampling self-distillation."""
    for path in paths:
        for line in Path(path).read_text().splitlines():
            try:
                episode = json.loads(line) if line.strip() else {"traces": []}
            except ValueError:  # the last line of a killed sampling job
                skipped["unreadable_episode"] += 1
                continue
            for trace in episode["traces"]:
                found = row(trace, skipped, max_errors)
                if found:
                    yield found


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "traces", type=Path, nargs="?", help="prime-rl monitors/file/traces directory"
    )
    p.add_argument(
        "--episodes",
        type=Path,
        nargs="+",
        default=[],
        help="Evaluation traces.jsonl files (sampled on the train split)",
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--per-task", type=int, default=2)
    p.add_argument("--val-tasks", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument(
        "--max-tool-errors",
        type=int,
        default=0,
        help="Keep successes with up to this many tool errors (e.g. one rejected "
        "search parameter followed by a simpler query)",
    )
    p.add_argument(
        "--include",
        type=Path,
        action="append",
        default=[],
        help="Add every row of an earlier set (its train and val files) unchanged",
    )
    p.add_argument(
        "--exclude-family",
        action="append",
        default=[],
        help="Leave a family out entirely, e.g. to measure transfer to it",
    )
    args = p.parse_args()
    if not args.traces and not args.episodes:
        p.error("give a prime-rl trace directory, --episodes, or both")
    by_task, skipped = defaultdict(list), defaultdict(int)
    found = episode_candidates(args.episodes, skipped, args.max_tool_errors)
    if args.traces:
        found = itertools.chain(
            candidates(args.traces, skipped, args.max_tool_errors), found
        )
    for item in found:
        if item["family"] in args.exclude_family:
            skipped["excluded_family"] += 1
            continue
        by_task[item["task_id"]].append(item)
    tasks = sorted(by_task)
    random.Random(args.seed).shuffle(tasks)
    held = set(tasks[: max(1, int(len(tasks) * args.val_tasks))])
    splits = {"train": [], "val": []}
    for task in tasks:
        rows = sorted(by_task[task], key=lambda r: r["tokens"])[: args.per_task]
        splits["val" if task in held else "train"].extend(rows)
    for earlier in args.include:
        for name in splits:
            splits[name] += [
                json.loads(line)
                for line in (earlier / f"{name}.jsonl").read_text().splitlines()
                if line
            ]
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "source": str(args.traces) if args.traces else None,
        "episodes": [str(path) for path in args.episodes],
        "per_task": args.per_task,
        "max_tool_errors": args.max_tool_errors,
        "included": {
            str(d): json.loads((d / "manifest.json").read_text())["splits"]
            for d in args.include
        },
        "excluded_families": sorted(args.exclude_family),
        "skipped_successes": dict(skipped),
        "splits": {},
    }
    for name, rows in splits.items():
        path = args.output / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        families = defaultdict(int)
        for row in rows:
            families[row["family"]] += 1
        manifest["splits"][name] = {
            "rows": len(rows),
            "tasks": len({r["task_id"] for r in rows}),
            "families": dict(sorted(families.items())),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v["rows"] for k, v in manifest["splits"].items()}))


if __name__ == "__main__":
    main()
