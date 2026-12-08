#!/usr/bin/env python3
"""Build a GRPO task set: train-split FHIR tasks with the evaluation's exact prompts.

Each row holds the system and user messages the evaluation sends (contract
patches applied), the task's case (gold answer, shard, write permissions) as
JSON, and the data directory relative to the repository. scripts/grpo_train.py
rebuilds each rollout's isolated chart from the case, so the GPU stage needs
neither verifiers nor the dataset loader. Dev-split tasks never enter the set.
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def task_rows(data_dir, per_family, families=None, exclude=()):
    """Rows of one data set; `families` may name families of other sets too."""
    from fhir_query_rl import load_environment

    env = load_environment(data_dir=str(data_dir), split="train", per_family=per_family)
    relative = str(Path(data_dir).resolve().relative_to(ROOT))
    for task in env.taskset:
        data = task.data
        case = data.case
        if case["family"] in exclude or (families and case["family"] not in families):
            continue
        prompt = data.prompt
        user = prompt if isinstance(prompt, str) else prompt[-1]["content"]
        yield {
            "prompt": [
                {"role": "system", "content": data.system_prompt},
                {"role": "user", "content": user},
            ],
            "task_id": case["id"],
            "family": case["family"],
            "case": json.dumps(case),
            "data_dir": relative,
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, nargs="+", required=True)
    p.add_argument("--per-family", type=int, default=24)
    p.add_argument("--family", action="append", help="Keep only these families")
    p.add_argument("--exclude-family", action="append", default=[])
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    rows = [
        row
        for data in args.data
        for row in task_rows(
            data, args.per_family, args.family, set(args.exclude_family)
        )
    ]
    random.Random(args.seed).shuffle(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "tasks.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    manifest = {
        "data": [str(d) for d in args.data],
        "per_family": args.per_family,
        "excluded_families": sorted(args.exclude_family),
        "tasks": len(rows),
        "families": dict(sorted(Counter(r["family"] for r in rows).items())),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("tasks", "sha256")}))


if __name__ == "__main__":
    main()
