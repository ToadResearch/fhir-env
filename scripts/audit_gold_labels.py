#!/usr/bin/env python3
"""Audit benchmark gold answers with Claude reading the chart as a clinician.

Samples dev tasks per family and, for each, gives Claude Opus 5.5 the request,
the gold answer and evidence, and the patient's records of the evidence types
(so a second candidate answer would be visible). Claude judges whether the gold
answer is correct for the chart, whether it is the only reasonable answer, and
whether the request is clinically sensible, quoting the record that shows any
problem. Writes one JSON row per task and prints rates per tier and family.

    uv run python scripts/audit_gold_labels.py --data data/clinical-v0.5.0 --data data/clinical-hard-v0.6.0 --per-family 8

Reads ANTHROPIC_API_KEY from the environment or the repository's .env.
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_notes import MODEL, api_key, cost, text_of

SYSTEM = """You are a physician auditing the answer key of a benchmark in which AI agents search a \
patient's FHIR chart. For one task you get the request, the gold answer and evidence the grader \
expects, and the patient's records of the relevant types. Judge, strictly and from the records only:

- gold_correct: the gold answer is what a careful clinician would answer from these records.
- unique: no other answer is equally defensible (another record, an ambiguous reading of the \
request, a time-window or status rule the request does not state).
- sensible: a clinician or staff member would plausibly ask this, and the answer would help them.

When a judgment is false, say why in one or two sentences and cite the record id that shows it."""

SCHEMA = {
    "type": "object",
    "properties": {
        "gold_correct": {"type": "boolean"},
        "unique": {"type": "boolean"},
        "sensible": {"type": "boolean"},
        "issue": {"type": "string"},
    },
    "required": ["gold_correct", "unique", "sensible", "issue"],
    "additionalProperties": False,
}


def patient_of(r):
    if r["resourceType"] == "Patient":
        return r["id"]
    for key in ("subject", "patient", "beneficiary", "for"):
        value = r.get(key)
        value = value[0] if isinstance(value, list) and value else value
        if isinstance(value, dict) and value.get("reference", "").startswith("Patient/"):
            return value["reference"].split("/")[-1]
    return None


def charts(data_dir, shard):
    by_patient = defaultdict(list)
    for line in (data_dir / shard).open():
        r = json.loads(line)
        by_patient[patient_of(r)].append(r)
    return by_patient


def context(task, data_dir, cache):
    if task["shard"] not in cache:
        cache[task["shard"]] = charts(data_dir, task["shard"])
    records = cache[task["shard"]].get(task["patient_id"], [])
    evidence = set(task["gold"]["evidence"])
    types = {e.split("/")[0] for e in evidence} - {"Patient"}
    shown = [r for r in records if r["resourceType"] in types or f"{r['resourceType']}/{r['id']}" in evidence]
    return shown[:80]


def audit(client, data_dir, task, cache):
    records = context(task, data_dir, cache)
    message = client.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM,
        messages=[{"role": "user", "content": json.dumps({
            "request": task["prompt"],
            "as_of": task.get("snapshot_date"),
            "gold_answer": task["gold"]["answer"],
            "gold_evidence": task["gold"]["evidence"],
            "patient_records": records,
        }, indent=1)}],
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
    )
    verdict = json.loads(text_of(message))
    return {"task": task["id"], "family": task["family"], "data": data_dir.name, **verdict}, cost(message.usage)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, action="append", required=True)
    p.add_argument("--per-family", type=int, default=8)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, default=Path("docs/research/gold-label-audit.jsonl"))
    args = p.parse_args()
    client = anthropic.Anthropic(api_key=api_key(), max_retries=4)
    rng = random.Random(0)
    jobs = []
    for data_dir in args.data:
        tasks = [json.loads(l) for l in (data_dir / "dev/tasks.jsonl").read_text().splitlines()]
        by_family = defaultdict(list)
        for t in tasks:
            by_family[t["family"]].append(t)
        for family in sorted(by_family):
            jobs += [(data_dir, t) for t in rng.sample(by_family[family], min(args.per_family, len(by_family[family])))]
    caches = defaultdict(dict)
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda job: audit(client, job[0], job[1], caches[job[0]]), jobs))
    rows = [r for r, _ in results]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    by_family = defaultdict(list)
    for r in rows:
        by_family[(r["data"], r["family"])].append(r)
    for (data, family), rs in sorted(by_family.items()):
        bad = [r for r in rs if not (r["gold_correct"] and r["unique"] and r["sensible"])]
        print(f"{data:<22} {family:<32} {len(rs) - len(bad)}/{len(rs)} clean")
    print(json.dumps({
        "tasks": len(rows), "gold_correct": sum(r["gold_correct"] for r in rows),
        "unique": sum(r["unique"] for r in rows), "sensible": sum(r["sensible"] for r in rows),
        "clean": sum(r["gold_correct"] and r["unique"] and r["sensible"] for r in rows),
        "cost": round(sum(c for _, c in results), 2),
    }))


if __name__ == "__main__":
    main()
