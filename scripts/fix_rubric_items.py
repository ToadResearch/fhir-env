#!/usr/bin/env python3
"""Repair rubric criteria that every judge rejects on the reference answer.

docs/research/rubric-judge-calibration.jsonl records, per rubric item, each
judge's verdict on the reference answer. A criterion that all judges mark unmet
there is a rubric defect: the reference answer does not make that claim. For each
affected item Claude Opus 5.5 gets the question, the reference answer, the
flagged criteria and their source notes, and either adds the claim to the
reference answer (when the notes support it) or rephrases or drops the
criterion. Originals are kept as rubric-tasks-v1/.

    uv run python scripts/fix_rubric_items.py --notes data/mimic-notes

Reads ANTHROPIC_API_KEY from the environment or the repository's .env.
"""

import argparse
import json
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_rubric_tasks import CRITERION
from generate_notes import MODEL, api_key, cost, text_of

SCHEMA = {
    "type": "object",
    "properties": {
        "reference_answer": {"type": "string"},
        "criteria": {"type": "array", "items": CRITERION},
        "changes": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["reference_answer", "criteria", "changes"],
    "additionalProperties": False,
}
SYSTEM = """You repair a rubric item for grading clinicians' free-text answers. Some criteria are \
flagged: graders found that the reference answer does not make that claim. For each flagged \
criterion, check its source note. If the note supports the claim and it matters for the question, \
add it to the reference answer in the same concise clinical style. Otherwise rephrase the criterion \
to what the reference answer and notes do support, or drop it. Leave unflagged criteria unchanged. \
Keep criteria atomic: one checkable claim each. Return the full reference answer and criteria list, \
and one line per change."""


def flagged_items(calibration):
    rows = [json.loads(l) for l in calibration.read_text().splitlines()]
    verdicts = defaultdict(list)
    for r in rows:
        if r["kind"] == "reference":
            verdicts[r["question"]].append(r["criteria_met"])
    out = {}
    for question, judged in verdicts.items():
        n = min(len(v) for v in judged)
        bad = [i for i in range(n) if all(not v[i] for v in judged)]
        if bad:
            out[question] = bad
    return out


def fix(client, notes_dir, path, item, bad):
    raw = json.loads((notes_dir / "raw" / f"{item['patient_id']}.jsonl").read_text().splitlines()[0])
    by_id = {n["note_id"]: n for n in raw["notes"]}
    sources = {c["source"] for i, c in enumerate(item["criteria"]) if i in bad}
    message = client.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM,
        messages=[{"role": "user", "content": json.dumps({
            "question": item["question"], "reference_answer": item["reference_answer"],
            "criteria": [{**c, "flagged": i in bad} for i, c in enumerate(item["criteria"])],
            "source_notes": {s: by_id[s]["text"] for s in sources if s in by_id},
        }, indent=1)}],
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
    )
    out = json.loads(text_of(message))
    return {**item, "reference_answer": out["reference_answer"], "criteria": out["criteria"],
            "repairs": out["changes"]}, cost(message.usage)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--notes", type=Path, default=Path("data/mimic-notes"))
    p.add_argument("--calibration", type=Path, default=Path("docs/research/rubric-judge-calibration.jsonl"))
    args = p.parse_args()
    flagged = flagged_items(args.calibration)
    tasks_dir = args.notes / "rubric-tasks"
    backup = args.notes / "rubric-tasks-v1"
    if not backup.exists():
        shutil.copytree(tasks_dir, backup)
    jobs = []
    for path in sorted(tasks_dir.glob("*.jsonl")):
        for line_no, line in enumerate(path.read_text().splitlines()):
            item = json.loads(line)
            if item["question"] in flagged:
                jobs.append((path, line_no, item, flagged[item["question"]]))
    client = anthropic.Anthropic(api_key=api_key(), max_retries=4)
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda j: fix(client, args.notes, j[0], j[2], j[3]), jobs))
    by_path = defaultdict(dict)
    for (path, line_no, _, _), (fixed, _) in zip(jobs, results):
        by_path[path][line_no] = fixed
    for path, fixes in by_path.items():
        lines = path.read_text().splitlines()
        for line_no, fixed in fixes.items():
            lines[line_no] = json.dumps(fixed)
        path.write_text("\n".join(lines) + "\n")
    print(json.dumps({"items_fixed": len(jobs), "criteria_flagged": sum(len(j[3]) for j in jobs),
                      "cost": round(sum(c for _, c in results), 2)}))


if __name__ == "__main__":
    main()
