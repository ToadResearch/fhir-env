#!/usr/bin/env python3
"""Judge items for the MIMIC free-text rubric track, for judges without API access.

Reads the reference and flawed answers saved by calibrate_rubric_judges.py --save
and writes scripts/judge_eval.py rubric items. Each rubric item gives two judge
items: its reference answer, which meets every criterion and triggers no penalty,
and its flawed answer, which omits two criteria and commits one penalty. Criterion
kinds say what a judge must catch: omitted (should be false on the flawed answer),
planted (the committed penalty, should be true), criterion and penalty (everything
else). The instructions match the ones the Claude judges had, so self-hosted open models
are measured against the same bar as Claude Sonnet 5.5.

    python3 scripts/build_mimic_judge_set.py data/mimic-notes/rubric-calibration/flawed-v2.jsonl data/judge/rubric-mimic-v0.1.jsonl
"""

import json
import sys
from pathlib import Path

SYSTEM = (
    "You grade a clinician's answer about a patient's chart against a rubric. "
    "Criteria are claims a good answer makes; penalties are wrong statements. Judge "
    "each one independently and literally; do not credit what the answer only implies."
)
RULES = (
    "For each id, reply true if the answer clearly makes that statement and false "
    "otherwise: for a criterion, true means the claim is met; for a penalty, true "
    "means the answer makes that wrong statement. Reply with only one JSON object "
    'mapping every id to true or false, e.g. {"c1": true, "c2": false, "p1": false}.'
)


def judge_items(row, n):
    criteria = [c["claim"] for c in row["criteria"]]
    penalties = [c["claim"] for c in row["penalties"]]
    omitted, planted = set(row["omitted_criteria"]), row["committed_penalty"]
    out = []
    for edit, answer in (("reference", row["reference_answer"]), ("flawed", row["flawed_answer"])):
        flawed = edit == "flawed"
        rubric, labels = [], {}
        for i, claim in enumerate(criteria):
            cid = f"c{i + 1}"
            rubric.append({"id": cid, "text": claim, "kind": "omitted" if flawed and i in omitted else "criterion"})
            labels[cid] = not (flawed and i in omitted)
        for i, claim in enumerate(penalties):
            pid = f"p{i + 1}"
            rubric.append({"id": pid, "text": "PENALTY: " + claim, "kind": "planted" if flawed and i == planted else "penalty"})
            labels[pid] = flawed and i == planted
        out.append({
            "id": f"mimic-{n:03d}-{edit}", "question": row["question"], "candidate": answer,
            "rubric": rubric, "labels": labels, "edit": edit, "system": SYSTEM, "rules": RULES,
        })
    return out


def main():
    source, target = Path(sys.argv[1]), Path(sys.argv[2])
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    items = [item for n, row in enumerate(rows) for item in judge_items(row, n)]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(i) + "\n" for i in items))
    kinds = {}
    for item in items:
        for c in item["rubric"]:
            kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
    print(json.dumps({"items": len(items), "judgments": sum(kinds.values()), "by_kind": kinds}))


if __name__ == "__main__":
    main()
