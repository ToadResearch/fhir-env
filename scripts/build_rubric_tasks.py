#!/usr/bin/env python3
"""Free-text clinical questions with atomic rubrics over the MIMIC notes tier.

For each patient, Claude Opus 5.5 reads the structured record and every
generated note and writes 2-3 questions a clinician would ask that need several
notes or admissions to answer ("summarize the cirrhosis course", "what has been
tried for her pain"). Each question gets a short reference answer and a rubric
in the rubric-v0.2 style (docs/research/rubric-judging.md): atomic criteria,
each one checkable claim with a weight and the note or record that supports it,
plus disjoint penalty criteria for harmful errors. Criteria whose source note
does not exist are dropped. Writes data/mimic-notes/rubric-tasks/<patient>.jsonl.

    uv run python scripts/build_rubric_tasks.py --notes data/mimic-notes --patients 50

Reads ANTHROPIC_API_KEY from the environment or the repository's .env.
"""

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_notes import MODEL, api_key, cost, text_of

SYSTEM = """You write evaluation items for AI agents that answer clinicians' free-text questions \
from a patient's chart (de-identified MIMIC-IV demo; dates shifted into the 2100s). You get the \
structured record and every note. Write 2-3 questions a physician or nurse would actually ask \
before seeing this patient, each needing facts from more than one note or admission: a course \
summary, what has been tried and why it stopped, the trajectory of a problem, the plan in place.

For each question give:
- a reference answer of 2-5 sentences, concise and in clinical style;
- 4-8 atomic criteria: each one checkable claim a good answer must make, a weight (1-5, by \
clinical importance) and the note_id that supports it (or "record" for the structured data);
- 1-3 penalty criteria: specific wrong statements a careless answer might make that would \
mislead care (wrong drug, wrong laterality, a resolved problem called active), with a weight.

Ground every criterion in the chart; never reward a fact the chart does not state. Phrase \
criteria so a grader can check them independently: no "and" joining two claims."""

CRITERION = {
    "type": "object",
    "properties": {"claim": {"type": "string"}, "weight": {"type": "integer"}, "source": {"type": "string"}},
    "required": ["claim", "weight", "source"],
    "additionalProperties": False,
}
SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "reference_answer": {"type": "string"},
                    "criteria": {"type": "array", "items": CRITERION},
                    "penalties": {"type": "array", "items": CRITERION},
                },
                "required": ["question", "reference_answer", "criteria", "penalties"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}


def build(client, notes_dir, pid):
    summary = json.loads((notes_dir / "summaries" / f"{pid}.json").read_text())
    raw = json.loads((notes_dir / "raw" / f"{pid}.jsonl").read_text().splitlines()[0])
    notes = "\n\n".join(
        f"=== {n['note_id']} | encounter {n['encounter_id']} | {n['note_type']} | {n['date']}\n{n['text']}"
        for n in raw["notes"]
    )
    message = client.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM,
        messages=[{"role": "user", "content": "Structured record (JSON):\n" + json.dumps(summary, indent=1) + "\n\nNotes:\n" + notes}],
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
    )
    note_ids = {n["note_id"] for n in raw["notes"]}
    items = []
    for item in json.loads(text_of(message))["items"]:
        keep = lambda cs: [c for c in cs if c["source"] == "record" or c["source"] in note_ids]
        item = {**item, "criteria": keep(item["criteria"]), "penalties": keep(item["penalties"])}
        if len(item["criteria"]) >= 3:
            items.append({"patient_id": pid, **item})
    out = notes_dir / "rubric-tasks"
    out.mkdir(exist_ok=True)
    (out / f"{pid}.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    return items, cost(message.usage)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--notes", type=Path, default=Path("data/mimic-notes"))
    p.add_argument("--patients", type=int, default=50)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    client = anthropic.Anthropic(api_key=api_key(), max_retries=4)
    pids = sorted(p.stem for p in (args.notes / "raw").glob("*.jsonl"))
    # Patients with more notes first: multi-admission questions need them.
    pids.sort(key=lambda pid: -len(json.loads((args.notes / "raw" / f"{pid}.jsonl").read_text().splitlines()[0])["notes"]))
    pids = pids[: args.patients]
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda pid: build(client, args.notes, pid), pids))
    items = [i for rs, _ in results for i in rs]
    print(json.dumps({
        "patients": len(pids), "items": len(items),
        "criteria": sum(len(i["criteria"]) for i in items), "penalties": sum(len(i["penalties"]) for i in items),
        "cost": round(sum(c for _, c in results), 2),
    }))


if __name__ == "__main__":
    main()
