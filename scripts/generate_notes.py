#!/usr/bin/env python3
"""Write clinical notes for MIMIC-IV demo admissions with Claude, plus a ledger of
facts that only the notes state, and convert the notes to FHIR DocumentReferences.

Input: per-patient summaries from scripts/mimic_charts.py. For each patient, one
request asks Claude Opus 5.5 for the notes of each admission (history and
physical, progress notes, consult and radiology notes where they fit, discharge
summary), consistent with the structured data, plus 5-10 note-only facts per
admission. Each fact carries a clinician question, a short answer and a verbatim
quote. Quotes are checked against the note text; facts whose quote is missing
are dropped.

    uv run python scripts/generate_notes.py pilot --summaries data/mimic-notes/summaries --output data/mimic-notes --limit 2
    uv run python scripts/generate_notes.py submit --summaries ... --output ...   # Batches API, half price
    uv run python scripts/generate_notes.py collect --output ...                  # after the batch ends

Reads ANTHROPIC_API_KEY from the environment or the repository's .env.
"""

import argparse
import base64
import hashlib
import json
import os
import re
import sys
from pathlib import Path

MODEL = "claude-opus-5-5"
# Claude Opus 5.5 list prices per million tokens; the Batches API halves them.
PRICE = {"input": 4.0, "output": 20.0, "cache_read": 0.2, "cache_write": 5.0}
# Other models as a fraction of Opus 5.5 prices.
PRICE_SCALE = {MODEL: 1.0, "claude-sonnet-5-5": 0.5, "claude-haiku-5-5": 0.025}
DOC_TYPES = {
    "history_and_physical": ("34117-2", "History and physical note"),
    "progress_note": ("11506-3", "Progress note"),
    "consult_note": ("11488-4", "Consult note"),
    "radiology_report": ("18748-4", "Diagnostic imaging study"),
    "discharge_summary": ("18842-5", "Discharge summary"),
}
CATEGORIES = [
    "presenting_symptom",
    "social_history",
    "medication_change_reason",
    "allergy_or_intolerance",
    "exam_finding",
    "clinical_reasoning",
    "plan_or_followup",
    "pending_at_discharge",
    "goals_of_care",
    "functional_status",
]
SYSTEM = """You write realistic hospital documentation for a de-identified research chart from the \
MIMIC-IV demo, where all dates are shifted into the 2100s. You receive the structured record of \
one patient's hospital admissions: dates, disposition, coded diagnoses and procedures, medication \
orders, labs that were outside their reference range (first, most extreme and last value) and \
microbiology. You write the notes a real chart would hold for each admission.

Consistency comes first. Use the dates, diagnoses, procedures, medications and lab values you are \
given. Never contradict them, and never invent a lab value, medication, diagnosis or procedure \
that the record does not support. Medication names may appear as order strings: write them the \
way a clinician would.

Add what structured data leaves out, the way real notes do. That includes the presenting story \
and history of present illness, social history, functional status, exam findings, clinical \
reasoning, why medications were started, stopped or changed, discussions with the patient or \
family, follow-up plans and results still pending at discharge. Keep every added detail plausible \
for the documented problems. Write in the style of US hospital notes: standard section headers \
(HPI, PMH, Medications, Allergies, Exam, Labs, Assessment and Plan, Hospital Course, Discharge \
Medications, Follow-up), common abbreviations and terse phrasing. Use fictional clinician names.

For each admission, write an admission history and physical, a progress note from the most \
eventful hospital day (two progress notes on different days if the stay lasted more than four \
days), and a discharge summary. Add a consult note when a consulting service clearly took part, \
and a radiology report for each imaging study among the procedures, up to two per admission. \
Notes written on different days may differ the way real notes do: an early working diagnosis \
that is later revised, a plan that changes, a detail carried forward from an earlier note.

Then list 5-10 facts per admission that a clinician might ask about and that appear only in your \
notes, not in the structured record. Spread them over the note types. For each fact, give a \
natural clinician question that names the admission by its timing or reason (never by note id), \
a short exact answer, and a quote that supports it, copied character for character from the note \
text."""

SCHEMA = {
    "type": "object",
    "properties": {
        "notes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "note_id": {"type": "string", "description": "n1, n2, ..."},
                    "encounter_id": {"type": "string"},
                    "note_type": {"type": "string", "enum": list(DOC_TYPES)},
                    "date": {"type": "string", "description": "YYYY-MM-DD"},
                    "author": {"type": "string"},
                    "title": {"type": "string"},
                    "text": {"type": "string"},
                },
                "required": ["note_id", "encounter_id", "note_type", "date", "author", "title", "text"],
                "additionalProperties": False,
            },
        },
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "note_id": {"type": "string"},
                    "category": {"type": "string", "enum": CATEGORIES},
                    "question": {"type": "string"},
                    "answer": {"type": "string"},
                    "quote": {"type": "string"},
                },
                "required": ["note_id", "category", "question", "answer", "quote"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["notes", "facts"],
    "additionalProperties": False,
}


def api_key():
    if os.environ.get("ANTHROPIC_API_KEY"):
        return os.environ["ANTHROPIC_API_KEY"]
    env = Path(__file__).resolve().parents[1] / ".env"
    for line in env.read_text().splitlines() if env.exists() else []:
        if line.startswith("ANTHROPIC_API_KEY="):
            return line.split("=", 1)[1].strip()
    sys.exit("ANTHROPIC_API_KEY is not set (environment or .env)")


def params(summary):
    return {
        "model": MODEL,
        "max_tokens": 64000,
        "system": [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}],
        "messages": [
            {
                "role": "user",
                "content": "Structured record (JSON). Use encounter_id values exactly as given.\n\n"
                + json.dumps(summary, indent=1),
            }
        ],
        "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
    }


def cost(usage, batch=False, model=MODEL):
    dollars = (
        usage.input_tokens * PRICE["input"]
        + usage.output_tokens * PRICE["output"]
        + (usage.cache_read_input_tokens or 0) * PRICE["cache_read"]
        + (usage.cache_creation_input_tokens or 0) * PRICE["cache_write"]
    ) / 1e6
    dollars *= PRICE_SCALE[model]
    return dollars / 2 if batch else dollars


def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


def plain(text):
    """Typewriter punctuation, as clinicians type it: no em dashes or curly quotes."""
    text = re.sub(r"\s*—\s*", " - ", text).replace("–", "-")
    return text.translate(str.maketrans("‘’“”", "''\"\""))


def plain_output(generated):
    return {
        "notes": [{**n, "title": plain(n["title"]), "text": plain(n["text"])} for n in generated["notes"]],
        "facts": [{**f, **{k: plain(f[k]) for k in ("question", "answer", "quote")}} for f in generated["facts"]],
    }


def resources(summary, generated):
    """DocumentReferences for the notes, and the facts whose quotes check out."""
    admissions = {a["encounter_id"] for a in summary["admissions"]}
    docs, ids = [], {}
    for note in generated["notes"]:
        if note["encounter_id"] not in admissions or note["note_type"] not in DOC_TYPES:
            continue
        key = f"{summary['patient_id']}|{note['encounter_id']}|{note['note_id']}"
        doc_id = hashlib.sha256(key.encode()).hexdigest()[:24]
        ids[note["note_id"]] = (doc_id, note)
        code, label = DOC_TYPES[note["note_type"]]
        docs.append(
            {
                "resourceType": "DocumentReference",
                "id": doc_id,
                "meta": {
                    "versionId": "1",
                    "tag": [{"system": "https://fhir-workflows.example/origin", "code": "generated-note"}],
                },
                "status": "current",
                "docStatus": "final",
                "type": {"coding": [{"system": "http://loinc.org", "code": code, "display": label}], "text": label},
                "category": [{"coding": [{
                    "system": "http://hl7.org/fhir/us/core/CodeSystem/us-core-documentreference-category",
                    "code": "clinical-note",
                }]}],
                "subject": {"reference": f"Patient/{summary['patient_id']}"},
                "date": f"{note['date']}T12:00:00-05:00",
                "author": [{"display": note["author"]}],
                "description": note["title"],
                "context": {"encounter": [{"reference": f"Encounter/{note['encounter_id']}"}]},
                "content": [{"attachment": {
                    "contentType": "text/plain",
                    "title": note["title"],
                    "data": base64.b64encode(note["text"].encode()).decode(),
                }}],
            }
        )
    facts = []
    for fact in generated["facts"]:
        if fact["note_id"] not in ids:
            continue
        doc_id, note = ids[fact["note_id"]]
        if normalize(fact["quote"]) and normalize(fact["quote"]) in normalize(note["text"]):
            facts.append({**fact, "patient_id": summary["patient_id"], "document": f"DocumentReference/{doc_id}",
                          "encounter_id": note["encounter_id"], "note_type": note["note_type"]})
    return docs, facts


def save(output, summary, generated, usage_cost):
    generated = plain_output(generated)
    docs, facts = resources(summary, generated)
    pid = summary["patient_id"]
    for name, rows in (("raw", [generated]), ("documents", docs), ("facts", facts)):
        folder = output / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{pid}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return {"patient": pid, "notes": len(docs), "facts": len(facts),
            "facts_dropped": len(generated["facts"]) - len(facts), "cost": round(usage_cost, 4)}


def summaries(folder, limit=None, skip=()):
    paths = sorted(folder.glob("*.json"))
    rows = [json.loads(p.read_text()) for p in paths if p.stem not in skip]
    return rows[:limit] if limit else rows


def text_of(message):
    return next(b.text for b in message.content if b.type == "text")


def submit_batch(client, ledger, requests):
    """Send {custom_id: params} through the Batches API (half price) and log the batch id."""
    batch = client.messages.batches.create(requests=[{"custom_id": k, "params": v} for k, v in requests.items()])
    with ledger.open("a") as handle:
        handle.write(json.dumps({"id": batch.id, "requests": len(requests)}) + "\n")
    return batch.id


def batch_messages(client, ledger):
    """Completed messages of the latest logged batch by custom_id, or None while it runs."""
    batch_id = json.loads(ledger.read_text().splitlines()[-1])["id"]
    batch = client.messages.batches.retrieve(batch_id)
    if batch.processing_status != "ended":
        print(json.dumps({"status": batch.processing_status, "counts": batch.request_counts.to_dict()}))
        return None
    return {r.custom_id: r.result.message for r in client.messages.batches.results(batch_id)
            if r.result.type == "succeeded" and r.result.message.stop_reason == "end_turn"}


def pilot(args, client):
    for summary in summaries(args.summaries, args.limit):
        with client.messages.stream(**params(summary)) as stream:
            message = stream.get_final_message()
        if message.stop_reason != "end_turn":
            print(json.dumps({"patient": summary["patient_id"], "stop_reason": message.stop_reason}))
            continue
        report = save(args.output, summary, json.loads(text_of(message)), cost(message.usage))
        report["usage"] = {"input": message.usage.input_tokens, "output": message.usage.output_tokens}
        print(json.dumps(report))


def submit(args, client):
    done = {p.stem for p in (args.output / "raw").glob("*.jsonl")} if (args.output / "raw").exists() else set()
    rows = summaries(args.summaries, args.limit, skip=done)
    batch = client.messages.batches.create(
        requests=[{"custom_id": s["patient_id"], "params": params(s)} for s in rows]
    )
    (args.output / "batches.jsonl").open("a").write(json.dumps({"id": batch.id, "patients": len(rows)}) + "\n")
    print(json.dumps({"batch": batch.id, "patients": len(rows), "status": batch.processing_status}))


def collect(args, client):
    by_id = {s["patient_id"]: s for s in summaries(args.summaries)}
    total, reports = 0.0, []
    for line in (args.output / "batches.jsonl").read_text().splitlines():
        batch_id = json.loads(line)["id"]
        batch = client.messages.batches.retrieve(batch_id)
        if batch.processing_status != "ended":
            print(json.dumps({"batch": batch_id, "status": batch.processing_status,
                              "counts": batch.request_counts.to_dict()}))
            continue
        for result in client.messages.batches.results(batch_id):
            if result.result.type != "succeeded":
                reports.append({"patient": result.custom_id, "error": result.result.type})
                continue
            message = result.result.message
            if message.stop_reason != "end_turn":
                reports.append({"patient": result.custom_id, "stop_reason": message.stop_reason})
                continue
            report = save(args.output, by_id[result.custom_id], json.loads(text_of(message)),
                          cost(message.usage, batch=True))
            total += report["cost"]
            reports.append(report)
    (args.output / "collect-report.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reports))
    ok = [r for r in reports if "notes" in r]
    print(json.dumps({"patients": len(ok), "notes": sum(r["notes"] for r in ok),
                      "facts": sum(r["facts"] for r in ok), "problems": len(reports) - len(ok),
                      "batch_cost": round(total, 2)}))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["pilot", "submit", "collect"])
    p.add_argument("--summaries", type=Path, default=Path("data/mimic-notes/summaries"))
    p.add_argument("--output", type=Path, default=Path("data/mimic-notes"))
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    import anthropic  # only the API modes need the SDK; the helpers import without it

    client = anthropic.Anthropic(api_key=api_key(), max_retries=4)
    {"pilot": pilot, "submit": submit, "collect": collect}[args.mode](args, client)


if __name__ == "__main__":
    main()
