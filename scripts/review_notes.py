#!/usr/bin/env python3
"""Clinical review of generated notes, with span-level fixes.

For each patient, Claude Opus 5.5 reads the structured record and every
generated note as an attending would, and reports problems a careful clinician
would correct: clinical errors (scores, doses, reasoning), statements the record
contradicts, notes that disagree with each other without a clinical reason,
invented data, and padding. Each finding quotes the exact span and gives a terse
replacement built only from the record and the notes. Fixes whose span occurs
exactly once in its note are applied; the original model output is kept in
raw-original/. Documents and the fact ledger are rebuilt, so a fact whose quote
a fix touched is dropped by quote verification.

    uv run python scripts/review_notes.py --notes data/mimic-notes --workers 8

For notes added later to a chart (generate_older_notes.py), review only the new
ones against the full record, with the earlier notes as context:

    uv run python scripts/review_notes.py --summaries summaries-all --prefix o --out reviews-older

--batch submit, then --batch collect, runs the same review through the Batches API.

Reads ANTHROPIC_API_KEY from the environment or the repository's .env.
"""

import argparse
import json
import shutil
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_notes import MODEL, api_key, batch_messages, cost, save, submit_batch, text_of

KINDS = ["clinical_error", "contradicts_record", "inconsistent_between_notes", "invented_data", "padding"]
SYSTEM = """You are an attending physician auditing generated hospital notes for a de-identified \
research chart (MIMIC-IV demo; dates are shifted into the 2100s). You receive the structured record \
and every note for one patient. Find what a careful clinician would correct:

- clinical_error: wrong reasoning or arithmetic (risk scores, doses, unit conversions, criteria).
- contradicts_record: a statement the structured record contradicts (dates, values, drugs, \
procedures, disposition).
- inconsistent_between_notes: notes that disagree without a clinical reason. A working diagnosis \
revised later is fine.
- invented_data: a lab value, drug, procedure or diagnosis the record does not support. Plausible \
narrative detail (history, exam, social history, reasoning, plans) is expected and is not invented data.
- padding: words that carry no clinical information, or phrasing a clinician would not write: stock \
AI phrases, hedging, editorializing, repetition.

Report real problems only, not style preferences, and skip anything you are unsure of. For each, \
copy the exact span from the note character for character, as short as it can be while still \
unique in that note, and give a replacement in terse clinical style that fixes it using only facts \
from the record or the notes. Use an empty replacement to delete padding. Severity is major if a \
clinician acting on the note could be misled, minor otherwise. Most notes need no change."""

SCHEMA = {
    "type": "object",
    "properties": {
        "issues": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "note_id": {"type": "string"},
                    "kind": {"type": "string", "enum": KINDS},
                    "severity": {"type": "string", "enum": ["major", "minor"]},
                    "span": {"type": "string"},
                    "replacement": {"type": "string"},
                    "reason": {"type": "string"},
                },
                "required": ["note_id", "kind", "severity", "span", "replacement", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["issues"],
    "additionalProperties": False,
}


def request(notes_dir, pid, summaries="summaries", prefix=""):
    summary = json.loads((notes_dir / summaries / f"{pid}.json").read_text())
    raw = json.loads((notes_dir / "raw" / f"{pid}.jsonl").read_text().splitlines()[0])
    notes = "\n\n".join(
        f"=== {n['note_id']} | encounter {n['encounter_id']} | {n['note_type']} | {n['date']} | {n['author']}\n{n['text']}"
        for n in raw["notes"]
    )
    scope = f"\n\nReview only the notes whose id starts with {prefix}; the others were reviewed already and are context." if prefix else ""
    return {
        "model": MODEL,
        "max_tokens": 64000,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": "Structured record (JSON):\n" + json.dumps(summary, indent=1) + "\n\nNotes:\n" + notes + scope}],
        "output_config": {"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}},
    }


def apply(notes_dir, pid, message, summaries="summaries", prefix="", out="reviews", batch=False):
    summary = json.loads((notes_dir / summaries / f"{pid}.json").read_text())
    raw_path = notes_dir / "raw" / f"{pid}.jsonl"
    raw = json.loads(raw_path.read_text().splitlines()[0])
    issues = json.loads(text_of(message))["issues"]
    by_id = {n["note_id"]: n for n in raw["notes"]}
    applied = []
    for issue in issues:
        note = by_id.get(issue["note_id"]) if issue["note_id"].startswith(prefix) else None
        issue["applied"] = bool(note) and issue["span"] and note["text"].count(issue["span"]) == 1
        if issue["applied"]:
            note["text"] = note["text"].replace(issue["span"], issue["replacement"], 1)
            applied.append(issue)
    if applied:
        original = notes_dir / "raw-original" / f"{pid}.jsonl"
        original.parent.mkdir(exist_ok=True)
        if not original.exists():
            shutil.copy(raw_path, original)
        save(notes_dir, summary, raw, 0.0)
    folder = notes_dir / out
    folder.mkdir(exist_ok=True)
    (folder / f"{pid}.json").write_text(json.dumps({"patient": pid, "issues": issues}, indent=1))
    return issues, cost(message.usage, batch)


def review(client, notes_dir, pid, summaries="summaries", prefix="", out="reviews"):
    with client.messages.stream(**request(notes_dir, pid, summaries, prefix)) as stream:
        message = stream.get_final_message()
    return apply(notes_dir, pid, message, summaries, prefix, out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--notes", type=Path, default=Path("data/mimic-notes"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int)
    p.add_argument("--summaries", default="summaries", help="Summary folder under --notes")
    p.add_argument("--prefix", default="", help="Review only notes whose id starts with this")
    p.add_argument("--out", default="reviews", help="Review folder under --notes; patients in it are skipped")
    p.add_argument("--batch", choices=["submit", "collect"], help="Use the Batches API (half price)")
    args = p.parse_args()
    client = anthropic.Anthropic(api_key=api_key(), max_retries=4)
    done = {p.stem for p in (args.notes / args.out).glob("*.json")}
    pids = [
        p.stem for p in sorted((args.notes / "raw").glob("*.jsonl"))
        if p.stem not in done
        and any(n["note_id"].startswith(args.prefix) for n in json.loads(p.read_text().splitlines()[0])["notes"])
    ][: args.limit]
    ledger = args.notes / f"batches-{args.out}.jsonl"
    if args.batch == "submit":
        batch_id = submit_batch(client, ledger, {pid: request(args.notes, pid, args.summaries, args.prefix) for pid in pids})
        print(json.dumps({"batch": batch_id, "patients": len(pids)}))
        return
    if args.batch == "collect":
        messages = batch_messages(client, ledger)
        if messages is None:
            return
        pids = [pid for pid in messages if pid not in done]
        results = [apply(args.notes, pid, messages[pid], args.summaries, args.prefix, args.out, batch=True) for pid in pids]
    else:
        with ThreadPoolExecutor(args.workers) as pool:
            results = list(pool.map(lambda pid: review(client, args.notes, pid, args.summaries, args.prefix, args.out), pids))
    issues = [i for rs, _ in results for i in rs]
    print(json.dumps({
        "patients": len(pids), "issues": len(issues), "applied": sum(i["applied"] for i in issues),
        "by_kind": dict(Counter(i["kind"] for i in issues)),
        "by_severity": dict(Counter(i["severity"] for i in issues)),
        "patients_changed": sum(any(i["applied"] for i in rs) for rs, _ in results),
        "cost": round(sum(c for _, c in results), 2),
    }))


if __name__ == "__main__":
    main()
