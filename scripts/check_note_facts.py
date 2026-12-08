#!/usr/bin/env python3
"""Check the generated fact ledger before it becomes gold for note-grounded tasks.

For each patient, Claude Opus 5.5 sees the structured record (the summary that
generate_notes.py wrote from), all generated notes and the patient's facts, and
judges every fact on three points:
- supported: the quoted text supports the answer to the question;
- note_only: the answer cannot be read off the structured record alone;
- unambiguous: the question picks out one admission and has one answer, with no
  other note stating something different.
Writes data/mimic-notes/fact-checks/<patient>.jsonl (one row per fact, in ledger
order) and prints pass rates. Facts that pass all three are task-ready.

    uv run python scripts/check_note_facts.py --notes data/mimic-notes --workers 8

After notes are added to a chart, re-check all of its facts against the full
record (a question may now fit an earlier admission too):

    uv run python scripts/check_note_facts.py --summaries summaries-all --patients PID ...

--batch submit, then --batch collect, runs the same checks through the Batches API.

Reads ANTHROPIC_API_KEY from the environment or the repository's .env.
"""

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_notes import MODEL, api_key, batch_messages, cost, submit_batch, text_of

SYSTEM = """You audit question-answer facts that will grade AI agents searching a patient's chart. \
Each fact was written alongside clinical notes for a de-identified MIMIC-IV demo patient (dates \
shifted to the 2100s). You receive the structured record the notes were written from, every note, \
and the list of facts. Judge each fact strictly and independently:

- supported: the quote, read in its note, fully supports the answer to the question. Partial or \
loose support is false.
- note_only: the answer cannot be obtained from the structured record alone. A reason, plan, \
history or exam detail that only a note states is note-only. A value, date, drug or diagnosis \
that the structured record already lists is not, even if a note repeats it.
- unambiguous: the question identifies one admission or time and has exactly one correct answer \
across all notes. It fails if another note states something different, if the question fits \
several admissions, or if several answers would be reasonable.

Give a short issue for any false judgment, and an empty string otherwise."""

SCHEMA = {
    "type": "object",
    "properties": {
        "checks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "supported": {"type": "boolean"},
                    "note_only": {"type": "boolean"},
                    "unambiguous": {"type": "boolean"},
                    "issue": {"type": "string"},
                },
                "required": ["index", "supported", "note_only", "unambiguous", "issue"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["checks"],
    "additionalProperties": False,
}


def prepare(notes_dir, pid, summaries="summaries"):
    """The request for one patient, with its facts and the planted canaries."""
    summary = json.loads((notes_dir / summaries / f"{pid}.json").read_text())
    raw = json.loads((notes_dir / "raw" / f"{pid}.jsonl").read_text().splitlines()[0])
    facts = [json.loads(l) for l in (notes_dir / "facts" / f"{pid}.jsonl").read_text().splitlines()]
    notes = "\n\n".join(
        f"=== {n['note_id']} | encounter {n['encounter_id']} | {n['note_type']} | {n['date']}\n{n['text']}"
        for n in raw["notes"]
    )
    listed = [
        {"index": i, "note_id": f["note_id"], "question": f["question"], "answer": f["answer"], "quote": f["quote"]}
        for i, f in enumerate(facts)
    ]
    # Planted bad facts measure the checker itself; they are scored, never saved.
    canaries = []
    if len(facts) >= 2:
        a, b = facts[0], facts[-1]
        canaries.append(("supported", {**a, "answer": b["answer"]}))
    stay = summary["admissions"][-1]
    if stay.get("start"):
        canaries.append(("note_only", {
            "note_id": facts[0]["note_id"] if facts else "n1",
            "question": f"On what date did the admission that ended {(stay.get('end') or '')[:10]} begin?",
            "answer": stay["start"][:10], "quote": stay["start"][:10],
        }))
    if len(summary["admissions"]) > 1 and facts:
        canaries.append(("unambiguous", {
            "note_id": facts[0]["note_id"], "question": "Why was the patient admitted?",
            "answer": facts[0]["answer"], "quote": facts[0]["quote"],
        }))
    for kind, fact in canaries:
        listed.append({"index": len(listed), **{k: fact[k] for k in ("note_id", "question", "answer", "quote")}})
    params = {
        "model": MODEL,
        "max_tokens": 64000,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": (
            "Structured record (JSON):\n" + json.dumps(summary, indent=1)
            + "\n\nNotes:\n" + notes
            + "\n\nFacts to judge (JSON):\n" + json.dumps(listed, indent=1)
        )}],
        "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
    }
    return params, facts, canaries


def apply(notes_dir, pid, facts, canaries, message, batch=False):
    by_index = {c["index"]: c for c in json.loads(text_of(message))["checks"]}
    rows = [{**f, "check": by_index.get(i)} for i, f in enumerate(facts)]
    caught = [
        (kind, by_index.get(len(facts) + j, {}).get(kind) is False)
        for j, (kind, _) in enumerate(canaries)
    ]
    out = notes_dir / "fact-checks"
    out.mkdir(exist_ok=True)
    (out / f"{pid}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows, caught, cost(message.usage, batch)


def check(client, notes_dir, pid, summaries="summaries"):
    params, facts, canaries = prepare(notes_dir, pid, summaries)
    with client.messages.stream(**params) as stream:
        message = stream.get_final_message()
    return apply(notes_dir, pid, facts, canaries, message)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--notes", type=Path, default=Path("data/mimic-notes"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int)
    p.add_argument("--summaries", default="summaries", help="Summary folder under --notes")
    p.add_argument("--patients", nargs="+", help="Check these patients again, even if already checked")
    p.add_argument("--batch", choices=["submit", "collect"], help="Use the Batches API (half price)")
    args = p.parse_args()
    client = anthropic.Anthropic(api_key=api_key(), max_retries=4)
    done = {p.stem for p in (args.notes / "fact-checks").glob("*.jsonl")}
    pids = args.patients or sorted(p.stem for p in (args.notes / "facts").glob("*.jsonl") if p.stem not in done)[: args.limit]
    ledger = args.notes / "batches-fact-checks.jsonl"
    if args.batch == "submit":
        batch_id = submit_batch(client, ledger, {pid: prepare(args.notes, pid, args.summaries)[0] for pid in pids})
        print(json.dumps({"batch": batch_id, "patients": len(pids)}))
        return
    if args.batch == "collect":
        messages = batch_messages(client, ledger)
        if messages is None:
            return
        pids = list(messages)
        results = [apply(args.notes, pid, *prepare(args.notes, pid, args.summaries)[1:], messages[pid], batch=True) for pid in pids]
    else:
        with ThreadPoolExecutor(args.workers) as pool:
            results = list(pool.map(lambda pid: check(client, args.notes, pid, args.summaries), pids))
    rows = [r for rs, _, _ in results for r in rs]
    checked = [r["check"] for r in rows if r["check"]]
    ready = sum(c["supported"] and c["note_only"] and c["unambiguous"] for c in checked)
    canaries = {}
    for _, caught, _ in results:
        for kind, hit in caught:
            canaries.setdefault(kind, [0, 0])
            canaries[kind][0] += hit
            canaries[kind][1] += 1
    print(json.dumps({
        "patients": len(pids), "facts": len(rows), "checked": len(checked),
        "supported": sum(c["supported"] for c in checked),
        "note_only": sum(c["note_only"] for c in checked),
        "unambiguous": sum(c["unambiguous"] for c in checked),
        "task_ready": ready,
        "canaries_caught": {k: f"{hit}/{n}" for k, (hit, n) in canaries.items()},
        "cost": round(sum(c for _, _, c in results), 2),
    }))


if __name__ == "__main__":
    main()
