#!/usr/bin/env python3
"""Machine-checkable answer keys for note-grounded tasks, written by Claude.

The fact ledger's answers are short free text ("Missed lactulose doses"), which
the exact-match scorer cannot grade. For every task-ready fact (supported,
note-only and unambiguous in data/mimic-notes/fact-checks/), Claude Opus 5.5
writes a key: a boolean, a number with unit and tolerance, a date, or keyword
groups (an answer passes when every group has at least one alternative in it).
It also writes one plausible wrong answer from the same chart. A key is kept
only when it accepts the ledger's own answer and rejects the wrong one, so every
task ships with a negative test for the scorer.

    uv run python scripts/note_answer_keys.py --notes data/mimic-notes --workers 8

--patients limits the run; --batch submit, then --batch collect, uses the Batches API.
--reuse DIR keeps the keys in DIR (an earlier answer-keys folder) for facts that are
still task-ready, so only new facts are sent.

Reads ANTHROPIC_API_KEY from the environment or the repository's .env.
"""

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_notes import MODEL, PRICE_SCALE, api_key, batch_messages, cost, submit_batch, text_of

SYSTEM = """You turn clinician question-answer facts from a patient's notes into answer keys that a \
program uses to grade AI agents' free-text answers. For each fact choose the simplest type:

- boolean: a yes/no question. Give value true or false.
- number: one quantity. Give value, unit (or empty) and an absolute tolerance.
- date: one calendar date as YYYY-MM-DD (dates are shifted into the 2100s; keep them as given).
- keywords: anything else. Give 1-4 groups. Each group lists lowercase alternatives (words, short \
phrases, abbreviations, spelling variants) for one essential idea. An answer passes when every \
group has at least one alternative as a substring. Use word stems where helpful ("adheren" covers \
adherence and nonadherence only if both are correct, so avoid stems that a wrong answer shares). \
Leave out details that are not needed to be right.

Also write one plausible wrong answer a careless agent could give from the same chart, for \
example the value from another admission, the opposite decision, or a related but different \
finding. It must fail the key."""

SCHEMA = {
    "type": "object",
    "properties": {
        "keys": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "type": {"type": "string", "enum": ["boolean", "number", "date", "keywords"]},
                    "boolean": {"type": "boolean"},
                    "number": {"type": "number"},
                    "unit": {"type": "string"},
                    "tolerance": {"type": "number"},
                    "date": {"type": "string"},
                    "groups": {"type": "array", "items": {"type": "array", "items": {"type": "string"}}},
                    "wrong_answer": {"type": "string"},
                },
                "required": ["index", "type", "boolean", "number", "unit", "tolerance", "date", "groups", "wrong_answer"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["keys"],
    "additionalProperties": False,
}
YES = re.compile(r"\b(yes|true|did|was|accepted|agreed)\b")
NO = re.compile(r"\b(no|not|false|declined|denied|never|none|refused|didn't|wasn't)\b")


def matches(key, text):
    """Whether a free-text answer satisfies an answer key."""
    text = str(text).lower()
    if key["type"] == "boolean":
        negative = bool(NO.search(text))
        return negative != key["boolean"] if (negative or YES.search(text)) else False
    if key["type"] == "number":
        values = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))]
        return any(abs(v - key["number"]) <= key["tolerance"] for v in values)
    if key["type"] == "date":
        return key["date"] in text or key["date"][5:].replace("-", "/").lstrip("0") in text
    return bool(key["groups"]) and all(any(alt.lower() in text for alt in group) for group in key["groups"])


def prepare(notes_dir, pid, reuse=None, model=MODEL):
    """The request for one patient's task-ready facts without a reusable key (None
    if there are none), those facts, and the reused key rows."""
    path = notes_dir / "fact-checks" / f"{pid}.jsonl"
    facts = [json.loads(l) for l in path.read_text().splitlines()]
    ready = [
        f for f in facts
        if f["check"] and f["check"]["supported"] and f["check"]["note_only"] and f["check"]["unambiguous"]
    ]
    earlier = reuse / f"{pid}.jsonl" if reuse else None
    previous = [json.loads(l) for l in earlier.read_text().splitlines()] if earlier and earlier.exists() else []
    wanted = {(f["question"], f["answer"]) for f in ready}
    kept = [r for r in previous if (r["question"], r["answer"]) in wanted]
    keyed = {(r["question"], r["answer"]) for r in kept}
    ready = [f for f in ready if (f["question"], f["answer"]) not in keyed]
    if not ready:
        return None, ready, kept
    listed = [{"index": i, "question": f["question"], "answer": f["answer"], "quote": f["quote"]} for i, f in enumerate(ready)]
    return {
        "model": model,
        "max_tokens": 64000,
        "system": SYSTEM,
        "messages": [{"role": "user", "content": "Facts (JSON):\n" + json.dumps(listed, indent=1)}],
        "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
    }, ready, kept


def apply(notes_dir, pid, ready, message, batch=False, kept=(), model=MODEL):
    keys = {k["index"]: k for k in json.loads(text_of(message))["keys"]} if message else {}
    rows = list(kept)
    for i, fact in enumerate(ready):
        key = keys.get(i)
        if key is None:
            continue
        rows.append({
            **{k: fact[k] for k in ("patient_id", "encounter_id", "document", "note_type", "category", "question", "answer", "quote")},
            "key": {k: key[k] for k in ("type", "boolean", "number", "unit", "tolerance", "date", "groups")},
            "wrong_answer": key["wrong_answer"],
            "accepts_gold": matches(key, fact["answer"]),
            "rejects_wrong": not matches(key, key["wrong_answer"]),
        })
    out = notes_dir / "answer-keys"
    out.mkdir(exist_ok=True)
    (out / f"{pid}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return rows, cost(message.usage, batch, model) if message else 0.0


def write_keys(client, notes_dir, pid, reuse=None, model=MODEL):
    params, ready, kept = prepare(notes_dir, pid, reuse, model)
    if params is None:
        return apply(notes_dir, pid, ready, None, kept=kept) if kept else ([], 0.0)
    with client.messages.stream(**params) as stream:
        message = stream.get_final_message()
    return apply(notes_dir, pid, ready, message, kept=kept, model=model)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--notes", type=Path, default=Path("data/mimic-notes"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int)
    p.add_argument("--patients", nargs="+", help="Only these patients")
    p.add_argument("--batch", choices=["submit", "collect"], help="Use the Batches API (half price)")
    p.add_argument("--reuse", help="Earlier answer-keys folder under --notes whose keys are kept")
    p.add_argument("--model", default=MODEL, choices=sorted(PRICE_SCALE))
    args = p.parse_args()
    client = anthropic.Anthropic(api_key=api_key(), max_retries=4)
    pids = args.patients or sorted(p.stem for p in (args.notes / "fact-checks").glob("*.jsonl"))[: args.limit]
    reuse = args.notes / args.reuse if args.reuse else None
    ledger = args.notes / "batches-answer-keys.jsonl"
    if args.batch == "submit":
        requests = {pid: params for pid in pids for params in [prepare(args.notes, pid, reuse, args.model)[0]] if params}
        print(json.dumps({"batch": submit_batch(client, ledger, requests), "patients": len(requests)}))
        return
    if args.batch == "collect":
        messages = batch_messages(client, ledger)
        if messages is None:
            return
        results = []
        for pid in pids:
            params, ready, kept = prepare(args.notes, pid, reuse, args.model)
            if pid in messages:
                results.append(apply(args.notes, pid, ready, messages[pid], batch=True, kept=kept, model=args.model))
            elif params is None and kept:
                results.append(apply(args.notes, pid, ready, None, kept=kept))
    else:
        with ThreadPoolExecutor(args.workers) as pool:
            results = list(pool.map(lambda pid: write_keys(client, args.notes, pid, reuse, args.model), pids))
    rows = [r for rs, _ in results for r in rs]
    usable = [r for r in rows if r["accepts_gold"] and r["rejects_wrong"]]
    types = {}
    for r in usable:
        types[r["key"]["type"]] = types.get(r["key"]["type"], 0) + 1
    print(json.dumps({
        "patients": len(pids), "keys": len(rows), "accepts_gold": sum(r["accepts_gold"] for r in rows),
        "rejects_wrong": sum(r["rejects_wrong"] for r in rows), "usable": len(usable), "types": types,
        "cost": round(sum(c for _, c in results), 2),
    }))


if __name__ == "__main__":
    main()
