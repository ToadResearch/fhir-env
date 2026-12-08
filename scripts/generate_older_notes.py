#!/usr/bin/env python3
"""Notes for the older MIMIC encounters, consistent with the notes already written.

generate_notes.py covered each patient's three most recent encounters. This
writes notes for the earlier ones (summaries from mimic_charts.py with a large
--admissions), in chronological groups of at most three encounters per request.
Each request also gets the patient's whole admission timeline and the existing
discharge summaries, as later documentation it must not contradict. Requests go
through the Batches API; on collection the new notes are renumbered (o1, o2, ...)
and merged into the patient's existing record (the record before the merge is
kept in raw-before-older/, the model output in raw-older-generated/), and
documents and facts are rebuilt from the merge.
Existing note ids, and so existing DocumentReference ids, do not change.

    uv run python scripts/generate_older_notes.py submit
    uv run python scripts/generate_older_notes.py collect

Reads ANTHROPIC_API_KEY from the environment or the repository's .env.
"""

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import anthropic

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_notes import MODEL, SCHEMA, SYSTEM, api_key, cost, save, text_of

CHUNK = 3
CONTINUITY = """

These admissions came BEFORE the later documentation provided. Write notes only for the admissions \
in the structured record. Keep them consistent with the admission timeline and the later notes: a \
history the later notes describe must not be contradicted here, and nothing here may require the \
later notes to have said something they do not."""


def older(notes_dir, pid):
    full = json.loads((notes_dir / "summaries-all" / f"{pid}.json").read_text())
    done = {a["encounter_id"] for a in json.loads((notes_dir / "summaries" / f"{pid}.json").read_text())["admissions"]}
    earlier = [a for a in full["admissions"] if a["encounter_id"] not in done]
    return full, {**full, "admissions": earlier}


def groups(stays):
    """Chronological groups of at most CHUNK stays, as even as possible."""
    n = -(-len(stays) // CHUNK)
    return [stays[i * len(stays) // n:(i + 1) * len(stays) // n] for i in range(n)]


def timeline(full):
    return "\n".join(
        f"{(a['start'] or '')[:10]} to {(a['end'] or '')[:10]} ({a['class']}): "
        + "; ".join(d for d in a["diagnoses"][:6] if d)
        for a in full["admissions"]
    )


def params(notes_dir, pid, stays):
    full, _ = older(notes_dir, pid)
    raw = json.loads((notes_dir / "raw" / f"{pid}.jsonl").read_text().splitlines()[0])
    later = "\n\n".join(f"=== {n['date']} {n['title']}\n{n['text']}" for n in raw["notes"] if n["note_type"] == "discharge_summary")
    return {
        "model": MODEL,
        "max_tokens": 128000,
        "system": [{"type": "text", "text": SYSTEM + CONTINUITY, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": (
            "Structured record of the encounters to document now (JSON). Write notes only for these "
            "encounters, and use encounter_id values exactly as given.\n\n"
            + json.dumps({**full, "admissions": stays}, indent=1)
            + "\n\nThe patient's full admission timeline, for context only:\n" + timeline(full)
            + "\n\nLater documentation already in the chart (discharge summaries):\n\n" + later
        )}],
        "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
    }


def merge(notes_dir, pid, outputs):
    """Renumber the new notes across groups and save them with the existing ones."""
    full, _ = older(notes_dir, pid)
    raw_path = notes_dir / "raw" / f"{pid}.jsonl"
    before = notes_dir / "raw-before-older" / f"{pid}.jsonl"
    before.parent.mkdir(exist_ok=True)
    if not before.exists():
        shutil.copy(raw_path, before)
    raw = json.loads(before.read_text().splitlines()[0])
    generated_dir = notes_dir / "raw-older-generated"
    generated_dir.mkdir(exist_ok=True)
    (generated_dir / f"{pid}.json").write_text(json.dumps(outputs, indent=1))
    notes, facts = [], []
    for generated in outputs:
        rename = {n["note_id"]: f"o{len(notes) + i + 1}" for i, n in enumerate(generated["notes"])}
        notes += [{**n, "note_id": rename[n["note_id"]]} for n in generated["notes"]]
        facts += [{**f, "note_id": rename[f["note_id"]]} for f in generated["facts"] if f["note_id"] in rename]
    return save(notes_dir, full, {"notes": raw["notes"] + notes, "facts": raw["facts"] + facts}, 0.0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["submit", "collect"])
    p.add_argument("--notes", type=Path, default=Path("data/mimic-notes"))
    args = p.parse_args()
    client = anthropic.Anthropic(api_key=api_key(), max_retries=4)
    ledger = args.notes / "batches-older.jsonl"
    if args.mode == "submit":
        requests = []
        for s in sorted((args.notes / "summaries-all").glob("*.json")):
            for k, stays in enumerate(groups(older(args.notes, s.stem)[1]["admissions"])):
                requests.append({"custom_id": f"{s.stem}_{k}", "params": params(args.notes, s.stem, stays)})
        batch = client.messages.batches.create(requests=requests)
        ledger.open("a").write(json.dumps({"id": batch.id, "requests": len(requests)}) + "\n")
        print(json.dumps({"batch": batch.id, "requests": len(requests)}))
        return
    batch_id = json.loads(ledger.read_text().splitlines()[-1])["id"]
    batch = client.messages.batches.retrieve(batch_id)
    if batch.processing_status != "ended":
        print(json.dumps({"status": batch.processing_status, "counts": batch.request_counts.to_dict()}))
        return
    outputs, problems, total = defaultdict(dict), [], 0.0
    for result in client.messages.batches.results(batch_id):
        pid, k = result.custom_id.rsplit("_", 1)
        if result.result.type != "succeeded" or result.result.message.stop_reason != "end_turn":
            problems.append({"request": result.custom_id, "problem": result.result.type})
            continue
        total += cost(result.result.message.usage, batch=True)
        outputs[pid][int(k)] = json.loads(text_of(result.result.message))
    # A patient with a failed group keeps its old record until the group is regenerated.
    failed = {r["request"].rsplit("_", 1)[0] for r in problems}
    reports = [merge(args.notes, pid, [groups_[k] for k in sorted(groups_)]) for pid, groups_ in outputs.items() if pid not in failed]
    print(json.dumps({"merged": reports, "problems": problems, "cost": round(total, 2)}))


if __name__ == "__main__":
    main()
