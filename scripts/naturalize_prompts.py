#!/usr/bin/env python3
"""A natural-language track: the same tasks with unkeyed, staff-style requests.

The v0.5 prompts hand over record identifiers, FHIR types, write payloads and
sometimes the answer (a no-LLM script passes 37% of workflow dev tasks). For a
per-family sample of dev tasks, Claude Opus 5.5 rewrites each prompt as a short
request in the voice of the staff member who would ask, keeping only the facts
needed for a unique answer (from the family's must_keep list in
docs/research/natural-phrasings/families.jsonl), then adds a minimal answer
line naming the answer keys and types so exact scoring still works. Charts, gold
answers and reference plans are unchanged, so the gap between the two tracks
measures how much a model relies on the leaks.

    uv run python scripts/naturalize_prompts.py --tasks .../dev/tasks.jsonl --per-family 5 --out .../tasks-natural.jsonl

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

SYSTEM = """You rewrite benchmark task prompts for an AI agent that searches a FHIR chart. The \
current prompt leaks: it names record identifiers, FHIR resource types, fields, codes, write \
payloads, and sometimes the answer. Write instead what the staff member would actually say: \
10-35 words, natural, no FHIR vocabulary, no record ids or business identifiers, no codes, no write \
payload, no answer values. Keep every fact on the must_keep list that the task needs for a unique \
answer, using this task's own values (patient MRN or name and birth date as given, dates, the \
test, drug or event of interest). Fill every value from this task: never output placeholders such \
as {patient_name}. Always keep the patient identifier exactly as the current prompt gives it (the \
MRN, or the patient reference when no MRN is given) and every date, as-of date or time window. \
Replace other record identifiers with a plain description (test, date, status) that singles the \
record out. If the task requires a write, say what should change in plain words. Then write answer_contract: one line naming the JSON answer keys and their types exactly as \
the gold answer uses them, plus the evidence list, and nothing else."""

SCHEMA = {
    "type": "object",
    "properties": {"request": {"type": "string"}, "answer_contract": {"type": "string"}},
    "required": ["request", "answer_contract"],
    "additionalProperties": False,
}


def rewrite(client, task, family):
    message = client.messages.create(
        model=MODEL,
        max_tokens=8000,
        system=SYSTEM,
        messages=[{"role": "user", "content": json.dumps({
            "current_prompt": task["prompt"],
            "gold_answer_keys": {k: type(v).__name__ for k, v in (task["gold"].get("answer") or {}).items()},
            "must_keep": family.get("must_keep", []),
            "example_requests": [p["template"] for p in family.get("phrasings", [])[:2]],
        }, indent=1)}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
    )
    out = json.loads(text_of(message))
    natural = {**task, "prompt": out["request"].strip() + "\n" + out["answer_contract"].strip(),
               "original_prompt": task["prompt"], "track": "natural-v0.1"}
    return natural, cost(message.usage)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", type=Path, action="append", required=True)
    p.add_argument("--phrasings", type=Path, default=Path("docs/research/natural-phrasings/families.jsonl"))
    p.add_argument("--per-family", type=int, default=5)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    families = {json.loads(l)["family"]: json.loads(l) for l in args.phrasings.read_text().splitlines()}
    rng = random.Random(0)
    jobs = []
    for path in args.tasks:
        by_family = defaultdict(list)
        for line in path.read_text().splitlines():
            t = json.loads(line)
            by_family[t["family"]].append(t)
        for family in sorted(by_family):
            jobs += rng.sample(by_family[family], min(args.per_family, len(by_family[family])))
    client = anthropic.Anthropic(api_key=api_key(), max_retries=4)
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda t: rewrite(client, t, families.get(t["family"], {})), jobs))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(t) + "\n" for t, _ in results))
    lengths = sorted(len(t["prompt"].split()) for t, _ in results)
    original = sorted(len(t["original_prompt"].split()) for t, _ in results)
    print(json.dumps({"tasks": len(results), "words_median": lengths[len(lengths) // 2],
                      "original_words_median": original[len(original) // 2],
                      "cost": round(sum(c for _, c in results), 2)}))


if __name__ == "__main__":
    main()
