#!/usr/bin/env python3
"""Natural, unkeyed request phrasings for every task family, written by Claude.

The v0.5 prompts name records, identifiers, write bodies and sometimes answers
(see docs/benchmark-v0.6-plan.md). For each family this asks Claude Opus 5.5,
given three sample prompts and their gold answer shapes, for the underlying
information need, the facts a request must keep for the answer to stay unique,
what the current prompt leaks, and five phrasings as slot templates in the voice
of the staff member who would ask, 10-30 words each, with rules common to every task listed
separately for the system prompt. The output seeds v0.6's "three phrasings per
family" and the template-held-out split; generators still have to fill slots.

    uv run python scripts/phrase_families.py --output docs/research/natural-phrasings/families.jsonl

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

TIERS = {
    "workflow": "data/synthetic-hospital-v0.4.0/dev/tasks.jsonl",
    "clinical": "data/clinical-v0.5.0/dev/tasks.jsonl",
    "clinical_hard": "data/clinical-hard-v0.6.0/dev/tasks.jsonl",
}
SPEAKERS = [
    "physician", "nurse", "pharmacist", "care_coordinator", "scheduler",
    "billing_specialist", "health_information_management", "case_manager",
]
SYSTEM = """You redesign task prompts for a FHIR chart-search benchmark for AI agents. An agent \
receives a request, queries a FHIR server for one patient's chart, may write to it, and answers \
in JSON. The current prompts are templated and leak: they name record identifiers, FHIR resource \
types, codes, element paths, write bodies, and sometimes the answer, so a script can pass without \
reading the chart.

For the family you are given, write requests the way the staff member who would really ask \
them speaks: a physician, nurse, pharmacist, care coordinator, scheduler, billing specialist, \
health information management or case manager. A good request states the clinical or \
operational need and only the facts needed to make the answer unique, such as who the patient is \
(as staff would identify them), the as-of date or time window, and which test, medication or \
event. It must not name record ids, FHIR resource types, element paths, search parameters, \
LOINC/RxNorm/SNOMED codes, write payloads or the answer. A request must still have exactly one \
correct answer given the chart, so list every fact that must stay. If the family cannot be \
asked naturally without becoming ambiguous, say so in `ambiguity_risk` and explain what the \
generator must add. Templates use {slot} placeholders; every slot must be fillable from the \
task's chart or the current prompt, and must not leak the answer.

Keep each request short, 10-30 words, the way staff actually ask: no preamble, no restated \
instructions, no politeness padding. Rules that hold for every task belong in the system prompt, \
not the request: the as-of date is today, only final or corrected results count, change nothing \
unless asked, cite the records used, answer in the JSON contract. List each rule the request would \
otherwise repeat under standing_rules."""

SCHEMA = {
    "type": "object",
    "properties": {
        "information_need": {"type": "string"},
        "must_keep": {"type": "array", "items": {"type": "string"}},
        "current_leaks": {"type": "array", "items": {"type": "string"}},
        "slots": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "source": {"type": "string"}},
                "required": ["name", "source"],
                "additionalProperties": False,
            },
        },
        "phrasings": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "speaker": {"type": "string", "enum": SPEAKERS},
                    "template": {"type": "string"},
                },
                "required": ["speaker", "template"],
                "additionalProperties": False,
            },
        },
        "ambiguity_risk": {"type": "string"},
        "standing_rules": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["information_need", "must_keep", "current_leaks", "slots", "phrasings", "ambiguity_risk", "standing_rules"],
    "additionalProperties": False,
}


def samples(path, per_family=3, seed=0):
    by_family = {}
    for line in Path(path).read_text().splitlines():
        task = json.loads(line)
        by_family.setdefault(task["family"], []).append(task)
    rng = random.Random(seed)
    return {f: rng.sample(tasks, min(per_family, len(tasks))) for f, tasks in sorted(by_family.items())}


def request(client, tier, family, tasks):
    shown = [
        {"prompt": t["prompt"], "gold_answer": t["gold"]["answer"],
         "writes": bool(t["gold"]["creates"] or t["gold"]["updates"] or t["gold"]["deletes"])}
        for t in tasks
    ]
    message = client.messages.create(
        model=MODEL,
        max_tokens=16000,
        system=SYSTEM,
        messages=[{"role": "user", "content": (
            f"Tier: {tier}. Family: {family}. Write five phrasings from at least three speakers.\n\n"
            "Sample tasks (JSON):\n" + json.dumps(shown, indent=1)
        )}],
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
    )
    out = json.loads(text_of(message))
    return {"tier": tier, "family": family, **out, "cost": round(cost(message.usage), 4)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, default=Path("docs/research/natural-phrasings/families.jsonl"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    client = anthropic.Anthropic(api_key=api_key(), max_retries=4)
    jobs = [(tier, f, tasks) for tier, path in TIERS.items() for f, tasks in samples(path).items()]
    jobs = jobs[: args.limit] if args.limit else jobs
    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(lambda job: request(client, *job), jobs))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(json.dumps({"families": len(rows), "phrasings": sum(len(r["phrasings"]) for r in rows),
                      "cost": round(sum(r["cost"] for r in rows), 2)}))


if __name__ == "__main__":
    main()
