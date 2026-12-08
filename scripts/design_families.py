#!/usr/bin/env python3
"""Design harder, clinically robust v0.6 task families over the MIMIC tier with Claude.

v0.5 is saturated at the frontier: Claude Opus 5.5 scores 100% and 99.3% on the
clinical tiers, mostly by following contracts that name the FHIR route and by
composing server features (_sort/_count, chains) that production EHRs lack. This
asks Claude Opus 5.5, given the real MIMIC-IV demo data model, sample resources
and the generated notes, for task families a clinician would care about, each
with natural requests, an answer schema, an evidence rule, planted wrong
answers, and two pure-Python functions: instances(chart) proposes task slots,
gold(chart, slots) computes the answer and evidence deterministically. The code
is validated separately (scripts/validate_families.py) on every patient.

    uv run python scripts/design_families.py --samples mimic-samples.json --out docs/research/v06-family-designs

Reads ANTHROPIC_API_KEY from the environment or the repository's .env.
"""

import argparse
import json
import sys
from pathlib import Path

import anthropic

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_notes import MODEL, api_key, cost, text_of

SYSTEM = """You design task families for a benchmark and RL environment in which AI agents answer \
clinicians' questions by searching one patient's FHIR R4 chart over a REST tool, then reply with JSON \
(answer plus evidence: the Type/id of every record used). A program grades the reply exactly against \
a gold answer, so every family needs one correct answer that code can compute from the chart.

What makes the current benchmark too easy, measured on Claude Opus 5.5 (100% and 99.3% on the \
clinical tiers): prompts name the FHIR types, fields and statuses to use; workflow prompts hand over \
record identifiers; and the simulated server allows _sort/_count and chained searches everywhere, so \
"latest value" is one query. Production EHRs (Epic, Oracle) allow no _sort, one to three chains, page \
large results and code labs with local codes.

Design families that are hard in fair ways:
- Clinically meaningful: a physician, pharmacist or nurse would ask it and act on the answer.
- Requests in natural staff language (10-30 words): no FHIR types, fields, codes or record ids.
- Hard because of the chart, not the wording: volume that needs paging and client-side work, local \
code systems (MIMIC item ids, not LOINC), several records to join (orders vs administrations vs \
dispenses, cultures vs susceptibilities), time windows anchored to clinical events, status and \
correction rules, facts that live only in notes, and conflicts between notes and structured data.
- Fair: exactly one defensible answer; every rule the answer depends on is in the request or is a \
standard clinical convention (state it if in doubt); no unit or rounding conventions left unstated; \
answers as short typed fields (numbers with units, dates, codes or exact display strings, booleans, \
small sorted lists).

Lessons from reviewing the first round (each was a real defect):
- The agent sees only the request, so every rule the gold applies goes in the request: the as-of \
date (as a slot), window edges, rounding, tie-breaks and the exact form of names. Rules written only \
in the answer schema are hidden rules.
- Balance instances so no single answer covers more than about 35% of a family's instances. For \
yes/no families, select positive and negative cases deliberately.
- Evidence is the records that determine the answer (boundaries, the extreme value, the defining \
order), at most about 10, never every record summed.
- Generated notes were written from diagnoses, procedures, medication orders, abnormal labs and \
microbiology only. Never build on note content about anything else (code status, vitals, nursing \
charting).
- Name standard clinical definitions (KDIGO for AKI, Sepsis-3 lactate) instead of ad hoc ones, and \
check that a definition is clinically sound for patients who present already sick.

Code contract (Python 3, standard library only: datetime, re, math, collections, itertools, json; no \
I/O, no other imports):
- chart is a dict mapping a base resourceType ("Observation", "MedicationRequest", \
"MedicationAdministration", "MedicationDispense", "Medication", "Condition", "Procedure", \
"Encounter", "Specimen", "DocumentReference", "Patient", "Location") to the list of that patient's \
resources, exactly as in the samples (MIMIC profiles collapse to base types; DocumentReferences are \
generated notes with base64 text/plain attachments).
- def instances(chart) -> list[dict]: zero or more slot dicts for task instances in this chart (each \
slot dict must include "as_of", an ISO date treated as today). Return [] when the family does not \
apply. At most 3 instances per chart.
- def gold(chart, slots) -> dict: {"answer": {...}, "evidence": ["Type/id", ...]}, deterministic, \
using only records dated on or before slots["as_of"].
- Both functions must tolerate missing fields."""

FAMILY = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "clinical_question": {"type": "string"},
        "why_hard": {"type": "array", "items": {"type": "string"}},
        "requests": {"type": "array", "items": {"type": "string"}},
        "answer_schema": {"type": "string"},
        "evidence_rule": {"type": "string"},
        "vendor_profile_effect": {"type": "string"},
        "failure_cases": {"type": "array", "items": {"type": "string"}},
        "code": {"type": "string"},
    },
    "required": ["name", "clinical_question", "why_hard", "requests", "answer_schema", "evidence_rule",
                 "vendor_profile_effect", "failure_cases", "code"],
    "additionalProperties": False,
}
SCHEMA = {
    "type": "object",
    "properties": {"families": {"type": "array", "items": FAMILY}},
    "required": ["families"],
    "additionalProperties": False,
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--samples", type=Path, required=True, help="Sample MIMIC resources per profile (JSON)")
    p.add_argument("--notes", type=Path, default=Path("data/mimic-notes"))
    p.add_argument("--out", type=Path, default=Path("docs/research/v06-family-designs"))
    p.add_argument("--families", type=int, default=4)
    p.add_argument("--theme", default="labs, medications, microbiology, ICU data, encounters and notes")
    args = p.parse_args()
    samples = json.loads(args.samples.read_text())
    doc = json.loads((args.notes / "documents" / "0a8eebfd-a352-522e-89f0-1d4a13abdebc.jsonl").read_text().splitlines()[0])
    doc["content"][0]["attachment"]["data"] = doc["content"][0]["attachment"]["data"][:120] + "..."
    existing = sorted({json.loads(l)["family"] for l in Path("docs/research/natural-phrasings/families.jsonl").read_text().splitlines()})
    volumes = ("Per patient (mean): 8,135 Observations (labs with MIMIC d_labitems codes; ICU chartevents "
               "with d_items codes; ED vitals with LOINC), 919 medication resources (requests, administrations, "
               "dispenses), 50 Conditions (ICD-9/10 under MIMIC system URIs), 35 Procedures, 6.4 encounters "
               "(ED, observation, inpatient, ICU), 8.3 generated notes. No standard RxNorm codes; medication "
               "names live in Medication.identifier (mimic-medication-name) or medicationCodeableConcept.")
    client = anthropic.Anthropic(api_key=api_key(), max_retries=4)
    with client.messages.stream(
        model=MODEL,
        max_tokens=128000,
        system=SYSTEM,
        messages=[{"role": "user", "content": (
            f"Design {args.families} families about {args.theme}, none duplicating these existing families: "
            + ", ".join(existing)
            + "\n\nData volumes: " + volumes
            + "\n\nSample resources per MIMIC profile (truncated):\n" + json.dumps(samples)
            + "\n\nSample generated note (DocumentReference):\n" + json.dumps(doc)
        )}],
        output_config={"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}},
    ) as stream:
        message = stream.get_final_message()
    args.out.mkdir(parents=True, exist_ok=True)
    slug = args.theme.split(",")[0].strip().replace(" ", "-")
    (args.out / f"raw-{slug}.txt").write_text(text_of(message))
    if message.stop_reason != "end_turn":
        sys.exit(json.dumps({"stop": message.stop_reason, "cost": round(cost(message.usage), 2)}))
    families = json.loads(text_of(message))["families"]
    (args.out / f"families-{slug}.json").write_text(json.dumps(families, indent=1))
    for f in families:
        (args.out / f"{f['name']}.py").write_text(f["code"].rstrip() + "\n")
    print(json.dumps({"families": [f["name"] for f in families], "stop": message.stop_reason,
                      "cost": round(cost(message.usage), 2)}))


if __name__ == "__main__":
    main()
