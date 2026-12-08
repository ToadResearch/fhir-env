#!/usr/bin/env python3
"""Fairness review of the drafted v0.6 task families, with revised code.

For each family drafted by scripts/design_families.py, Claude Opus 5.5 reviews
the requests, answer schema, evidence rule and gold code together with the
validation statistics (answer distribution) and sample instances, against the
benchmark's fairness rules: one defensible answer, every rule stated or
standard, no answer guessable from the distribution, an evidence burden an agent
can meet, and no reliance on artifacts of how the data were generated. It
returns the issues and either a revised family or a recommendation to drop it.
Revised code goes to <designs>/revised/ for re-validation.

    uv run python scripts/review_families.py --designs docs/research/v06-family-designs

Reads ANTHROPIC_API_KEY from the environment or the repository's .env.
"""

import argparse
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import anthropic

sys.path.insert(0, str(Path(__file__).resolve().parent))
from design_families import FAMILY
from generate_notes import MODEL, api_key, cost, text_of

SYSTEM = """You review draft task families for a clinical FHIR chart-search benchmark that also \
serves as an RL environment, so any unfairness becomes reward noise or a shortcut. An agent sees \
only the request and the chart through a REST tool; a program grades its JSON reply exactly against \
the gold code's answer and evidence. Judge each family strictly:

- Unique answer: could a careful clinician defensibly give a different answer from the same chart?
- Stated rules: does the gold apply any window, status filter, unit, rounding, tie-break or \
selection rule the request neither states nor a clinician would assume by default?
- Guessability: from the answer distribution, can a constant or majority answer score well \
(for example most answers are 0, false or null)?
- Evidence burden: can an agent reasonably cite exactly the evidence the gold requires? Aggregates \
over dozens of records should cite the records that define the answer (boundaries, the extreme \
value), not every record summed.
- Data artifacts: generated notes were written from a summary of diagnoses, procedures, \
medication orders, abnormal labs and microbiology only. They never saw nursing flowsheets, vitals, \
code status charting, ICU infusions or outputs, so disagreements between notes and those data are \
generation artifacts, not clinical facts. The notes write code status as "Code: Full code" or \
"DNR/DNI", not always "code status".
- Clinical soundness of definitions (for example what counts as a vasopressor, a blood culture, \
clearance, a repeat lactate).

Return the issues, then a verdict: keep, revise or drop. For revise, return the full revised family \
(requests, answer_schema, evidence_rule, failure_cases and complete code following the same code \
contract: instances(chart) and gold(chart, slots), standard library only). Prefer fixes that keep \
the family hard because of the chart, not because of hidden rules."""

SCHEMA = {
    "type": "object",
    "properties": {
        "issues": {"type": "array", "items": {"type": "string"}},
        "verdict": {"type": "string", "enum": ["keep", "revise", "drop"]},
        "revised": FAMILY,
    },
    "required": ["issues", "verdict", "revised"],
    "additionalProperties": False,
}


def review(client, designs, family):
    rows = [json.loads(l) for l in (designs / "validation" / f"{family['name']}.jsonl").read_text().splitlines()]
    answers = Counter(json.dumps(r["answer"], sort_keys=True) for r in rows)
    samples = [{"slots": r["slots"], "answer": r["answer"], "evidence_count": len(r["evidence"])} for r in rows[:4]]
    with client.messages.stream(
        model=MODEL,
        max_tokens=32000,
        system=SYSTEM,
        messages=[{"role": "user", "content": json.dumps({
            "family": family,
            "validation": {"instances": len(rows), "distinct_answers": len(answers),
                           "most_common_answers": answers.most_common(5),
                           "evidence_count_max": max((len(r["evidence"]) for r in rows), default=0)},
            "sample_instances": samples,
        }, indent=1)}],
        output_config={"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}},
    ) as stream:
        message = stream.get_final_message()
    if message.stop_reason != "end_turn":
        return {"name": family["name"], "verdict": "error", "issues": [f"stop_reason {message.stop_reason}"]}, cost(message.usage)
    out = {"name": family["name"], **json.loads(text_of(message))}
    (designs / "reviews").mkdir(exist_ok=True)
    (designs / "reviews" / f"{family['name']}.json").write_text(json.dumps(out, indent=1))
    if out["verdict"] == "revise":
        (designs / "revised").mkdir(exist_ok=True)
        (designs / "revised" / f"{family['name']}.py").write_text(out["revised"]["code"].rstrip() + "\n")
    return out, cost(message.usage)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--designs", type=Path, default=Path("docs/research/v06-family-designs"))
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    families = [f for path in sorted(args.designs.glob("families-*.json")) for f in json.loads(path.read_text())]
    client = anthropic.Anthropic(api_key=api_key(), max_retries=4)
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda f: review(client, args.designs, f), families))
    reviews = [r for r, _ in results]
    (args.designs / "reviews.json").write_text(json.dumps(reviews, indent=1))
    print(json.dumps({"verdicts": {r["name"]: r["verdict"] for r in reviews},
                      "cost": round(sum(c for _, c in results), 2)}))


if __name__ == "__main__":
    main()
