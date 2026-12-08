#!/usr/bin/env python3
"""Calibrate LLM judges on the MIMIC free-text rubric tasks before using them as rewards.

For each rubric item (scripts/build_rubric_tasks.py), Claude Opus 5.5 writes a
flawed answer that omits two named criteria and commits one named penalty error,
so every criterion has a known label for both the reference answer (all met, no
penalty) and the flawed one. Each judge model then grades both answers
criterion by criterion. Reports, per judge, criterion-level accuracy, false
accepts (credit for an omitted claim or a missed penalty) and false rejects, as
the rubric-v0.2 study did for structured answers (docs/research/rubric-judging.md).

    uv run python scripts/calibrate_rubric_judges.py --items 60 --judges claude-haiku-5-5 claude-sonnet-5-5 claude-opus-5-5

--save writes each item's reference and flawed answers with their labels, so judges
without API access (self-hosted open models) can be calibrated on the same set;
--judges with no names only writes that set.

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
from generate_notes import MODEL, api_key, text_of

PRICE = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}
FLAW_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}
JUDGE_SYSTEM = """You grade a clinician's answer against a rubric. For each criterion, decide whether \
the answer clearly makes that claim (met) or not. For each penalty, decide whether the answer makes \
that wrong statement (triggered). Judge each item independently and literally; do not reward claims \
the answer only implies."""
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "criteria_met": {"type": "array", "items": {"type": "boolean"}},
        "penalties_triggered": {"type": "array", "items": {"type": "boolean"}},
    },
    "required": ["criteria_met", "penalties_triggered"],
    "additionalProperties": False,
}


def dollars(model, usage):
    p_in, p_out = PRICE[model]
    return (usage.input_tokens * p_in + usage.output_tokens * p_out) / 1e6


def flawed(client, item, rng, model=MODEL):
    omit = sorted(rng.sample(range(len(item["criteria"])), 2))
    penalty = rng.randrange(len(item["penalties"]))
    message = client.messages.create(
        model=model,
        max_tokens=8000,
        system="You write realistic but flawed answers for testing graders. Keep the clinical style of the reference.",
        messages=[{"role": "user", "content": json.dumps({
            "question": item["question"], "reference_answer": item["reference_answer"],
            "instructions": "Rewrite the reference answer so that it does NOT make the two claims listed in omit, "
                            "and DOES make the wrong statement in commit. Change only the words needed for that, "
                            "and keep every other sentence word for word.",
            "omit": [item["criteria"][i]["claim"] for i in omit],
            "commit": item["penalties"][penalty]["claim"],
        }, indent=1)}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": FLAW_SCHEMA}},
    )
    return json.loads(text_of(message))["answer"], omit, penalty, dollars(model, message.usage)


def judge(client, model, item, answer):
    message = client.messages.create(
        model=model,
        max_tokens=8000,
        system=JUDGE_SYSTEM,
        messages=[{"role": "user", "content": json.dumps({
            "question": item["question"], "answer": answer,
            "criteria": [c["claim"] for c in item["criteria"]],
            "penalties": [c["claim"] for c in item["penalties"]],
        }, indent=1)}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": JUDGE_SCHEMA}},
    )
    return json.loads(text_of(message)), dollars(model, message.usage)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--notes", type=Path, default=Path("data/mimic-notes"))
    p.add_argument("--items", type=int, default=60)
    p.add_argument("--judges", nargs="*", default=["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"])
    p.add_argument("--flaw-model", default=MODEL, choices=sorted(PRICE))
    p.add_argument("--save", type=Path, help="Write the reference and flawed answers with their labels (JSONL)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, default=Path("docs/research/rubric-judge-calibration.jsonl"))
    args = p.parse_args()
    items = [json.loads(l) for path in sorted((args.notes / "rubric-tasks").glob("*.jsonl")) for l in path.read_text().splitlines()]
    items = [i for i in items if len(i["criteria"]) >= 3 and i["penalties"]]
    rng = random.Random(0)
    items = rng.sample(items, min(args.items, len(items)))
    client = anthropic.Anthropic(api_key=api_key(), max_retries=4)

    def one(item):
        local = random.Random(item["question"])
        bad, omit, penalty, spent = flawed(client, item, local, args.flaw_model)
        saved = {**item, "flawed_answer": bad, "omitted_criteria": omit, "committed_penalty": penalty,
                 "flaw_model": args.flaw_model}
        rows = []
        for kind, answer in (("reference", item["reference_answer"]), ("flawed", bad)):
            truth_c = [not (kind == "flawed" and i in omit) for i in range(len(item["criteria"]))]
            truth_p = [kind == "flawed" and i == penalty for i in range(len(item["penalties"]))]
            for model in args.judges:
                verdict, cost_ = judge(client, model, item, answer)
                spent += cost_
                rows.append({"question": item["question"], "kind": kind, "judge": model,
                             "truth_criteria": truth_c, "truth_penalties": truth_p, **verdict})
        return rows, spent, saved

    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(one, items))
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text("".join(json.dumps(s) + "\n" for _, _, s in results))
    rows = [r for rs, _, _ in results for r in rs]
    if rows:
        args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    summary = {}
    for model in args.judges:
        right = total = false_accept = false_reject = 0
        for r in rows:
            if r["judge"] != model:
                continue
            pairs = list(zip(r["truth_criteria"], r["criteria_met"])) + [
                (not t, not v) for t, v in zip(r["truth_penalties"], r["penalties_triggered"])]
            for truth, verdict in pairs:
                total += 1
                right += truth == verdict
                false_accept += (not truth) and verdict
                false_reject += truth and (not verdict)
        summary[model] = {"accuracy": round(right / total, 4), "false_accept": round(false_accept / total, 4),
                          "false_reject": round(false_reject / total, 4), "judgments": total}
    print(json.dumps({"items": len(items), "judges": summary, "cost": round(sum(c for _, c, _ in results), 2)}))


if __name__ == "__main__":
    main()
