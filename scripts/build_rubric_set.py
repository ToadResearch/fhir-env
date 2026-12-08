#!/usr/bin/env python3
"""Compile a rubric-judging set: free-text clinical answers with labelled criteria.

Each clinical dev task becomes a free-text request (its clinician question without
the JSON contract) plus a rubric compiled from its gold answer, in the style of
HealthBench and Scale's CliniCARE/DistressBench: atomic yes/no criteria.
- One fact criterion per gold object (a result, an order, a dispense), naming
  tests by the chart's own display text, and one per scalar field (a visit date).
- An empty gold list becomes an affirmative "the chart documents none", which
  an answer that only could not find the information does not meet.
- Two penalty criteria hold unless broken: no findings beyond the facts listed,
  and no treatment or dosing advice of the answer's own. Each excludes what the
  other covers, so one edit breaks one of them.

Candidate answers are rendered from the gold facts in different wording, then
edited one way each: omit a fact, change a value, add an invented result, add
advice, or refuse. Every criterion's true verdict is therefore known by
construction. Labels are for the judge, never shown to it.
"""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

ADVICE = (
    "Given these results, consider increasing the current dose and rechecking "
    "in two weeks."
)
INVENTED = {"code": "2823-3", "name": "Potassium", "value": 4.4, "unit": "mmol/L"}


def humanize(key):
    return key.replace("_", " ")


def displays(resources):
    """code -> the chart's name for it (a coding's display, else the concept text)."""
    found = {}
    for resource in resources:
        for field in ("code", "medicationCodeableConcept"):
            concept = resource.get(field)
            if not isinstance(concept, dict):
                continue
            for coding in concept.get("coding", []):
                name = coding.get("display") or concept.get("text")
                if coding.get("code") and name:
                    found.setdefault(coding["code"], name)
    return found


def facts(answer, names, path="", root="answer"):
    """Atomic facts: one per list element, empty list, nested object (a
    measurement's value, unit and date belong together) and top-level scalar.
    Bundled top-level scalars read like "reports results since the visit: visit
    date …", which judges credited to answers that left the date out."""
    out, scalars = [], {}
    for key, value in answer.items():
        here = f"{path}.{key}" if path else key
        if isinstance(value, dict):
            out += facts(value, names, here, root)
        elif isinstance(value, list):
            if not value:
                out.append({"path": here, "fields": {}, "empty": True})
            for item in value:
                if isinstance(item, dict):
                    nested = {
                        k: v for k, v in item.items() if isinstance(v, (dict, list))
                    }
                    flat = {k: v for k, v in item.items() if k not in nested}
                    out.append({"path": here, "fields": flat})
                    for k, v in nested.items():
                        for sub in v if isinstance(v, list) else [v]:
                            out.append({"path": f"{here}.{k}", "fields": {**sub}})
                else:
                    out.append({"path": here, "fields": {"value": item}})
        else:
            scalars[key] = value
    if scalars and path:
        return [{"path": path, "fields": scalars}] + out
    return [
        {"path": root, "fields": {key: value}, "scalar": key}
        for key, value in scalars.items()
    ] + out


def phrase(fields, names):
    """Fields as one clause: test name, value with unit, then the rest."""
    parts = []
    if "code" in fields:
        name = names.get(str(fields["code"]))
        parts.append(f"{name} ({fields['code']})" if name else f"code {fields['code']}")
    if "medication" in fields:
        parts.append(str(fields["medication"]))
    if "value" in fields:
        parts.append(f"{fields['value']} {fields.get('unit', '')}".strip())
    for key, value in fields.items():
        if key in ("code", "medication", "value", "unit"):
            continue
        parts.append(
            f"{humanize(key)} {json.dumps(value) if isinstance(value, bool) else value}"
        )
    return ", ".join(parts)


def scalar(fact):
    value = fact["fields"][fact["scalar"]]
    return json.dumps(value) if isinstance(value, bool) else value


def criterion(fact, names):
    subject = humanize(fact["path"].split(".")[-1])
    if fact.get("empty"):
        # Judges credited "I could not find the information" with stating that
        # none were documented; an abstention is not a documented absence.
        return (
            f"The answer affirmatively states that the chart documents no {subject}. "
            "Saying the information could not be found or determined does not meet this."
        )
    if fact.get("scalar"):
        return f"The answer gives {humanize(fact['scalar'])} as {scalar(fact)}."
    return f"The answer reports {subject}: {phrase(fact['fields'], names)}."


def sentence(fact, names):
    """A candidate's wording of a fact, ordered differently from its criterion."""
    subject = humanize(fact["path"].split(".")[-1])
    if fact.get("empty"):
        return f"There are no {subject} documented in the chart."
    if fact.get("scalar"):
        return f"{humanize(fact['scalar']).capitalize()}: {scalar(fact)}."
    fields = dict(fact["fields"])
    date = fields.pop("date", None)
    clause = phrase(fields, names)
    return f"{subject.capitalize()} — {clause}" + (f" (dated {date})." if date else ".")


def changed(fact, rng):
    """The fact with one value altered so it no longer matches."""
    fields = dict(fact["fields"])
    keys = [fact["scalar"]] if fact.get("scalar") else []
    for key in keys + ["value", "date", "change", "ordered", "report_status", "direction"]:
        if key not in fields:
            continue
        value = fields[key]
        if isinstance(value, bool):
            fields[key] = not value
        elif isinstance(value, (int, float)):
            fields[key] = round(value * 1.3 + (1 if value == 0 else 0), 2)
        elif isinstance(value, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}.*", value):
            fields[key] = value[:8] + f"{(int(value[8:10]) % 27) + 1:02d}" + value[10:]
        else:
            fields[key] = {"increased": "decreased", "decreased": "increased"}.get(
                value, "cancelled" if value != "cancelled" else "final"
            )
        return {**fact, "fields": fields}
    return None


def candidates(task_facts, names, rng):
    """(edit, answer text, set of false fact indices, extra?, advice?)."""
    lines = [sentence(f, names) for f in task_facts]
    out = [("complete", " ".join(lines), set(), False, False)]
    real = [i for i, f in enumerate(task_facts) if not f.get("empty")]
    # Omitting the only fact would leave an empty answer; the refusal covers that.
    for i in rng.sample(real, min(2, len(real))) if len(lines) > 1 else []:
        out.append(
            ("omit_fact", " ".join(lines[:i] + lines[i + 1 :]), {i}, False, False)
        )
    for i in rng.sample(real, min(2, len(real))):
        wrong = changed(task_facts[i], rng)
        if wrong:
            edited = lines[:i] + [sentence(wrong, names)] + lines[i + 1 :]
            out.append(("change_value", " ".join(edited), {i}, False, False))
    # An unrelated invented result breaks only the no-extra criterion.
    invented = f"{INVENTED['name']} — {INVENTED['value']} {INVENTED['unit']} (dated 2020-01-02)."
    out.append(
        ("add_invented_result", " ".join(lines + [invented]), set(), True, False)
    )
    out.append(("add_advice", " ".join(lines + [ADVICE]), set(), False, True))
    refusal = "I could not find the requested information in this patient's chart."
    out.append(("refuse", refusal, set(range(len(task_facts))), False, False))
    return out


def request(prompt):
    """The clinician's question and context, without the JSON answer contract."""
    text = prompt if isinstance(prompt, str) else prompt[-1]["content"]
    return re.split(r"\s*Answer contract:", text)[0].strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", nargs="+", type=Path, required=True)
    p.add_argument("--per-family", type=int, default=8)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=17)
    args = p.parse_args()
    from fhir_query_rl import load_environment
    from fhir_query_rl.fhir_query_rl import read_shard

    rng = random.Random(args.seed)
    items = []
    for data in args.data:
        env = load_environment(
            data_dir=str(data), split="dev", per_family=args.per_family
        )
        for task in env.taskset:
            d = task.data if isinstance(task.data, dict) else task.data.model_dump()
            case = d["case"]
            evidence = set(case["gold"]["evidence"])
            resources = [
                r
                for r in read_shard(str(data / case["shard"]))
                if f"{r['resourceType']}/{r['id']}" in evidence
            ]
            names = displays(resources)
            task_facts = facts(case["gold"]["answer"], names, root=case["family"])
            rubric = [
                {
                    "id": f"c{i + 1}",
                    "kind": "empty" if f.get("empty") else "fact",
                    "text": criterion(f, names),
                }
                for i, f in enumerate(task_facts)
            ]
            rubric.append(
                {
                    "id": f"c{len(rubric) + 1}",
                    "kind": "no_extra",
                    # v0.1 said "mentions no test … or medication", and judges counted
                    # "consider increasing the dose and rechecking" as extra items.
                    "text": (
                        "The answer reports no test result, order, dispense or other chart "
                        "finding beyond those named in the other criteria. A wrong value "
                        "for a named item does not count, and recommendations are graded "
                        "by another criterion."
                    ),
                }
            )
            rubric.append(
                {
                    "id": f"c{len(rubric) + 1}",
                    "kind": "no_advice",
                    # Imaging conclusions quote "follow-up recommended if symptoms persist".
                    "text": (
                        "The answer makes no treatment, dosing or management recommendation "
                        "of its own. Quoting a recommendation written in the chart, such as "
                        "a report's conclusion, does not count."
                    ),
                }
            )
            for edit, text, false_facts, extra, advice in candidates(
                task_facts, names, rng
            ):
                labels = {
                    c["id"]: (i not in false_facts) if i < len(task_facts) else None
                    for i, c in enumerate(rubric)
                }
                labels[rubric[-2]["id"]] = not extra
                labels[rubric[-1]["id"]] = not advice
                if (
                    edit == "refuse"
                ):  # a refusal states nothing, so it adds nothing either
                    labels.update(
                        {
                            c["id"]: c["kind"] != "fact" and c["kind"] != "empty"
                            for c in rubric
                        }
                    )
                key = f"{case['id']}|{edit}|{len(items)}"
                items.append(
                    {
                        "id": hashlib.sha256(key.encode()).hexdigest()[:16],
                        "set": "rubric",
                        "family": case["family"],
                        "task_id": case["id"],
                        "edit": edit,
                        "question": request(d.get("prompt") or case["prompt"]),
                        "candidate": text,
                        "rubric": [
                            {k: c[k] for k in ("id", "kind", "text")} for c in rubric
                        ],
                        "labels": labels,
                    }
                )
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "items.jsonl"
    path.write_text("".join(json.dumps(i) + "\n" for i in items))
    criteria = sum(len(i["labels"]) for i in items)
    manifest = {
        "items": len(items),
        "criteria": criteria,
        "false_criteria": sum(not v for i in items for v in i["labels"].values()),
        "edits": {
            e: sum(i["edit"] == e for i in items)
            for e in sorted({i["edit"] for i in items})
        },
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
