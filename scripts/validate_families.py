#!/usr/bin/env python3
"""Validate generated v0.6 task families on every MIMIC-IV demo patient.

Loads each patient's full chart (all MIMIC profiles collapsed to base FHIR
types, shared Medications, and the generated notes as DocumentReferences), then
for each family file runs instances(chart) and gold(chart, slots) on every
patient. Family code is checked statically first: standard-library imports
only, no file, process or network access, no eval/exec. Reports per family how
many patients it applies to, errors, answer diversity, empty answers, whether
cited evidence exists, and how many records of the evidence types the agent
would face (paging pressure). Standard library only.

    python3 scripts/validate_families.py --mimic <dir of Mimic*.ndjson.gz> --notes data/mimic-notes \
        --families docs/research/v06-family-designs --out outputs/v06-families
"""

import argparse
import ast
import gzip
import json
import signal
from collections import Counter, defaultdict
from pathlib import Path

ALLOWED_IMPORTS = {"datetime", "re", "math", "collections", "itertools", "json", "base64", "statistics", "functools", "operator", "hashlib"}
FORBIDDEN_NAMES = {"open", "exec", "eval", "compile", "__import__", "input", "globals", "locals", "breakpoint", "vars"}
SHARED = {"Medication", "Location", "Organization"}


def patient_of(r):
    if r["resourceType"] == "Patient":
        return r["id"]
    for key in ("subject", "patient"):
        value = r.get(key)
        value = value[0] if isinstance(value, list) and value else value
        if isinstance(value, dict) and value.get("reference", "").startswith("Patient/"):
            return value["reference"].split("/")[-1]
    return None


def load_charts(mimic, notes):
    charts, shared = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    for path in sorted(mimic.glob("Mimic*.ndjson*")):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as handle:
            for line in handle:
                r = json.loads(line)
                if r["resourceType"] in SHARED:
                    shared[r["resourceType"]].append(r)
                elif (pid := patient_of(r)):
                    charts[pid][r["resourceType"]].append(r)
    for pid in charts:
        for kind, rows in shared.items():
            charts[pid][kind] = rows
        doc_path = notes / "documents" / f"{pid}.jsonl"
        if doc_path.exists():
            charts[pid]["DocumentReference"] = [json.loads(l) for l in doc_path.read_text().splitlines()]
    return {pid: dict(c) for pid, c in charts.items()}


def static_check(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad = [a.name for a in node.names if a.name.split(".")[0] not in ALLOWED_IMPORTS]
        elif isinstance(node, ast.ImportFrom):
            bad = [node.module] if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS else []
        elif isinstance(node, ast.Name) and (node.id in FORBIDDEN_NAMES or node.id.startswith("__")):
            bad = [node.id]
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr not in ("__name__",):
            bad = [node.attr]
        else:
            bad = []
        if bad:
            return f"rejected: {bad}"
    return None


class Timeout(Exception):
    pass


def alarm(signum, frame):
    raise Timeout()


def run_family(path, charts, per_call_seconds=20):
    source = path.read_text()
    problem = static_check(source)
    if problem:
        return {"family": path.stem, "status": problem}, []
    namespace = {}
    exec(compile(source, str(path), "exec"), namespace)  # checked above: stdlib-only, no I/O
    instances, gold = namespace.get("instances"), namespace.get("gold")
    if not callable(instances) or not callable(gold):
        return {"family": path.stem, "status": "missing instances() or gold()"}, []
    signal.signal(signal.SIGALRM, alarm)
    rows, errors = [], Counter()
    applicable = 0
    for pid, chart in charts.items():
        try:
            signal.alarm(per_call_seconds)
            slots_list = instances(chart) or []
            signal.alarm(0)
        except Exception as exc:  # noqa: BLE001 - generated code; record and continue
            signal.alarm(0)
            errors[f"instances: {type(exc).__name__}: {str(exc)[:80]}"] += 1
            continue
        applicable += bool(slots_list)
        for slots in slots_list[:3]:
            try:
                signal.alarm(per_call_seconds)
                result = gold(chart, slots)
                signal.alarm(0)
                json.dumps(result)
            except Exception as exc:  # noqa: BLE001
                signal.alarm(0)
                errors[f"gold: {type(exc).__name__}: {str(exc)[:80]}"] += 1
                continue
            refs = {f"{r['resourceType']}/{r['id']}" for rows_ in chart.values() for r in rows_}
            evidence = result.get("evidence", []) if isinstance(result, dict) else []
            types = {e.split("/")[0] for e in evidence}
            rows.append({
                "patient": pid, "slots": slots, "answer": result.get("answer") if isinstance(result, dict) else None,
                "evidence": evidence, "evidence_valid": all(e in refs for e in evidence),
                "records_of_evidence_types": sum(len(chart.get(t, [])) for t in types - {"Patient"}),
            })
    answers = [json.dumps(r["answer"], sort_keys=True) for r in rows]
    empty = sum(1 for r in rows if not r["answer"] or all(v in (None, [], {}, "") for v in (r["answer"] or {}).values()))
    volume = sorted(r["records_of_evidence_types"] for r in rows)
    summary = {
        "family": path.stem, "status": "ok" if rows else "no instances",
        "patients_applicable": applicable, "instances": len(rows),
        "errors": sum(errors.values()), "top_error": errors.most_common(1)[0][0] if errors else "",
        "distinct_answers": len(set(answers)), "empty_answers": empty,
        "majority_share": round(Counter(answers).most_common(1)[0][1] / len(answers), 3) if answers else 0.0,
        "evidence_valid": sum(r["evidence_valid"] for r in rows),
        "median_records_to_search": volume[len(volume) // 2] if volume else 0,
    }
    return summary, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mimic", type=Path, required=True)
    p.add_argument("--notes", type=Path, required=True)
    p.add_argument("--families", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    charts = load_charts(args.mimic, args.notes)
    args.out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for path in sorted(args.families.glob("*.py")):
        summary, rows = run_family(path, charts)
        summaries.append(summary)
        (args.out / f"{path.stem}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(json.dumps(summary), flush=True)
    (args.out / "summary.json").write_text(json.dumps(summaries, indent=1))


if __name__ == "__main__":
    main()
