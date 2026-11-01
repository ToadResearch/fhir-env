"""Build a small, separate dev-only wording pilot; never modify the base corpus.

Uses original wording inspired by a public clinical workflow, not source prompts.
The reference replay checks executability, not clinician realism or model quality.
"""

import argparse
import copy
import hashlib
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from fhir_query_rl.cli import replay_task

SOURCE_URL = "https://www.abridge.com/platform/assistant-for-clinicians/prompt-library"


def variants(task):
    if task["family"] != "longitudinal_lab_trend" or task["split"] != "dev":
        raise ValueError("This pilot only supports dev longitudinal_lab_trend tasks")
    if any(task["gold"][key] for key in ("updates", "creates", "deletes")):
        raise ValueError("Read-only pilot received a mutation task")
    # Bind only existing task context, never gold values or selected result dates.
    queries = {
        urlsplit(step["path"]).path: parse_qs(urlsplit(step["path"]).query)
        for step in task["reference_steps"]
        if step["method"] == "GET"
    }
    identifier = queries["Patient"]["identifier"][0]
    system, mrn = identifier.split("|", 1)
    query = queries["Observation"]
    if query["code"] != ["http://loinc.org|718-7"] or query["status"] != ["final"]:
        raise ValueError("Unexpected lab semantics; update the pilot explicitly")
    dates = query["date"]
    start = next(value[2:] for value in dates if value.startswith("ge"))
    end = next(value[2:] for value in dates if value.startswith("le"))
    requests = [
        f"I'm reviewing this patient's blood counts. Put their hemoglobin measurements from {start} through {end} in date order so I can compare them.",
        f"Before I see this patient, I need the hemoglobin history between {start} and {end}. Include each measurement's date, value, and units, beginning with the earliest.",
    ]
    contract = (
        f"\nPatient context: MRN {mrn}; identifier system {system}."
        "\nScope: recorded final hemoglobin results (LOINC 718-7), inclusive dates above; no diagnostic interpretation or chart changes."
        "\nOutput contract: JSON with exactly answer and evidence. answer has results: an array of {date, value, unit} objects in ascending measurement-date order; dates use YYYY-MM-DD. evidence contains the retrieved Patient and qualifying Observation Type/id references."
    )
    for index, request in enumerate(requests, 1):
        result = copy.deepcopy(task)
        result["id"] = hashlib.sha256(
            f"clinician-wording-v1:{task['id']}:{index}".encode()
        ).hexdigest()[:24]
        result["prompt"] = request + contract
        result["wording_provenance"] = {
            "base_task_id": task["id"],
            "source_url": SOURCE_URL,
            "source_id": "lab-trend",
            "wording": "original",
            "variant": index,
            "status": "dev_pilot_not_clinically_validated",
        }
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path("data/synthetic-hospital-v0.4.0")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--patients", type=int, default=3)
    args = parser.parse_args()
    if args.patients < 1:
        parser.error("--patients must be positive")
    if (
        args.output.resolve() == args.source.resolve()
        or args.source.resolve() in args.output.resolve().parents
    ):
        parser.error("Output must be separate from the source corpus")
    if args.output.exists():
        parser.error("Output must be a new directory")
    task_path = args.source / "dev/tasks.jsonl"
    tasks = [json.loads(line) for line in task_path.read_text().splitlines() if line]
    selected = sorted(
        (task for task in tasks if task["family"] == "longitudinal_lab_trend"),
        key=lambda task: task["id"],
    )[: args.patients]
    if len(selected) != args.patients:
        raise ValueError("Not enough eligible dev tasks")
    rows, checks = [], []
    for base in selected:
        replay_task(args.source, base)
        for variant in variants(base):
            for key in base:
                if key not in {"id", "prompt"} and variant[key] != base[key]:
                    raise ValueError(f"Changed base task contract: {key}")
            replay = replay_task(args.source, variant)
            rows.append(variant)
            checks.append(
                {
                    "task_id": variant["id"],
                    "base_task_id": base["id"],
                    "strict_success": replay["metrics"]["strict_success"],
                }
            )
    manifest = {
        "status": "reference_verified_wording_pilot",
        "source_corpus": str(args.source.resolve()),
        "base_tasks_sha256": hashlib.sha256(task_path.read_bytes()).hexdigest(),
        "source_manifest_sha256": hashlib.sha256(
            (args.source / "manifest.json").read_bytes()
        ).hexdigest(),
        "patients": len(selected),
        "tasks": len(rows),
        "family": "longitudinal_lab_trend",
        "split": "dev",
        "source_id": "lab-trend",
        "source_url": SOURCE_URL,
        "checks": checks,
        "limitations": "Reference replay supplies the gold answer and validates preserved contracts. It does not evaluate a model, prove natural-language equivalence, or validate clinical realism. Shard paths resolve against source_corpus; this is not a standalone dataset.",
    }
    args.output.mkdir(parents=True)
    (args.output / "tasks.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)
    )
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "patients": len(selected),
                "tasks": len(rows),
                "reference_replay": "passed",
            }
        )
    )


if __name__ == "__main__":
    main()
