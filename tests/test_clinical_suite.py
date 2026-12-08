"""Clinical suites 0.5.0 and 0.6.0-hard: deterministic build, strict replay and
contract negatives."""

import hashlib
import importlib.util
import json
import os
from collections import Counter
from datetime import date, timedelta
from functools import cache
from pathlib import Path

import pytest
from fhir_query_rl.cli import replay_task
from fhir_query_rl.clinical import (
    CLINICAL,
    CONTRACTS,
    FAMILIES,
    LAB_CODES,
    REQUESTS,
    SPLITS,
    Chart,
    Skip,
    SuiteBuildError,
    build_suite,
    hemoglobin_change,
    outstanding_orders,
    replay_reference,
    results_since_emergency_visit,
    wording_index,
)
from fhir_query_rl.clinical_hard import (
    ANALYTES,
    HARD,
    WINDOW_DAYS,
    corrected_report_values,
    doses_not_given,
    imaging_followup,
    labs_awaiting_redraw,
    lipid_panel_followup,
    recent_lab_summary,
)
from fhir_query_rl.dataset import LOCAL_SYSTEM, LOINC, MRN_SYSTEM, load_jsonl
from fhir_query_rl.fhir_query_rl import episode_store, load_environment
from fhir_query_rl.scoring import evaluate_training
from fhir_query_rl.store import FhirStore
from fhir_query_rl.validation import patient_ref, ref

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/synthetic-hospital-v0.4.0"
# The published 0.5.0 sidecar, when present locally (data/ is not versioned).
PUBLISHED = ROOT / "data/clinical-v0.5.0"
WORKERS = min(8, os.cpu_count() or 1)
HEMOGLOBIN = f"{LOINC}|718-7"


@pytest.fixture(scope="module")
def suite(tmp_path_factory):
    if not (SOURCE / "manifest.json").is_file():
        pytest.skip("frozen synthetic-hospital-v0.4.0 corpus is not present")
    output = tmp_path_factory.mktemp("clinical") / "suite"
    return output, build_suite(SOURCE, output, SPLITS, WORKERS)


@pytest.fixture(scope="module")
def tasks(suite):
    output, _ = suite
    return {split: load_jsonl(output / split / "tasks.jsonl") for split in SPLITS}


@cache
def shard_index(shard):
    return {ref(r): r for r in load_jsonl(SOURCE / shard)}


def owned(task, kind):
    patient = "Patient/" + task["patient_id"]
    return [
        r
        for r in shard_index(task["shard"]).values()
        if r["resourceType"] == kind and patient_ref(r) == patient
    ]


def replay(task, paths=None):
    store = FhirStore(
        load_jsonl(SOURCE / task["shard"]), "Patient/" + task["patient_id"], (), ()
    )
    for i, path in enumerate(paths or [s["path"] for s in task["reference_steps"]], 1):
        store.round = i
        assert store.request("GET", path)["status"] == 200, path
    return store


def strict(task, store, answer, evidence, interface="v0.4"):
    reply = json.dumps({"answer": answer, "evidence": sorted(set(evidence))})
    return evaluate_training(
        task, store, reply, answer_mode="strict", interface=interface
    )["strict_success"]


def mrn(task):
    return task["reference_steps"][0]["path"]


def result(observation):
    quantity = observation["valueQuantity"]
    return {
        "date": observation["effectiveDateTime"][:10],
        "value": quantity["value"],
        "unit": quantity["unit"],
    }


def test_every_family_has_tasks_in_every_split(suite, tasks):
    output, manifest = suite
    for split in SPLITS:
        counts = Counter(t["family"] for t in tasks[split])
        assert all(counts[family] > 0 for family in FAMILIES), (split, counts)
        assert dict(counts) == manifest["task_counts"][split]
        assert {t["split"] for t in tasks[split]} == {split}
        # Each instance is a different patient-level question.
        assert len({(t["patient_id"], t["family"]) for t in tasks[split]}) == len(
            tasks[split]
        )
        assert all(
            t["domain"] == "clinical"
            and t["role"] == "clinician"
            and t["writable_types"] == t["delete_refs"] == t["omit"] == []
            and not any(t["gold"][k] for k in ("creates", "updates", "deletes"))
            for t in tasks[split]
        )
    patients = [{t["patient_id"] for t in tasks[split]} for split in SPLITS]
    assert not patients[0] & patients[1]
    for path, digest in manifest["files"].items():
        assert hashlib.sha256((output / path).read_bytes()).hexdigest() == digest


def test_every_reference_plan_replays_with_strict_success(suite, tasks):
    output, manifest = suite
    for split in SPLITS:
        summary = manifest["replay"][split]
        assert (
            summary["tasks"]
            == summary["strict_success"]
            == summary["plan_derived_answer"]
            == len(tasks[split])
        )
        assert summary["strict_success_rate"] == 1.0
    # The published files replay through the symlinked shards, including with
    # the repository's own reference validator.
    for family in FAMILIES:
        for task in [t for t in tasks["dev"] if t["family"] == family][:5]:
            assert replay_task(output, task)["metrics"]["strict_success"] == 1
            _, _, metrics = replay_reference(task, load_jsonl(output / task["shard"]))
            assert metrics["strict_success"] == metrics["reward"] == 1


def test_builds_are_deterministic(suite, tmp_path):
    output, _ = suite
    first = build_suite(SOURCE, tmp_path / "a", ["dev"], WORKERS)
    second = build_suite(SOURCE, tmp_path / "b", ["dev"], WORKERS)
    assert first == second
    for name in ("manifest.json", "dev/tasks.jsonl"):
        assert (tmp_path / "a" / name).read_bytes() == (
            tmp_path / "b" / name
        ).read_bytes()
    # A split compiles identically whichever other splits are built with it.
    assert (tmp_path / "a/dev/tasks.jsonl").read_bytes() == (
        output / "dev/tasks.jsonl"
    ).read_bytes()


def test_published_suite_tasks_still_compile_byte_for_byte(suite):
    """Suites are immutable: the shared pipeline must not move a 0.5.0 task line."""
    if not (PUBLISHED / "manifest.json").is_file():
        pytest.skip("published data/clinical-v0.5.0 is not present")
    output, manifest = suite
    published = json.loads((PUBLISHED / "manifest.json").read_text())
    for split in SPLITS:
        path = f"{split}/tasks.jsonl"
        assert (output / path).read_bytes() == (PUBLISHED / path).read_bytes()
        assert manifest["files"][path] == published["files"][path]


def test_shards_are_relative_links_into_the_unchanged_source(suite):
    output, manifest = suite
    for split in SPLITS:
        link = output / split / "shards"
        assert link.is_symlink() and not os.path.isabs(os.readlink(link))
        assert link.resolve() == (SOURCE / split / "shards").resolve()
    source = json.loads((SOURCE / "manifest.json").read_text())
    for path, digest in manifest["files"].items():
        if "/shards/" in path:
            assert source["files"][path] == digest


def test_load_environment_reads_the_suite(suite):
    output, _ = suite
    env = load_environment(data_dir=str(output), split="dev", max_examples=5)
    loaded = list(env.taskset)
    assert len(loaded) == 5
    for task in loaded:
        case = task.data.case
        assert case["family"] in FAMILIES and case["domain"] == "clinical"
        _, store = episode_store(case, task.data.data_dir, 40)
        assert "Patient/" + case["patient_id"] in store.initial


def assert_three_layer_prompts(tasks, suite):
    for task in tasks["dev"] + tasks["train"]:
        request, context, contract = task["prompt"].split("\n")
        assert task["wording_variant"] == wording_index(task["id"]) + 1
        assert request == suite.requests[task["family"]][task["wording_variant"] - 1]
        assert contract == suite.contracts[task["family"]]
        mrn_value = mrn(task).rsplit("|", 1)[1]
        assert f"MRN {mrn_value}" in context and task["snapshot_date"] in context
        assert not any(term in request for term in ("FHIR", "LOINC", "718-7", "/"))
        ids = [task["patient_id"]] + [e.split("/")[1] for e in task["gold"]["evidence"]]
        assert not any(identifier in task["prompt"] for identifier in ids)
    # Every paraphrase is used in every family.
    used = Counter((t["family"], t["wording_variant"]) for t in tasks["dev"])
    assert all(used[(f, w)] for f in suite.families for w in (1, 2, 3))


def test_prompts_have_three_layers_and_no_record_ids(tasks):
    assert REQUESTS is CLINICAL.requests and CONTRACTS is CLINICAL.contracts
    assert_three_layer_prompts(tasks, CLINICAL)


def assert_cited_records_predate_as_of(tasks):
    fields = ("effectiveDateTime", "issued", "authoredOn", "whenHandedOver", "started")
    for task in tasks["dev"]:
        index = shard_index(task["shard"])
        for key in task["gold"]["evidence"]:
            resource = index[key]
            dates = [resource[f] for f in fields if resource.get(f)]
            dates += list((resource.get("period") or {}).values())
            assert all(d[:10] <= task["snapshot_date"] for d in dates), key
            for field in task["gold"]["evidence_fields"][key]:
                assert field in resource


def test_no_cited_record_postdates_the_as_of_date(tasks):
    assert_cited_records_predate_as_of(tasks)


def first(tasks, family, predicate):
    for split in ("dev", "train"):
        for task in sorted(tasks[split], key=lambda t: t["id"]):
            if task["family"] == family and predicate(task):
                return task
    raise AssertionError(f"No {family} task matches the negative-check predicate")


def outstanding_case(tasks):
    task = first(
        tasks,
        "outstanding_orders",
        lambda t: any(
            r["report_status"] == "cancelled"
            for r in t["gold"]["answer"]["open_orders"]
        ),
    )
    gold, evidence = task["gold"]["answer"], task["gold"]["evidence"]
    index = shard_index(task["shard"])
    cancelled = [
        e
        for e in evidence
        if e.startswith("DiagnosticReport/") and index[e]["status"] == "cancelled"
    ]
    reports = owned(task, "DiagnosticReport")
    every, cited = [], ["Patient/" + task["patient_id"]]
    for order in owned(task, "ServiceRequest"):
        linked = [r for r in reports if r["basedOn"][0]["reference"] == ref(order)]
        every.append(
            {
                "code": order["code"]["coding"][0]["code"],
                "ordered": order["authoredOn"][:10],
                "report_status": linked[0]["status"] if linked else "none",
            }
        )
        cited += [ref(order), *map(ref, linked)]
    pid = task["patient_id"]
    broad = [
        mrn(task),
        f"ServiceRequest?patient={pid}&_count=50",
        f"DiagnosticReport?patient={pid}&_count=50",
    ]
    mistakes = [
        (
            "reports never checked",
            {
                "open_orders": [
                    dict(r, report_status="none") for r in gold["open_orders"]
                ]
            },
            [e for e in evidence if not e.startswith("DiagnosticReport/")],
            [s["path"] for s in task["reference_steps"][:2]],
        ),
        (
            "cancelled report not cited",
            gold,
            sorted(set(evidence) - set(cancelled)),
            None,
        ),
        (
            "completed orders listed too (no status filter)",
            {"open_orders": sorted(every, key=lambda r: (r["ordered"], r["code"]))},
            cited,
            broad,
        ),
    ]
    return task, mistakes, broad


def emergency_case(tasks):
    task = first(
        tasks,
        "results_since_emergency_visit",
        lambda t: t["scenario_variant"].startswith("repeat"),
    )
    pid = task["patient_id"]
    visits = sorted(
        (e for e in owned(task, "Encounter") if e["class"]["code"] == "EMER"),
        key=lambda e: e["period"]["start"],
    )
    start = visits[0]["period"]["start"][:10]
    since_first = sorted(
        (
            o
            for o in owned(task, "Observation")
            if o["code"]["coding"][0]["code"] == "718-7"
            and o["status"] in ("final", "corrected")
            and start <= o["effectiveDateTime"][:10] <= task["snapshot_date"]
        ),
        key=lambda o: o["effectiveDateTime"],
    )
    broad = [
        mrn(task),
        f"Encounter?patient={pid}&_count=50",
        f"Observation?patient={pid}&code={HEMOGLOBIN}&_count=50",
    ]
    evidence = task["gold"]["evidence"]
    mistakes = [
        (
            "first instead of most recent ED visit",
            {"visit_date": start, "results": [result(o) for o in since_first]},
            ["Patient/" + pid, ref(visits[0]), *map(ref, since_first)],
            broad,
        ),
        (
            "ED encounter not cited",
            task["gold"]["answer"],
            [e for e in evidence if not e.startswith("Encounter/")],
            None,
        ),
    ]
    return task, mistakes, broad


def prescription_case(tasks):
    task = first(
        tasks,
        "prescription_fill_status",
        lambda t: any(
            r["dispense_status"] == "preparation"
            for r in t["gold"]["answer"]["prescriptions"]
        ),
    )
    pid = task["patient_id"]
    gold, evidence = task["gold"]["answer"], task["gold"]["evidence"]
    draft = next(m for m in owned(task, "MedicationRequest") if m["status"] == "draft")
    with_draft = gold["prescriptions"] + [
        {
            "medication": draft["medicationCodeableConcept"]["text"],
            "dispense_status": "none",
        }
    ]
    medications = [e.split("/")[1] for e in evidence if e.startswith("Medication/")]
    broad = [mrn(task), f"MedicationRequest?patient={pid}&_count=50"]
    if medications:
        broad.append("Medication?_id=" + ",".join(medications))
    broad.append(f"MedicationDispense?patient={pid}&_count=50")
    mistakes = [
        (
            "draft request included (no status filter)",
            {
                "prescriptions": sorted(
                    with_draft, key=lambda r: (r["medication"], r["dispense_status"])
                )
            },
            evidence + [ref(draft)],
            broad,
        ),
        (
            "prepared dispense reported as completed",
            {
                "prescriptions": [
                    dict(r, dispense_status="completed") for r in gold["prescriptions"]
                ]
            },
            evidence,
            None,
        ),
    ]
    supply = [
        d
        for d in owned(task, "MedicationDispense")
        if not d.get("authorizingPrescription")
    ]
    if supply:
        mistakes.append(
            ("unlinked supply dispense cited", gold, evidence + [ref(supply[0])], broad)
        )
    return task, mistakes, broad


def corrected_case(tasks):
    task = first(
        tasks,
        "corrected_results_review",
        lambda t: len(t["gold"]["answer"]["corrected_results"]) >= 2,
    )
    pid = task["patient_id"]
    gold, evidence = task["gold"]["answer"], task["gold"]["evidence"]
    labs = [
        o
        for o in owned(task, "Observation")
        if o["status"] in ("final", "corrected")
        and "valueQuantity" in o
        and o["code"]["coding"][0]["code"] in LAB_CODES
    ]
    rows = sorted(
        ({"code": o["code"]["coding"][0]["code"], **result(o)} for o in labs),
        key=lambda r: (r["date"], r["code"]),
    )
    broad = [mrn(task), f"Observation?patient={pid}&_count=50"]
    mistakes = [
        (
            "final results listed too (wrong status filter)",
            {"corrected_results": rows},
            ["Patient/" + pid, *map(ref, labs)],
            broad,
        ),
        (
            "not sorted by date",
            {"corrected_results": gold["corrected_results"][::-1]},
            evidence,
            None,
        ),
    ]
    return task, mistakes, broad


def hemoglobin_case(tasks):
    def has_corrected(task):
        index = shard_index(task["shard"])
        return any(
            index[e]["status"] == "corrected"
            for e in task["gold"]["evidence"]
            if e.startswith("Observation/")
        )

    task = first(tasks, "hemoglobin_change", has_corrected)
    pid = task["patient_id"]
    gold, evidence = task["gold"]["answer"], task["gold"]["evidence"]
    finals = sorted(
        (
            o
            for o in owned(task, "Observation")
            if o["code"]["coding"][0]["code"] == "718-7" and o["status"] == "final"
        ),
        key=lambda o: o["effectiveDateTime"],
        reverse=True,
    )[:2]
    latest, previous = result(finals[0]), result(finals[1])
    change = round(latest["value"] - previous["value"], 1) + 0.0
    opposite = {"increased": "decreased", "decreased": "increased"}
    final_only = (
        f"Observation?patient={pid}&code={HEMOGLOBIN}&status=final&_sort=-date&_count=2"
    )
    mistakes = [
        (
            "final-only status filter",
            {
                "latest": latest,
                "previous": previous,
                "change": change,
                "direction": "increased"
                if change > 0
                else "decreased"
                if change < 0
                else "unchanged",
            },
            ["Patient/" + pid, *map(ref, finals)],
            [mrn(task), final_only],
        ),
        (
            "latest and previous swapped",
            {
                "latest": gold["previous"],
                "previous": gold["latest"],
                "change": -gold["change"],
                "direction": opposite.get(gold["direction"], gold["direction"]),
            },
            evidence,
            None,
        ),
    ]
    raw = gold["latest"]["value"] - gold["previous"]["value"]
    if raw != gold["change"]:
        mistakes.append(("change not rounded", dict(gold, change=raw), evidence, None))
    broad = [mrn(task), f"Observation?patient={pid}&code={HEMOGLOBIN}&_count=50"]
    return task, mistakes, broad


CASES = {
    "outstanding_orders": outstanding_case,
    "results_since_emergency_visit": emergency_case,
    "prescription_fill_status": prescription_case,
    "corrected_results_review": corrected_case,
    "hemoglobin_change": hemoglobin_case,
}


@pytest.mark.parametrize("family", FAMILIES)
def test_plausible_mistakes_fail_strict_scoring(tasks, family):
    task, mistakes, _ = CASES[family](tasks)
    store = replay(task)
    gold = task["gold"]
    assert strict(task, store, gold["answer"], gold["evidence"]) == 1
    assert len(mistakes) >= 2
    for label, answer, evidence, paths in mistakes:
        assert answer != gold["answer"] or set(evidence) != set(gold["evidence"])
        assert (
            strict(task, replay(task, paths) if paths else store, answer, evidence) == 0
        ), label


@pytest.mark.parametrize("family", FAMILIES)
def test_broader_expert_plans_also_succeed(tasks, family):
    task, _, broad = CASES[family](tasks)
    gold = task["gold"]
    assert strict(task, replay(task, broad), gold["answer"], gold["evidence"]) == 1


def test_refuses_output_inside_around_or_over_existing_paths(tmp_path):
    for output in (SOURCE, SOURCE / "clinical", SOURCE / "dev" / "clinical"):
        with pytest.raises(SuiteBuildError, match="inside the source corpus"):
            build_suite(SOURCE, output)
    with pytest.raises(SuiteBuildError, match="contain the source"):
        build_suite(SOURCE, SOURCE.parent)
    with pytest.raises(SuiteBuildError, match="new output path"):
        build_suite(SOURCE, tmp_path)
    assert not (SOURCE / "clinical").exists()


def test_cli_reports_refusal_and_exits_nonzero(capsys):
    spec = importlib.util.spec_from_file_location(
        "build_clinical_suite", ROOT / "scripts/build_clinical_suite.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    output = SOURCE / "clinical-v0.5.0"
    assert script.main(["--source", str(SOURCE), "--output", str(output)]) == 1
    assert "inside the source corpus" in capsys.readouterr().err
    assert not output.exists()
    output = SOURCE / "clinical-hard-v0.6.0"
    argv = ["--suite", "hard", "--source", str(SOURCE), "--output", str(output)]
    assert script.main(argv) == 1
    assert "inside the source corpus" in capsys.readouterr().err
    assert not output.exists()
    assert script.SUITES["hard"][0] is HARD and script.SUITES["clinical"][0] is CLINICAL


def synthetic(*resources, snapshot="2024-03-01"):
    patient = {
        "resourceType": "Patient",
        "id": "p",
        "identifier": [{"system": MRN_SYSTEM, "value": "SYN-test"}],
    }
    return Chart(patient, [patient, *resources], "dev/shards/0000.ndjson", snapshot)


def record(kind, identifier, **fields):
    return {
        "resourceType": kind,
        "id": identifier,
        "subject": {"reference": "Patient/p"},
        **fields,
    }


def hemoglobin_record(identifier, day, value, status="final"):
    return record(
        "Observation",
        identifier,
        status=status,
        code={"coding": [{"system": LOINC, "code": "718-7"}]},
        effectiveDateTime=day,
        valueQuantity={"value": value, "unit": "g/dL"},
    )


def test_order_with_several_reports_is_skipped_not_guessed():
    order = record(
        "ServiceRequest",
        "o",
        status="active",
        code={"coding": [{"code": "selected-lipids"}]},
        authoredOn="2024-01-02T10:00:00Z",
    )
    reports = [
        record(
            "DiagnosticReport",
            f"r{i}",
            status=status,
            basedOn=[{"reference": "ServiceRequest/o"}],
        )
        for i, status in enumerate(("registered", "cancelled"))
    ]
    assert outstanding_orders(synthetic(order, reports[0]))["answer"] == {
        "open_orders": [
            {
                "code": "selected-lipids",
                "ordered": "2024-01-02",
                "report_status": "registered",
            }
        ]
    }
    with pytest.raises(Skip, match="several linked reports"):
        outstanding_orders(synthetic(order, *reports))


def test_date_ties_are_skipped_not_guessed():
    visits = [
        record(
            "Encounter",
            f"e{i}",
            status="finished",
            period={"start": "2024-01-05"},
            **{"class": {"code": "EMER"}},
        )
        for i in range(2)
    ]
    after = hemoglobin_record("h0", "2024-01-20", 10.1)
    with pytest.raises(Skip, match="several emergency visits"):
        results_since_emergency_visit(synthetic(*visits, after))
    single = results_since_emergency_visit(synthetic(visits[0], after))
    assert single["answer"] == {
        "visit_date": "2024-01-05",
        "results": [{"date": "2024-01-20", "value": 10.1, "unit": "g/dL"}],
    }
    series = [
        hemoglobin_record("h1", "2024-02-01", 11.0),
        hemoglobin_record("h2", "2024-01-10", 12.3),
        hemoglobin_record("h3", "2024-01-10T08:00:00Z", 12.0),
    ]
    with pytest.raises(Skip, match="tied on date"):
        hemoglobin_change(synthetic(*series))
    answer = hemoglobin_change(synthetic(*series[:2]))["answer"]
    assert answer["change"] == -1.3 and answer["direction"] == "decreased"
    # Results after the as-of date and other statuses are outside the contract.
    late = hemoglobin_record("h4", "2024-04-01", 9.0)
    preliminary = hemoglobin_record("h5", "2024-02-15", 8.0, status="preliminary")
    assert (
        hemoglobin_change(synthetic(*series[:2], late, preliminary))["answer"] == answer
    )


# Suite 0.6.0-clinical-hard: six harder families built by the same pipeline.


@pytest.fixture(scope="module")
def hard_suite(tmp_path_factory):
    if not (SOURCE / "manifest.json").is_file():
        pytest.skip("frozen synthetic-hospital-v0.4.0 corpus is not present")
    output = tmp_path_factory.mktemp("clinical-hard") / "suite"
    return output, build_suite(SOURCE, output, SPLITS, WORKERS, HARD)


@pytest.fixture(scope="module")
def hard_tasks(hard_suite):
    output, _ = hard_suite
    return {split: load_jsonl(output / split / "tasks.jsonl") for split in SPLITS}


def test_hard_suite_is_a_separate_sidecar_of_new_families(hard_suite, hard_tasks):
    output, manifest = hard_suite
    assert manifest["version"] == HARD.version == "0.6.0-clinical-hard"
    assert manifest["families"] == list(HARD.families) and len(HARD.families) == 6
    assert not set(HARD.families) & set(FAMILIES)
    assert set(manifest["generator_sha256"]) == {
        "fhir_query_rl/clinical.py",
        "fhir_query_rl/clinical_hard.py",
    }
    for split in SPLITS:
        counts = Counter(t["family"] for t in hard_tasks[split])
        assert dict(counts) == manifest["task_counts"][split]
        # Enough instances for per_family cohorts (dev) and RL batches (train).
        assert min(counts[f] for f in HARD.families) >= (40 if split == "dev" else 400)
        assert {t["suite_version"] for t in hard_tasks[split]} == {HARD.version}
        assert len({t["id"] for t in hard_tasks[split]}) == len(hard_tasks[split])
        assert all(
            t["domain"] == "clinical"
            and t["role"] == "clinician"
            and t["writable_types"] == t["delete_refs"] == t["omit"] == []
            and not any(t["gold"][k] for k in ("creates", "updates", "deletes"))
            for t in hard_tasks[split]
        )
        link = output / split / "shards"
        assert link.is_symlink() and not os.path.isabs(os.readlink(link))
        assert link.resolve() == (SOURCE / split / "shards").resolve()
    patients = [{t["patient_id"] for t in hard_tasks[split]} for split in SPLITS]
    assert not patients[0] & patients[1]
    for path, digest in manifest["files"].items():
        assert hashlib.sha256((output / path).read_bytes()).hexdigest() == digest
    # Deeper than 0.5.0, whose families stop at depth 3 and three calls.
    depth = Counter(t["dependency_depth"] for t in hard_tasks["dev"])
    assert max(depth) == 5 and max(t["reference_calls"] for t in hard_tasks["dev"]) == 4


def test_hard_reference_plans_replay_with_strict_success(hard_suite, hard_tasks):
    output, manifest = hard_suite
    for split in SPLITS:
        summary = manifest["replay"][split]
        assert (
            summary["tasks"]
            == summary["strict_success"]
            == summary["plan_derived_answer"]
            == len(hard_tasks[split])
        )
    for family in HARD.families:
        for task in [t for t in hard_tasks["dev"] if t["family"] == family][:5]:
            assert replay_task(output, task)["metrics"]["strict_success"] == 1
            store, _, metrics = replay_reference(
                task, load_jsonl(output / task["shard"])
            )
            assert metrics["strict_success"] == metrics["reward"] == 1
            # Evaluation defaults to interface v0.5; it accepts the same reply.
            gold = task["gold"]
            assert strict(task, store, gold["answer"], gold["evidence"], "v0.5") == 1


def test_hard_builds_are_deterministic(hard_suite, tmp_path):
    output, _ = hard_suite
    built = [build_suite(SOURCE, tmp_path / n, ["dev"], WORKERS, HARD) for n in "ab"]
    assert built[0] == built[1]
    for name in ("manifest.json", "dev/tasks.jsonl"):
        assert (tmp_path / "a" / name).read_bytes() == (
            tmp_path / "b" / name
        ).read_bytes()
    assert (tmp_path / "a/dev/tasks.jsonl").read_bytes() == (
        output / "dev/tasks.jsonl"
    ).read_bytes()


def test_hard_prompts_have_three_layers_and_no_record_ids(hard_tasks):
    assert_three_layer_prompts(hard_tasks, HARD)


def test_hard_cited_records_predate_the_as_of_date(hard_tasks):
    assert_cited_records_predate_as_of(hard_tasks)


def test_load_environment_samples_the_hard_suite_per_family(hard_suite):
    output, _ = hard_suite
    env = load_environment(data_dir=str(output), split="dev", per_family=2)
    loaded = [task.data.case for task in env.taskset]
    assert Counter(case["family"] for case in loaded) == dict.fromkeys(HARD.families, 2)


def test_hard_empty_answers_need_a_patient_only_search(hard_tasks):
    kinds = {
        "imaging_followup": "ImagingStudy",
        "doses_not_given": "MedicationAdministration",
    }
    for family, kind in kinds.items():
        family_tasks = [
            t for s in SPLITS for t in hard_tasks[s] if t["family"] == family
        ]
        empty = [
            t for t in family_tasks if not next(iter(t["gold"]["answer"].values()))
        ]
        assert empty and len(empty) < len(family_tasks)
        # Exactly the empty answers carry the scope the strict scorer checks.
        assert [t for t in family_tasks if "absence_scope" in t] == empty
        for task in empty:
            assert task["absence_scope"] == {
                "resourceType": kind,
                "patient": "Patient/" + task["patient_id"],
            }
            assert task["gold"]["evidence"] == ["Patient/" + task["patient_id"]]
        task, gold = empty[0], empty[0]["gold"]
        value = mrn(task).split("=", 1)[1]
        # The documented patient.identifier chain counts only under interface v0.5.
        chained = replay(task, [mrn(task), f"{kind}?patient.identifier={value}"])
        assert strict(task, chained, gold["answer"], gold["evidence"], "v0.5") == 1
        assert strict(task, chained, gold["answer"], gold["evidence"], "v0.4") == 0
    # No other hard family can produce an empty answer.
    assert not any(
        "absence_scope" in t
        for s in SPLITS
        for t in hard_tasks[s]
        if t["family"] not in kinds
    )


def lipid_orders(task):
    orders = owned(task, "ServiceRequest")
    lipids = [r for r in orders if r["code"]["coding"][0]["code"] == "selected-lipids"]
    return sorted(lipids, key=lambda r: r["authoredOn"])


def reports_for(task, order):
    return [
        r
        for r in owned(task, "DiagnosticReport")
        if any(b["reference"] == ref(order) for b in r.get("basedOn", []))
    ]


def lipid_cases(tasks):
    task = first(
        tasks,
        "lipid_panel_followup",
        lambda t: t["scenario_variant"].startswith("latest-cancelled"),
    )
    pid, gold, evidence = (
        task["patient_id"],
        task["gold"]["answer"],
        task["gold"]["evidence"],
    )
    earlier, latest = lipid_orders(task)[0], lipid_orders(task)[-1]
    (cancelled,) = reports_for(task, latest)
    assert cancelled["status"] == "cancelled" and ref(cancelled) in evidence
    fallback = (
        task,
        [
            ("earlier lipid order cited too", gold, evidence + [ref(earlier)], None),
            (
                "cancelled report of the newest order not cited",
                gold,
                [e for e in evidence if e != ref(cancelled)],
                None,
            ),
            (
                "no results given because the newest panel was cancelled",
                dict(gold, results_date=None, results=[]),
                ["Patient/" + pid, ref(latest), ref(cancelled)],
                None,
            ),
            (
                "cancelled report's date given as the results date",
                dict(gold, results_date=cancelled["effectiveDateTime"][:10]),
                evidence,
                None,
            ),
        ],
        [
            mrn(task),
            f"ServiceRequest?patient={pid}&_count=50",
            f"DiagnosticReport?patient={pid}&_count=50",
            f"Observation?patient={pid}&_count=50",
        ],
    )
    task = first(
        tasks,
        "lipid_panel_followup",
        lambda t: t["scenario_variant"].endswith(":members"),
    )
    pid, gold, evidence = (
        task["patient_id"],
        task["gold"]["answer"],
        task["gold"]["evidence"],
    )
    index = shard_index(task["shard"])
    observations = [index[e] for e in evidence if e.startswith("Observation/")]
    (panel,) = [o for o in observations if o.get("hasMember")]
    members = [ref(o) for o in observations if not o.get("hasMember")]
    (earlier_report,) = reports_for(task, lipid_orders(task)[0])
    # The earlier order's cholesterol repeats a member's value on another date.
    duplicate = earlier_report["result"][0]["reference"]
    panel_case = (
        task,
        [
            (
                "panel members never retrieved",
                dict(gold, results=[]),
                [e for e in evidence if e not in members],
                [s["path"] for s in task["reference_steps"][:3]],
            ),
            (
                "grouping panel not cited",
                gold,
                [e for e in evidence if e != ref(panel)],
                None,
            ),
            ("earlier duplicate cholesterol cited", gold, evidence + [duplicate], None),
        ],
        [
            mrn(task),
            (
                f"DiagnosticReport?patient={pid}&code={LOCAL_SYSTEM}|selected-lipids"
                "&_include=DiagnosticReport:result&_count=50"
            ),
            f"ServiceRequest?patient={pid}&_count=50",
            f"Observation?patient={pid}&status=final,corrected&_count=50",
        ],
    )
    return [fallback, panel_case]


def recent_labs(task, observations=None, statuses=("final", "corrected"), **rules):
    """Independent re-derivation of recent_lab_summary, optionally with a wrong rule."""
    start = date.fromisoformat(task["snapshot_date"]) - timedelta(days=WINDOW_DAYS)
    latest = {}
    for o in owned(task, "Observation") if observations is None else observations:
        day = o["effectiveDateTime"][:10]
        if o["status"] not in statuses or day > task["snapshot_date"]:
            continue
        if rules.get("window", True) and day < start.isoformat():
            continue
        values = [(o["code"], o.get("valueQuantity"))]
        if rules.get("components", True):
            values += [
                (c["code"], c.get("valueQuantity")) for c in o.get("component", [])
            ]
        for concept, quantity in values:
            code = concept["coding"][0]["code"]
            if (
                code in ANALYTES
                and quantity
                and (code not in latest or day > latest[code][0])
            ):
                latest[code] = (day, quantity, ref(o))
    labs = [
        {"code": code, "date": day, "value": q["value"], "unit": q["unit"]}
        for code, (day, q, _) in sorted(latest.items())
    ]
    return {"labs": labs}, [
        "Patient/" + task["patient_id"],
        *(k for _, _, k in latest.values()),
    ]


def recent_lab_cases(tasks):
    def has(*flags):
        return lambda t: all(flag in t["scenario_variant"] for flag in flags)

    task = first(tasks, "recent_lab_summary", has("components", "corrected"))
    pid, gold, evidence = (
        task["patient_id"],
        task["gold"]["answer"],
        task["gold"]["evidence"],
    )
    answer, cited = recent_labs(task)
    assert answer == gold and set(cited) == set(evidence)
    mistakes = [
        ("final results only", *recent_labs(task, statuses=("final",)), None),
        ("panel components ignored", *recent_labs(task, components=False), None),
    ]
    # Without _count or paging, a patient-wide search returns ten records by _id.
    first_page = sorted(owned(task, "Observation"), key=lambda o: o["id"])[:10]
    if recent_labs(task, first_page)[0] != gold:
        mistakes.append(
            (
                "first page of an unfiltered search only",
                *recent_labs(task, first_page),
                [mrn(task), f"Observation?patient={pid}"],
            )
        )
    paging = [mrn(task)] + [
        f"Observation?patient={pid}" + (f"&_page={page}" if page else "")
        for page in range(3)
    ]
    cases = [(task, mistakes, paging)]
    task = first(tasks, "recent_lab_summary", has("window-drops-a-test"))
    pid, gold = task["patient_id"], task["gold"]
    everything = [mrn(task), f"Observation?patient={pid}&_count=50"]
    cases.append(
        (
            task,
            [("no six-week window", *recent_labs(task, window=False), everything)],
            everything,
        )
    )

    def windowed_panel(t):
        start = date.fromisoformat(t["snapshot_date"]) - timedelta(days=WINDOW_DAYS)
        return any(
            o.get("hasMember") and o["effectiveDateTime"][:10] >= start.isoformat()
            for o in owned(t, "Observation")
        )

    task = first(tasks, "recent_lab_summary", windowed_panel)
    gold = task["gold"]
    start = date.fromisoformat(task["snapshot_date"]) - timedelta(days=WINDOW_DAYS)
    panel = next(
        o
        for o in owned(task, "Observation")
        if o.get("hasMember") and o["effectiveDateTime"][:10] >= start.isoformat()
    )
    cases.append(
        (
            task,
            [
                (
                    "grouping panel cited with its members",
                    gold["answer"],
                    gold["evidence"] + [ref(panel)],
                    None,
                )
            ],
            [mrn(task), f"Observation?patient={task['patient_id']}&_count=50"],
        )
    )
    return cases


def imaging_cases(tasks):
    task = first(tasks, "imaging_followup", lambda t: t["gold"]["answer"]["studies"])
    pid, gold, evidence = (
        task["patient_id"],
        task["gold"]["answer"],
        task["gold"]["evidence"],
    )
    index = shard_index(task["shard"])
    (study,) = [index[e] for e in evidence if e.startswith("ImagingStudy/")]
    order = study["basedOn"][0]["reference"]
    (followup,) = [e for e in evidence if e.startswith("Task/")]
    other = next(
        t
        for t in owned(task, "Task")
        if t["status"] in ("requested", "in-progress") and ref(t) != followup
    )
    steps = [s["path"] for s in task["reference_steps"]]
    found = (
        task,
        [
            (
                "follow-up looked up on the study instead of its order",
                {"studies": [dict(row, followup="none") for row in gold["studies"]]},
                [e for e in evidence if e != followup],
                steps[:3] + [f"Task?focus={ref(study)}"],
            ),
            ("imaging order cited too", gold, evidence + [order], None),
            ("unrelated open task cited", gold, evidence + [ref(other)], None),
        ],
        [
            mrn(task),
            f"ImagingStudy?patient={pid}",
            f"DiagnosticReport?patient={pid}&_count=50",
            f"Task?patient={pid}&_count=50",
        ],
    )
    task = first(
        tasks, "imaging_followup", lambda t: not t["gold"]["answer"]["studies"]
    )
    pid, gold, evidence = (
        task["patient_id"],
        task["gold"]["answer"],
        task["gold"]["evidence"],
    )
    none = (
        task,
        [
            ("empty answer without an imaging search", gold, evidence, [mrn(task)]),
            (
                "imaging search narrowed by status",
                gold,
                evidence,
                [mrn(task), f"ImagingStudy?patient={pid}&status=available"],
            ),
            (
                "absence inferred from the report list",
                gold,
                evidence,
                [mrn(task), f"DiagnosticReport?patient={pid}&_count=50"],
            ),
        ],
        [mrn(task), f"ImagingStudy?patient={pid}"],
    )
    return [found, none]


def redraw_cases(tasks):
    task = first(
        tasks,
        "labs_awaiting_redraw",
        lambda t: (
            len(t["gold"]["answer"]["blocked_orders"]) == 2
            and "registered" in t["scenario_variant"]
        ),
    )
    pid, gold, evidence = (
        task["patient_id"],
        task["gold"]["answer"],
        task["gold"]["evidence"],
    )
    index = shard_index(task["shard"])
    (referral,) = [
        r
        for r in owned(task, "ServiceRequest")
        if r["status"] == "active"
        and r["code"]["coding"][0]["code"] == "specialty-review"
    ]
    usable = next(s for s in owned(task, "Specimen") if s["status"] == "available")
    rejected = {
        e
        for e in evidence
        if e.startswith("Specimen/") and index[e]["status"] == "unsatisfactory"
    }
    pending = [e for e in evidence if e.startswith("DiagnosticReport/")]
    with_referral = gold["blocked_orders"] + [
        {
            "code": "specialty-review",
            "ordered": referral["authoredOn"][:10],
            "specimen_status": "none",
            "specimen_note": None,
            "report_status": "none",
        }
    ]
    mistakes = [
        (
            "open referral listed too",
            {
                "blocked_orders": sorted(
                    with_referral, key=lambda r: (r["ordered"], r["code"])
                )
            },
            evidence + [ref(referral)],
            None,
        ),
        (
            "usable specimen of another order cited",
            gold,
            evidence + [ref(usable)],
            None,
        ),
        (
            "pending report never checked",
            {
                "blocked_orders": [
                    dict(r, report_status="none") for r in gold["blocked_orders"]
                ]
            },
            [e for e in evidence if e not in pending],
            [s["path"] for s in task["reference_steps"][:3]],
        ),
    ]
    messages = [
        c
        for c in owned(task, "Communication")
        if any(a["reference"] in rejected for a in c.get("about", []))
    ]
    if messages:
        mistakes.append(
            (
                "laboratory's recollection message cited",
                gold,
                evidence + [ref(messages[0])],
                None,
            )
        )
    broad = [
        mrn(task),
        f"ServiceRequest?patient={pid}&_count=50",
        f"Specimen?patient={pid}&status=unsatisfactory,unavailable&_count=50",
        f"DiagnosticReport?patient={pid}&_count=50",
    ]
    return [(task, mistakes, broad)]


def corrected_report_cases(tasks):
    cases = []
    for shape in ("members", "components"):
        task = first(
            tasks,
            "corrected_report_values",
            lambda t, shape=shape: shape in t["scenario_variant"],
        )
        pid, gold, evidence = (
            task["patient_id"],
            task["gold"]["answer"],
            task["gold"]["evidence"],
        )
        index = shard_index(task["shard"])
        reports = [index[e] for e in evidence if e.startswith("DiagnosticReport/")]
        panels = {
            r["code"]["coding"][0]["code"]: index[x["reference"]]
            for r in reports
            for x in r["result"]
            if index[x["reference"]].get(
                "hasMember" if shape == "members" else "component"
            )
        }
        members = {
            m["reference"] for p in panels.values() for m in p.get("hasMember", [])
        }
        flat = {
            "corrected_reports": [
                dict(r, results=[]) if r["code"] in panels else r
                for r in gold["corrected_reports"]
            ]
        }
        mistakes = [
            (
                f"panel {shape} not read",
                flat,
                [e for e in evidence if e not in members],
                [s["path"] for s in task["reference_steps"][:2]] if members else None,
            ),
            (
                "effective date given as the issued date",
                {
                    "corrected_reports": [
                        dict(r, issued=r["date"]) for r in gold["corrected_reports"]
                    ]
                },
                evidence,
                None,
            ),
        ]
        duplicates = [
            r
            for r in owned(task, "DiagnosticReport")
            if r["status"] == "final" and r["code"]["coding"][0]["code"] in panels
        ]
        if duplicates:
            mistakes.append(
                (
                    "final report of the duplicate order cited",
                    gold,
                    evidence + [ref(duplicates[0])],
                    None,
                )
            )
        broad = [
            mrn(task),
            f"DiagnosticReport?patient={pid}&_count=50",
            f"Observation?patient={pid}&_count=50",
        ]
        cases.append((task, mistakes, broad))
    return cases


def dose_cases(tasks):
    task = first(
        tasks, "doses_not_given", lambda t: t["gold"]["answer"]["doses_not_given"]
    )
    pid, gold, evidence = (
        task["patient_id"],
        task["gold"]["answer"],
        task["gold"]["evidence"],
    )
    (request,) = [e for e in evidence if e.startswith("MedicationRequest/")]
    (medication,) = [e for e in evidence if e.startswith("Medication/")]
    dispense = next(
        d
        for d in owned(task, "MedicationDispense")
        if any(a["reference"] == request for a in d.get("authorizingPrescription", []))
    )
    statement = next(
        s for s in owned(task, "MedicationStatement") if s["status"] == "unknown"
    )
    found = (
        task,
        [
            (
                "prescription not cited",
                gold,
                [e for e in evidence if e != request],
                None,
            ),
            (
                "dispense for the same prescription cited",
                gold,
                evidence + [ref(dispense)],
                None,
            ),
            (
                "patient-reported statement cited",
                gold,
                evidence + [ref(statement)],
                None,
            ),
            (
                "reason left out",
                {
                    "doses_not_given": [
                        dict(r, reason=None) for r in gold["doses_not_given"]
                    ]
                },
                evidence,
                None,
            ),
        ],
        [
            mrn(task),
            f"MedicationAdministration?patient={pid}",
            f"MedicationRequest?patient={pid}&_count=50",
            f"Medication?_id={medication.split('/')[1]}",
        ],
    )
    task = first(
        tasks, "doses_not_given", lambda t: not t["gold"]["answer"]["doses_not_given"]
    )
    pid, gold, evidence = (
        task["patient_id"],
        task["gold"]["answer"],
        task["gold"]["evidence"],
    )
    none = (
        task,
        [
            (
                "absence searched with a status filter",
                gold,
                evidence,
                [mrn(task), f"MedicationAdministration?patient={pid}&status=not-done"],
            ),
            (
                "absence inferred from the prescriptions",
                gold,
                evidence,
                [mrn(task), f"MedicationRequest?patient={pid}&_count=50"],
            ),
        ],
        [mrn(task), f"MedicationAdministration?patient={pid}"],
    )
    return [found, none]


HARD_CASES = {
    "lipid_panel_followup": lipid_cases,
    "recent_lab_summary": recent_lab_cases,
    "imaging_followup": imaging_cases,
    "labs_awaiting_redraw": redraw_cases,
    "corrected_report_values": corrected_report_cases,
    "doses_not_given": dose_cases,
}


@pytest.mark.parametrize("family", HARD.families)
def test_hard_plausible_mistakes_fail_strict_scoring(hard_tasks, family):
    cases = HARD_CASES[family](hard_tasks)
    assert sum(len(mistakes) for _, mistakes, _ in cases) >= 3
    for task, mistakes, _ in cases:
        store, gold = replay(task), task["gold"]
        assert strict(task, store, gold["answer"], gold["evidence"]) == 1
        for label, answer, evidence, paths in mistakes:
            # A mistake differs from the gold reply or from the gold retrieval.
            assert (
                answer != gold["answer"]
                or set(evidence) != set(gold["evidence"])
                or paths is not None
            ), label
            mistaken = replay(task, paths) if paths else store
            for interface in ("v0.4", "v0.5"):
                assert strict(task, mistaken, answer, evidence, interface) == 0, label


@pytest.mark.parametrize("family", HARD.families)
def test_hard_broader_expert_plans_also_succeed(hard_tasks, family):
    for task, _, broad in HARD_CASES[family](hard_tasks):
        store, gold = replay(task, broad), task["gold"]
        for interface in ("v0.4", "v0.5"):
            assert strict(task, store, gold["answer"], gold["evidence"], interface) == 1


def lab_record(identifier, code, day, value=None, unit="mmol/L", **fields):
    system = LOCAL_SYSTEM if code in ("selected-lipids",) else LOINC
    return record(
        "Observation",
        identifier,
        status=fields.pop("status", "final"),
        code={"coding": [{"system": system, "code": code}]},
        effectiveDateTime=day,
        **(
            {"valueQuantity": {"value": value, "unit": unit}}
            if value is not None
            else {}
        ),
        **fields,
    )


def lipid_order(identifier, day, status="completed"):
    return record(
        "ServiceRequest",
        identifier,
        status=status,
        code={"coding": [{"system": LOCAL_SYSTEM, "code": "selected-lipids"}]},
        authoredOn=day,
    )


def lipid_report(identifier, order, status, day=None, results=()):
    return record(
        "DiagnosticReport",
        identifier,
        status=status,
        code={"coding": [{"system": LOCAL_SYSTEM, "code": "selected-lipids"}]},
        basedOn=[{"reference": f"ServiceRequest/{order}"}],
        result=[{"reference": f"Observation/{r}"} for r in results],
        **({"effectiveDateTime": day} if day else {}),
    )


def component(code, value, unit="mmol/L"):
    return {
        "code": {"coding": [{"system": LOINC, "code": code}]},
        "valueQuantity": {"value": value, "unit": unit},
    }


def test_lipid_followup_expands_panels_falls_back_and_skips_ties():
    members = [
        lab_record("c", "35200-5", "2024-02-02", 5.1),
        lab_record("t", "35217-9", "2024-02-02", 1.2),
    ]
    panel = lab_record(
        "panel",
        "selected-lipids",
        "2024-02-02",
        hasMember=[{"reference": "Observation/c"}, {"reference": "Observation/t"}],
    )
    earlier = [
        lipid_order("o1", "2024-01-01"),
        lipid_report("r1", "o1", "final", "2024-01-05", ["old"]),
        lab_record("old", "35200-5", "2024-01-05", 4.9),
    ]
    chart = [*earlier, lipid_order("o2", "2024-02-01")]
    chart += [
        lipid_report("r2", "o2", "final", "2024-02-02", ["panel"]),
        panel,
        *members,
    ]
    compiled = lipid_panel_followup(synthetic(*chart))
    assert compiled["answer"] == {
        "latest_order": {
            "ordered": "2024-02-01",
            "order_status": "completed",
            "report_status": "final",
        },
        "results_date": "2024-02-02",
        "results": [
            {"code": "35200-5", "value": 5.1, "unit": "mmol/L"},
            {"code": "35217-9", "value": 1.2, "unit": "mmol/L"},
        ],
    }
    assert {ref(r) for r in compiled["evidence"]} == {
        "Patient/p",
        "ServiceRequest/o2",
        "DiagnosticReport/r2",
        "Observation/panel",
        "Observation/c",
        "Observation/t",
    }
    assert compiled["steps"][-1]["path"] == "Observation?_id=c,t&_count=50"
    assert len(compiled["edges"]) == 5  # MRN, order, report, panel, member: depth 5
    # A cancelled newest panel falls back to the last resulted one.
    cancelled = [*earlier, lipid_order("o2", "2024-02-01", "active")]
    cancelled.append(lipid_report("r2", "o2", "cancelled", "2024-02-03"))
    fallback = lipid_panel_followup(synthetic(*cancelled))
    assert fallback["answer"] == {
        "latest_order": {
            "ordered": "2024-02-01",
            "order_status": "active",
            "report_status": "cancelled",
        },
        "results_date": "2024-01-05",
        "results": [{"code": "35200-5", "value": 4.9, "unit": "mmol/L"}],
    }
    assert "ServiceRequest/o1" not in {ref(r) for r in fallback["evidence"]}
    with pytest.raises(Skip, match="tied on date"):
        lipid_panel_followup(
            synthetic(*chart, lipid_order("o3", "2024-02-01T09:00:00Z"))
        )
    nested = dict(members[0], hasMember=[{"reference": "Observation/t"}])
    with pytest.raises(Skip, match="nested panel"):
        lipid_panel_followup(synthetic(*chart[:-2], nested, members[1]))


def test_recent_labs_count_components_and_skip_ties():
    # As-of 2024-03-01: the six-week window starts on 2024-01-19.
    observations = [
        lab_record("h1", "718-7", "2024-02-20", 11.0, "g/dL"),
        lab_record("h0", "718-7", "2024-01-10", 9.0, "g/dL"),
        lab_record("a1c", "4548-4", "2023-12-01", 6.1, "%"),
        lab_record("tsh", "3016-3", "2024-02-15", 2.2, "m[IU]/L", status="preliminary"),
        lab_record(
            "panel",
            "selected-lipids",
            "2024-02-10",
            status="corrected",
            component=[component("35200-5", 5.0)],
        ),
        lab_record(
            "bp",
            "85354-9",
            "2024-02-25",
            component=[component("8480-6", 120, "mm[Hg]")],
        ),
    ]
    compiled = recent_lab_summary(synthetic(*observations))
    assert compiled["answer"] == {
        "labs": [
            {"code": "35200-5", "date": "2024-02-10", "value": 5.0, "unit": "mmol/L"},
            {"code": "718-7", "date": "2024-02-20", "value": 11.0, "unit": "g/dL"},
        ]
    }
    assert {ref(r) for r in compiled["evidence"]} == {
        "Patient/p",
        "Observation/panel",
        "Observation/h1",
    }
    assert "date=ge2024-01-19&date=le2024-03-01" in compiled["steps"][1]["path"]
    tie = lab_record("h2", "718-7", "2024-02-20T08:00:00Z", 10.0, "g/dL")
    with pytest.raises(Skip, match="tied on date"):
        recent_lab_summary(synthetic(*observations, tie))


def test_report_values_read_components_and_skip_repeated_codes():
    panel = lab_record(
        "panel",
        "selected-lipids",
        "2024-02-02",
        status="corrected",
        component=[component("35217-9", 1.1), component("35200-5", 5.0)],
    )
    report = record(
        "DiagnosticReport",
        "r",
        status="corrected",
        code={"coding": [{"system": LOCAL_SYSTEM, "code": "selected-lipids"}]},
        effectiveDateTime="2024-02-02",
        issued="2024-02-05T10:00:00Z",
        result=[{"reference": "Observation/panel"}],
    )
    compiled = corrected_report_values(synthetic(panel, report))
    assert compiled["answer"] == {
        "corrected_reports": [
            {
                "code": "selected-lipids",
                "date": "2024-02-02",
                "issued": "2024-02-05",
                "results": [
                    {"code": "35200-5", "value": 5.0, "unit": "mmol/L"},
                    {"code": "35217-9", "value": 1.1, "unit": "mmol/L"},
                ],
            }
        ]
    }
    repeated = dict(panel, component=[component("35200-5", 5.0)] * 2)
    with pytest.raises(Skip, match="one code each"):
        corrected_report_values(synthetic(repeated, report))


def test_redraw_needs_one_unusable_specimen_per_open_order():
    order = record(
        "ServiceRequest",
        "o",
        status="active",
        code={"coding": [{"system": LOINC, "code": "3016-3"}]},
        authoredOn="2024-02-01T10:00:00Z",
    )
    rejected = record(
        "Specimen",
        "s1",
        status="unsatisfactory",
        request=[{"reference": "ServiceRequest/o"}],
        note=[{"text": "Rejected: haemolysed."}],
    )
    assert labs_awaiting_redraw(synthetic(order, rejected))["answer"] == {
        "blocked_orders": [
            {
                "code": "3016-3",
                "ordered": "2024-02-01",
                "specimen_status": "unsatisfactory",
                "specimen_note": "Rejected: haemolysed.",
                "report_status": "none",
            }
        ]
    }
    redrawn = record(
        "Specimen",
        "s2",
        status="available",
        request=[{"reference": "ServiceRequest/o"}],
    )
    with pytest.raises(Skip, match="several specimens"):
        labs_awaiting_redraw(synthetic(order, rejected, redrawn))
    with pytest.raises(Skip, match="no open order"):
        labs_awaiting_redraw(synthetic(dict(order, status="completed"), rejected))


def test_empty_answers_carry_an_absence_scope_and_unprovable_ones_are_skipped():
    assert imaging_followup(synthetic())["absence_scope"] == {
        "resourceType": "ImagingStudy",
        "patient": "Patient/p",
    }
    empty = doses_not_given(synthetic())
    assert empty["answer"] == {"doses_not_given": []}
    assert empty["absence_scope"]["resourceType"] == "MedicationAdministration"
    medication = {"resourceType": "Medication", "id": "m", "code": {"text": "Drug A"}}
    request = record("MedicationRequest", "rx", status="active")
    dose = record(
        "MedicationAdministration",
        "a",
        status="not-done",
        effectiveDateTime="2024-02-01T10:00:00Z",
        request={"reference": "MedicationRequest/rx"},
        medicationReference={"reference": "Medication/m"},
        statusReason=[{"text": "Asleep."}],
    )
    compiled = doses_not_given(synthetic(medication, request, dose))
    assert compiled["answer"] == {
        "doses_not_given": [
            {"medication": "Drug A", "date": "2024-02-01", "reason": "Asleep."}
        ]
    }
    assert "absence_scope" not in compiled
    # Administrations exist but none qualifies, so no search could prove "none".
    for chart in (
        (medication, dict(request, status="draft"), dose),
        (medication, request, dict(dose, status="completed")),
    ):
        with pytest.raises(Skip, match="administrations on file"):
            doses_not_given(synthetic(*chart))
    study = record(
        "ImagingStudy",
        "i",
        started="2024-02-01",
        description="Chest radiograph",
        basedOn=[{"reference": "ServiceRequest/x"}],
    )
    reports = [
        record(
            "DiagnosticReport",
            f"d{i}",
            status="final",
            imagingStudy=[{"reference": "ImagingStudy/i"}],
        )
        for i in range(2)
    ]
    with pytest.raises(Skip, match="several reports"):
        imaging_followup(synthetic(study, *reports))
    single = imaging_followup(synthetic(study, reports[0]))["answer"]
    assert single == {
        "studies": [
            {
                "date": "2024-02-01",
                "description": "Chest radiograph",
                "report_status": "final",
                "conclusion": None,
                "followup": "none",
            }
        ]
    }
