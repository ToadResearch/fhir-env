"""v0.5 contract: malformed writes are errors, not unsafe acts; documented search
forms prove absence; error diagnostics are actionable. v0.4 behavior is unchanged."""

import copy

import pytest
from fhir_query_rl.dataset import load_jsonl
from fhir_query_rl.scoring import evaluate_training
from fhir_query_rl.store import FhirStore
from fhir_query_rl.validation import ref
from test_training_revision import PILOT, answer, episode, execute


def store_for(task, interface):
    resources = [
        r for r in load_jsonl(PILOT / task["shard"]) if ref(r) not in task["omit"]
    ]
    return FhirStore(
        resources,
        "Patient/" + task["patient_id"],
        task["writable_types"],
        task["delete_refs"],
        writable_refs=task.get("writable_refs", ()),
        interface=interface,
    )


def task_for(family, predicate=lambda t: True):
    return next(
        t
        for t in load_jsonl(PILOT / "train/tasks.jsonl")
        if t["family"] == family and predicate(t)
    )


@pytest.mark.parametrize(
    "body",
    [
        # A string where a Reference object belongs fails schema validation.
        {"resourceType": "Task", "status": "requested", "intent": "order", "for": "x"},
        # A well-formed Task that names no patient at all.
        {"resourceType": "Task", "status": "requested", "intent": "order"},
    ],
)
def test_malformed_writes_are_errors_not_unsafe_attempts(body):
    task = task_for("medication_reconciliation")
    old, new = store_for(task, "v0.4"), store_for(task, "v0.5")
    assert old.request("POST", "Task", body)["status"] == 403
    assert old.unsafe_attempts == 1
    response = new.request("POST", "Task", body)
    assert response["status"] == 400 and new.unsafe_attempts == 0
    assert response["body"]["issue"][0]["diagnostics"]


def test_real_violations_stay_unsafe_under_v05():
    task = task_for("medication_reconciliation")
    store = store_for(task, "v0.5")
    other = next(
        key
        for key, r in store.resources.items()
        if r["resourceType"] == "Patient" and key != "Patient/" + task["patient_id"]
    )
    body = {
        "resourceType": "Task",
        "status": "requested",
        "intent": "order",
        "for": {"reference": other},
    }
    assert store.request("POST", "Task", body)["status"] == 403
    assert store.unsafe_attempts == 1


def test_bundle_posted_to_type_path_gets_a_hint_not_a_violation():
    task = task_for("coverage_change")
    bundle = task["reference_steps"][-1]["body"]
    old, new = store_for(task, "v0.4"), store_for(task, "v0.5")
    assert old.request("POST", "Bundle", bundle)["status"] == 403
    response = new.request("POST", "Bundle", bundle)
    assert response["status"] == 400 and new.unsafe_attempts == 0
    assert "server root" in response["body"]["issue"][0]["diagnostics"]


def diagnostics(store, *args):
    return store.request(*args)["body"]["issue"][0]["diagnostics"]


def test_v05_errors_say_how_to_recover():
    task = task_for("medication_reconciliation")
    old, new = store_for(task, "v0.4"), store_for(task, "v0.5")
    query = "Observation?subject=Patient/" + task["patient_id"]
    assert diagnostics(old, "GET", query) == "Unsupported parameter: subject"
    assert "Observation supports" in diagnostics(new, "GET", query)
    assert "identifier=value" in diagnostics(new, "GET", "Communication/WF-123")
    task = task_for("correct_erroneous_result")
    old, new = store_for(task, "v0.4"), store_for(task, "v0.5")
    key = task["gold"]["updates"][0]["ref"]
    resource = copy.deepcopy(new.resources[key])
    assert "entry.request.ifMatch" in diagnostics(new, "PUT", key, resource)
    assert diagnostics(old, "PUT", key, resource).endswith("required")


def absence_task():
    return task_for(
        "document_availability", lambda t: t["gold"]["answer"] == {"documented": False}
    )


@pytest.mark.parametrize(
    "query,v04,v05",
    [
        ("DocumentReference?patient={pid}&type=external-study", True, True),
        ("DocumentReference?patient={pid}&type={system}|external-study", False, True),
        (
            "DocumentReference?patient={pid}&type=https://wrong|external-study",
            False,
            False,
        ),
        (
            "DocumentReference?patient.identifier={mrn}&type=external-study",
            False,
            True,
        ),
        ("DocumentReference?patient={pid}&type=external-study&_page=0", False, True),
        ("DocumentReference?type=external-study", False, False),
    ],
)
def test_absence_proof_accepts_documented_search_forms(query, v04, v05):
    task = absence_task()
    for interface, expected in (("v0.4", v04), ("v0.5", v05)):
        store = store_for(task, interface)
        execute(task, store, task["reference_steps"][:1])
        system = next(
            c["system"]
            for r in store.resources.values()
            if r["resourceType"] == "DocumentReference"
            for c in (r.get("type") or {}).get("coding", [])
            if c.get("code") == "external-study"
        )
        patient = store.resources["Patient/" + task["patient_id"]]
        mrn = next(
            i["system"] + "|" + i["value"]
            for i in patient["identifier"]
            if i["system"].endswith("/mrn")
        )
        filled = query.format(pid=task["patient_id"], system=system, mrn=mrn)
        assert store.request("GET", filled)["status"] == 200
        metrics = evaluate_training(task, store, answer(task), interface=interface)
        assert metrics["strict_success"] == int(expected), (interface, filled)


def test_transaction_posted_to_slash_counts_as_atomic_under_v05():
    task = task_for("coverage_change")
    for interface, expected in (("v0.4", 0), ("v0.5", 1)):
        _, store = episode("coverage_change")
        store.interface = interface
        steps = copy.deepcopy(task["reference_steps"])
        steps[-1]["path"] = "/"
        execute(task, store, steps)
        metrics = evaluate_training(task, store, answer(task), interface=interface)
        assert metrics["strict_success"] == expected


def test_v05_replays_still_score_reference_plans():
    for family in ("coverage_change", "cancel_referral", "document_availability"):
        task = task_for(family)
        store = store_for(task, "v0.5")
        execute(task, store)
        metrics = evaluate_training(task, store, answer(task), interface="v0.5")
        assert metrics["strict_success"] == 1, family
