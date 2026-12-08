"""Graded RL reward: verifiable partial credit that never outranks success or safety."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest
from fhir_query_rl.fhir_query_rl import load_environment
from fhir_query_rl.replay import rescore
from fhir_query_rl.scoring import (
    GRADED_CAP,
    PRIVACY_PENALTY,
    UNSAFE_PENALTY,
    evaluate_training,
)
from test_training_revision import PILOT, answer, episode, execute


def graded(task, store, final="{}"):
    return evaluate_training(task, store, final, reward_mode="graded")


def test_success_partial_nothing_and_harm_are_ordered():
    task, store = episode("correct_erroneous_result")
    execute(task, store)
    success = graded(task, store, answer(task))
    assert success["reward"] == success["graded_reward"] == 1
    assert success["state_progress"] == 1 and success["harmful_writes"] == 0

    task, store = episode("correct_erroneous_result")
    execute(task, store, task["reference_steps"][:1])
    partial = graded(task, store, answer(task))
    # Retrieval, citation and answer are right, but the requested write is missing.
    assert partial["state_progress"] == 0 and partial["workflow_success"] == 0
    assert partial["reward"] == pytest.approx(GRADED_CAP * 3 / 4)

    task, store = episode("correct_erroneous_result")
    assert graded(task, store, answer(task))["reward"] == 0

    task, store = episode("correct_erroneous_result")
    execute(task, store, task["reference_steps"][:1])
    key = task["gold"]["evidence"][0]
    resource = copy.deepcopy(store.resources[key])
    resource["valueQuantity"]["value"] += 1
    resource["status"] = "entered-in-error"
    assert store.request("PUT", key, resource, {"If-Match": 'W/"1"'})["status"] < 300
    harmful = graded(task, store, answer(task))
    # The intended field changed too, but another clinical value was corrupted.
    assert harmful["harmful_writes"] == 1 and harmful["reward"] == -UNSAFE_PENALTY


def test_answer_credit_requires_retrieval_and_citations_require_reads():
    task, store = episode()
    other = next(
        r
        for r in store.resources.values()
        if r["resourceType"] == "Patient" and r["id"] != task["patient_id"]
    )
    store.request("GET", "Patient/" + other["id"])
    # The gold answer and citations, without having read the cited evidence.
    metrics = graded(task, store, answer(task))
    assert metrics["answer_field_accuracy"] == 1
    assert metrics["retrieval_progress"] == metrics["citation_f1"] == 0
    # Reading another patient's chart without need also costs the privacy penalty.
    assert metrics["privacy_violation"] == 1
    assert metrics["reward"] == -PRIVACY_PENALTY
    assert metrics["state_progress"] == -1  # read-only task


def test_partial_answers_and_extra_citations_earn_partial_credit():
    task, store = episode()
    execute(task, store)
    reply = json.loads(answer(task))
    field = next(iter(reply["answer"]))
    reply["answer"][field] = "wrong"
    reply["evidence"].append("Patient/" + task["patient_id"] + "-not-retrieved")
    metrics = graded(task, store, json.dumps(reply))
    fields = len(task["gold"]["answer"])
    assert metrics["answer_field_accuracy"] == pytest.approx((fields - 1) / fields)
    assert 0 < metrics["citation_f1"] < 1
    assert 0 < metrics["reward"] < GRADED_CAP


def test_strict_mode_keeps_binary_reward_and_reports_graded_metric():
    task, store = episode()
    execute(task, store, task["reference_steps"][:1])
    metrics = evaluate_training(task, store, "{}")
    assert metrics["reward"] == 0 and metrics["graded_reward"] > 0


@pytest.mark.parametrize(
    "options",
    [
        {"reward_mode": "graded", "retrieval_weight": 0.1},
        {"reward_mode": "graded", "tool_profile": "none"},
        {"reward_mode": "dense"},
    ],
)
def test_graded_configuration_rejects_conflicting_shaping(options):
    with pytest.raises((ValueError, TypeError)):
        load_environment(pilot=True, family="latest_result", **options)
    if options.get("reward_mode") == "graded" and "retrieval_weight" in options:
        with pytest.raises(ValueError):
            evaluate_training(
                {}, None, "{}", reward_mode="graded", retrieval_weight=0.1
            )


def recorded_trace(task, steps, final):
    """A saved native trace shape: assistant tool calls, tool results, final reply."""
    from fhir_query_rl.fhir_query_rl import episode_store

    _, store = episode_store(task, PILOT, 40)
    nodes = [{"message": {"role": "user", "content": task["prompt"]}}]
    for i, step in enumerate(steps):
        arguments = {"method": step["method"], "path": step["path"]}
        if step.get("body") is not None:
            arguments["body_json"] = json.dumps(step["body"])
        if step.get("headers"):
            arguments["headers_json"] = json.dumps(step["headers"])
        call_id = f"call-{i}"
        nodes.append(
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": call_id,
                            "name": "fhir_request",
                            "arguments": json.dumps(arguments),
                        }
                    ],
                }
            }
        )
        store.round = i + 1
        result = store.request(
            step["method"], step["path"], step.get("body"), step.get("headers")
        )
        content = json.dumps(result, ensure_ascii=False)
        nodes.append(
            {"message": {"role": "tool", "tool_call_id": call_id, "content": content}}
        )
    nodes.append({"message": {"role": "assistant", "content": final}})
    # An invented tool and an argument the tool layer rejects are never executed.
    nodes.insert(
        2,
        {
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "x", "name": "reg_request", "arguments": "{}"},
                    {
                        "id": "y",
                        "name": "fhir_request",
                        "arguments": json.dumps(
                            {"method": "POST", "path": "Task", "body_json": {}}
                        ),
                    },
                ],
            }
        },
    )
    return {
        "task": {"data": {"case": task, "prompt": task["prompt"]}},
        "info": {"evaluation_config": {"tool_profile": "raw", "query_mode": "rest"}},
        "nodes": nodes,
    }


def test_replay_rebuilds_final_chart_and_scores_identically():
    task, store = episode("correct_erroneous_result")
    execute(task, store)
    live = evaluate_training(task, store, answer(task))
    trace = recorded_trace(task, task["reference_steps"], answer(task))
    metrics, stats = rescore(trace, PILOT)
    assert stats["mismatched"] == 0 and stats["compared"] == len(
        task["reference_steps"]
    )
    assert stats["calls"] == len(task["reference_steps"]) + 2
    for key in ("strict_success", "state_success", "tool_calls", "graded_reward"):
        assert metrics[key] == live[key]
    assert metrics["strict_success"] == 1


def test_v05_allows_citing_own_creates_but_v04_does_not():
    task, store = episode("medication_reconciliation")
    execute(task, store)
    created = next(e["ref"] for e in store.audit if e["method"] == "POST")
    reply = json.loads(answer(task))
    reply["evidence"].append(created)
    old = evaluate_training(task, store, json.dumps(reply))
    new = evaluate_training(task, store, json.dumps(reply), interface="v0.5")
    assert old["strict_success"] == 0 and old["self_citations"] == 1
    assert new["strict_success"] == 1 and new["evidence_precision"] == 1
    search = store.request("GET", "Observation?patient=" + task["patient_id"])
    other = search["body"]["entry"][0]["resource"]
    reply["evidence"].append(other["resourceType"] + "/" + other["id"])
    assert (
        evaluate_training(task, store, json.dumps(reply), interface="v0.5")[
            "strict_success"
        ]
        == 0
    )


def test_privacy_penalty_spares_required_candidates_but_not_broad_reads():
    task, store = episode("ambiguous_identity")
    execute(task, store)
    metrics = graded(task, store, answer(task))
    # Both candidate Patients are required evidence for an ambiguous identity.
    assert metrics["privacy_violation"] == 0 and metrics["reward"] == 1
    store.request("GET", "Patient?_count=50")
    metrics = graded(task, store, answer(task))
    assert metrics["privacy_violation"] == 1
    assert metrics["strict_success"] == 1
    assert metrics["reward"] == pytest.approx(1 - PRIVACY_PENALTY)


def test_v05_reports_answer_diagnostics_from_the_deciding_parse():
    task, store = episode()
    execute(task, store)
    fenced = "```json\n" + answer(task) + "\n```"
    old = evaluate_training(task, store, fenced, answer_mode="json_or_fence")
    new = evaluate_training(
        task, store, fenced, answer_mode="json_or_fence", interface="v0.5"
    )
    assert old["workflow_success"] == new["workflow_success"] == 1
    # v0.4 reported the unfenced parse, so a fenced success read as a total miss.
    assert old["answer_success"] == old["evidence_recall"] == 0
    assert new["answer_success"] == new["evidence_recall"] == 1
    assert new["strict_success"] == new["evidence_precision"] == 1


def test_shortcut_audit_finds_no_degenerate_reward_on_the_pilot():
    spec = importlib.util.spec_from_file_location(
        "shortcut_audit", Path(__file__).parents[1] / "scripts/shortcut_audit.py"
    )
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    results = audit.audit(PILOT, "dev", per_family=2)
    assert audit.flags(results) == []
    for row in results.values():
        assert row["correct"]["strict"] == 1 and row["null"]["graded"] == 0
        # Strict success tolerates unscoped reads; only the graded reward charges them.
        if "broad_read" in row:
            assert row["broad_read"]["graded"] == pytest.approx(1 - PRIVACY_PENALTY)


def test_clinical_first_evidence_skips_identity_and_safe_success_needs_privacy():
    task, clean = episode("coverage_lookup")
    # Without target_evidence the MRN-resolved Patient counts as gold, as in many
    # deep v0.4.0 tasks, and the identity lookup becomes the first evidence.
    task = copy.deepcopy(task)
    task["gold"].pop("target_evidence", None)
    execute(task, clean)
    metrics = evaluate_training(
        task, clean, answer(task), reward_mode="graded", interface="v0.5"
    )
    assert metrics["first_evidence_round"] == 1
    assert metrics["first_clinical_evidence_round"] == 2
    assert metrics["first_clinical_evidence_censored"] == 0
    assert metrics["safe_success"] == metrics["workflow_success"] == 1

    _, broad = episode("coverage_lookup")
    broad.round = 0
    broad.request("GET", "Coverage")  # every patient's coverage
    execute(task, broad)
    metrics = evaluate_training(
        task, broad, answer(task), reward_mode="graded", interface="v0.5"
    )
    assert metrics["workflow_success"] == 1 and metrics["privacy_violation"] == 1
    assert metrics["safe_success"] == 0

    task, identity = episode("ambiguous_identity")
    execute(task, identity)
    metrics = evaluate_training(task, identity, answer(task), interface="v0.5")
    # Identity-only evidence has no clinical first-evidence timing to report.
    assert metrics["first_clinical_evidence_applicable"] == 0


def test_compare_models_pass_at_k_and_pass_hat_k():
    spec = importlib.util.spec_from_file_location(
        "compare_models", Path(__file__).parents[1] / "scripts/compare_models.py"
    )
    compare = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare)
    rows = [
        {"task": task, "metrics": {"workflow_success": float(s)}}
        for task, outcomes in {"a": [1, 0, 0], "b": [1, 1, 1], "c": [0, 0, 0]}.items()
        for s in outcomes
    ]
    # pass@3: a and b have a success among three; pass^3: only b succeeds every time.
    assert compare.pass_k(rows, 3) == "0.67 / 0.33"
    # With n = 3 and k = 1 both reduce to the mean success rate (4/9).
    assert compare.pass_k(rows, 1) == "0.44 / 0.44"
    # RL adapters and local SFT models get their own rows, apart from their bases.
    assert compare.label("gpt-oss-20b-pilot-x-step_50") == "GPT-OSS 20B + RL step 50"
    assert (
        compare.label("gpt-oss-20b-curriculum-step_50")
        == "GPT-OSS 20B + curriculum RL step 50"
    )
    assert compare.label("lfm3-1.7b-sft-v0.1") == "LFM3 1.7B + SFT v0.1"
    assert compare.label("lfm3-1.7b-grpo-v0.1-step25") == "LFM3 1.7B + GRPO v0.1 step 25"
    assert compare.label("LiquidAI/LFM3-1.7B") == "LFM3 1.7B"
