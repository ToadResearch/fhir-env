"""The object-argument request tool and the preserved v0.4.0 JSON-string tool."""

import asyncio
import json
from pathlib import Path

import pytest
from fhir_query_rl.fhir_query_rl import (
    CONTRACT_PATCHES,
    FhirToolConfig,
    FhirToolset,
    fhir_request_object,
    load_environment,
    patched_prompt,
)
from fhir_query_rl.replay import rescore
from fhir_query_rl.scoring import evaluate_training
from mcp.server.fastmcp import FastMCP
from test_graded_reward import recorded_trace
from test_training_revision import PILOT, answer, episode


def schema(interface):
    mcp = FastMCP("schema")
    FhirToolset(FhirToolConfig(interface=interface)).register(mcp)
    (tool,) = asyncio.run(mcp.list_tools())
    return tool.name, tool.inputSchema["properties"]


def test_both_interfaces_are_exposed_as_fhir_request():
    name, properties = schema("v0.5")
    assert name == "fhir_request"
    assert properties["body"]["type"] == "object"
    assert set(properties) == {"method", "path", "body", "if_match", "if_none_exist"}
    assert all(p.get("description") for p in properties.values())
    name, properties = schema("v0.4")
    assert name == "fhir_request"
    assert set(properties) == {"method", "path", "body_json", "headers_json"}
    assert properties["body_json"]["type"] == "string"


def execute_objects(task, store):
    for i, step in enumerate(task["reference_steps"], 1):
        store.round = i
        headers = step.get("headers") or {}
        result = json.loads(
            asyncio.run(
                fhir_request_object(
                    step["method"],
                    step["path"],
                    step.get("body"),
                    headers.get("If-Match", ""),
                    headers.get("If-None-Exist", ""),
                    _store=store,
                )
            )
        )
        assert result["status"] < 300


@pytest.mark.parametrize(
    "family", ["correct_erroneous_result", "coverage_change", "delete_duplicate_draft"]
)
def test_reference_writes_succeed_with_object_bodies(family):
    task, store = episode(family)
    execute_objects(task, store)
    assert evaluate_training(task, store, answer(task))["strict_success"] == 1


def test_object_tool_accepts_object_or_encoded_body_and_rejects_empty_text():
    from mcp.server.fastmcp.utilities.func_metadata import func_metadata
    from pydantic import ValidationError

    metadata = func_metadata(FhirToolset.fhir_request, skip_names=["self"])
    body = {"resourceType": "Task", "status": "requested"}
    for value in (body, json.dumps(body)):
        parsed = metadata.arg_model.model_validate(
            metadata.pre_parse_json({"method": "POST", "path": "Task", "body": value})
        )
        assert parsed.body == body
    with pytest.raises(ValidationError):
        metadata.arg_model.model_validate(
            metadata.pre_parse_json({"method": "GET", "path": "Task", "body": ""})
        )


def test_object_interface_traces_replay_exactly():
    task, _ = episode("correct_erroneous_result")
    trace = recorded_trace(task, task["reference_steps"], answer(task))
    trace["info"]["evaluation_config"]["interface"] = "v0.5"
    for node in trace["nodes"]:
        for call in node["message"].get("tool_calls") or []:
            arguments = json.loads(call["arguments"])
            if isinstance(arguments.get("body_json"), str):
                arguments["body"] = json.loads(arguments.pop("body_json"))
            if "headers_json" in arguments:
                arguments["if_match"] = json.loads(arguments.pop("headers_json"))[
                    "If-Match"
                ]
            call["arguments"] = json.dumps(arguments)
    metrics, stats = rescore(trace, PILOT)
    assert stats["mismatched"] == 0 and metrics["strict_success"] == 1


def test_environment_defaults_to_v05_interface():
    env = load_environment(pilot=True, family="latest_result", max_examples=1)
    assert env.config.taskset.task.interface == "v0.5"
    legacy = load_environment(
        pilot=True, family="latest_result", max_examples=1, interface="v0.4"
    )
    assert legacy.config.taskset.task.interface == "v0.4"


DATA = Path(__file__).resolve().parents[1] / "data/synthetic-hospital-v0.4.0"


@pytest.mark.skipif(not DATA.exists(), reason="full v0.4.0 corpus not built")
@pytest.mark.parametrize("family", sorted(CONTRACT_PATCHES))
def test_v05_contract_patches_apply_to_every_task(family):
    old, new = CONTRACT_PATCHES[family]
    for interface, expected in (("v0.5", new), ("v0.4", old)):
        env = load_environment(
            data_dir=str(DATA), split="dev", family=family, interface=interface
        )
        assert all(expected in task.data.prompt_text for task in env.taskset)


def test_contract_patch_anchor_must_match():
    family = next(iter(CONTRACT_PATCHES))
    with pytest.raises(ValueError, match="anchor missing"):
        patched_prompt({"id": "x", "family": family, "prompt": "reworded"})
