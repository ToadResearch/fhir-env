"""GRPO task rows and the rollout environment, scored by the benchmark's own scorer."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/clinical-hard-v0.6.0"
WORKFLOWS = ROOT / "data/synthetic-hospital-v0.4.0"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tasks = load("build_grpo_tasks", "scripts/build_grpo_tasks.py")
grpo = load("grpo_train", "scripts/grpo_train.py")


def first_task(data=DATA, write=False):
    for row in tasks.task_rows(data, per_family=1):
        steps = json.loads(row["case"])["reference_steps"]
        if write == any(s["method"] != "GET" for s in steps):
            return row
    raise AssertionError("no such task")


def replay(episode, case):
    """The task's reference calls, as the policy would make them."""
    for step in case["reference_steps"]:
        headers = step.get("headers") or {}
        reply = json.loads(
            episode.fhir_request(
                step["method"],
                step["path"],
                step.get("body"),
                if_match=headers.get("If-Match", ""),
                if_none_exist=headers.get("If-None-Exist", ""),
            )
        )
        assert reply["status"] < 300, reply


def test_rows_carry_the_evaluation_prompt_and_case():
    row = first_task()
    system, user = row["prompt"]
    assert system["role"] == "system" and "Final answer format" in system["content"]
    assert user["role"] == "user" and "Answer contract" in user["content"]
    case = json.loads(row["case"])
    assert case["split"] == "train" and row["task_id"] == case["id"]
    assert (ROOT / row["data_dir"] / case["shard"]).exists()


def test_episode_scores_the_gold_answer_and_rejects_a_wrong_one():
    for row in (first_task(), first_task(WORKFLOWS, write=True)):
        case = json.loads(row["case"])
        episode = grpo.FhirEpisode()
        final = json.dumps(
            {"answer": case["gold"]["answer"], "evidence": case["gold"]["evidence"]}
        )
        rewards = {}
        for label, answer in (("gold", final), ("wrong", '{"answer": {}, "evidence": []}')):
            assert episode.reset(**row) is None
            replay(episode, case)
            rewards[label] = episode._score([{"role": "assistant", "content": answer}])
        assert rewards["gold"]["strict_success"] == 1, case["family"]
        assert rewards["gold"]["safe_success"] == 1
        assert rewards["wrong"]["strict_success"] == 0
        assert rewards["gold"]["reward"] > rewards["wrong"]["reward"]
        # Scored once per reset, then cached.
        assert grpo.graded_reward(
            [[{"role": "assistant", "content": final}]], [episode]
        ) == [rewards["wrong"]["reward"]]


def test_unanswered_rollouts_score_as_no_answer():
    row = first_task()
    episode = grpo.FhirEpisode()
    episode.reset(**row)
    call = {"type": "function", "function": {"name": "fhir_request", "arguments": {}}}
    metrics = episode._score([{"role": "assistant", "content": "", "tool_calls": [call]}])
    assert metrics["strict_success"] == 0


def test_tool_schema_is_the_evaluation_schema():
    # TRL offers every public method as a tool; only the request may be one.
    assert [t.__name__ for t in grpo.tool_methods(grpo.FhirEpisode())] == ["fhir_request"]
    schema = grpo.FhirEpisode.fhir_request.json_schema
    assert schema["function"]["name"] == "fhir_request"
    assert schema["function"]["parameters"]["required"] == ["method", "path"]
    assert set(schema["function"]["parameters"]["properties"]) == {
        "method",
        "path",
        "body",
        "if_match",
        "if_none_exist",
    }
