"""The locked harness under verifiers 0.3.1 (workspace) and 0.4.x (prime-rl main).

Tests marked ``v04`` need the prime-rl verifiers (see docs/rl-pilot-plan.md,
"Environment port status") and skip under the workspace's verifiers 0.3.1. The
renderer-client test also needs a gpt-oss tokenizer in FHIR_GPT_OSS_TOKENIZER.
"""

import asyncio
import importlib.util
import json
import os
from contextlib import asynccontextmanager

import fhir_locked_harness
import pytest
from fhir_locked_harness import FhirLockedHarness, FhirLockedHarnessConfig

V04 = importlib.util.find_spec("verifiers.v1.runtimes.backends") is not None
v04 = pytest.mark.skipif(not V04, reason="needs verifiers 0.4.x (prime-rl main)")
TOKENIZER = os.environ.get("FHIR_GPT_OSS_TOKENIZER")
GRADED = {
    "graded_reward",
    "retrieval_progress",
    "citation_f1",
    "answer_field_accuracy",
    "state_progress",
    "harmful_writes",
}


def test_tool_loop_program_and_dependencies_resolve_for_installed_verifiers():
    assert fhir_locked_harness.PROGRAM.startswith("# /// script\n")
    assert {"openai", "mcp", "httpx", "tenacity"} <= set(
        fhir_locked_harness.DEPENDENCIES
    )
    if V04:
        assert {"httpx2", "certifi"} <= set(fhir_locked_harness.DEPENDENCIES)


def test_environment_selects_locked_harness():
    from fhir_query_rl import load_environment

    # 0.4.x re-resolves the harness from the config's set fields ("bash" if no id).
    assert FhirLockedHarnessConfig().model_dump(exclude_unset=True) == {
        "id": "fhir-locked-harness"
    }
    env = load_environment(pilot=True, family="latest_result", max_examples=1)
    assert type(env.config.agent.harness) is FhirLockedHarnessConfig
    assert env.config.agent.runtime.type == "subprocess"


def test_setup_requires_local_runtime_and_tool_loop_dependencies(monkeypatch):
    harness = FhirLockedHarness(FhirLockedHarnessConfig())
    with pytest.raises(TypeError, match="subprocess runtime"):
        asyncio.run(harness.setup(object()))

    class Local(fhir_locked_harness.LocalRuntime):
        def __init__(self):  # no provisioning; setup only inspects the type
            pass

    runtime = Local()
    asyncio.run(harness.setup(runtime))
    monkeypatch.setattr(fhir_locked_harness, "DEPENDENCIES", ["not-installed-dep"])
    with pytest.raises(RuntimeError, match="not-installed-dep"):
        asyncio.run(harness.setup(runtime))


@v04
def test_mcp2_schema_keeps_object_body_with_descriptions():
    from fhir_query_rl.fhir_query_rl import FhirToolConfig, FhirToolset
    from mcp.server.mcpserver import MCPServer
    from pydantic import ValidationError

    def tool(interface):
        server = MCPServer("schema")
        FhirToolset(FhirToolConfig(interface=interface)).register(server)
        (listed,) = asyncio.run(server.list_tools())
        return listed, server._tool_manager.get_tool(listed.name)

    listed, registered = tool("v0.5")
    properties = listed.input_schema["properties"]
    assert listed.name == "fhir_request"
    assert set(properties) == {"method", "path", "body", "if_match", "if_none_exist"}
    assert (
        properties["body"]["type"] == "object" and properties["body"]["default"] == {}
    )
    assert all(p.get("description") for p in properties.values())
    assert listed.input_schema["required"] == ["method", "path"]

    # Tool.run validates through this metadata before the toolset sees the call.
    metadata = registered.fn_metadata
    body = {"resourceType": "Task", "status": "requested"}
    for value in (body, json.dumps(body)):
        arguments = {"method": "POST", "path": "Task", "body": value}
        assert metadata.validate_arguments(arguments)["body"] == body
    with pytest.raises(ValidationError):
        metadata.validate_arguments({"method": "GET", "path": "Task", "body": ""})

    legacy, _ = tool("v0.4")
    assert legacy.name == "fhir_request"
    assert set(legacy.input_schema["properties"]) == {
        "method",
        "path",
        "body_json",
        "headers_json",
    }


def reference_arguments(step, encode_body=False):
    """fhir_request arguments for a reference step, as a model would send them."""
    arguments = {"method": step["method"], "path": step["path"]}
    if step.get("body"):
        body = step["body"]
        arguments["body"] = json.dumps(body) if encode_body else body
    for header, name in (("If-Match", "if_match"), ("If-None-Exist", "if_none_exist")):
        if header in step.get("headers", {}):
            arguments[name] = step["headers"][header]
    return arguments


def gold_reply(task):
    gold = task.data.case["gold"]
    return json.dumps({"answer": gold["answer"], "evidence": gold["evidence"]})


def offline_graded_task(monkeypatch):
    from fhir_query_rl import load_environment
    from verifiers.v1.runtimes.runtime import Runtime

    async def prepare(self, script, env=None, **kwargs):
        raise AssertionError("The locked harness must not install a uv script")

    monkeypatch.setattr(Runtime, "prepare_uv_script", prepare)
    monkeypatch.setenv("UV_OFFLINE", "1")
    monkeypatch.setenv("LOCAL_TEST_KEY", "test")
    env = load_environment(
        pilot=True,
        split="train",
        family="coverage_change",
        max_examples=1,
        reward_mode="graded",
        answer_mode="json_or_fence",
    )
    return env, next(iter(env.taskset))


@asynccontextmanager
async def serve(routes):
    from aiohttp import web

    app = web.Application()
    app.add_routes(routes)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        yield f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}/v1"
    finally:
        await runner.cleanup()


def check_episode(episode, task, calls):
    assert episode.ok, "\n".join(
        e.traceback or e.message
        for e in episode.errors + [e for t in episode.traces for e in t.errors]
    )
    (trace,) = episode.traces
    metrics = trace.metrics
    steps = task.data.case["reference_steps"]
    assert metrics["strict_success"] == 1 and metrics["workflow_success"] == 1
    assert trace.info["evaluation_config"]["reward_mode"] == "graded"
    assert GRADED <= set(metrics)
    assert set(trace.rewards) == {"workflow_reward"}
    assert metrics["graded_reward"] == trace.reward == 1
    assert metrics["state_progress"] == 1 and metrics["harmful_writes"] == 0
    assert len(trace.calls) == calls == len(steps) + 1
    assert json.loads(trace.last_reply) == json.loads(gold_reply(task))
    events = trace.info["fhir_trace"]
    assert [e["round"] for e in events] == list(range(1, len(steps) + 1))
    assert all(e["status"] < 300 for e in events)
    assert "state" not in trace.model_dump(mode="json")
    return trace


def completion(message, finish):
    return {
        "id": "mock",
        "object": "chat.completion",
        "created": 1,
        "model": "mock",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    }


def sse(body):
    """The chat-completions stream a provider sends for ``body`` (one delta)."""
    (choice,) = body["choices"]
    delta = dict(choice["message"])
    if delta.get("tool_calls"):
        delta["tool_calls"] = [
            {"index": i, **call} for i, call in enumerate(delta["tool_calls"])
        ]
    head = {k: v for k, v in body.items() if k not in {"choices", "usage"}}
    chunks = [
        {
            **head,
            "object": "chat.completion.chunk",
            "choices": [
                {"index": 0, "delta": delta, "finish_reason": choice["finish_reason"]}
            ],
        },
        {
            **head,
            "object": "chat.completion.chunk",
            "choices": [],
            "usage": body["usage"],
        },
    ]
    events = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks]
    return "".join(events) + "data: [DONE]\n\n"


@v04
def test_v04_mocked_graded_episode_runs_offline_with_interpreter(monkeypatch):
    import verifiers.v1 as vf
    from aiohttp import web

    env, task = offline_graded_task(monkeypatch)
    steps = task.data.case["reference_steps"]
    # One body travels as a JSON string; MCP must accept both encodings.
    encoded = next(i for i, step in enumerate(steps) if step.get("body"))
    seen = []

    async def provider(request):
        payload = await request.json()
        seen.append(payload)
        count = sum(m["role"] == "assistant" for m in payload["messages"])
        (schema,) = payload["tools"]
        parameters = schema["function"]["parameters"]
        assert schema["function"]["name"] == "fhir_request"
        assert parameters["properties"]["body"]["type"] == "object"
        assert "_store" not in parameters["properties"]
        if count < len(steps):
            arguments = reference_arguments(steps[count], count == encoded)
            call = {
                "id": f"call-{count}",
                "type": "function",
                "function": {
                    "name": "fhir_request",
                    "arguments": json.dumps(arguments),
                },
            }
            message = {"role": "assistant", "content": None, "tool_calls": [call]}
            body = completion(message, "tool_calls")
        else:
            body = completion(
                {"role": "assistant", "content": gold_reply(task)}, "stop"
            )
        if payload.get("stream"):  # 0.4.x relays the chat program's stream upstream
            return web.Response(text=sse(body), content_type="text/event-stream")
        return web.json_response(body)

    async def run():
        async with serve([web.post("/v1/chat/completions", provider)]) as url:
            ctx = vf.ModelContext(
                "mock", vf.EvalClientConfig(base_url=url, api_key_var="LOCAL_TEST_KEY")
            )
            async with env.serving():
                return await env.run_episode(task, ctx)

    trace = check_episode(asyncio.run(run()), task, len(seen))
    assert trace.metrics["model_input_tokens"] == 100 * len(seen)


@v04
@pytest.mark.skipif(
    not TOKENIZER, reason="set FHIR_GPT_OSS_TOKENIZER to a gpt-oss tokenizer"
)
def test_v04_renderer_client_episode_is_one_training_sample(monkeypatch):
    """prime-rl's path: TrainClient renders, a mock vLLM /generate samples tokens."""
    import verifiers.v1 as vf
    from aiohttp import web
    from renderers import create_renderer
    from renderers.base import load_tokenizer
    from renderers.configs import GptOssRendererConfig

    env, task = offline_graded_task(monkeypatch)
    steps = task.data.case["reference_steps"]
    # As configs/rl/gpt-oss-20b.toml configures the orchestrator renderer.
    config = GptOssRendererConfig(
        reasoning_effort="medium",
        auto_drop_analysis=False,
        conversation_start_date="2026-11-01",
    )
    tokenizer = load_tokenizer(TOKENIZER)
    renderer = create_renderer(tokenizer, config)

    def text(value):
        return tokenizer.encode(value, add_special_tokens=False)

    def special(name):
        return [tokenizer.convert_tokens_to_ids(name)]

    def sampled(turn):
        """Harmony tokens after the <|channel|>analysis<|message|> prefill."""
        ids = text(f"Step {turn}: query the chart.") + special("<|end|>")
        ids += special("<|start|>") + text("assistant") + special("<|channel|>")
        if turn < len(steps):
            arguments = json.dumps(reference_arguments(steps[turn]))
            ids += text("commentary to=functions.fhir_request ")
            ids += special("<|constrain|>") + text("json") + special("<|message|>")
            return ids + text(arguments) + special("<|call|>")
        ids += text("final") + special("<|message|>") + text(gold_reply(task))
        return ids + special("<|return|>")

    prompts, completions = [], []

    async def generate(request):
        payload = await request.json()
        turn = len(prompts)
        prompts.append(payload["token_ids"])
        completions.append(sampled(turn))
        logprobs = [{"token_id": t, "logprob": -0.5} for t in completions[-1]]
        choice = {
            "token_ids": completions[-1],
            "logprobs": {"content": logprobs},
            "finish_reason": "stop",
        }
        return web.json_response({"request_id": f"r{turn}", "choices": [choice]})

    async def models(request):
        return web.json_response({"data": [{"id": "mock", "max_model_len": 32768}]})

    async def run():
        routes = [
            web.post("/inference/v1/generate", generate),
            web.get("/v1/models", models),
        ]
        async with serve(routes) as url:
            client = vf.TrainClientConfig(
                base_url=url,
                api_key_var="LOCAL_TEST_KEY",
                renderer=config,
                renderer_model_name=TOKENIZER,
            )
            async with env.serving():
                return await env.run_episode(task, vf.ModelContext("mock", client))

    trace = check_episode(asyncio.run(run()), task, len(prompts))
    # Every turn bridged: each prompt extends the previous prompt and completion.
    for k in range(1, len(prompts)):
        previous = prompts[k - 1] + completions[k - 1]
        assert prompts[k][: len(previous)] == previous
    (branch,) = trace.branches  # one root-to-leaf path = one training sample
    assert branch.token_ids.tolist() == prompts[-1] + completions[-1]
    assert int(branch.sampled_mask.sum()) == sum(map(len, completions))
    for turn, step in enumerate(steps):  # object bodies parse back as objects
        parsed = renderer.parse_response(completions[turn], prompt_ids=prompts[turn])
        (call,) = parsed.tool_calls
        assert (call.name, call.arguments) == (
            "fhir_request",
            reference_arguments(step),
        )
    assert any(isinstance(step.get("body"), dict) and step["body"] for step in steps)
