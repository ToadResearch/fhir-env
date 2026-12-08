"""Rebuild a saved rollout's final chart by re-executing its recorded tool calls.

Saved traces omit runtime chart state, so offline rescoring replays each recorded
call against the same frozen shard. The simulator is deterministic, so replayed
tool results must equal the recorded ones; any difference is counted, never hidden.
"""

import asyncio
import json
from functools import cache

from mcp.server.fastmcp.utilities.func_metadata import func_metadata
from pydantic import ValidationError

from .fhir_query_rl import FhirToolset, episode_store, request_function, sql_query
from .helpers import HELPERS
from .scoring import EVIDENCE_TIMINGS, evaluate_training

# Saved traces from before the interface option used the v0.4.0 contract.
LEGACY_INTERFACE = "v0.4"


def functions(interface):
    """Executable tools and the toolset method whose signature the model saw."""
    request = (
        FhirToolset.fhir_request
        if interface == "v0.5"
        else FhirToolset.fhir_request_json_string
    )
    return {
        "fhir_request": (request_function(interface), request),
        "sql_query": (sql_query, FhirToolset.sql_query),
        **{h.__name__: (h, getattr(FhirToolset, h.__name__)) for h in HELPERS},
    }


def allowed_tools(config):
    if config.get("tool_profile") == "none":
        return set()
    allowed = {"fhir_request"}
    if config.get("query_mode") == "hybrid":
        allowed.add("sql_query")
    if config.get("tool_profile") == "assisted":
        allowed.update(h.__name__ for h in HELPERS)
    return allowed


@cache
def _metadata(method):
    return func_metadata(method, skip_names=["self"])


def _arguments(method, raw):
    """Arguments as the MCP tool layer validates them, or None if it rejects them."""
    try:
        arguments = json.loads(raw) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        return None
    if not isinstance(arguments, dict):
        return None
    metadata = _metadata(method)
    try:
        model = metadata.arg_model.model_validate(metadata.pre_parse_json(arguments))
    except ValidationError:
        return None
    return model.model_dump_one_level()


async def _replay(trace, data_dir):
    data = trace["task"]["data"]
    case = data["case"]
    config = trace.get("info", {}).get("evaluation_config", {})
    if config.get("tool_profile") == "none":
        raise ValueError("Supplied-chart controls have no tool calls to replay")
    prompt = data["prompt"] if isinstance(data["prompt"], str) else ""
    _, store = episode_store(
        case,
        data_dir,
        config.get("max_calls", 40),
        (prompt, data.get("system_prompt") or ""),
        config.get("interface", LEGACY_INTERFACE),
    )
    allowed = allowed_tools(config)
    tools = functions(config.get("interface", LEGACY_INTERFACE))
    replayed = {}
    stats = {"calls": 0, "executed": 0, "compared": 0, "mismatched": 0}
    turn = 0
    for node in trace["nodes"]:
        message = node["message"]
        if message["role"] == "assistant":
            turn += 1
            for call in message.get("tool_calls") or []:
                stats["calls"] += 1
                name = call.get("name")
                arguments = (
                    _arguments(tools[name][1], call.get("arguments"))
                    if name in allowed
                    else None
                )
                if arguments is None:
                    continue
                store.active_tool = name
                store.agent_tools.append(name)
                store.round = turn
                try:
                    replayed[call.get("id")] = await tools[name][0](
                        **arguments, _store=store
                    )
                except Exception:  # noqa: BLE001 -- the tool layer reported these
                    replayed[call.get("id")] = None
                stats["executed"] += 1
        elif message["role"] == "tool" and replayed.get(message.get("tool_call_id")):
            stats["compared"] += 1
            if replayed[message["tool_call_id"]] != message.get("content"):
                stats["mismatched"] += 1
    final = next(
        (
            (n["message"].get("content") or "").strip()
            for n in reversed(trace["nodes"])
            if n["message"]["role"] == "assistant"
        ),
        "",
    )
    return store, final, stats


def replay(trace, data_dir):
    """Return (store, final reply, replay statistics) for one saved trace."""
    return asyncio.run(_replay(trace, data_dir))


def rescore(trace, data_dir, **scoring):
    """Recompute workflow metrics for one saved trace under the given scoring."""
    config = trace.get("info", {}).get("evaluation_config", {})
    options = {
        "efficiency_weight": config.get("efficiency_weight", 0.0),
        "answer_mode": config.get("answer_mode", "strict"),
        "retrieval_weight": config.get("retrieval_weight", 0.0),
        "reward_mode": config.get("reward_mode", "strict"),
        "interface": config.get("interface", LEGACY_INTERFACE),
        **scoring,
    }
    store, final, stats = replay(trace, data_dir)
    metrics = evaluate_training(trace["task"]["data"]["case"], store, final, **options)
    for name in EVIDENCE_TIMINGS:
        del metrics[name]
    return metrics, stats
