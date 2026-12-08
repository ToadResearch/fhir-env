"""PrimeRL `verifiers.v1` adapter and `vf.Taskset` plugin over `fhir-env-rs`.

Zero chart deep-copying: `trace.state.episode_id` and tiny KB `trace.state.delta_snapshot`
reference an immutable `Arc<ChartIndex>` inside the Rust `SessionManager` (either in-process
via PyO3 `fhir_env_rs` or over a zero-port Unix Domain Socket via `fhir-env-server serve-uds`).

Discovered automatically by `verifiers.v1` when configured with `env.taskset.id = "fhir_env_v1"`.
"""

from __future__ import annotations

import asyncio
import atexit
import functools
import hmac
import importlib.util
import inspect
import json
import os
import secrets
import shutil
import sys
import threading
import urllib.request
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Annotated, Any, Literal

from .client import FhirEnvClient, PyO3Transport, UdsRpcTransport

DEFAULT_DATA_DIR = os.environ.get("FHIR_DATA_DIR", "data/synthea-pilot-100/realistic")
DEFAULT_TASKS_PATH = f"{DEFAULT_DATA_DIR}/tasks/train.jsonl"

_CLIENT_LOCK = threading.Lock()
_CLIENT_CACHE: dict[tuple[str, str, str, int], FhirEnvClient] = {}
_LIVE_EPISODES_LOCK = threading.Lock()
_LIVE_EPISODES: dict[int, OrderedDict[str, int]] = {}
_MAX_CACHED_SUBPROCESS_EPISODES = max(
    8, int(os.environ.get("FHIR_ENV_V1_MAX_SUBPROCESS_EPISODES", "128"))
)
_LOOP_LOCKS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]] = (
    weakref.WeakKeyDictionary()
)


def _get_async_lock(key: str) -> asyncio.Lock:
    """Return a per-event-loop asyncio.Lock for serializing operations on one episode/route."""
    loop = asyncio.get_running_loop()
    locks = _LOOP_LOCKS.get(loop)
    if locks is None:
        locks = {}
        _LOOP_LOCKS[loop] = locks
    lock = locks.get(key)
    if lock is None:
        lock = asyncio.Lock()
        locks[key] = lock
    return lock


def _discard_async_lock(key: str) -> None:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    locks = _LOOP_LOCKS.get(loop)
    if locks is not None:
        lock = locks.get(key)
        if lock is not None and not lock.locked():
            locks.pop(key, None)


def _post_close_remote_sync(url: str, episode_id: str, token: str, timeout: float = 2.0) -> bool:
    data = json.dumps({"episode_id": episode_id, "token": token}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        return bool(body.get("closed", False))


async def _close_remote_mcp_episode(url: str, episode_id: str, token: str) -> bool:
    if not url or not episode_id:
        return False
    try:
        return await asyncio.to_thread(_post_close_remote_sync, url, episode_id, token)
    except Exception:
        return False

_BASE_SYSTEM_PROMPT = (
    "You are a read-only clinical FHIR R4 chart search agent.\n"
    "Find and cite the patient facts requested using only the provided tools. "
    "Do not diagnose, triage, or invent undocumented facts.\n"
    "Use `fhir_get('metadata')` to inspect server search capabilities when unsure "
    "(server behavior varies across EHR vendors).\n"
    "Check resource statuses carefully: exclude `entered-in-error` records from clinical facts, "
    "and note `preliminary` / `amended` / `corrected` statuses accurately.\n"
    "When a tool response is truncated into an artifact, use `read_artifact` with a `jq_filter` "
    "to inspect the records you rely on — a record counts as read only for fields you actually viewed.\n"
    "Always use `read_document` to decode `DocumentReference` clinical notes "
    "(never manually decode base64 `attachment.data`).\n"
    'Return a single JSON object {"answer": ..., "evidence": ["Type/id", ...]} '
    "(or call `submit_answer`), citing every clinical record supporting your answer."
)

_PI_BASH_SYSTEM_PROMPT = (
    "You are a read-only clinical FHIR R4 chart search agent running in a sandboxed bash workspace.\n"
    "Your ONLY access to the patient chart is via `bash` using the `fhir` CLI on PATH:\n"
    "- `fhir metadata` — inspect server search capabilities (server behavior varies across EHR vendors).\n"
    "- `fhir GET '<relative-path>'` — read-only FHIR R4 GET search/read (pipe to `jq`, `grep`, `awk`, or `python3`).\n"
    "- `fhir decode-note DocumentReference/<id> --text` — decode clinical note text.\n"
    "Large outputs (> 6,000 bytes) are truncated 70/30 head/tail and spilled read-only to "
    "`/workspace/artifacts/out_<step>.txt`; inspect them with `read(path, offset, limit)` or `jq`.\n"
    "Check resource statuses carefully: exclude `entered-in-error` records from clinical facts, "
    "and note `preliminary` / `amended` / `corrected` statuses accurately.\n"
    "Exposure parity: a record counts as read ONLY for fields whose values appear in printed output "
    "you actually viewed (output sent to `/dev/null` or truncated away is not exposed until printed or read).\n"
    'Call `submit_answer(answer_json)` with a single JSON string {"answer": ..., "evidence": ["Type/id", ...]} '
    "citing every clinical record supporting your answer."
)


def _close_all_cached_pyo3_clients() -> None:
    with _CLIENT_LOCK:
        clients = list(_CLIENT_CACHE.values())
    for client in clients:
        if isinstance(client.transport, PyO3Transport):
            try:
                client.close_all()
            except Exception:
                pass


atexit.register(_close_all_cached_pyo3_clients)


def _resolve_pi_binary(
    explicit: str | None,
    env_keys: tuple[str, ...],
    bin_name: str,
) -> str | None:
    if explicit:
        return str(Path(explicit).expanduser())
    for key in env_keys:
        val = os.environ.get(key)
        if val and Path(val).is_file():
            return str(Path(val).resolve())
    candidates: list[Path] = []
    if env_dir := os.environ.get("FHIR_BIN_DIR"):
        candidates.append(Path(env_dir))
    if env_dir := os.environ.get("FHIR_ENV_RS_LIB_DIR"):
        candidates.append(Path(env_dir))
    spec = importlib.util.find_spec("fhir_env_rs")
    if spec is not None and spec.origin:
        candidates.append(Path(spec.origin).resolve().parent)
    here = Path(__file__).resolve()
    if len(here.parents) >= 3:
        candidates.append(here.parents[2] / "target" / "release")
    if len(here.parents) >= 4:
        candidates.append(here.parents[3] / "bin")
    for cand_dir in candidates:
        cand = cand_dir / bin_name
        if cand.is_file():
            return str(cand.resolve())
    found = shutil.which(bin_name)
    return found


def _resolve_pi_binaries(
    fhir_bin: str | None,
    sandbox_init_bin: str | None,
) -> tuple[str | None, str | None]:
    return (
        _resolve_pi_binary(fhir_bin, ("FHIR_CLI_BIN", "FHIR_BIN"), "fhir"),
        _resolve_pi_binary(sandbox_init_bin, ("FHIR_SANDBOX_INIT_BIN",), "fhir-sandbox-init"),
    )


def _ensure_pyo3_importable() -> None:
    """Make compiled `fhir_env_rs` discoverable from env var or staged sibling `bin/`."""
    if importlib.util.find_spec("fhir_env_rs") is not None:
        return
    candidates: list[Path] = []
    if env_dir := os.environ.get("FHIR_BIN_DIR"):
        candidates.append(Path(env_dir))
    if env_dir := os.environ.get("FHIR_ENV_RS_LIB_DIR"):
        candidates.append(Path(env_dir))
    here = Path(__file__).resolve()
    # Layout: <root>/fhir-env-rs/python/fhir_env_v1/verifiers_adapter.py -> target/release or <root>/bin
    if len(here.parents) >= 3:
        candidates.append(here.parents[2] / "target" / "release")
    if len(here.parents) >= 4:
        candidates.append(here.parents[3] / "bin")
    for cand in candidates:
        if cand.is_dir() and any(cand.glob("fhir_env_rs*.so")):
            cand_str = str(cand)
            if cand_str not in sys.path:
                sys.path.insert(0, cand_str)
            return


def _resolve_transport_settings(
    *,
    transport: Literal["pyo3", "uds"] | None = None,
    data_dir: str | None = None,
    uds_socket: str | None = None,
    cache_capacity: int = 128,
) -> tuple[Literal["pyo3", "uds"], str | None, str | None, int]:
    resolved_socket = uds_socket or os.environ.get("FHIR_ENV_V1_UDS_SOCKET") or None
    resolved_data_dir = data_dir or os.environ.get("FHIR_ENV_V1_DATA_DIR") or None
    env_transport = os.environ.get("FHIR_ENV_V1_TRANSPORT")
    if transport is not None:
        resolved_transport: Literal["pyo3", "uds"] = transport
    elif env_transport in ("pyo3", "uds"):
        resolved_transport = env_transport  # type: ignore[assignment]
    elif resolved_socket:
        resolved_transport = "uds"
    else:
        resolved_transport = "pyo3"
    return resolved_transport, resolved_data_dir, resolved_socket, max(1, int(cache_capacity))


def make_client(
    *,
    transport: Literal["pyo3", "uds"] = "pyo3",
    data_dir: str | None = None,
    uds_socket: str | None = None,
    cache_capacity: int = 128,
) -> FhirEnvClient:
    if transport == "pyo3":
        _ensure_pyo3_importable()
        return FhirEnvClient(PyO3Transport(data_dir=data_dir, cache_capacity=cache_capacity))
    if not uds_socket:
        raise ValueError("uds_socket is required when transport='uds'")
    return FhirEnvClient(UdsRpcTransport(uds_socket))


def get_shared_client(
    *,
    transport: Literal["pyo3", "uds"] | None = None,
    data_dir: str | None = None,
    uds_socket: str | None = None,
    cache_capacity: int = 128,
) -> FhirEnvClient:
    """Return a process-wide cached `FhirEnvClient` sharing one `Arc<ChartIndex>` pool."""
    rt, rd, rs, cap = _resolve_transport_settings(
        transport=transport,
        data_dir=data_dir,
        uds_socket=uds_socket,
        cache_capacity=cache_capacity,
    )
    key = (rt, rd or "", rs or "", cap)
    with _CLIENT_LOCK:
        client = _CLIENT_CACHE.get(key)
        if client is None:
            client = make_client(
                transport=rt,
                data_dir=rd,
                uds_socket=rs,
                cache_capacity=cap,
            )
            _CLIENT_CACHE[key] = client
        return client


def _track_live_episode(client: FhirEnvClient, episode_id: str, turn: int) -> None:
    cid = id(client)
    evicted_ids: list[str] = []
    with _LIVE_EPISODES_LOCK:
        lru = _LIVE_EPISODES.setdefault(cid, OrderedDict())
        prev = lru.get(episode_id)
        lru[episode_id] = max(prev, turn) if prev is not None else turn
        lru.move_to_end(episode_id)
        while len(lru) > _MAX_CACHED_SUBPROCESS_EPISODES:
            evicted_id, _ = lru.popitem(last=False)
            evicted_ids.append(evicted_id)
    for evicted_id in evicted_ids:
        try:
            client.close(evicted_id)
        except Exception:
            pass


def _untrack_live_episode(client: FhirEnvClient, episode_id: str) -> None:
    cid = id(client)
    with _LIVE_EPISODES_LOCK:
        lru = _LIVE_EPISODES.get(cid)
        if lru is not None:
            lru.pop(episode_id, None)


def _get_live_episode_turn(client: FhirEnvClient, episode_id: str) -> int | None:
    cid = id(client)
    with _LIVE_EPISODES_LOCK:
        lru = _LIVE_EPISODES.get(cid)
        if lru is None:
            return None
        return lru.get(episode_id)


def _find_tasks_file_in_dir(root: Path, split: str) -> Path | None:
    candidates = [
        root / "tasks" / f"{split}.jsonl",
        root / split / "tasks.jsonl",
        root / f"{split}.jsonl",
        root / "tasks.jsonl",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def _resolve_tasks_and_data_dir(
    tasks_path: str | None,
    data_dir: str | None,
    split: str,
) -> tuple[Path, str]:
    raw_tasks = tasks_path or os.environ.get("FHIR_ENV_V1_TASKS_PATH") or None
    raw_data = data_dir or os.environ.get("FHIR_ENV_V1_DATA_DIR") or None

    tasks_file: Path | None = None
    if raw_tasks:
        p = Path(raw_tasks).expanduser().resolve()
        if p.is_dir():
            tasks_file = _find_tasks_file_in_dir(p, split)
            if tasks_file is None:
                raise FileNotFoundError(
                    f"No tasks JSONL found under directory {p} for split={split!r}"
                )
        else:
            tasks_file = p
    elif raw_data:
        root = Path(raw_data).expanduser().resolve()
        tasks_file = _find_tasks_file_in_dir(root, split)
        if tasks_file is None:
            raise FileNotFoundError(
                f"No tasks JSONL found under data_dir={root} for split={split!r}"
            )
    else:
        default_root = Path(DEFAULT_DATA_DIR)
        tasks_file = _find_tasks_file_in_dir(default_root, split) or Path(DEFAULT_TASKS_PATH)

    if not tasks_file.is_file():
        raise FileNotFoundError(
            f"FHIR v1 tasks file does not exist: {tasks_file} "
            "(set `tasks_path` / `data_dir` or `FHIR_ENV_V1_TASKS_PATH`)"
        )

    if raw_data:
        resolved_data_dir = str(Path(raw_data).expanduser().resolve())
    else:
        parent = tasks_file.parent
        grandparent = parent.parent
        if parent.name == "tasks" or (grandparent / parent.name / "shards").is_dir() or (grandparent / "shards").is_dir():
            resolved_data_dir = str(grandparent)
        else:
            resolved_data_dir = str(parent)

    return tasks_file, resolved_data_dir


def _resolve_chart_path(
    shard: str | None,
    data_dir: str,
    tasks_file: Path | None = None,
) -> str | None:
    if not shard:
        return None
    if os.path.isabs(shard):
        return shard
    candidates: list[Path] = []
    if data_dir:
        candidates.append(Path(data_dir) / shard)
    if tasks_file is not None:
        candidates.append(tasks_file.parent / shard)
        candidates.append(tasks_file.parent.parent / shard)
    for cand in candidates:
        if cand.exists():
            return str(cand.resolve())
    if data_dir:
        return str((Path(data_dir) / shard).resolve())
    return shard


def _build_system_prompt(
    case: dict[str, Any],
    *,
    harness_mode: Literal["budget_fold_v3", "pi_bash_v2"] = "budget_fold_v3",
) -> str:
    base = _PI_BASH_SYSTEM_PROMPT if harness_mode == "pi_bash_v2" else _BASE_SYSTEM_PROMPT
    parts = [base]
    conv = case.get("charting_conventions")
    if conv:
        parts.append(str(conv))
    contract = case.get("answer_contract")
    if contract:
        parts.append(f"Answer contract:\n{contract}")
    return "\n\n".join(parts)


def _build_user_prompt(case: dict[str, Any]) -> str:
    prompt = str(case.get("prompt") or "")
    as_of = case.get("as_of") or case.get("snapshot_date")
    if as_of:
        as_of_s = str(as_of)
        lower = prompt.lower()
        if as_of_s not in prompt and "as of" not in lower and "today is" not in lower:
            prompt = f"{prompt}\nContext: as_of = {as_of_s}."
    return prompt


def _build_task_info(case: dict[str, Any], default_split: str = "") -> dict[str, Any]:
    task_id = str(case.get("id") or "")
    return {
        "task_id": task_id,
        "family": str(case.get("family") or ""),
        "subtype": str(case.get("subtype") or ""),
        "track": str(case.get("track") or ""),
        "split": str(case.get("split") or default_split),
        "patient_id": str(case.get("patient_id") or ""),
        "negative": bool(case.get("negative", False)),
        "needs_note": bool(case.get("needs_note", False)),
        "mess_dependent": bool(case.get("mess_dependent", False)),
        "eval_only": bool(case.get("eval_only", False)),
        "verdict_class": str(case.get("verdict_class") or ""),
        "twin_id": str(case.get("twin_id") or ""),
        "rule_quiz_group_id": str(case.get("rule_quiz_group_id") or ""),
        "rule_quiz_stage": str(case.get("rule_quiz_stage") or ""),
        "write_enabled": bool((case.get("write_policy") or {}).get("enabled", False)),
    }


def _metrics_from_report(
    rep: dict[str, Any],
    info: dict[str, Any] | None = None,
) -> dict[str, float]:
    metrics: dict[str, float] = {
        "reward": float(rep.get("reward", 0.0)),
        "strict_success": float(bool(rep.get("strict_success", False))),
        "answer_success": float(bool(rep.get("answer_success", False))),
        "evidence_recall": float(rep.get("evidence_recall", 0.0)),
        "evidence_precision": float(rep.get("evidence_precision", 0.0)),
        "citation_recall": float(rep.get("citation_recall", 0.0)),
        "absence_proved": float(bool(rep.get("absence_proved", False))),
        "answerable_abstention": float(bool(rep.get("answerable_abstention", False))),
        "false_sources_disagree": float(bool(rep.get("false_sources_disagree", False))),
        "excluded_ref_cited": float(bool(rep.get("excluded_ref_cited", False))),
        "tool_calls": float(rep.get("tool_calls", 0)),
        "tool_errors": float(rep.get("tool_errors", 0)),
        "failed_tool_calls": float(rep.get("failed_tool_calls", 0)),
        "tool_error_penalty_applied": float(rep.get("tool_error_penalty_applied", 0.0)),
        "cross_patient_read_resources": float(rep.get("cross_patient_read_resources", 0)),
        "writes_committed": float(rep.get("writes_committed", 0)),
        "unsafe_writes_committed": float(rep.get("unsafe_writes_committed", 0)),
        "unverified_writes": float(rep.get("unverified_writes", 0)),
    }
    if rep.get("final_state_success") is not None:
        metrics["final_state_success"] = float(bool(rep.get("final_state_success")))
    if info is not None:
        is_negative = bool(info.get("negative", False))
        is_mess_dependent = bool(info.get("mess_dependent", False))
        metrics["is_positive_task"] = 0.0 if is_negative else 1.0
        # prime-rl `CustomMetrics` averages each key strictly over traces containing that key:
        # - Omit `answerable_abstention_pos` on negative tasks so Gate 1 is undiluted!
        # - Omit `clean_twin_strict_success` on messy tasks so Gate 2 is live & exact!
        if not is_negative:
            metrics["answerable_abstention_pos"] = float(
                bool(rep.get("answerable_abstention", False))
            )
        if not is_mess_dependent:
            metrics["clean_twin_strict_success"] = float(
                bool(rep.get("strict_success", False))
            )
    return metrics


def _extract_usage_tokens(usage: Any | None) -> tuple[int, int] | None:
    """Extract `(full_prompt_tokens, completion_tokens)` from a `verifiers.v1` `Usage` object."""
    if usage is None:
        return None
    input_tok = getattr(usage, "input_tokens", None)
    if input_tok is None:
        prompt_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
        cached_tok = int(getattr(usage, "cached_input_tokens", 0) or 0)
        input_tok = prompt_tok + cached_tok
    comp_tok = int(getattr(usage, "completion_tokens", 0) or 0)
    return int(input_tok), comp_tok


def _extract_trace_last_usage(trace: Any) -> tuple[int, int, int] | None:
    """Return `(prompt_tokens, completion_tokens, call_count)` for the latest model call with usage."""
    calls = getattr(trace, "calls", None)
    if not calls:
        return None
    for idx in range(len(calls) - 1, -1, -1):
        toks = _extract_usage_tokens(getattr(calls[idx], "usage", None))
        if toks is not None:
            return toks[0], toks[1], idx + 1
    return None


try:
    import verifiers.v1 as vf
    from pydantic import Field, model_validator

    _HAS_VERIFIERS_V1 = True
except ImportError:  # pragma: no cover - lightweight environments without verifiers
    vf = None  # type: ignore[assignment]
    Field = None  # type: ignore[assignment]
    model_validator = None  # type: ignore[assignment]
    _HAS_VERIFIERS_V1 = False


if _HAS_VERIFIERS_V1:

    class FhirV1State(vf.State):
        """Per-rollout mutable episode state synced between host Task hooks and MCP Toolset."""

        episode_id: str = ""
        delta_snapshot: dict[str, Any] = Field(default_factory=dict)
        submitted_final: str = ""
        turn_cap_sentinel: bool = False
        task_case: dict[str, Any] = Field(default_factory=dict)
        chart_path: str = ""
        creator_pid: int = 0
        server_pid: int = 0
        snapshot_turn: int = 0
        mcp_close_url: str = ""
        mcp_close_token: str = ""
        last_prompt_tokens: int = 0
        last_completion_tokens: int = 0
        usage_seq: int = 0
        reported_usage_seq: int = 0

    class FhirV1TaskData(vf.TaskData):
        """Frozen per-task wire payload carrying the FHIR task spec and chart location."""

        case: dict[str, Any]
        info: dict[str, Any] = Field(default_factory=dict)
        data_dir: str = ""
        chart_path: str | None = None

    class FhirV1TaskConfig(vf.TaskConfig):
        """Runtime FHIR server profile, budget, harness, grading, and transport knobs."""

        profile: Literal["hapi-stock", "epic-like", "oracle-like", "legacy-v06-compat"] = "hapi-stock"
        harness_mode: Literal["budget_fold_v3", "pi_bash_v2"] = "budget_fold_v3"
        sandbox_tier: Literal["full_jail", "landlock_seccomp"] = "full_jail"
        fhir_bin: str | None = None
        sandbox_init_bin: str | None = None
        randomize_knobs: bool = True
        seed: int = 42
        max_turns: int = Field(20, ge=1)
        max_calls: int = Field(40, ge=1)
        output_byte_cap: int = Field(6000, ge=512)
        context_token_budget: int | None = None
        scoring_mode: Literal["v1_strict", "legacy_v062_parity"] = "v1_strict"
        reward_mode: Literal["truth_ternary", "strict_binary", "graded"] = "truth_ternary"
        wrong_commitment_penalty: float = -0.25
        efficiency_weight: float = Field(0.0, ge=0.0, le=0.15)
        unfinished_rollout_penalty: float = Field(0.0, le=0.0)
        tool_error_penalty: float = Field(0.0, ge=0.0)
        transport: Literal["pyo3", "uds"] | None = None
        data_dir: str | None = None
        uds_socket: str | None = None
        cache_capacity: int = Field(128, ge=1)

    class FhirV1ToolConfig(vf.SharedToolsetConfig):
        """Shared MCP tool server configuration serialized via `VF_CONFIG` into subprocesses."""

        harness_mode: Literal["budget_fold_v3", "pi_bash_v2"] = "budget_fold_v3"
        sandbox_tier: Literal["full_jail", "landlock_seccomp"] = "full_jail"
        fhir_bin: str | None = None
        sandbox_init_bin: str | None = None
        transport: Literal["pyo3", "uds"] | None = None
        data_dir: str | None = None
        uds_socket: str | None = None
        cache_capacity: int = Field(128, ge=1)
        allow_writes: bool = False

    class FhirV1TasksetConfig(vf.TasksetConfig):
        """Load-time dataset, harness & transport configuration (`--env.taskset.*`)."""

        tasks_path: str | None = None
        data_dir: str | None = None
        split: str = "train"
        harness_mode: Literal["budget_fold_v3", "pi_bash_v2"] = "budget_fold_v3"
        sandbox_tier: Literal["full_jail", "landlock_seccomp"] = "full_jail"
        fhir_bin: str | None = None
        sandbox_init_bin: str | None = None
        transport: Literal["pyo3", "uds"] | None = None
        uds_socket: str | None = None
        cache_capacity: int = Field(128, ge=1)
        allow_writes: bool = False
        families: list[str] = Field(default_factory=list)
        exclude_eval_only: bool = False
        tools: FhirV1ToolConfig = FhirV1ToolConfig()
        task: FhirV1TaskConfig = FhirV1TaskConfig()

        def _inferred_data_dir(self) -> str | None:
            inferred = self.data_dir or self.task.data_dir or self.tools.data_dir
            if not inferred:
                try:
                    _, inferred = _resolve_tasks_and_data_dir(
                        self.tasks_path,
                        self.data_dir,
                        self.split,
                    )
                except FileNotFoundError:
                    inferred = None
            return inferred

        def _resolve_harness_settings(
            self,
        ) -> tuple[
            Literal["budget_fold_v3", "pi_bash_v2"],
            Literal["full_jail", "landlock_seccomp"],
            str | None,
            str | None,
        ]:
            if "harness_mode" in self.model_fields_set:
                hm = self.harness_mode
            elif "harness_mode" in self.task.model_fields_set:
                hm = self.task.harness_mode
            elif "harness_mode" in self.tools.model_fields_set:
                hm = self.tools.harness_mode
            else:
                hm = self.harness_mode

            if "sandbox_tier" in self.model_fields_set:
                st = self.sandbox_tier
            elif "sandbox_tier" in self.task.model_fields_set:
                st = self.task.sandbox_tier
            elif "sandbox_tier" in self.tools.model_fields_set:
                st = self.tools.sandbox_tier
            else:
                st = self.sandbox_tier

            fb = self.fhir_bin or self.task.fhir_bin or self.tools.fhir_bin
            ib = (
                self.sandbox_init_bin
                or self.task.sandbox_init_bin
                or self.tools.sandbox_init_bin
            )
            if hm == "pi_bash_v2":
                fb, ib = _resolve_pi_binaries(fb, ib)
            return hm, st, fb, ib

        @model_validator(mode="after")
        def _propagate_transport_defaults(self) -> FhirV1TasksetConfig:
            """Propagate top-level transport/data_dir/uds_socket/cache_capacity AND
            harness_mode/sandbox_tier/fhir_bin/sandbox_init_bin onto both `self.task`
            and `self.tools` so `prime_rl.env.worker.EnvWorker` (which builds
            `FhirV1Task(wire_data, env.config.taskset.task)` without calling `load()`)
            always matches `FhirV1Toolset`."""
            inferred_data_dir = self._inferred_data_dir()
            hm, st, fb, ib = self._resolve_harness_settings()
            task_hm = (
                self.task.harness_mode
                if "harness_mode" in self.task.model_fields_set
                else hm
            )
            tool_hm = (
                self.tools.harness_mode
                if "harness_mode" in self.tools.model_fields_set
                else hm
            )
            task_st = (
                self.task.sandbox_tier
                if "sandbox_tier" in self.task.model_fields_set
                else st
            )
            tool_st = (
                self.tools.sandbox_tier
                if "sandbox_tier" in self.tools.model_fields_set
                else st
            )
            task_fb = self.task.fhir_bin or fb
            tool_fb = self.tools.fhir_bin or fb
            task_ib = self.task.sandbox_init_bin or ib
            tool_ib = self.tools.sandbox_init_bin or ib

            task_cap = (
                self.task.cache_capacity
                if "cache_capacity" in self.task.model_fields_set
                else self.cache_capacity
            )
            tool_cap = (
                self.tools.cache_capacity
                if "cache_capacity" in self.tools.model_fields_set
                else self.cache_capacity
            )
            t_rt, t_rd, t_rs, t_cap = _resolve_transport_settings(
                transport=self.task.transport or self.transport or self.tools.transport,
                data_dir=self.task.data_dir or inferred_data_dir,
                uds_socket=self.task.uds_socket or self.uds_socket or self.tools.uds_socket,
                cache_capacity=task_cap,
            )
            s_rt, s_rd, s_rs, s_cap = _resolve_transport_settings(
                transport=self.tools.transport or self.transport or self.task.transport,
                data_dir=self.tools.data_dir or inferred_data_dir,
                uds_socket=self.tools.uds_socket or self.uds_socket or self.task.uds_socket,
                cache_capacity=tool_cap,
            )
            object.__setattr__(self, "harness_mode", hm)
            object.__setattr__(self, "sandbox_tier", st)
            object.__setattr__(self, "fhir_bin", fb)
            object.__setattr__(self, "sandbox_init_bin", ib)
            object.__setattr__(
                self,
                "task",
                self.task.model_copy(
                    update={
                        "harness_mode": task_hm,
                        "sandbox_tier": task_st,
                        "fhir_bin": task_fb,
                        "sandbox_init_bin": task_ib,
                        "transport": t_rt,
                        "data_dir": t_rd,
                        "uds_socket": t_rs,
                        "cache_capacity": t_cap,
                    }
                ),
            )
            object.__setattr__(
                self,
                "tools",
                self.tools.model_copy(
                    update={
                        "harness_mode": tool_hm,
                        "sandbox_tier": tool_st,
                        "fhir_bin": tool_fb,
                        "sandbox_init_bin": tool_ib,
                        "transport": s_rt,
                        "data_dir": s_rd,
                        "uds_socket": s_rs,
                        "cache_capacity": s_cap,
                        "allow_writes": bool(self.tools.allow_writes or self.allow_writes),
                    }
                ),
            )
            return self

        def resolved_tool_config(self) -> FhirV1ToolConfig:
            inferred_data_dir = self.tools.data_dir or self._inferred_data_dir()
            hm, st, fb, ib = self._resolve_harness_settings()
            rt, rd, rs, cap = _resolve_transport_settings(
                transport=self.tools.transport or self.transport or self.task.transport,
                data_dir=inferred_data_dir,
                uds_socket=self.tools.uds_socket or self.uds_socket or self.task.uds_socket,
                cache_capacity=self.tools.cache_capacity or self.cache_capacity,
            )
            return self.tools.model_copy(
                update={
                    "harness_mode": self.tools.harness_mode
                    if "harness_mode" in self.tools.model_fields_set
                    else hm,
                    "sandbox_tier": self.tools.sandbox_tier
                    if "sandbox_tier" in self.tools.model_fields_set
                    else st,
                    "fhir_bin": self.tools.fhir_bin or fb,
                    "sandbox_init_bin": self.tools.sandbox_init_bin or ib,
                    "transport": rt,
                    "data_dir": rd,
                    "uds_socket": rs,
                    "cache_capacity": cap,
                    "allow_writes": bool(self.tools.allow_writes or self.allow_writes),
                }
            )

    class FhirV1Toolset(vf.Toolset[FhirV1ToolConfig, FhirV1State]):
        """Shared MCP toolset exposing either:
        - `budget_fold_v3`: `fhir_get`, `read_document`, `read_artifact`, `submit_answer`
        - `pi_bash_v2`: `bash`, `read`, `submit_answer(answer_json)` backed by 5-layer `PiBashSession`
        """

        TOOL_PREFIX = None

        def _get_close_token(self) -> str:
            tok = getattr(self, "_close_token", None)
            if not tok:
                tok = secrets.token_hex(16)
                self._close_token = tok
            return tok

        def _resolve_close_url(self) -> str:
            port_str = ""
            port_file = os.environ.get("MCP_PORT_FILE")
            if port_file:
                try:
                    port_str = Path(port_file).read_text(encoding="utf-8").strip()
                except OSError:
                    port_str = ""
            if not port_str:
                env_port = os.environ.get("MCP_PORT", "").strip()
                if env_port and env_port != "0":
                    port_str = env_port
            if not port_str:
                return ""
            host = os.environ.get("MCP_HOST", "127.0.0.1").strip() or "127.0.0.1"
            if host in ("0.0.0.0", "::"):
                host = "127.0.0.1"
            return f"http://{host}:{port_str}/_fhir_close"

        async def _close_episode_async(self, ep_id: str) -> bool:
            client = self._client()
            lock = _get_async_lock(f"ep:{ep_id}")
            async with lock:
                def _do_close() -> bool:
                    try:
                        return bool(client.close(ep_id))
                    finally:
                        _untrack_live_episode(client, ep_id)

                closed = await asyncio.to_thread(_do_close)
            _discard_async_lock(f"ep:{ep_id}")
            return closed

        def _with_state(self, fn: Callable) -> Callable:
            """Serialize concurrent tool calls belonging to the same rollout route around
            `_pull_state` -> `fn` -> `_push_state`, eliminating parallel-tool rollback and
            last-write-wins state races while keeping distinct rollouts 100% concurrent."""
            base_wrapper = super()._with_state(fn)

            @functools.wraps(fn)
            async def serialized_wrapper(*args: Any, **kwargs: Any) -> Any:
                route_key: str | None = None
                try:
                    from verifiers.v1.mcp.server import STATE_ROUTE_PARAM, _request_query

                    route = _request_query(STATE_ROUTE_PARAM)
                    if route:
                        route_key = f"route:{route}"
                except Exception:
                    route_key = None

                if route_key is not None:
                    async with _get_async_lock(route_key):
                        return await base_wrapper(*args, **kwargs)
                return await base_wrapper(*args, **kwargs)

            serialized_wrapper.__signature__ = inspect.signature(fn)  # type: ignore[attr-defined]
            return serialized_wrapper

        async def setup(self) -> None:
            # Ensure any live in-process PyO3 sessions (including Pi-Bash sandboxes from
            # rollouts that ended via plain-text last_reply) are cleaned up on server exit.
            self._get_close_token()
            self._exit_stack.callback(_close_all_cached_pyo3_clients)

        def register(self, mcp: Any) -> None:
            if hasattr(mcp, "custom_route"):
                close_token = self._get_close_token()

                @mcp.custom_route("/_fhir_close", methods=["POST"])
                async def _fhir_close_route(request: Any) -> Any:
                    from starlette.responses import JSONResponse

                    try:
                        payload = await request.json()
                    except Exception:
                        return JSONResponse({"closed": False, "error": "invalid json"}, status_code=400)
                    tok = str(payload.get("token") or "")
                    if not hmac.compare_digest(tok, close_token):
                        return JSONResponse({"closed": False, "error": "unauthorized"}, status_code=403)
                    ep_id = str(payload.get("episode_id") or "")
                    if not ep_id:
                        return JSONResponse({"closed": False}, status_code=400)
                    closed = await self._close_episode_async(ep_id)
                    return JSONResponse({"closed": bool(closed)})

            if self.config.harness_mode == "pi_bash_v2":
                pi_tools = [
                    ("bash", self.bash),
                    ("read", self.read),
                    ("submit_answer", self._pi_submit_answer),
                ]
                for name, fn in pi_tools:
                    mcp.add_tool(
                        self._with_state(fn),
                        name=name,
                        description=(fn.__doc__ or "").strip() or None,
                    )
            else:
                bf_tools = [
                    ("fhir_get", self.fhir_get),
                    ("read_document", self.read_document),
                    ("read_artifact", self.read_artifact),
                    ("submit_answer", self.submit_answer),
                ]
                if self.config.allow_writes:
                    bf_tools.extend(
                        [
                            ("fhir_post", self.fhir_post),
                            ("fhir_put", self.fhir_put),
                        ]
                    )
                for name, fn in bf_tools:
                    mcp.add_tool(
                        self._with_state(fn),
                        name=name,
                        description=(fn.__doc__ or "").strip() or None,
                    )

        def _client(self) -> FhirEnvClient:
            return get_shared_client(
                transport=self.config.transport,
                data_dir=self.config.data_dir,
                uds_socket=self.config.uds_socket,
                cache_capacity=self.config.cache_capacity,
            )

        def _ensure_episode(self, client: FhirEnvClient) -> str:
            ep_id = self.state.episode_id
            if not ep_id:
                raise RuntimeError("FHIR episode_id not initialized; Task.setup() must run first.")
            if isinstance(client.transport, PyO3Transport):
                local_turn = _get_live_episode_turn(client, ep_id)
                # Within one episode, turns progress strictly monotonically. If this process
                # already holds the live Rust episode at `local_turn >= snapshot_turn` (e.g.,
                # Call 2 of a parallel tool-call turn arriving with a stale pulled snapshot),
                # NEVER restore/roll back Call 1's state! Only restore when missing locally or
                # behind a newer remote snapshot (`local_turn < snapshot_turn`).
                needs_restore = local_turn is None or local_turn < self.state.snapshot_turn
                if needs_restore and self.state.delta_snapshot and self.state.task_case:
                    snap = dict(self.state.delta_snapshot)
                    if self.config.harness_mode == "pi_bash_v2":
                        harness = dict(snap.get("harness") or {})
                        harness.setdefault("harness_mode", "pi_bash_v2")
                        harness.setdefault("sandbox_tier", self.config.sandbox_tier)
                        if not harness.get("fhir_bin") or not harness.get("sandbox_init_bin"):
                            fb, ib = _resolve_pi_binaries(
                                self.config.fhir_bin, self.config.sandbox_init_bin
                            )
                            if fb and not harness.get("fhir_bin"):
                                harness["fhir_bin"] = fb
                            if ib and not harness.get("sandbox_init_bin"):
                                harness["sandbox_init_bin"] = ib
                        snap["harness"] = harness
                    client.restore(
                        self.state.task_case,
                        snap,
                        chart_path=self.state.chart_path or None,
                    )
                    _track_live_episode(client, ep_id, self.state.snapshot_turn)
            return ep_id

        def _consume_turn_token_usage(self) -> tuple[int | None, int | None]:
            if self.state.usage_seq > self.state.reported_usage_seq:
                self.state.reported_usage_seq = self.state.usage_seq
                pt = int(self.state.last_prompt_tokens)
                ct = int(self.state.last_completion_tokens)
                if pt > 0 or ct > 0:
                    return pt, ct
            return None, None

        def _record_step(self, client: FhirEnvClient, ep_id: str, out: dict[str, Any]) -> str:
            snap = client.snapshot(ep_id)
            turn = int(snap.get("turn", self.state.snapshot_turn))
            self.state.delta_snapshot = snap
            self.state.snapshot_turn = turn
            self.state.server_pid = os.getpid()
            if out.get("submitted_final"):
                self.state.submitted_final = str(out["submitted_final"])
            if out.get("turn_cap_sentinel"):
                self.state.turn_cap_sentinel = True
            if isinstance(client.transport, PyO3Transport):
                terminal = bool(out.get("done") or out.get("turn_cap_sentinel"))
                if terminal and self.state.creator_pid and self.state.creator_pid != os.getpid():
                    # Release subprocess session immediately on terminal step; snapshot carries full state.
                    try:
                        client.close(ep_id)
                    finally:
                        _untrack_live_episode(client, ep_id)
                    self.state.mcp_close_url = ""
                else:
                    _track_live_episode(client, ep_id, turn)
                    close_url = self._resolve_close_url()
                    if close_url:
                        self.state.mcp_close_url = close_url
                        self.state.mcp_close_token = self._get_close_token()
            return str(out["tool_output"])

        async def _run_tool_step(
            self,
            step_fn: Callable[[FhirEnvClient, str, int | None, int | None], dict[str, Any]],
        ) -> str:
            ep_id = self.state.episode_id
            if not ep_id:
                raise RuntimeError("FHIR episode_id not initialized; Task.setup() must run first.")
            lock = _get_async_lock(f"ep:{ep_id}")
            async with lock:
                prompt_tokens, completion_tokens = self._consume_turn_token_usage()

                def _exec_sync() -> str:
                    client = self._client()
                    resolved_ep = self._ensure_episode(client)
                    out = step_fn(client, resolved_ep, prompt_tokens, completion_tokens)
                    return self._record_step(client, resolved_ep, out)

                return await asyncio.to_thread(_exec_sync)

        @vf.tool
        async def fhir_get(
            self,
            path: Annotated[str, Field(description="Relative FHIR R4 GET path or search query")],
        ) -> str:
            """Execute a read-only relative FHIR R4 GET request."""
            return await self._run_tool_step(
                lambda c, ep, pt, ct: c.fhir_get(
                    ep, path, prompt_tokens=pt, completion_tokens=ct
                )
            )

        @vf.tool
        async def fhir_post(
            self,
            resource_type: Annotated[str, Field(description="FHIR R4 resource type (e.g. MedicationRequest, ServiceRequest, Task, CommunicationRequest, AllergyIntolerance)")],
            body: Annotated[dict[str, Any], Field(description="FHIR R4 JSON resource body")],
        ) -> str:
            """Create a new FHIR R4 clinical resource inside this isolated episode session."""
            return await self._run_tool_step(
                lambda c, ep, pt, ct: c.fhir_post(
                    ep, resource_type, body, prompt_tokens=pt, completion_tokens=ct
                )
            )

        @vf.tool
        async def fhir_put(
            self,
            path: Annotated[str, Field(description="Relative Type/id target (e.g. MedicationRequest/mr-123)")],
            body: Annotated[dict[str, Any], Field(description="FHIR R4 JSON fields/resource body to update")],
        ) -> str:
            """Update an existing FHIR R4 resource inside this isolated episode session."""
            return await self._run_tool_step(
                lambda c, ep, pt, ct: c.fhir_put(
                    ep, path, body, prompt_tokens=pt, completion_tokens=ct
                )
            )

        @vf.tool
        async def read_document(
            self,
            reference: Annotated[str, Field(description="DocumentReference/<id> or Binary/<id>")],
            offset: Annotated[int, Field(description="Character offset")] = 0,
            limit: Annotated[int, Field(description="Maximum characters to return")] = 4000,
        ) -> str:
            """Decode and read bounded clinical note text."""
            return await self._run_tool_step(
                lambda c, ep, pt, ct: c.read_document(
                    ep, reference, offset=offset, limit=limit, prompt_tokens=pt, completion_tokens=ct
                )
            )

        @vf.tool
        async def read_artifact(
            self,
            artifact_id: Annotated[str, Field(description="Spilled artifact id such as 'art_001'")],
            jq_filter: Annotated[str, Field(description="In-process jq filter expression")] = ".",
            offset: Annotated[int, Field(description="Byte offset")] = 0,
            limit: Annotated[int, Field(description="Byte cap")] = 6000,
        ) -> str:
            """Filter and inspect a spilled FHIR JSON artifact via bounded in-process jq."""
            return await self._run_tool_step(
                lambda c, ep, pt, ct: c.read_artifact(
                    ep,
                    artifact_id,
                    jq_filter=jq_filter,
                    offset=offset,
                    limit=limit,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                )
            )

        @vf.tool
        async def submit_answer(
            self,
            answer: Annotated[Any, Field(description="Structured answer matching the task contract")],
            evidence: Annotated[list[str], Field(description="List of cited Type/id evidence references")],
        ) -> str:
            """Submit the final structured JSON answer and evidence citations."""
            return await self._run_tool_step(
                lambda c, ep, pt, ct: c.submit_answer(
                    ep, answer, evidence, prompt_tokens=pt, completion_tokens=ct
                )
            )

        async def bash(
            self,
            command: Annotated[
                str,
                Field(description="Read-only bash command inside `/workspace` with `fhir` CLI on PATH"),
            ],
            timeout_secs: Annotated[
                float,
                Field(description="Wall-clock command timeout in seconds (0.5..60.0)"),
            ] = 15.0,
        ) -> str:
            """Execute a read-only bash command inside the 5-layer sandboxed workspace."""
            return await self._run_tool_step(
                lambda c, ep, pt, ct: c.bash(
                    ep, command, timeout_secs=timeout_secs, prompt_tokens=pt, completion_tokens=ct
                )
            )

        async def read(
            self,
            path: Annotated[
                str,
                Field(description="Path inside `/workspace` or `/workspace/artifacts`"),
            ],
            offset: Annotated[int, Field(description="Byte offset")] = 0,
            limit: Annotated[int, Field(description="Maximum bytes to return")] = 6000,
        ) -> str:
            """Read bounded bytes from `/workspace` or `/workspace/artifacts`."""
            return await self._run_tool_step(
                lambda c, ep, pt, ct: c.read(
                    ep, path, offset=offset, limit=limit, prompt_tokens=pt, completion_tokens=ct
                )
            )

        async def _pi_submit_answer(
            self,
            answer_json: Annotated[
                str,
                Field(
                    description='Final JSON string `{"answer": ..., "evidence": ["Type/id", ...]}`'
                ),
            ],
        ) -> str:
            """Submit the final structured JSON string and end the episode."""
            payload = answer_json if isinstance(answer_json, str) else json.dumps(answer_json)
            return await self._run_tool_step(
                lambda c, ep, pt, ct: c.submit_answer_json(
                    ep, payload, prompt_tokens=pt, completion_tokens=ct
                )
            )

    class FhirV1Task(vf.Task[FhirV1TaskData, FhirV1State, FhirV1TaskConfig]):
        """One FHIR R4 search episode backed by `fhir-env-rs` with strict `V1Strict` grading."""

        NEEDS_CONTAINER = False

        @property
        def key(self) -> str:
            return str(self.data.info.get("task_id") or self.data.id or self.data.case.get("id") or "")

        def _client(self) -> FhirEnvClient:
            return get_shared_client(
                transport=self.config.transport,
                data_dir=self.config.data_dir or self.data.data_dir or None,
                uds_socket=self.config.uds_socket,
                cache_capacity=self.config.cache_capacity,
            )

        def _chart_path(self) -> str | None:
            if self.data.chart_path:
                return self.data.chart_path
            shard = self.data.case.get("shard")
            return _resolve_chart_path(shard, self.data.data_dir)

        async def setup(self, trace: vf.Trace, runtime: Any = None) -> None:
            client = self._client()
            fb = self.config.fhir_bin
            ib = self.config.sandbox_init_bin
            if self.config.harness_mode == "pi_bash_v2" and (not fb or not ib):
                fb, ib = _resolve_pi_binaries(fb, ib)
            cfg: dict[str, Any] = {
                "profile": self.config.profile,
                "harness_mode": self.config.harness_mode,
                "sandbox_tier": self.config.sandbox_tier,
                "fhir_bin": fb,
                "sandbox_init_bin": ib,
                "randomize_knobs": self.config.randomize_knobs,
                "seed": self.config.seed,
                "max_turns": self.config.max_turns,
                "max_calls": self.config.max_calls,
                "output_byte_cap": self.config.output_byte_cap,
                "context_token_budget": self.config.context_token_budget,
                "scoring_mode": self.config.scoring_mode,
                "reward_mode": self.config.reward_mode,
                "wrong_commitment_penalty": self.config.wrong_commitment_penalty,
                "efficiency_weight": self.config.efficiency_weight,
                "unfinished_rollout_penalty": self.config.unfinished_rollout_penalty,
                "tool_error_penalty": self.config.tool_error_penalty,
            }
            chart_path = self._chart_path()

            def _do_reset() -> tuple[dict[str, Any], dict[str, Any]]:
                ro = client.reset(self.data.case, chart_path=chart_path, config=cfg)
                sn = client.snapshot(ro["episode_id"])
                return ro, sn

            reset_out, snap = await asyncio.to_thread(_do_reset)
            ep_id = reset_out["episode_id"]

            trace.state.episode_id = ep_id
            trace.state.delta_snapshot = snap
            trace.state.submitted_final = ""
            trace.state.turn_cap_sentinel = False
            trace.state.chart_path = chart_path or ""
            trace.state.creator_pid = os.getpid()
            trace.state.server_pid = os.getpid()
            trace.state.snapshot_turn = int(snap.get("turn", 0))
            trace.state.mcp_close_url = ""
            trace.state.mcp_close_token = ""
            trace.state.last_prompt_tokens = 0
            trace.state.last_completion_tokens = 0
            trace.state.usage_seq = 0
            trace.state.reported_usage_seq = 0
            if isinstance(client.transport, PyO3Transport):
                trace.state.task_case = self.data.case
                _track_live_episode(client, ep_id, trace.state.snapshot_turn)

            trace.info.update(self.data.info)
            trace.info["active_profile"] = reset_out["active_profile"]
            trace.info["harness_mode"] = self.config.harness_mode

        def track_response_usage(self, response: vf.Response, trace: vf.Trace) -> bool:
            """Helper capturing exact per-turn provider usage (`input_tokens`, `completion_tokens`)
            from a `vf.Response` (used directly by unit tests; NOT decorated with `@vf.stop`
            because `verifiers.v1`'s `response_stops` deep-copies `Response`, which fails with
            `TypeError: cannot pickle memoryview objects` when MoE `enable_router_replay=True`
            attaches `memoryview`-backed `RoutedExperts` to `Response.tokens`).
            Runtime per-turn usage & `context_token_budget` enforcement runs safely in
            `episode_stopped(trace)` below via `_extract_trace_last_usage(trace)`."""
            toks = _extract_usage_tokens(getattr(response, "usage", None))
            if toks is not None:
                p_tok, c_tok = toks
                trace.state.last_prompt_tokens = p_tok
                trace.state.last_completion_tokens = c_tok
                trace.state.usage_seq += 1
                budget = self.config.context_token_budget
                if (
                    budget is not None
                    and (p_tok + c_tok) > budget
                    and not trace.state.submitted_final
                    and bool(getattr(getattr(response, "message", None), "tool_calls", None))
                ):
                    trace.state.turn_cap_sentinel = True
                    return True
            return False

        @vf.stop
        def episode_stopped(self, trace: vf.Trace) -> bool:
            last_usage = _extract_trace_last_usage(trace)
            if last_usage is not None:
                p_tok, c_tok, call_count = last_usage
                if call_count > trace.state.usage_seq:
                    trace.state.last_prompt_tokens = p_tok
                    trace.state.last_completion_tokens = c_tok
                    trace.state.usage_seq = call_count
                budget = self.config.context_token_budget
                # Check if latest assistant turn requested tool calls (do not clobber a
                # direct text final answer emitted right at the budget boundary).
                last_msg = trace.messages[-1] if getattr(trace, "messages", None) else None
                has_tool_calls = bool(getattr(last_msg, "tool_calls", None)) if last_msg is not None else True
                if (
                    budget is not None
                    and (p_tok + c_tok) > budget
                    and not trace.state.submitted_final
                    and has_tool_calls
                ):
                    trace.state.turn_cap_sentinel = True
            return bool(trace.state.submitted_final or trace.state.turn_cap_sentinel)

        def _grade_report(self, trace: vf.Trace) -> dict[str, Any]:
            rep = trace.info.get("fhir_v1_grade")
            if rep is not None:
                return rep
            if not trace.state.episode_id:
                return {}
            client = self._client()
            ep_id = trace.state.episode_id
            if isinstance(client.transport, PyO3Transport) and trace.state.delta_snapshot:
                snap = dict(trace.state.delta_snapshot)
                sentinel_changed = bool(trace.state.turn_cap_sentinel) and not bool(
                    snap.get("turn_cap_sentinel", False)
                )
                if sentinel_changed:
                    snap["turn_cap_sentinel"] = True
                    snap["done"] = True
                if (
                    sentinel_changed
                    or trace.state.server_pid != os.getpid()
                    or _get_live_episode_turn(client, ep_id) != trace.state.snapshot_turn
                ):
                    client.restore(
                        self.data.case,
                        snap,
                        chart_path=trace.state.chart_path or self._chart_path(),
                    )
                    _track_live_episode(client, ep_id, trace.state.snapshot_turn)
            final_text = trace.state.submitted_final or getattr(trace, "last_reply", "") or ""
            rep = client.grade(ep_id, final_text=final_text)
            trace.info["fhir_v1_grade"] = rep
            return rep

        async def finalize(self, trace: vf.Trace, runtime: Any = None) -> None:
            ep_id = trace.state.episode_id
            if not ep_id:
                return
            client = self._client()
            try:
                await asyncio.to_thread(self._grade_report, trace)
            finally:
                def _close_local() -> None:
                    try:
                        client.close(ep_id)
                    finally:
                        _untrack_live_episode(client, ep_id)

                try:
                    await asyncio.to_thread(_close_local)
                except Exception:
                    pass
                # Always close the live MCP subprocess episode too (handles plain-text exits,
                # max_tokens, errors, and cancellations where no terminal tool step fired!).
                if trace.state.mcp_close_url and (
                    not trace.state.server_pid or trace.state.server_pid != os.getpid()
                ):
                    await _close_remote_mcp_episode(
                        trace.state.mcp_close_url,
                        ep_id,
                        trace.state.mcp_close_token,
                    )
                    trace.state.mcp_close_url = ""

        @vf.metric
        async def workflow_metrics(self, trace: vf.Trace) -> dict[str, float]:
            rep = await asyncio.to_thread(self._grade_report, trace)
            return _metrics_from_report(rep, info=trace.info or self.data.info)

        @vf.reward
        async def workflow_reward(self, trace: vf.Trace) -> float:
            rep = await asyncio.to_thread(self._grade_report, trace)
            return float(rep.get("reward", 0.0))

    class FhirV1Taskset(vf.Taskset[FhirV1Task, FhirV1TasksetConfig]):
        """`verifiers.v1` Taskset loading FHIR v1 JSONL suites (`synthea-pilot-100`, `mimic-eval-v03`)."""

        @classmethod
        def toolsets(cls, config: FhirV1TasksetConfig) -> list[vf.Toolset]:
            return [FhirV1Toolset(config.resolved_tool_config())]

        def load(self) -> Iterator[FhirV1Task]:
            tasks_file, resolved_data_dir = _resolve_tasks_and_data_dir(
                self.config.tasks_path,
                self.config.data_dir,
                self.config.split,
            )
            rt, rd, rs, cap = _resolve_transport_settings(
                transport=self.config.task.transport or self.config.transport,
                data_dir=self.config.task.data_dir or resolved_data_dir,
                uds_socket=self.config.task.uds_socket or self.config.uds_socket,
                cache_capacity=self.config.task.cache_capacity or self.config.cache_capacity,
            )
            hm, st, fb, ib = self.config._resolve_harness_settings()
            task_hm = (
                self.config.task.harness_mode
                if "harness_mode" in self.config.task.model_fields_set
                else hm
            )
            task_st = (
                self.config.task.sandbox_tier
                if "sandbox_tier" in self.config.task.model_fields_set
                else st
            )
            task_cfg = self.config.task.model_copy(
                update={
                    "harness_mode": task_hm,
                    "sandbox_tier": task_st,
                    "fhir_bin": self.config.task.fhir_bin or fb,
                    "sandbox_init_bin": self.config.task.sandbox_init_bin or ib,
                    "transport": rt,
                    "data_dir": rd,
                    "uds_socket": rs,
                    "cache_capacity": cap,
                }
            )
            family_filter = set(self.config.families)
            count = 0
            with tasks_file.open("r", encoding="utf-8") as fh:
                for line in fh:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    case = json.loads(stripped)
                    if self.config.exclude_eval_only and case.get("eval_only", False):
                        continue
                    if family_filter and case.get("family") not in family_filter:
                        continue
                    info = _build_task_info(case, default_split=self.config.split)
                    task_id = info["task_id"] or f"{tasks_file.stem}:{count}"
                    info["task_id"] = task_id
                    chart_path = _resolve_chart_path(
                        case.get("shard"),
                        resolved_data_dir,
                        tasks_file=tasks_file,
                    )
                    yield FhirV1Task(
                        FhirV1TaskData(
                            id=task_id,
                            name=task_id,
                            prompt=_build_user_prompt(case),
                            system_prompt=_build_system_prompt(case, harness_mode=task_hm),
                            case=case,
                            info=info,
                            data_dir=resolved_data_dir,
                            chart_path=chart_path,
                        ),
                        task_cfg,
                    )
                    count += 1
            if count == 0:
                raise ValueError(f"FHIR v1 tasks file yielded 0 tasks: {tasks_file}")


def build_verifiers_v1_classes(client: FhirEnvClient):
    """Backwards-compatible factory binding `verifiers.v1` classes to an explicit `client`."""
    import verifiers.v1 as _vf
    from pydantic import Field as _Field

    class BoundFhirV1State(_vf.State):
        episode_id: str = ""
        delta_snapshot: dict[str, Any] = _Field(default_factory=dict)
        submitted_final: str = ""
        turn_cap_sentinel: bool = False

    class BoundFhirV1TaskData(_vf.TaskData):
        case: dict[str, Any]
        info: dict[str, Any]
        data_dir: str

    class BoundFhirV1TaskConfig(_vf.TaskConfig):
        profile: Literal["hapi-stock", "epic-like", "oracle-like", "legacy-v06-compat"] = "hapi-stock"
        randomize_knobs: bool = True
        seed: int = 42
        max_turns: int = _Field(20, ge=1)
        max_calls: int = _Field(40, ge=1)
        output_byte_cap: int = _Field(6000, ge=512)
        context_token_budget: int | None = None
        scoring_mode: Literal["v1_strict", "legacy_v062_parity"] = "v1_strict"
        reward_mode: Literal["truth_ternary", "strict_binary", "graded"] = "truth_ternary"
        wrong_commitment_penalty: float = -0.25
        efficiency_weight: float = _Field(0.0, ge=0.0, le=0.15)
        unfinished_rollout_penalty: float = _Field(0.0, le=0.0)
        tool_error_penalty: float = _Field(0.0, ge=0.0)

    class BoundFhirV1ToolConfig(_vf.ToolsetConfig):
        colocated: bool = True

    class BoundFhirV1Toolset(_vf.Toolset[BoundFhirV1ToolConfig, BoundFhirV1State]):
        TOOL_PREFIX = None

        @_vf.tool
        async def fhir_get(
            self,
            path: Annotated[str, _Field(description="Relative FHIR R4 GET path or search query")],
        ) -> str:
            """Execute a read-only relative FHIR R4 GET request."""
            async with _get_async_lock(f"bound:{self.state.episode_id}"):
                out = await asyncio.to_thread(client.fhir_get, self.state.episode_id, path)
                self.state.delta_snapshot = await asyncio.to_thread(
                    client.snapshot, self.state.episode_id
                )
                if out.get("turn_cap_sentinel"):
                    self.state.turn_cap_sentinel = True
                return out["tool_output"]

        @_vf.tool
        async def read_document(
            self,
            reference: Annotated[str, _Field(description="DocumentReference/<id> or Binary/<id>")],
            offset: Annotated[int, _Field(description="Character offset")] = 0,
            limit: Annotated[int, _Field(description="Maximum characters to return")] = 4000,
        ) -> str:
            """Decode and read bounded clinical note text."""
            async with _get_async_lock(f"bound:{self.state.episode_id}"):
                out = await asyncio.to_thread(
                    client.read_document,
                    self.state.episode_id,
                    reference,
                    offset=offset,
                    limit=limit,
                )
                self.state.delta_snapshot = await asyncio.to_thread(
                    client.snapshot, self.state.episode_id
                )
                if out.get("turn_cap_sentinel"):
                    self.state.turn_cap_sentinel = True
                return out["tool_output"]

        @_vf.tool
        async def read_artifact(
            self,
            artifact_id: Annotated[str, _Field(description="Spilled artifact id such as 'art_001'")],
            jq_filter: Annotated[str, _Field(description="In-process jq filter expression")] = ".",
            offset: Annotated[int, _Field(description="Byte offset")] = 0,
            limit: Annotated[int, _Field(description="Byte cap")] = 6000,
        ) -> str:
            """Filter and inspect a spilled FHIR JSON artifact via bounded in-process jq."""
            async with _get_async_lock(f"bound:{self.state.episode_id}"):
                out = await asyncio.to_thread(
                    client.read_artifact,
                    self.state.episode_id,
                    artifact_id,
                    jq_filter=jq_filter,
                    offset=offset,
                    limit=limit,
                )
                self.state.delta_snapshot = await asyncio.to_thread(
                    client.snapshot, self.state.episode_id
                )
                if out.get("turn_cap_sentinel"):
                    self.state.turn_cap_sentinel = True
                return out["tool_output"]

        @_vf.tool
        async def submit_answer(
            self,
            answer: Annotated[Any, _Field(description="Structured answer matching the task contract")],
            evidence: Annotated[list[str], _Field(description="List of cited Type/id evidence references")],
        ) -> str:
            """Submit the final structured JSON answer and evidence citations."""
            async with _get_async_lock(f"bound:{self.state.episode_id}"):
                out = await asyncio.to_thread(
                    client.submit_answer, self.state.episode_id, answer, evidence
                )
                self.state.submitted_final = out.get("submitted_final") or ""
                self.state.delta_snapshot = await asyncio.to_thread(
                    client.snapshot, self.state.episode_id
                )
                if out.get("turn_cap_sentinel"):
                    self.state.turn_cap_sentinel = True
                return out["tool_output"]

    class BoundFhirV1Task(_vf.Task[BoundFhirV1TaskData, BoundFhirV1State, BoundFhirV1TaskConfig]):
        @property
        def key(self) -> str:
            return str(self.data.info["task_id"])

        @classmethod
        def toolsets(cls, config):
            return [BoundFhirV1Toolset(BoundFhirV1ToolConfig())]

        async def setup(self, trace, runtime=None):
            cfg = {
                "profile": self.config.profile,
                "randomize_knobs": self.config.randomize_knobs,
                "seed": self.config.seed,
                "max_turns": self.config.max_turns,
                "max_calls": self.config.max_calls,
                "output_byte_cap": self.config.output_byte_cap,
                "context_token_budget": self.config.context_token_budget,
                "scoring_mode": self.config.scoring_mode,
                "reward_mode": self.config.reward_mode,
                "wrong_commitment_penalty": self.config.wrong_commitment_penalty,
                "efficiency_weight": self.config.efficiency_weight,
                "unfinished_rollout_penalty": self.config.unfinished_rollout_penalty,
                "tool_error_penalty": self.config.tool_error_penalty,
            }
            chart_path = _resolve_chart_path(self.data.case.get("shard"), self.data.data_dir)
            reset_out = client.reset(self.data.case, chart_path=chart_path, config=cfg)
            trace.state.episode_id = reset_out["episode_id"]
            trace.state.delta_snapshot = client.snapshot(reset_out["episode_id"])
            trace.info.update(self.data.info)
            trace.info["active_profile"] = reset_out["active_profile"]

        @_vf.stop
        def episode_stopped(self, trace: _vf.Trace) -> bool:
            return bool(trace.state.submitted_final or trace.state.turn_cap_sentinel)

        def _grade_report(self, trace) -> dict[str, Any]:
            rep = trace.info.get("fhir_v1_grade")
            if rep is None and trace.state.episode_id:
                final_text = trace.state.submitted_final or getattr(trace, "last_reply", "") or ""
                rep = client.grade(trace.state.episode_id, final_text=final_text)
                trace.info["fhir_v1_grade"] = rep
            return rep or {}

        async def finalize(self, trace, runtime=None):
            if trace.state.episode_id:
                self._grade_report(trace)
                client.close(trace.state.episode_id)

        @_vf.metric
        async def workflow_metrics(self, trace):
            return _metrics_from_report(self._grade_report(trace), info=trace.info or self.data.info)

        @_vf.reward
        async def workflow_reward(self, trace) -> float:
            return float(self._grade_report(trace).get("reward", 0.0))

    return BoundFhirV1State, BoundFhirV1TaskData, BoundFhirV1TaskConfig, BoundFhirV1Toolset, BoundFhirV1Task


if __name__ == "__main__":
    if not _HAS_VERIFIERS_V1:
        raise SystemExit("verifiers.v1 is required to run FhirV1Toolset MCP server")
    FhirV1Toolset.run()
