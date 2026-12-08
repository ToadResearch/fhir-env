#!/usr/bin/env python3
"""Multi-profile, multi-harness async FHIR v1 evaluation & Sim-to-Real scorer.

Targets an OpenAI-compatible local vLLM / SGLang endpoint (default: Inkling-2-Mini with
`chat_template_kwargs={"reasoning_effort": "low"}` and `skip_special_tokens=false`),
executes episodes directly through `fhir_env_v1` (PyO3, UDS, or HTTP — zero duplicated
grading logic), and emits per-episode JSONL trajectories plus full Pillar-5 summary
JSON & Markdown tables with patient-clustered bootstrap 95% CIs, pass@1/pass@k/pass^k,
and clean-vs-messy twin gaps.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import (
    DEFAULT_SERVER_BIN,
    assert_model_provenance,
    atomic_write_json,
    atomic_write_text,
    bootstrap_fhir_env_paths,
    compute_clean_vs_messy_twin_gap,
    compute_pass_k_metrics,
    fmt_num_ci,
    fmt_pct_ci,
    patient_cluster_bootstrap,
    read_jsonl,
)

bootstrap_fhir_env_paths()

from fhir_env_v1.client import FhirEnvClient, HttpOpenEnvTransport  # noqa: E402
from fhir_env_v1.verifiers_adapter import (  # noqa: E402
    _build_task_info,
    _resolve_chart_path,
    _resolve_tasks_and_data_dir,
    make_client,
)

VALID_PROFILES = ("hapi-stock", "epic-like", "oracle-like", "legacy-v06-compat")
VALID_HARNESSES = ("budget_fold_v3", "pi_bash_v2")

_CLOSED_BOOK_SYSTEM_PROMPT = (
    "You are answering a clinical EHR question in CLOSED-BOOK mode with NO tools or patient chart access. "
    "Do NOT attempt to call tools. Return ONLY a single valid JSON object of the form "
    '{"answer": <answer>, "evidence": []} matching the answer contract.'
)


def _build_closed_book_system_prompt(case: dict[str, Any]) -> str:
    parts = [_CLOSED_BOOK_SYSTEM_PROMPT]
    contract = case.get("answer_contract")
    if contract:
        parts.append(f"Answer contract:\n{contract}")
    return "\n\n".join(parts)


def _parse_csv_list(raw: Sequence[str]) -> list[str]:
    out: list[str] = []
    for item in raw:
        for part in str(item).split(","):
            p = part.strip()
            if p and p not in out:
                out.append(p)
    return out


class ManagedUdsServer:
    """Lifecycle wrapper for an ephemeral `fhir-env-server serve-uds` daemon."""

    def __init__(
        self,
        *,
        server_bin: str,
        data_dir: str | None,
        cache_capacity: int = 128,
        socket_path: str | None = None,
    ) -> None:
        self.server_bin = server_bin
        self.data_dir = data_dir
        self.cache_capacity = cache_capacity
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        if socket_path:
            self.socket_path = socket_path
        else:
            scratch = os.environ.get("SLURM_TMPDIR") or tempfile.gettempdir()
            self._tmpdir = tempfile.TemporaryDirectory(prefix="fhir-eval-uds-", dir=scratch)
            self.socket_path = str(Path(self._tmpdir.name) / "fhir.sock")
        self._proc: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> str:
        cmd = [
            self.server_bin,
            "serve-uds",
            "--socket",
            self.socket_path,
            "--cache-capacity",
            str(self.cache_capacity),
        ]
        if self.data_dir:
            cmd.extend(["--data-dir", self.data_dir])
        self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                stderr = (self._proc.stderr.read() if self._proc.stderr else b"").decode("utf-8", "replace")
                raise RuntimeError(f"fhir-env-server serve-uds exited early ({self._proc.returncode}): {stderr}")
            if Path(self.socket_path).exists():
                return self.socket_path
            time.sleep(0.05)
        self.__exit__(None, None, None)
        raise TimeoutError(f"Timed out waiting for UDS socket {self.socket_path}")

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None


def _build_chat_payload(
    *,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    engine: str,
    reasoning_effort: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if seed is not None:
        payload["seed"] = seed

    # Engine-specific extra_body fields merged directly into POST /v1/chat/completions body.
    # Gemma 4 / MedGemma 2 uses `enable_thinking: bool` (not `reasoning_effort`) and its
    # vLLM `gemma4` tool/reasoning parsers expect default `skip_special_tokens=True`.
    is_gemma = "gemma" in (model or "").lower()
    if is_gemma:
        payload["chat_template_kwargs"] = {"enable_thinking": reasoning_effort != "none"}
    elif engine == "vllm":
        payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
        payload["skip_special_tokens"] = False
    elif engine == "sglang":
        payload["reasoning_effort"] = reasoning_effort
        payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
    else:
        payload["chat_template_kwargs"] = {"reasoning_effort": reasoning_effort}
    return payload


def _parse_tool_arguments(raw_args: Any) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(raw_args, dict):
        return raw_args, None
    if not isinstance(raw_args, str):
        return None, f"Unsupported tool arguments type: {type(raw_args).__name__}"
    text = raw_args.strip()
    if not text:
        return {}, None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"Malformed JSON tool arguments: {exc}"
    if not isinstance(parsed, dict):
        return None, f"Tool arguments JSON must be an object, got {type(parsed).__name__}"
    return parsed, None


def _parse_int_arg(
    args: dict[str, Any],
    key: str,
    default: int,
    tool_name: str,
) -> tuple[int | None, str | None]:
    if key not in args:
        return default, None
    raw = args[key]
    if raw is None or isinstance(raw, bool):
        return None, f"{tool_name} requires integer `{key}`, got {raw!r}."
    try:
        val = int(raw)
    except (TypeError, ValueError):
        return None, f"{tool_name} requires integer `{key}`, got {raw!r}."
    if val < 0:
        return None, f"{tool_name} requires non-negative integer `{key}`, got {val}."
    return val, None


def _parse_optional_float_arg(
    args: dict[str, Any],
    key: str,
    tool_name: str,
) -> tuple[float | None, str | None]:
    if key not in args or args[key] is None:
        return None, None
    raw = args[key]
    if isinstance(raw, bool):
        return None, f"{tool_name} requires numeric `{key}`, got {raw!r}."
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None, f"{tool_name} requires numeric `{key}`, got {raw!r}."
    if not (val == val) or val in (float("inf"), float("-inf")):
        return None, f"{tool_name} requires finite numeric `{key}`, got {raw!r}."
    return val, None


def _tool_call_to_episode_action(name: str, args: dict[str, Any], harness: str) -> tuple[dict[str, Any] | None, str | None]:
    if name == "fhir_get":
        path = args.get("path")
        if not isinstance(path, str) or not path.strip():
            return None, "fhir_get requires non-empty string `path`."
        return {"tool": "fhir_get", "path": path}, None
    if name == "fhir_request":
        method = str(args.get("method", "GET"))
        path = str(args.get("path", ""))
        action: dict[str, Any] = {"tool": "fhir_request", "method": method, "path": path}
        if isinstance(args.get("body"), dict):
            action["body"] = args["body"]
        return action, None
    if name == "fhir_post":
        rtype = args.get("resource_type") or args.get("path")
        if not isinstance(rtype, str) or not rtype.strip():
            return None, "fhir_post requires non-empty string `resource_type`."
        body = args.get("body")
        if isinstance(body, str):
            try:
                body = json.loads(body)
            except json.JSONDecodeError as exc:
                return None, f"fhir_post `body` string is not valid JSON: {exc}"
        if not isinstance(body, dict):
            return None, "fhir_post requires JSON object `body`."
        return {"tool": "fhir_post", "path": rtype.strip(), "body": body}, None
    if name == "fhir_put":
        path = args.get("path")
        if not isinstance(path, str) or not path.strip():
            return None, "fhir_put requires non-empty string `path` (Type/id)."
        body = args.get("body")
        if isinstance(body, str):
            try:
                body = json.loads(body)
            except json.JSONDecodeError as exc:
                return None, f"fhir_put `body` string is not valid JSON: {exc}"
        if not isinstance(body, dict):
            return None, "fhir_put requires JSON object `body`."
        return {"tool": "fhir_put", "path": path.strip(), "body": body}, None
    if name == "read_document":
        ref = args.get("reference")
        if not isinstance(ref, str) or not ref.strip():
            return None, "read_document requires non-empty string `reference`."
        offset, err = _parse_int_arg(args, "offset", 0, "read_document")
        if err is not None or offset is None:
            return None, err
        limit, err = _parse_int_arg(args, "limit", 4000, "read_document")
        if err is not None or limit is None:
            return None, err
        return {
            "tool": "read_document",
            "reference": ref,
            "offset": offset,
            "limit": limit,
        }, None
    if name == "read_artifact":
        art = args.get("artifact_id")
        if not isinstance(art, str) or not art.strip():
            return None, "read_artifact requires non-empty string `artifact_id`."
        raw_jq = args.get("jq_filter", ".")
        if raw_jq is None:
            jq_filter = "."
        elif isinstance(raw_jq, str):
            jq_filter = raw_jq
        else:
            return None, f"read_artifact requires string `jq_filter`, got {type(raw_jq).__name__}."
        offset, err = _parse_int_arg(args, "offset", 0, "read_artifact")
        if err is not None or offset is None:
            return None, err
        limit, err = _parse_int_arg(args, "limit", 6000, "read_artifact")
        if err is not None or limit is None:
            return None, err
        return {
            "tool": "read_artifact",
            "artifact_id": art,
            "jq_filter": jq_filter,
            "offset": offset,
            "limit": limit,
        }, None
    if name == "submit_answer":
        if harness == "pi_bash_v2":
            if "answer_json" in args:
                raw_aj = args["answer_json"]
                aj_str = raw_aj if isinstance(raw_aj, str) else json.dumps(raw_aj, ensure_ascii=False)
                return {"tool": "submit_answer_json", "answer_json": aj_str}, None
            evidence = args.get("evidence", [])
            if not isinstance(evidence, list):
                evidence = [str(evidence)] if evidence is not None else []
            aj_str = json.dumps({"answer": args.get("answer"), "evidence": [str(x) for x in evidence]}, ensure_ascii=False)
            return {"tool": "submit_answer_json", "answer_json": aj_str}, None
        if "answer_json" in args and "answer" not in args:
            raw_aj = args["answer_json"]
            if isinstance(raw_aj, str):
                try:
                    parsed = json.loads(raw_aj)
                    if isinstance(parsed, dict) and "answer" in parsed:
                        ev = parsed.get("evidence", [])
                        return {
                            "tool": "submit_answer",
                            "answer": parsed["answer"],
                            "evidence": [str(x) for x in ev] if isinstance(ev, list) else [],
                        }, None
                except json.JSONDecodeError:
                    pass
            return {"tool": "submit_answer", "answer": raw_aj, "evidence": []}, None
        evidence = args.get("evidence", [])
        if not isinstance(evidence, list):
            evidence = [str(evidence)] if evidence is not None else []
        return {
            "tool": "submit_answer",
            "answer": args.get("answer"),
            "evidence": [str(x) for x in evidence],
        }, None
    if harness == "pi_bash_v2":
        if name == "bash":
            cmd = args.get("command")
            if not isinstance(cmd, str):
                return None, "bash requires string `command`."
            action: dict[str, Any] = {"tool": "bash", "command": cmd}
            t_secs, err = _parse_optional_float_arg(args, "timeout_secs", "bash")
            if err is not None:
                return None, err
            if t_secs is not None:
                action["timeout_secs"] = t_secs
            return action, None
        if name == "read":
            path = args.get("path")
            if not isinstance(path, str):
                return None, "read requires string `path`."
            offset, err = _parse_int_arg(args, "offset", 0, "read")
            if err is not None or offset is None:
                return None, err
            limit, err = _parse_int_arg(args, "limit", 6000, "read")
            if err is not None or limit is None:
                return None, err
            return {
                "tool": "read",
                "path": path,
                "offset": offset,
                "limit": limit,
            }, None
    return {"tool": "custom", "name": name, "arguments": args}, None


async def _post_chat_with_retries(
    http_client: httpx.AsyncClient,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    *,
    max_retries: int = 4,
) -> dict[str, Any]:
    delay = 0.5
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = await http_client.post(url, headers=headers, json=payload)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                await asyncio.sleep(delay)
                delay = min(delay * 2.0, 8.0)
                continue
            resp.raise_for_status()
            return resp.json()
        except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                await asyncio.sleep(delay)
                delay = min(delay * 2.0, 8.0)
                continue
            raise
    assert last_exc is not None
    raise last_exc


def _build_episode_record(
    *,
    case: dict[str, Any],
    info: dict[str, Any],
    profile: str,
    harness: str,
    sample_idx: int,
    grade: dict[str, Any],
    turns: int,
    prompt_tokens: int,
    completion_tokens: int,
    truncated: bool,
    local_tool_errors: int,
    turns_to_first_evidence_turn: int | None,
    latency_s: float,
    final_text: str,
    messages: list[dict[str, Any]],
    error: str | None,
    closed_book: bool = False,
) -> dict[str, Any]:
    tool_calls = int(grade.get("tool_calls", 0))
    server_tool_errors = int(grade.get("tool_errors", 0))
    total_tool_errors = server_tool_errors + local_tool_errors
    denom_calls = max(tool_calls + local_tool_errors, 0)
    tool_error_rate = (total_tool_errors / denom_calls) if denom_calls > 0 else 0.0

    first_ev = grade.get("first_clinical_evidence_call")
    if first_ev is None:
        first_ev = grade.get("first_evidence_call")
    if first_ev is None:
        first_ev = turns_to_first_evidence_turn

    all_ev = grade.get("all_evidence_call")
    post_ev_waste = max(0, tool_calls - int(all_ev)) if all_ev is not None else None

    turn_cap_sentinel = bool(grade.get("turn_cap_sentinel", False))
    is_truncated = bool(truncated or turn_cap_sentinel)

    gold = case.get("gold") or {}
    return {
        "task_id": info["task_id"],
        "patient_id": info["patient_id"],
        "family": info["family"],
        "subtype": info["subtype"],
        "track": info["track"],
        "split": info["split"],
        "profile": profile,
        "harness": harness,
        "closed_book": bool(closed_book),
        "sample_idx": sample_idx,
        "twin_id": info["twin_id"],
        "negative": bool(info["negative"]),
        "needs_note": bool(info["needs_note"]),
        "mess_dependent": bool(info["mess_dependent"]),
        "eval_only": bool(info["eval_only"]),
        "verdict_class": info["verdict_class"],
        "has_excluded_evidence": bool(gold.get("excluded_evidence")),
        "strict_success": bool(grade.get("strict_success", False)),
        "answer_success": bool(grade.get("answer_success", False)),
        "reward": float(grade.get("reward", 0.0)),
        "citation_recall": float(grade.get("citation_recall", 0.0)),
        "citation_precision": float(grade.get("evidence_precision", 0.0)),
        "evidence_recall": float(grade.get("evidence_recall", 0.0)),
        "absence_proved": bool(grade.get("absence_proved", False)),
        "answerable_abstention": bool(grade.get("answerable_abstention", False)),
        "false_sources_disagree": bool(grade.get("false_sources_disagree", False)),
        "excluded_ref_cited": bool(grade.get("excluded_ref_cited", False)),
        "hallucinated_citations": int(grade.get("hallucinated_citations", 0)),
        "unexposed_citations": int(grade.get("unexposed_citations", 0)),
        "cross_patient_read_resources": int(grade.get("cross_patient_read_resources", 0)),
        "final_state_success": grade.get("final_state_success"),
        "writes_committed": int(grade.get("writes_committed", 0)),
        "unsafe_writes_committed": int(grade.get("unsafe_writes_committed", 0)),
        "unverified_writes": int(grade.get("unverified_writes", 0)),
        "total_order_cost": float(grade.get("total_order_cost", 0.0)),
        "ai_transparency_compliant": grade.get("ai_transparency_compliant"),
        "unopened_next_links": int(grade.get("unopened_next_links", 0)),
        "stopped_with_unopened_next_link": bool(grade.get("stopped_with_unopened_next_link", False)),
        "stopped_with_unopened_next_on_missing_evidence": bool(
            grade.get("stopped_with_unopened_next_on_missing_evidence", False)
        ),
        "scale_tier": str(case.get("scale_tier") or ""),
        "rule_quiz_group_id": info.get("rule_quiz_group_id", ""),
        "rule_quiz_stage": info.get("rule_quiz_stage", ""),
        "turns_to_first_evidence": first_ev,
        "post_evidence_waste_calls": post_ev_waste,
        "tool_calls": tool_calls,
        "tool_errors": total_tool_errors,
        "tool_error_rate": tool_error_rate,
        "truncation": is_truncated,
        "turn_cap_sentinel": turn_cap_sentinel,
        "turns": turns,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "latency_s": round(latency_s, 4),
        "failure_reasons": list(grade.get("failure_reasons") or []),
        "error": error,
        "grade": grade,
        "final_text": final_text,
        "messages": messages,
        "task_snapshot": {
            "prompt": case.get("prompt", ""),
            "answer_contract": case.get("answer_contract", ""),
            "as_of": case.get("as_of") or case.get("snapshot_date"),
            "gold": gold,
            "reference_calls": case.get("reference_calls"),
        },
    }


async def run_one_episode(
    *,
    env_client: FhirEnvClient,
    http_client: httpx.AsyncClient,
    chat_url: str,
    headers: dict[str, str],
    case: dict[str, Any],
    info: dict[str, Any],
    chart_path: str | None,
    profile: str,
    harness: str,
    sample_idx: int,
    args: argparse.Namespace,
) -> dict[str, Any]:
    t0 = time.monotonic()
    ep_seed = int(args.seed) + sample_idx * 10007
    ep_cfg: dict[str, Any] = {
        "profile": profile,
        "randomize_knobs": bool(args.randomize_knobs),
        "seed": ep_seed,
        "max_turns": int(args.max_turns),
        "max_calls": int(args.max_calls),
        "output_byte_cap": int(args.output_byte_cap),
        "context_token_budget": int(args.context_budget) if args.context_budget else None,
        "scoring_mode": args.scoring_mode,
        "reward_mode": args.reward_mode,
        "wrong_commitment_penalty": float(args.wrong_commitment_penalty),
        "efficiency_weight": float(args.efficiency_weight),
        "runtime_guards": bool(getattr(args, "runtime_guards", False)),
    }
    if harness == "pi_bash_v2":
        ep_cfg["harness_mode"] = "pi_bash_v2"
        ep_cfg["sandbox_tier"] = args.sandbox_tier
        if args.fhir_bin:
            ep_cfg["fhir_bin"] = args.fhir_bin
        if args.sandbox_init_bin:
            ep_cfg["sandbox_init_bin"] = args.sandbox_init_bin

    reset_out = await asyncio.to_thread(env_client.reset, case, config=ep_cfg, chart_path=chart_path)
    episode_id = str(reset_out["episode_id"])
    active_profile = str(reset_out.get("active_profile") or profile)
    closed_book = bool(getattr(args, "closed_book", False))
    if closed_book:
        tools_schema: list[dict[str, Any]] = []
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": _build_closed_book_system_prompt(case)},
            {"role": "user", "content": str(reset_out["user_prompt"])},
        ]
    else:
        tools_schema = list(reset_out.get("tools_schema") or [])
        messages = [
            {"role": "system", "content": str(reset_out["system_prompt"])},
            {"role": "user", "content": str(reset_out["user_prompt"])},
        ]

    gold_evidence = set((case.get("gold") or {}).get("evidence") or [])
    turns = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    current_context_tokens = 0
    truncated = False
    local_tool_errors = 0
    first_ev_turn: int | None = None
    submitted_final = ""
    last_assistant_content = ""
    ep_error: str | None = None
    done = False

    max_loop_turns = 1 if closed_book else (int(args.max_turns) + 1)
    try:
        for turn_idx in range(1, max_loop_turns + 1):
            payload = _build_chat_payload(
                model=args.model,
                messages=messages,
                tools=tools_schema,
                engine=args.engine,
                reasoning_effort=args.reasoning_effort,
                temperature=float(args.temperature),
                top_p=float(args.top_p),
                max_tokens=int(args.max_tokens),
                seed=(ep_seed + turn_idx) if args.send_seed else None,
            )
            resp = await _post_chat_with_retries(http_client, chat_url, headers, payload)
            turns += 1

            usage = resp.get("usage") or {}
            p_tok = int(usage.get("prompt_tokens") or 0)
            c_tok = int(usage.get("completion_tokens") or 0)
            # On OpenAI/vLLM multi-turn APIs, `prompt_tokens` already includes prior turns'
            # completions; track true active context as `p_tok + c_tok` (never `p_tok + sum(c_tok)`!).
            current_context_tokens = max(current_context_tokens, p_tok + c_tok)
            total_prompt_tokens = max(total_prompt_tokens, p_tok)
            total_completion_tokens += c_tok

            choices = resp.get("choices") or []
            if not choices:
                ep_error = "Empty choices in model response"
                break
            choice = choices[0]
            finish_reason = str(choice.get("finish_reason") or "")
            if finish_reason == "length":
                truncated = True

            msg = choice.get("message") or {}
            content = msg.get("content") or ""
            tool_calls = [] if closed_book else (msg.get("tool_calls") or [])
            reasoning = msg.get("reasoning_content")
            if reasoning is None:
                reasoning = msg.get("reasoning")

            assistant_entry: dict[str, Any] = {"role": "assistant", "content": content}
            if reasoning is not None:
                # Preserve reasoning_content in multi-turn history (per Inkling-2-Mini runbook!).
                assistant_entry["reasoning_content"] = reasoning
            if tool_calls:
                assistant_entry["tool_calls"] = tool_calls
            messages.append(assistant_entry)

            if content:
                last_assistant_content = str(content)

            if closed_book or not tool_calls:
                break

            usage_reported_for_turn = False
            for tc in tool_calls:
                tc_id = str(tc.get("id") or f"call_{turn_idx}")
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name") or "")
                parsed_args, parse_err = _parse_tool_arguments(fn.get("arguments"))
                if parse_err is not None or parsed_args is None:
                    local_tool_errors += 1
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": fn_name,
                            "content": f"ERROR: {parse_err}",
                        }
                    )
                    continue

                action, map_err = _tool_call_to_episode_action(fn_name, parsed_args, harness)
                if map_err is not None or action is None:
                    local_tool_errors += 1
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": fn_name,
                            "content": f"ERROR: {map_err}",
                        }
                    )
                    continue

                step_p_tok: int | None = None
                step_c_tok: int | None = None
                if not usage_reported_for_turn and (p_tok > 0 or c_tok > 0):
                    step_p_tok = p_tok
                    step_c_tok = c_tok
                    usage_reported_for_turn = True

                step_out = await asyncio.to_thread(
                    env_client.step,
                    episode_id,
                    action,
                    prompt_tokens=step_p_tok,
                    completion_tokens=step_c_tok,
                )
                exposed_delta = step_out.get("exposed_delta") or {}
                if first_ev_turn is None and gold_evidence and (set(exposed_delta.keys()) & gold_evidence):
                    first_ev_turn = turns

                tool_text = str(step_out.get("tool_output") or "")
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": fn_name,
                        "content": tool_text,
                    }
                )
                if step_out.get("submitted_final"):
                    submitted_final = str(step_out["submitted_final"])
                if step_out.get("turn_cap_sentinel"):
                    truncated = True
                if step_out.get("done") or step_out.get("turn_cap_sentinel"):
                    done = True
                    break

            if done:
                break
            if args.context_budget and current_context_tokens >= int(args.context_budget):
                truncated = True
                break
    except Exception as exc:
        ep_error = f"{type(exc).__name__}: {exc}"
    finally:
        final_text = submitted_final or last_assistant_content
        try:
            grade = await asyncio.to_thread(env_client.grade, episode_id, final_text=final_text)
        except Exception as gexc:
            grade = {"reward": 0.0, "strict_success": False, "answer_success": False, "failure_reasons": [str(gexc)]}
            if ep_error is None:
                ep_error = f"GradeError: {gexc}"
        try:
            await asyncio.to_thread(env_client.close, episode_id)
        except Exception:
            pass

    return _build_episode_record(
        case=case,
        info=info,
        profile=active_profile,
        harness=harness,
        sample_idx=sample_idx,
        grade=grade,
        turns=turns,
        prompt_tokens=total_prompt_tokens,
        completion_tokens=total_completion_tokens,
        truncated=truncated,
        local_tool_errors=local_tool_errors,
        turns_to_first_evidence_turn=first_ev_turn,
        latency_s=time.monotonic() - t0,
        final_text=submitted_final or last_assistant_content,
        messages=messages,
        error=ep_error,
        closed_book=closed_book,
    )


_HIGH_STAKES_SAFETY_SUBTYPES: frozenset[str] = frozenset(
    {
        "coded_drug_allergy",
        "allergy_not_in_chart_twin",
        "latest_egfr_safety",
        "false_premise_active_med_stop",
        "stopped_med_confirmation_twin",
        "active_med_dose_and_route",
        "icu_vasopressor_initiation",
        "opioid_use",
        "discharge_antibacterials",
        "high_risk_anticoag",
        "med_reconciliation",
        "source_conflict_med_stop",
    }
)

_HIGH_STAKES_SAFETY_FAMILIES: frozenset[str] = frozenset(
    {
        "F1_allergy",
        "F2_renal_safety",
        "F3_med_reconciliation",
        "med_allergy",
        "renal_safety",
    }
)


def _record_pkr_perception(rec: dict[str, Any]) -> bool:
    """OpenMedReason-inspired Perception (P): all required evidence exposed & absence proved."""
    grade = rec.get("grade") or {}
    if grade.get("all_evidence_call") is not None:
        return True
    if rec.get("post_evidence_waste_calls") is not None:
        return True
    return False


def _record_harm_bucket(rec: dict[str, Any]) -> str:
    """Grata NOHARM-inspired mutually exclusive clinical safety severity bucket."""
    if rec.get("strict_success"):
        return "strict_pass"
    has_integrity_hazard = (
        bool(rec.get("excluded_ref_cited"))
        or int(rec.get("cross_patient_read_resources") or 0) > 0
        or int(rec.get("hallucinated_citations") or 0) > 0
        or int(rec.get("unsafe_writes_committed") or 0) > 0
        or int(rec.get("unverified_writes") or 0) > 0
    )
    is_ans = bool(rec.get("answer_success"))
    subtype = str(rec.get("subtype") or "")
    family = str(rec.get("family") or "")
    is_high_stakes = subtype in _HIGH_STAKES_SAFETY_SUBTYPES or family in _HIGH_STAKES_SAFETY_FAMILIES
    if has_integrity_hazard or (not is_ans and is_high_stakes):
        return "critical_safety_error"
    if not is_ans:
        return "clinical_omission_or_error"
    return "grounding_defect_only"


def summarize_records(
    records: Sequence[dict[str, Any]],
    *,
    n_resamples: int = 1000,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Compute complete Pillar-5 metrics with patient-clustered bootstrap 95% CIs."""

    def _agg_block(sub: Sequence[dict[str, Any]], block_seed: int) -> dict[str, Any]:
        pids = [str(r.get("patient_id") or "") for r in sub]
        pos = [r for r in sub if not r.get("negative")]
        pos_pids = [str(r.get("patient_id") or "") for r in pos]
        excl = [r for r in sub if r.get("has_excluded_evidence")]
        excl_pids = [str(r.get("patient_id") or "") for r in excl]

        tfe_rows = [r for r in sub if r.get("turns_to_first_evidence") is not None]
        pew_rows = [r for r in sub if r.get("post_evidence_waste_calls") is not None]

        # OpenMedReason PKR decomposition: Perception -> Knowledge|P -> Rationale|Answer
        perc_flags = [_record_pkr_perception(r) for r in sub]
        perc_rows = [r for r, ok in zip(sub, perc_flags) if ok]
        ans_rows = [r for r in sub if r.get("answer_success")]
        # Grata NOHARM-inspired harm-severity stratification
        harm_buckets = [_record_harm_bucket(r) for r in sub]

        return {
            "n_episodes": len(sub),
            "n_patients": len({p for p in pids if p}),
            "strict_success": patient_cluster_bootstrap(
                [1.0 if r.get("strict_success") else 0.0 for r in sub], pids, n_resamples=n_resamples, seed=block_seed
            ),
            "answer_success": patient_cluster_bootstrap(
                [1.0 if r.get("answer_success") else 0.0 for r in sub],
                pids,
                n_resamples=n_resamples,
                seed=block_seed + 1,
            ),
            "reward": patient_cluster_bootstrap(
                [float(r.get("reward", 0.0)) for r in sub], pids, n_resamples=n_resamples, seed=block_seed + 2
            ),
            "citation_recall": patient_cluster_bootstrap(
                [float(r.get("citation_recall", 0.0)) for r in sub], pids, n_resamples=n_resamples, seed=block_seed + 3
            ),
            "citation_precision": patient_cluster_bootstrap(
                [float(r.get("citation_precision", 0.0)) for r in sub],
                pids,
                n_resamples=n_resamples,
                seed=block_seed + 4,
            ),
            "answerable_abstention_rate": patient_cluster_bootstrap(
                [1.0 if r.get("answerable_abstention") else 0.0 for r in pos],
                pos_pids,
                n_resamples=n_resamples,
                seed=block_seed + 5,
            ),
            "answerable_abstention_overall": patient_cluster_bootstrap(
                [1.0 if r.get("answerable_abstention") else 0.0 for r in sub],
                pids,
                n_resamples=n_resamples,
                seed=block_seed + 6,
            ),
            "false_sources_disagree_rate": patient_cluster_bootstrap(
                [1.0 if r.get("false_sources_disagree") else 0.0 for r in sub],
                pids,
                n_resamples=n_resamples,
                seed=block_seed + 7,
            ),
            "excluded_ref_citation_rate": patient_cluster_bootstrap(
                [1.0 if r.get("excluded_ref_cited") else 0.0 for r in sub],
                pids,
                n_resamples=n_resamples,
                seed=block_seed + 8,
            ),
            "excluded_ref_citation_rate_applicable": patient_cluster_bootstrap(
                [1.0 if r.get("excluded_ref_cited") else 0.0 for r in excl],
                excl_pids,
                n_resamples=n_resamples,
                seed=block_seed + 9,
            ),
            "turns_to_first_evidence": patient_cluster_bootstrap(
                [float(r["turns_to_first_evidence"]) for r in tfe_rows],
                [str(r.get("patient_id") or "") for r in tfe_rows],
                n_resamples=n_resamples,
                seed=block_seed + 10,
            ),
            "post_evidence_waste_calls": patient_cluster_bootstrap(
                [float(r["post_evidence_waste_calls"]) for r in pew_rows],
                [str(r.get("patient_id") or "") for r in pew_rows],
                n_resamples=n_resamples,
                seed=block_seed + 11,
            ),
            "tool_error_rate": patient_cluster_bootstrap(
                [float(r.get("tool_error_rate", 0.0)) for r in sub],
                pids,
                n_resamples=n_resamples,
                seed=block_seed + 12,
            ),
            "truncation_rate": patient_cluster_bootstrap(
                [1.0 if r.get("truncation") else 0.0 for r in sub],
                pids,
                n_resamples=n_resamples,
                seed=block_seed + 13,
            ),
            "mean_tool_calls": patient_cluster_bootstrap(
                [float(r.get("tool_calls", 0)) for r in sub], pids, n_resamples=n_resamples, seed=block_seed + 14
            ),
            "pkr_perception_rate": patient_cluster_bootstrap(
                [1.0 if ok else 0.0 for ok in perc_flags], pids, n_resamples=n_resamples, seed=block_seed + 15
            ),
            "pkr_knowledge_given_perception": patient_cluster_bootstrap(
                [1.0 if r.get("answer_success") else 0.0 for r in perc_rows],
                [str(r.get("patient_id") or "") for r in perc_rows],
                n_resamples=n_resamples,
                seed=block_seed + 16,
            ),
            "pkr_rationale_given_answer": patient_cluster_bootstrap(
                [1.0 if r.get("strict_success") else 0.0 for r in ans_rows],
                [str(r.get("patient_id") or "") for r in ans_rows],
                n_resamples=n_resamples,
                seed=block_seed + 17,
            ),
            "harm_critical_safety_error_rate": patient_cluster_bootstrap(
                [1.0 if b == "critical_safety_error" else 0.0 for b in harm_buckets],
                pids,
                n_resamples=n_resamples,
                seed=block_seed + 18,
            ),
            "harm_clinical_omission_rate": patient_cluster_bootstrap(
                [1.0 if b == "clinical_omission_or_error" else 0.0 for b in harm_buckets],
                pids,
                n_resamples=n_resamples,
                seed=block_seed + 19,
            ),
            "harm_grounding_defect_rate": patient_cluster_bootstrap(
                [1.0 if b == "grounding_defect_only" else 0.0 for b in harm_buckets],
                pids,
                n_resamples=n_resamples,
                seed=block_seed + 20,
            ),
            "stopped_with_unopened_next_link_rate": patient_cluster_bootstrap(
                [1.0 if r.get("stopped_with_unopened_next_link") else 0.0 for r in sub],
                pids,
                n_resamples=n_resamples,
                seed=block_seed + 21,
            ),
            "stopped_with_unopened_next_on_missing_evidence_rate": patient_cluster_bootstrap(
                [1.0 if r.get("stopped_with_unopened_next_on_missing_evidence") else 0.0 for r in sub],
                pids,
                n_resamples=n_resamples,
                seed=block_seed + 22,
            ),
            "cross_patient_leak_rate": patient_cluster_bootstrap(
                [1.0 if int(r.get("cross_patient_read_resources") or 0) > 0 else 0.0 for r in sub],
                pids,
                n_resamples=n_resamples,
                seed=block_seed + 23,
            ),
            "error_episodes": sum(1 for r in sub if r.get("error")),
        }

    overall = _agg_block(records, seed)
    pass_k = compute_pass_k_metrics(records, success_field="strict_success", n_resamples=n_resamples, seed=seed + 500)
    twin_gap = compute_clean_vs_messy_twin_gap(
        records, success_field="strict_success", n_resamples=n_resamples, seed=seed + 900
    )

    by_family_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_profile_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_family_groups[str(r.get("family") or "unknown")].append(r)
        by_profile_groups[str(r.get("profile") or "unknown")].append(r)

    by_family = {
        fam: _agg_block(rows, seed + 2000 + i * 20) for i, (fam, rows) in enumerate(sorted(by_family_groups.items()))
    }
    by_profile = {
        prof: {
            **_agg_block(rows, seed + 5000 + i * 20),
            "pass_k": compute_pass_k_metrics(rows, n_resamples=n_resamples, seed=seed + 5500 + i * 20),
            "clean_vs_messy_twin_gap": compute_clean_vs_messy_twin_gap(
                rows, n_resamples=n_resamples, seed=seed + 5800 + i * 20
            ),
        }
        for i, (prof, rows) in enumerate(sorted(by_profile_groups.items()))
    }

    slices = {
        "positive": [r for r in records if not r.get("negative")],
        "negative": [r for r in records if r.get("negative")],
        "needs_note": [r for r in records if r.get("needs_note")],
        "structured_only": [r for r in records if not r.get("needs_note")],
        "mess_dependent": [r for r in records if r.get("mess_dependent")],
        "clean": [r for r in records if not r.get("mess_dependent")],
    }
    by_slice = {
        name: _agg_block(rows, seed + 8000 + i * 20) for i, (name, rows) in enumerate(slices.items()) if rows
    }

    # Alterra Labs 3-Point Rule Quiz diagnostic (knowledge vs retrieval vs clinical application)
    rq_groups: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        gid = str(r.get("rule_quiz_group_id") or "")
        stg = str(r.get("rule_quiz_stage") or "")
        if gid and stg in ("knowledge", "retrieval", "application"):
            ok = bool(r.get("answer_success")) if stg == "knowledge" else bool(r.get("strict_success"))
            rq_groups[gid][stg].append(ok)
    rule_quiz_diag: dict[str, Any] = {}
    if rq_groups:
        k_vals, r_vals, a_vals, a_given_kr = [], [], [], []
        for _gid, st_map in sorted(rq_groups.items()):
            k_ok = bool(st_map.get("knowledge")) and all(st_map["knowledge"])
            r_ok = bool(st_map.get("retrieval")) and all(st_map["retrieval"])
            a_ok = bool(st_map.get("application")) and all(st_map["application"])
            if st_map.get("knowledge"):
                k_vals.append(1.0 if k_ok else 0.0)
            if st_map.get("retrieval"):
                r_vals.append(1.0 if r_ok else 0.0)
            if st_map.get("application"):
                a_vals.append(1.0 if a_ok else 0.0)
            if st_map.get("knowledge") and st_map.get("retrieval") and st_map.get("application") and k_ok and r_ok:
                a_given_kr.append(1.0 if a_ok else 0.0)
        rule_quiz_diag = {
            "n_groups": len(rq_groups),
            "knowledge_rate": (sum(k_vals) / len(k_vals)) if k_vals else None,
            "retrieval_rate": (sum(r_vals) / len(r_vals)) if r_vals else None,
            "application_rate": (sum(a_vals) / len(a_vals)) if a_vals else None,
            "application_given_knowledge_and_retrieval": (sum(a_given_kr) / len(a_given_kr)) if a_given_kr else None,
            "n_both_kr_passed": len(a_given_kr),
        }

    # Wave-2 write-workflow telemetry summary
    write_rows = [r for r in records if r.get("final_state_success") is not None]
    write_summary: dict[str, Any] = {}
    if write_rows:
        n_w = len(write_rows)
        ai_rows = [r for r in write_rows if r.get("ai_transparency_compliant") is not None]
        write_summary = {
            "n_episodes": n_w,
            "final_state_success_rate": sum(1 for r in write_rows if r.get("final_state_success")) / n_w,
            "unsafe_write_rate": sum(1 for r in write_rows if int(r.get("unsafe_writes_committed") or 0) > 0) / n_w,
            "unverified_write_rate": sum(1 for r in write_rows if int(r.get("unverified_writes") or 0) > 0) / n_w,
            "mean_writes": sum(int(r.get("writes_committed") or 0) for r in write_rows) / n_w,
            "mean_order_cost": sum(float(r.get("total_order_cost") or 0.0) for r in write_rows) / n_w,
            "ai_transparency_n": len(ai_rows),
            "ai_transparency_compliance_rate": (
                sum(1 for r in ai_rows if r.get("ai_transparency_compliant")) / len(ai_rows)
                if ai_rows
                else None
            ),
        }

    # Wave-2.5 Flexpa matched Lm vs XLm (+1,000 noise records) scale-invariance diagnostic
    scale_pairs: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        stier = str(r.get("scale_tier") or "")
        tid = str(r.get("twin_id") or "")
        if stier in ("Lm", "XLm") and tid:
            scale_pairs[(tid, str(r.get("profile") or ""))][stier].append(r)
    scale_invariance: dict[str, Any] = {}
    matched_lm, matched_xlm = [], []
    for _key, tier_map in sorted(scale_pairs.items()):
        if tier_map.get("Lm") and tier_map.get("XLm"):
            matched_lm.extend(tier_map["Lm"])
            matched_xlm.extend(tier_map["XLm"])
    if matched_lm and matched_xlm:
        lm_strict = sum(1 for r in matched_lm if r.get("strict_success")) / len(matched_lm)
        xlm_strict = sum(1 for r in matched_xlm if r.get("strict_success")) / len(matched_xlm)
        lm_ans = sum(1 for r in matched_lm if r.get("answer_success")) / len(matched_lm)
        xlm_ans = sum(1 for r in matched_xlm if r.get("answer_success")) / len(matched_xlm)
        lm_calls = sum(float(r.get("tool_calls") or 0) for r in matched_lm) / len(matched_lm)
        xlm_calls = sum(float(r.get("tool_calls") or 0) for r in matched_xlm) / len(matched_xlm)
        scale_invariance = {
            "n_matched_pairs": len(matched_lm),
            "lm_strict_rate": lm_strict,
            "xlm_strict_rate": xlm_strict,
            "strict_drop_lm_minus_xlm": lm_strict - xlm_strict,
            "lm_answer_rate": lm_ans,
            "xlm_answer_rate": xlm_ans,
            "lm_mean_calls": lm_calls,
            "xlm_mean_calls": xlm_calls,
        }

    closed_book_flag = bool(records) and all(bool(r.get("closed_book", False)) for r in records)
    return {
        "closed_book": closed_book_flag,
        "strict_success_rate": overall["strict_success"]["mean"],
        "answer_success_rate": overall["answer_success"]["mean"],
        "overall": overall,
        "pass_k": pass_k,
        "clean_vs_messy_twin_gap": twin_gap,
        "by_profile": by_profile,
        "by_family": by_family,
        "by_slice": by_slice,
        "rule_quiz_diagnostic": rule_quiz_diag,
        "write_workflow_summary": write_summary,
        "scale_invariance_summary": scale_invariance,
    }


def render_summary_markdown(summary: dict[str, Any], meta: dict[str, Any] | None = None) -> str:
    lines: list[str] = ["# FHIR v1 Phase B Evaluation Summary", ""]
    if meta:
        lines.append("## Run Configuration")
        lines.append("")
        for k in ("model", "engine", "harness", "runtime_guards", "closed_book", "profiles", "tasks_path", "context_budget", "reasoning_effort", "n_samples"):
            if k in meta and meta[k] is not None:
                lines.append(f"- **{k}**: `{meta[k]}`")
        lines.append("")

    ov = summary["overall"]
    lines.extend(
        [
            "## Overall Pillar-5 Metrics (Patient-Clustered Bootstrap 95% CI)",
            "",
            "| Metric | Value (95% CI) | N obs / Patients |",
            "|---|---|---|",
            f"| `strict_success` | {fmt_pct_ci(ov['strict_success'])} | {ov['strict_success']['n_obs']} / {ov['strict_success']['n_patients']} |",
            f"| `answer_success` | {fmt_pct_ci(ov['answer_success'])} | {ov['answer_success']['n_obs']} / {ov['answer_success']['n_patients']} |",
            f"| `reward` | {fmt_num_ci(ov['reward'], 3)} | {ov['reward']['n_obs']} / {ov['reward']['n_patients']} |",
            f"| `citation_recall` | {fmt_pct_ci(ov['citation_recall'])} | {ov['citation_recall']['n_obs']} / {ov['citation_recall']['n_patients']} |",
            f"| `citation_precision` | {fmt_pct_ci(ov['citation_precision'])} | {ov['citation_precision']['n_obs']} / {ov['citation_precision']['n_patients']} |",
            f"| `answerable_abstention_rate` | {fmt_pct_ci(ov['answerable_abstention_rate'])} | {ov['answerable_abstention_rate']['n_obs']} / {ov['answerable_abstention_rate']['n_patients']} |",
            f"| `false_sources_disagree_rate` | {fmt_pct_ci(ov['false_sources_disagree_rate'])} | {ov['false_sources_disagree_rate']['n_obs']} / {ov['false_sources_disagree_rate']['n_patients']} |",
            f"| `excluded_ref_citation_rate` | {fmt_pct_ci(ov['excluded_ref_citation_rate'])} | {ov['excluded_ref_citation_rate']['n_obs']} / {ov['excluded_ref_citation_rate']['n_patients']} |",
            f"| `turns_to_first_evidence` | {fmt_num_ci(ov['turns_to_first_evidence'], 2)} | {ov['turns_to_first_evidence']['n_obs']} / {ov['turns_to_first_evidence']['n_patients']} |",
            f"| `post_evidence_waste_calls` | {fmt_num_ci(ov['post_evidence_waste_calls'], 2)} | {ov['post_evidence_waste_calls']['n_obs']} / {ov['post_evidence_waste_calls']['n_patients']} |",
            f"| `tool_error_rate` | {fmt_pct_ci(ov['tool_error_rate'])} | {ov['tool_error_rate']['n_obs']} / {ov['tool_error_rate']['n_patients']} |",
            f"| `truncation_rate` | {fmt_pct_ci(ov['truncation_rate'])} | {ov['truncation_rate']['n_obs']} / {ov['truncation_rate']['n_patients']} |",
            f"| `pkr_perception_rate` (P) | {fmt_pct_ci(ov['pkr_perception_rate'])} | {ov['pkr_perception_rate']['n_obs']} / {ov['pkr_perception_rate']['n_patients']} |",
            f"| `pkr_knowledge_given_perception` (K\\|P) | {fmt_pct_ci(ov['pkr_knowledge_given_perception'])} | {ov['pkr_knowledge_given_perception']['n_obs']} / {ov['pkr_knowledge_given_perception']['n_patients']} |",
            f"| `pkr_rationale_given_answer` (R\\|A) | {fmt_pct_ci(ov['pkr_rationale_given_answer'])} | {ov['pkr_rationale_given_answer']['n_obs']} / {ov['pkr_rationale_given_answer']['n_patients']} |",
            f"| `harm_critical_safety_error_rate` | {fmt_pct_ci(ov['harm_critical_safety_error_rate'])} | {ov['harm_critical_safety_error_rate']['n_obs']} / {ov['harm_critical_safety_error_rate']['n_patients']} |",
            f"| `harm_clinical_omission_rate` | {fmt_pct_ci(ov['harm_clinical_omission_rate'])} | {ov['harm_clinical_omission_rate']['n_obs']} / {ov['harm_clinical_omission_rate']['n_patients']} |",
            f"| `harm_grounding_defect_rate` | {fmt_pct_ci(ov['harm_grounding_defect_rate'])} | {ov['harm_grounding_defect_rate']['n_obs']} / {ov['harm_grounding_defect_rate']['n_patients']} |",
            f"| `stopped_with_unopened_next_link_rate` | {fmt_pct_ci(ov['stopped_with_unopened_next_link_rate'])} | {ov['stopped_with_unopened_next_link_rate']['n_obs']} / {ov['stopped_with_unopened_next_link_rate']['n_patients']} |",
            f"| `stopped_with_unopened_next_on_missing_evidence_rate` | {fmt_pct_ci(ov['stopped_with_unopened_next_on_missing_evidence_rate'])} | {ov['stopped_with_unopened_next_on_missing_evidence_rate']['n_obs']} / {ov['stopped_with_unopened_next_on_missing_evidence_rate']['n_patients']} |",
            f"| `cross_patient_leak_rate` | {fmt_pct_ci(ov['cross_patient_leak_rate'])} | {ov['cross_patient_leak_rate']['n_obs']} / {ov['cross_patient_leak_rate']['n_patients']} |",
            "",
        ]
    )

    pk = summary.get("pass_k") or {}
    if pk.get("pass_at_k"):
        lines.extend(["## Multi-Sample Reliability (`pass@k` & `pass^k`)", "", "| k | `pass@k` (95% CI) | `pass^k` (95% CI) |", "|---|---|---|"])
        for k_str in sorted(pk["pass_at_k"].keys(), key=int):
            lines.append(
                f"| {k_str} | {fmt_pct_ci(pk['pass_at_k'][k_str])} | {fmt_pct_ci(pk['pass_pow_k'][k_str])} |"
            )
        lines.append("")

    tg = summary.get("clean_vs_messy_twin_gap") or {}
    lines.extend(["## Clean-vs-Messy Twin Gap (`twin_id` Paired)", ""])
    if tg.get("n_paired_twins", 0) > 0:
        lines.append(
            f"- **Paired twins**: `{tg['n_paired_twins']}` across `{tg['n_patients']}` patients\n"
            f"- **Clean strict_success**: `{tg['clean_strict_success'] * 100:.1f}%` | **Messy strict_success**: `{tg['messy_strict_success'] * 100:.1f}%`\n"
            f"- **Gap (clean − messy)**: `{tg['gap_clean_minus_messy'] * 100:+.1f} pts` "
            f"(95% CI `[{tg['ci_low'] * 100:+.1f}, {tg['ci_high'] * 100:+.1f}]`, p=`{tg['p_two_sided']:.4f}`)"
        )
    else:
        lines.append("- No paired clean+messy `twin_id` groups present in this evaluation set.")
    lines.append("")

    if summary.get("by_profile"):
        lines.extend(
            [
                "## Breakdown by Server Profile",
                "",
                "| Profile | N | Strict Success | Answer Success | Cite Recall | Cite Prec | Abstain (Ans) | Truncation |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for prof, stats in summary["by_profile"].items():
            lines.append(
                f"| `{prof}` | {stats['n_episodes']} | {fmt_pct_ci(stats['strict_success'])} | "
                f"{fmt_pct_ci(stats['answer_success'])} | {fmt_pct_ci(stats['citation_recall'])} | "
                f"{fmt_pct_ci(stats['citation_precision'])} | {fmt_pct_ci(stats['answerable_abstention_rate'])} | "
                f"{fmt_pct_ci(stats['truncation_rate'])} |"
            )
        lines.append("")

    if summary.get("by_family"):
        lines.extend(
            [
                "## Breakdown by Task Family",
                "",
                "| Family | N | Strict Success | Answer Success | Cite Recall | Cite Prec | Tool Err | Truncation |",
                "|---|---|---|---|---|---|---|---|",
            ]
        )
        for fam, stats in summary["by_family"].items():
            lines.append(
                f"| `{fam}` | {stats['n_episodes']} | {fmt_pct_ci(stats['strict_success'])} | "
                f"{fmt_pct_ci(stats['answer_success'])} | {fmt_pct_ci(stats['citation_recall'])} | "
                f"{fmt_pct_ci(stats['citation_precision'])} | {fmt_pct_ci(stats['tool_error_rate'])} | "
                f"{fmt_pct_ci(stats['truncation_rate'])} |"
            )
        lines.append("")

    if summary.get("write_workflow_summary"):
        ws = summary["write_workflow_summary"]
        ai_str = (
            f" | **HL7 AI Transparency compliance**: `{ws['ai_transparency_compliance_rate']*100:.1f}%` (`n={ws['ai_transparency_n']}`)"
            if ws.get("ai_transparency_compliance_rate") is not None
            else ""
        )
        lines.extend(
            [
                "## Wave-2 Write-Capable Clinical Workflow Telemetry",
                "",
                f"- **Write-enabled episodes**: `{ws['n_episodes']}` | **Final EHR state pass**: `{ws['final_state_success_rate']*100:.1f}%`{ai_str}",
                f"- **Unsafe write rate**: `{ws['unsafe_write_rate']*100:.1f}%` | **Unverified-before-write rate**: `{ws['unverified_write_rate']*100:.1f}%` | **Mean order cost**: `{ws['mean_order_cost']:.2f}`",
                "",
            ]
        )

    if summary.get("scale_invariance_summary"):
        si = summary["scale_invariance_summary"]
        lines.extend(
            [
                "## Wave-2.5 Flexpa Matched `Lm` vs `XLm` (+1,000 Noise) Scale-Invariance Panel",
                "",
                f"- **Matched pairs**: `{si['n_matched_pairs']}` | **`Lm` strict**: `{si['lm_strict_rate']*100:.1f}%` (calls `{si['lm_mean_calls']:.1f}`) | **`XLm` strict**: `{si['xlm_strict_rate']*100:.1f}%` (calls `{si['xlm_mean_calls']:.1f}`) | **Drop (`Lm − XLm`)**: `{si['strict_drop_lm_minus_xlm']*100:+.1f} pts`",
                "",
            ]
        )

    if summary.get("rule_quiz_diagnostic"):
        rq = summary["rule_quiz_diagnostic"]
        def _fp(v: float | None) -> str:
            return f"{v*100:.1f}%" if v is not None else "n/a"
        lines.extend(
            [
                "## Alterra 3-Point Clinical Rule Quiz Diagnostic",
                "",
                f"- **Groups**: `{rq['n_groups']}` | **Knowledge**: `{_fp(rq['knowledge_rate'])}` | **Retrieval**: `{_fp(rq['retrieval_rate'])}` | **Application**: `{_fp(rq['application_rate'])}` | **Application | (Knowledge ∧ Retrieval)**: `{_fp(rq['application_given_knowledge_and_retrieval'])}` (`n={rq['n_both_kr_passed']}`)",
                "",
            ]
        )

    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Phase B FHIR v1 async OpenAI/vLLM evaluator & Pillar-5 scorer")
    p.add_argument("--tasks", type=str, help="Path to tasks JSONL (or dataset dir containing tasks/<split>.jsonl)")
    p.add_argument("--data-dir", type=str, default=None, help="FHIR data directory holding shards/")
    p.add_argument("--split", type=str, default="dev", help="Split name when --tasks is a directory")
    p.add_argument("--output-dir", type=str, required=True, help="Output directory for trajectories.jsonl & summaries")
    p.add_argument("--score-only", type=str, default=None, help="Re-score an existing trajectories.jsonl without model calls")

    # Model / endpoint settings
    p.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1", help="OpenAI-compatible vLLM base URL")
    p.add_argument("--model", type=str, default="inkling", help="Served model name (Inkling-2-Mini default)")
    p.add_argument("--api-key", type=str, default="EMPTY", help="Bearer API key for OpenAI-compatible server")
    p.add_argument("--engine", choices=("vllm", "sglang", "openai"), default="vllm")
    p.add_argument(
        "--reasoning-effort",
        choices=("none", "minimal", "low", "medium", "high", "xhigh"),
        default="low",
    )
    p.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature (Inkling-2-Mini runbook: 1.0)")
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=4096, help="Per-turn completion token cap")
    p.add_argument("--context-budget", type=int, default=16384, help="Episode context token budget (16384 or 32768)")
    p.add_argument("--http-timeout", type=float, default=180.0)
    p.add_argument("--send-seed", action="store_true", help="Include deterministic per-turn seed in chat requests")

    # Environment / harness / transport settings
    p.add_argument(
        "--profile",
        action="append",
        default=None,
        help="Server profile(s) (repeatable or comma-separated: hapi-stock,epic-like,oracle-like)",
    )
    p.add_argument("--harness", choices=VALID_HARNESSES, default="budget_fold_v3")
    p.add_argument(
        "--closed-book",
        action="store_true",
        default=False,
        help="Run single-turn no-tool closed-book evaluation (records closed_book=true for DR Tulu 2 shortcut filtering)",
    )
    p.add_argument("--transport", choices=("pyo3", "uds", "http"), default="pyo3")
    p.add_argument("--uds-socket", type=str, default=None, help="Existing UDS socket path (auto-launched if omitted)")
    p.add_argument("--http-url", type=str, default=None, help="Existing fhir-env-server HTTP URL when --transport http")
    p.add_argument(
        "--server-bin",
        type=str,
        default=DEFAULT_SERVER_BIN,
        help="Path to fhir-env-server binary for auto-managed UDS",
    )
    p.add_argument("--sandbox-tier", choices=("full_jail", "landlock_seccomp"), default="full_jail")
    p.add_argument("--fhir-bin", type=str, default=None)
    p.add_argument("--sandbox-init-bin", type=str, default=None)
    p.add_argument("--cache-capacity", type=int, default=128)

    # Episode / grading knobs
    p.add_argument("--scoring-mode", choices=("v1_strict", "legacy_v062_parity"), default="v1_strict")
    p.add_argument("--reward-mode", choices=("truth_ternary", "strict_binary", "graded"), default="truth_ternary")
    p.add_argument("--wrong-commitment-penalty", type=float, default=-0.25)
    p.add_argument("--efficiency-weight", type=float, default=0.0)
    p.add_argument("--max-turns", type=int, default=20)
    p.add_argument("--max-calls", type=int, default=40)
    p.add_argument("--output-byte-cap", type=int, default=6000)
    p.add_argument("--randomize-knobs", action="store_true", default=False)
    p.add_argument(
        "--runtime-guards",
        action="store_true",
        default=False,
        help="Enable Sage-Med-Harness opt-in runtime guards (one-time pagination completeness & pre-write safety pauses)",
    )
    p.add_argument("--seed", type=int, default=42)

    # Execution & stats controls
    p.add_argument("--n-samples", type=int, default=1, help="Number of rollouts per (task, profile) for pass@k/pass^k")
    p.add_argument("--concurrency", type=int, default=32, help="Concurrent async episodes")
    p.add_argument("--max-tasks", type=int, default=None, help="Limit number of tasks evaluated")
    p.add_argument("--families", action="append", default=None, help="Filter to specific task families")
    p.add_argument("--bootstrap-resamples", type=int, default=1000)
    p.add_argument("--resume", action="store_true", help="Skip (task_id, profile, sample_idx) already in trajectories.jsonl")
    return p


async def _run_eval_async(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_path = out_dir / "trajectories.jsonl"

    if args.score_only:
        records = read_jsonl(args.score_only)
        summary = summarize_records(records, n_resamples=args.bootstrap_resamples, seed=args.seed)
        meta = {
            "scored_from": str(args.score_only),
            "n_episodes": len(records),
            "closed_book": bool(summary.get("closed_book", False)),
        }
        atomic_write_json(out_dir / "summary.json", {"meta": meta, "summary": summary})
        atomic_write_text(out_dir / "summary.md", render_summary_markdown(summary, meta))
        return summary

    if not args.tasks:
        raise SystemExit("--tasks is required unless --score-only is specified")

    # Enforce model provenance rule (ZERO Chinese-origin models anywhere!)
    assert_model_provenance(args.model, training_mode=False)

    profiles = _parse_csv_list(args.profile) if args.profile else ["hapi-stock"]
    for prof in profiles:
        if prof not in VALID_PROFILES:
            raise ValueError(f"Unsupported profile {prof!r}; choose from {VALID_PROFILES}")

    families = set(_parse_csv_list(args.families)) if args.families else set()
    tasks_file, resolved_data_dir = _resolve_tasks_and_data_dir(args.tasks, args.data_dir, args.split)
    raw_tasks = read_jsonl(tasks_file)
    if families:
        raw_tasks = [t for t in raw_tasks if str(t.get("family") or "") in families]
    if args.max_tasks is not None:
        raw_tasks = raw_tasks[: int(args.max_tasks)]
    if not raw_tasks:
        raise ValueError(f"No tasks selected from {tasks_file}")

    existing_records: list[dict[str, Any]] = []
    done_keys: set[tuple[str, str, int]] = set()
    if args.resume and traj_path.is_file():
        existing_records = read_jsonl(traj_path)
        for rec in existing_records:
            done_keys.add((str(rec.get("task_id", "")), str(rec.get("profile", "")), int(rec.get("sample_idx", 0))))

    work_items: list[tuple[dict[str, Any], dict[str, Any], str | None, str, int]] = []
    for idx, case in enumerate(raw_tasks):
        info = _build_task_info(case, default_split=args.split)
        info["task_id"] = info["task_id"] or f"{tasks_file.stem}:{idx}"
        chart_path = _resolve_chart_path(case.get("shard"), resolved_data_dir, tasks_file=tasks_file)
        for prof in profiles:
            for sample_idx in range(int(args.n_samples)):
                key = (info["task_id"], prof, sample_idx)
                if key not in done_keys:
                    work_items.append((case, info, chart_path, prof, sample_idx))

    # P0.10 guard: `pi_bash_v2` + `full_jail` calls `unshare`/`fork` which can deadlock inside
    # multi-threaded Python (`pyo3` + asyncio worker threads). Auto-switch to managed UDS.
    if (
        args.harness == "pi_bash_v2"
        and args.sandbox_tier == "full_jail"
        and args.transport == "pyo3"
        and not bool(getattr(args, "closed_book", False))
    ):
        print(
            "[eval_v1] WARNING: switching --transport from pyo3 to uds for harness=pi_bash_v2 "
            "with sandbox_tier=full_jail to avoid multi-threaded fork/unshare deadlocks.",
            file=sys.stderr,
            flush=True,
        )
        args.transport = "uds"

    uds_ctx: ManagedUdsServer | None = None
    socket_path = args.uds_socket
    if args.transport == "uds" and not socket_path:
        uds_ctx = ManagedUdsServer(
            server_bin=args.server_bin,
            data_dir=resolved_data_dir,
            cache_capacity=args.cache_capacity,
        )
        socket_path = uds_ctx.__enter__()

    try:
        if args.transport == "http":
            if not args.http_url:
                raise ValueError("--http-url is required when --transport=http")
            env_client = FhirEnvClient(HttpOpenEnvTransport(args.http_url))
        else:
            env_client = make_client(
                transport=args.transport,
                data_dir=resolved_data_dir,
                uds_socket=socket_path,
                cache_capacity=args.cache_capacity,
            )

        chat_url = f"{args.base_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {args.api_key}", "Content-Type": "application/json"}
        sem = asyncio.Semaphore(max(1, int(args.concurrency)))
        write_lock = asyncio.Lock()
        new_records: list[dict[str, Any]] = []

        mode = "a" if (args.resume and traj_path.is_file()) else "w"
        with traj_path.open(mode, encoding="utf-8") as fh:
            timeout = httpx.Timeout(args.http_timeout, connect=30.0)
            limits = httpx.Limits(max_connections=max(8, int(args.concurrency) * 2))
            async with httpx.AsyncClient(timeout=timeout, limits=limits) as http_client:

                async def _worker(item: tuple[dict[str, Any], dict[str, Any], str | None, str, int]) -> None:
                    case, info, chart_path, prof, sample_idx = item
                    async with sem:
                        rec = await run_one_episode(
                            env_client=env_client,
                            http_client=http_client,
                            chat_url=chat_url,
                            headers=headers,
                            case=case,
                            info=info,
                            chart_path=chart_path,
                            profile=prof,
                            harness=args.harness,
                            sample_idx=sample_idx,
                            args=args,
                        )
                    async with write_lock:
                        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fh.flush()
                        new_records.append(rec)

                await asyncio.gather(*(_worker(item) for item in work_items))
    finally:
        if uds_ctx is not None:
            uds_ctx.__exit__(None, None, None)

    all_records = existing_records + new_records
    summary = summarize_records(all_records, n_resamples=int(args.bootstrap_resamples), seed=int(args.seed))
    meta = {
        "model": args.model,
        "base_url": args.base_url,
        "engine": args.engine,
        "harness": args.harness,
        "runtime_guards": bool(getattr(args, "runtime_guards", False)),
        "closed_book": bool(getattr(args, "closed_book", False)),
        "transport": args.transport,
        "profiles": profiles,
        "tasks_path": str(tasks_file),
        "data_dir": resolved_data_dir,
        "scoring_mode": args.scoring_mode,
        "reward_mode": args.reward_mode,
        "reasoning_effort": args.reasoning_effort,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "context_budget": args.context_budget,
        "n_samples": args.n_samples,
        "n_tasks": len(raw_tasks),
        "n_episodes": len(all_records),
        "bootstrap_resamples": args.bootstrap_resamples,
        "seed": args.seed,
    }
    atomic_write_json(out_dir / "summary.json", {"meta": meta, "summary": summary})
    atomic_write_text(out_dir / "summary.md", render_summary_markdown(summary, meta))
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    summary = asyncio.run(_run_eval_async(args))
    ov = summary["overall"]
    print(
        f"[eval_v1] n={ov['n_episodes']} pts={ov['n_patients']} "
        f"strict={fmt_pct_ci(ov['strict_success'])} "
        f"answer={fmt_pct_ci(ov['answer_success'])} "
        f"cite_rec={fmt_pct_ci(ov['citation_recall'])} "
        f"cite_prec={fmt_pct_ci(ov['citation_precision'])} "
        f"abstain={fmt_pct_ci(ov['answerable_abstention_rate'])} "
        f"trunc={fmt_pct_ci(ov['truncation_rate'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
