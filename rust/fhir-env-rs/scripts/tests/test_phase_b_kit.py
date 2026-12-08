"""Comprehensive CPU verification suite for the FHIR v1 evaluation, note-generation, and RL kit.

Runs strictly on CPU against an in-process deterministic mock OpenAI/vLLM HTTP
server on localhost, exercising:
  1. `eval_v1.py` on real `synthea-pilot-100` + `mimic-eval-v03` tasks (when configured via env vars)
     across `hapi-stock`, `epic-like`, and `oracle-like` (both PyO3 and managed UDS transports),
     verifying trajectories, patient-clustered bootstrap 95% CIs, `pass@1`/`pass@k`/`pass^k`,
     clean-vs-messy twin gap, Pillar-5 metrics, and `compare_runs.py` paired Δ CIs!
  2. `generate_open_notes.py` + `verify_open_notes.py` on `synthea-pilot-100`
     `open_note_prompts.jsonl` entries (accepting faithful rewrites, REJECTING injected
     future-date leaks & wrong lab/dose numbers, patching shards, passing 100%
     `fhir-env-server replay`), plus MIMIC structured time-sliced prompt extraction!
  3. Provenance policy guards (rejecting disallowed models & commercial APIs in training mode).
  4. `filter_difficulty.py`, `export_fn_audit_packet.py`, and `rl_watchdog.py` (testing auto-stop
     triggers on abstention spike, clean-twin drop, and mismatch KL spike).
  5. `bash -n` syntax validation & generic-template lint on all `slurm_templates/*.sbatch.template` files.
"""

from __future__ import annotations

import base64
import http.server
import json
import os
import re
import socketserver
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from _common import (  # noqa: E402
    DEFAULT_MIMIC_V03,
    DEFAULT_SERVER_BIN,
    DEFAULT_SYNTHEA_PILOT,
    assert_model_provenance,
    assert_open_training_endpoint,
    bootstrap_fhir_env_paths,
    pick_free_port,
    read_jsonl,
    write_jsonl,
)
import compare_runs  # noqa: E402
import eval_v1  # noqa: E402
import export_fn_audit_packet  # noqa: E402
import filter_difficulty  # noqa: E402
import generate_open_notes  # noqa: E402
import rl_watchdog  # noqa: E402
import verify_open_notes  # noqa: E402

bootstrap_fhir_env_paths()

SYNTHEA_DATA_DIR = Path(os.environ.get("PHASE_B_SYNTHEA_DIR", DEFAULT_SYNTHEA_PILOT))
MIMIC_DATA_DIR = Path(os.environ.get("PHASE_B_MIMIC_DIR", DEFAULT_MIMIC_V03))
SERVER_BIN = os.environ.get("PHASE_B_SERVER_BIN", DEFAULT_SERVER_BIN)


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class MockVllmServer:
    """Deterministic in-process OpenAI/vLLM HTTP mock supporting:
    - Inkling-2 multi-turn FHIR tool calls (`fhir_get`, `read_document`, `submit_answer`)
      driven by a task lookup map (`prompt -> task`), with configurable failure modes
      (`perfect`, `baseline_noisy`) so we exercise wins, failures, abstentions, twin gaps,
      and paired Run A vs Run B comparisons!
    - Open-note clinical prose rewriting (`faithful`, `future_leak`, `numeric_drift`, `retry_fix`).
    - Wire assertions checking `chat_template_kwargs.reasoning_effort`, `skip_special_tokens`,
      and `reasoning_content` preservation across turns!
    """

    def __init__(
        self,
        *,
        tasks_by_prompt: dict[str, dict[str, Any]] | None = None,
        eval_mode: str = "perfect",
        note_mode: str = "faithful",
    ) -> None:
        self.tasks_by_prompt = tasks_by_prompt or {}
        self.eval_mode = eval_mode
        self.note_mode = note_mode
        self.requests_seen: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._note_attempt_counts: dict[str, int] = {}
        self.port = pick_free_port(max_port=32000)
        self._server: _ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def _find_task(self, user_prompt: str) -> dict[str, Any] | None:
        if user_prompt in self.tasks_by_prompt:
            return self.tasks_by_prompt[user_prompt]
        for k, task in self.tasks_by_prompt.items():
            if k and k in user_prompt:
                return task
        return None

    def _handle_chat(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self.requests_seen.append(body)

        messages = body.get("messages") or []
        tools = body.get("tools") or []

        # Branch A: Open-note generation (no tool schemas)
        if not tools:
            user_msg = next((str(m.get("content") or "") for m in messages if m.get("role") == "user"), "")
            attempt = sum(1 for m in messages if m.get("role") == "user")

            # Extract the structured clinical chart section after the instruction line
            parts = user_msg.split("\n\n", 1)
            chart_body = parts[1] if len(parts) > 1 else user_msg
            rewritten = (
                "CLINICAL SUMMARY (Open-Weight Rewritten Note):\n"
                "Patient evaluated as documented below with all clinical values verified against chart.\n\n"
                + chart_body
            )
            if self.note_mode == "future_leak":
                rewritten += "\nFOLLOW-UP NOTE: Patient returned on 2029-08-19 with elevated troponin."
            elif self.note_mode == "numeric_drift":
                # Deliberately corrupt EVERY occurrence of numeric doses/labs/LVEF (e.g., 50 mg -> 509 mg, 35% -> 359%)
                rewritten = re.sub(
                    r"(?<![0-9.])(\d+(?:\.\d+)?)(\s*(?:mg/dL|mmol/L|g/dL|mg|mcg|U/L|mIU/L|ng/mL|mL/min|10\*3/uL|%))",
                    r"\g<1>9\g<2>",
                    rewritten,
                )
            elif self.note_mode == "retry_fix" and attempt == 1:
                rewritten += "\nADDENDUM: Follow-up visit occurred on 2029-11-22."

            return {
                "id": "chatcmpl-mock-note",
                "object": "chat.completion",
                "model": body.get("model", "inkling"),
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": rewritten,
                            "reasoning_content": "Preserving every clinical fact and encounter date boundary.",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 250, "completion_tokens": 180, "total_tokens": 430},
            }

        # Branch B: Multi-turn FHIR tool-calling evaluation
        first_user = next((str(m.get("content") or "") for m in messages if m.get("role") == "user"), "")
        task = self._find_task(first_user)
        if task is None:
            return {
                "id": "chatcmpl-mock-unknown",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": '{"answer": null, "evidence": []}'},
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 12, "total_tokens": 62},
            }

        # Count how many tool responses have already been returned
        tool_turns = sum(1 for m in messages if m.get("role") == "tool")
        ref_steps = list(task.get("reference_steps") or [])

        # In `baseline_noisy` mode, deliberately degrade accuracy on messy tasks & every 3rd task
        tid = str(task.get("id") or "")
        noisy_fail = False
        noisy_abstain = False
        if self.eval_mode == "baseline_noisy":
            h = sum(ord(ch) for ch in tid)
            if task.get("mess_dependent") and (h % 2 == 0):
                noisy_fail = True
            elif (not task.get("negative")) and (h % 4 == 0):
                noisy_abstain = True

        # Execute reference_steps one by one via tool calls so Rust ExposureLedger sees real fields!
        if tool_turns < len(ref_steps):
            step_spec = ref_steps[tool_turns]
            path = str(step_spec.get("path") or "metadata")
            # Decode Binary/<doc>-b0 via read_document if path targets DocumentReference/Binary
            if path.startswith("Binary/") and path.endswith("-b0"):
                doc_id = path[len("Binary/") : -len("-b0")]
                tc = {
                    "id": f"call_{tool_turns}",
                    "type": "function",
                    "function": {
                        "name": "read_document",
                        "arguments": json.dumps({"reference": f"DocumentReference/{doc_id}", "offset": 0, "limit": 8000}),
                    },
                }
            else:
                tc = {
                    "id": f"call_{tool_turns}",
                    "type": "function",
                    "function": {
                        "name": "fhir_get",
                        "arguments": json.dumps({"path": path}),
                    },
                }
            return {
                "id": f"chatcmpl-mock-step-{tool_turns}",
                "object": "chat.completion",
                "model": body.get("model", "inkling"),
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": f"Executing FHIR step {tool_turns + 1}/{len(ref_steps)}: {path}",
                            "tool_calls": [tc],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 300 + tool_turns * 80, "completion_tokens": 45, "total_tokens": 345},
            }

        # Check if any gold evidence ref still needs direct read / read_document (e.g. when a large
        # MIMIC search Bundle spilled past Budget-Fold v3's 6 KB cap into an artifact!).
        called_docs: set[str] = set()
        called_gets: set[str] = set()
        for m in messages:
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                try:
                    a = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    a = {}
                if fn.get("name") == "read_document":
                    called_docs.add(str(a.get("reference") or ""))
                elif fn.get("name") == "fhir_get":
                    called_gets.add(str(a.get("path") or ""))
        tool_text_seen = "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "tool")
        gold = task.get("gold") or {}
        for ev_ref in gold.get("evidence") or []:
            if not isinstance(ev_ref, str):
                continue
            if ev_ref.startswith("DocumentReference/") and ev_ref not in called_docs:
                tc = {
                    "id": f"call_doc_{len(called_docs)}",
                    "type": "function",
                    "function": {
                        "name": "read_document",
                        "arguments": json.dumps({"reference": ev_ref, "offset": 0, "limit": 12000}),
                    },
                }
                return {
                    "id": "chatcmpl-mock-readdoc",
                    "object": "chat.completion",
                    "model": body.get("model", "inkling"),
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": f"Reading cited clinical note {ev_ref}.",
                                "tool_calls": [tc],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 450, "completion_tokens": 40, "total_tokens": 490},
                }
            if (
                not ev_ref.startswith("DocumentReference/")
                and ev_ref not in called_gets
                and (ev_ref.split("/", 1)[-1] not in tool_text_seen or "art_" in tool_text_seen)
            ):
                tc = {
                    "id": f"call_get_{len(called_gets)}",
                    "type": "function",
                    "function": {
                        "name": "fhir_get",
                        "arguments": json.dumps({"path": ev_ref}),
                    },
                }
                return {
                    "id": "chatcmpl-mock-readref",
                    "object": "chat.completion",
                    "model": body.get("model", "inkling"),
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": f"Inspecting truncated record {ev_ref} directly for Exposure Parity.",
                                "tool_calls": [tc],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 470, "completion_tokens": 35, "total_tokens": 505},
                }

        # Final submission via `submit_answer`
        if noisy_abstain:
            submit_args = {"answer": {"verdict": "not_in_chart", "value": None}, "evidence": []}
        elif noisy_fail:
            submit_args = {"answer": {"verdict": "wrong_value_sentinel", "value": -9999}, "evidence": list(gold.get("evidence") or [])}
        else:
            submit_args = {"answer": gold.get("answer"), "evidence": list(gold.get("evidence") or [])}

        tc = {
            "id": "call_submit",
            "type": "function",
            "function": {
                "name": "submit_answer",
                "arguments": json.dumps(submit_args),
            },
        }
        return {
            "id": "chatcmpl-mock-submit",
            "object": "chat.completion",
            "model": body.get("model", "inkling"),
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "All required clinical evidence verified; submitting final structured answer.",
                        "tool_calls": [tc],
                    },
                }
            ],
            "usage": {"prompt_tokens": 520, "completion_tokens": 60, "total_tokens": 580},
        }

    def __enter__(self) -> MockVllmServer:
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path.rstrip("/") == "/health":
                    self.send_response(200)
                    self.end_headers()
                    self.wfile.write(b"ok")
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                out = parent._handle_chat(body)
                data = json.dumps(out).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self._server = _ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


def _select_diverse_tasks(tasks: list[dict[str, Any]], n: int = 20) -> list[dict[str, Any]]:
    """Select `n` tasks spanning multiple patients, families, and paired clean/messy twins."""
    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    # First pull paired clean+messy twins if present
    by_twin: dict[str, list[dict[str, Any]]] = {}
    for t in tasks:
        tw = str(t.get("twin_id") or "")
        if tw:
            by_twin.setdefault(tw, []).append(t)
    for tw, members in sorted(by_twin.items()):
        if any(m.get("mess_dependent") for m in members) and any(not m.get("mess_dependent") for m in members):
            for m in members:
                if m["id"] not in seen_ids and len(selected) < min(10, n):
                    selected.append(m)
                    seen_ids.add(m["id"])
        if len(selected) >= min(10, n):
            break
    # Fill remainder across distinct families & patients
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for t in tasks:
        if t["id"] not in seen_ids:
            by_fam.setdefault(str(t.get("family") or ""), []).append(t)
    while len(selected) < n and any(by_fam.values()):
        for fam in sorted(by_fam.keys()):
            if by_fam[fam] and len(selected) < n:
                cand = by_fam[fam].pop(0)
                if cand["id"] not in seen_ids:
                    selected.append(cand)
                    seen_ids.add(cand["id"])
    return selected[:n]


# ---------------------------------------------------------------------------
# 1. Provenance Policy Guards
# ---------------------------------------------------------------------------


def test_provenance_guards_block_chinese_and_commercial():
    # Approved open models pass
    assert_open_training_endpoint("inkling", "http://127.0.0.1:8000/v1", training_mode=True)
    assert_open_training_endpoint("thinkingmachines/Inkling-2-Mini", "http://localhost:12345/v1", training_mode=True)
    assert_open_training_endpoint("openai/gpt-oss-120b", "http://10.13.4.5:8000/v1", training_mode=True)

    # Disallowed Chinese-origin models MUST fail everywhere (eval & training)
    for bad_model in ("Qwen/Qwen3-32B", "deepseek-ai/DeepSeek-R1", "zai-org/GLM-4.5", "moonshotai/Kimi-K2", "MiniMax-M1"):
        with pytest.raises(ValueError, match="PROVENANCE POLICY VIOLATION"):
            assert_model_provenance(bad_model, training_mode=False)

    # Commercial APIs & models MUST fail in training / open-note generation mode
    with pytest.raises(ValueError, match="PROVENANCE POLICY VIOLATION"):
        assert_open_training_endpoint("inkling", "https://api.openai.com/v1", training_mode=True)
    with pytest.raises(ValueError, match="PROVENANCE POLICY VIOLATION"):
        assert_open_training_endpoint("inkling", "https://api.anthropic.com/v1", training_mode=True)
    with pytest.raises(ValueError, match="PROVENANCE POLICY VIOLATION"):
        assert_open_training_endpoint("claude-sonnet-4-5", "http://127.0.0.1:8000/v1", training_mode=True)
    with pytest.raises(ValueError, match="PROVENANCE POLICY VIOLATION"):
        assert_open_training_endpoint("gpt-5", "http://127.0.0.1:8000/v1", training_mode=True)


# ---------------------------------------------------------------------------
# 2. E2E `eval_v1.py` + `compare_runs.py` on real Synthea-100 & MIMIC-v03
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not SYNTHEA_DATA_DIR.is_dir(), reason="Requires prepared synthea-pilot-100/realistic dataset")
def test_eval_v1_and_compare_runs_on_real_synthea_and_mimic(tmp_path: Path):
    syn_all = read_jsonl(SYNTHEA_DATA_DIR / "tasks" / "dev.jsonl")
    syn_20 = _select_diverse_tasks(syn_all, n=20)
    syn_tasks_path = tmp_path / "synthea_20.jsonl"
    write_jsonl(syn_tasks_path, syn_20)

    mimic_all = read_jsonl(MIMIC_DATA_DIR / "dev" / "tasks.jsonl")
    mimic_20 = _select_diverse_tasks(mimic_all, n=20)
    mimic_tasks_path = tmp_path / "mimic_20.jsonl"
    write_jsonl(mimic_tasks_path, mimic_20)

    tasks_map = {str(t["prompt"]): t for t in (syn_20 + mimic_20)}

    # (a) Synthea-20 across all 3 server profiles (`hapi-stock`, `epic-like`, `oracle-like`), n_samples=2, PyO3
    out_syn_a = tmp_path / "eval_syn_noisy"
    out_syn_b = tmp_path / "eval_syn_perfect"
    with MockVllmServer(tasks_by_prompt=tasks_map, eval_mode="baseline_noisy") as mock_a:
        rc = eval_v1.main(
            [
                "--tasks",
                str(syn_tasks_path),
                "--data-dir",
                str(SYNTHEA_DATA_DIR),
                "--output-dir",
                str(out_syn_a),
                "--base-url",
                mock_a.base_url,
                "--model",
                "inkling",
                "--engine",
                "vllm",
                "--reasoning-effort",
                "low",
                "--profile",
                "hapi-stock,epic-like,oracle-like",
                "--harness",
                "budget_fold_v3",
                "--transport",
                "pyo3",
                "--n-samples",
                "2",
                "--concurrency",
                "8",
                "--bootstrap-resamples",
                "1000",
            ]
        )
        assert rc == 0
        # Verify vLLM wire contract: chat_template_kwargs + skip_special_tokens + reasoning_content preserved
        assert len(mock_a.requests_seen) > 0
        assert all(req.get("chat_template_kwargs") == {"reasoning_effort": "low"} for req in mock_a.requests_seen)
        assert all(req.get("skip_special_tokens") is False for req in mock_a.requests_seen)
        multi_turn_reqs = [req for req in mock_a.requests_seen if len(req.get("messages", [])) > 2]
        assert multi_turn_reqs and any(
            any("reasoning_content" in m for m in req["messages"] if m.get("role") == "assistant")
            for req in multi_turn_reqs
        )

    with MockVllmServer(tasks_by_prompt=tasks_map, eval_mode="perfect") as mock_b:
        rc = eval_v1.main(
            [
                "--tasks",
                str(syn_tasks_path),
                "--data-dir",
                str(SYNTHEA_DATA_DIR),
                "--output-dir",
                str(out_syn_b),
                "--base-url",
                mock_b.base_url,
                "--model",
                "inkling",
                "--profile",
                "hapi-stock,epic-like,oracle-like",
                "--transport",
                "pyo3",
                "--n-samples",
                "2",
                "--concurrency",
                "8",
                "--bootstrap-resamples",
                "1000",
            ]
        )
        assert rc == 0

    sum_a = json.loads((out_syn_a / "summary.json").read_text())["summary"]
    sum_b = json.loads((out_syn_b / "summary.json").read_text())["summary"]
    assert sum_a["overall"]["n_episodes"] == 20 * 3 * 2
    assert sum_b["overall"]["n_episodes"] == 20 * 3 * 2
    assert set(sum_b["by_profile"].keys()) == {"hapi-stock", "epic-like", "oracle-like"}
    assert sum_b["overall"]["strict_success"]["mean"] > sum_a["overall"]["strict_success"]["mean"]
    assert sum_b["overall"]["strict_success"]["mean"] >= 0.90
    # Verify pass@1, pass@2, pass^2 invariants
    pk_a = sum_a["pass_k"]
    assert "1" in pk_a["pass_at_k"] and "2" in pk_a["pass_at_k"]
    assert pk_a["pass_pow_k"]["2"]["mean"] <= pk_a["pass_at_k"]["1"]["mean"] + 1e-9
    assert pk_a["pass_at_k"]["1"]["mean"] <= pk_a["pass_at_k"]["2"]["mean"] + 1e-9
    # Verify clean-vs-messy twin gap computed
    assert sum_a["clean_vs_messy_twin_gap"]["n_paired_twins"] > 0
    assert (out_syn_b / "summary.md").is_file()

    # (b) Paired patient-cluster bootstrap comparison (`compare_runs.py`)
    comp_json = tmp_path / "comparison.json"
    comp_md = tmp_path / "comparison.md"
    rc = compare_runs.main(
        [
            "--run-a",
            str(out_syn_a),
            "--run-b",
            str(out_syn_b),
            "--label-a",
            "Base-Noisy",
            "--label-b",
            "RL-Candidate",
            "--output-json",
            str(comp_json),
            "--output-md",
            str(comp_md),
        ]
    )
    assert rc == 0
    comp = json.loads(comp_json.read_text())
    assert comp["n_paired_units"] == 60
    assert comp["overall"]["strict_success"]["delta"] > 0.0
    assert comp["overall"]["strict_success"]["ci_low"] <= comp["overall"]["strict_success"]["delta"] <= comp["overall"]["strict_success"]["ci_high"]
    assert comp_md.is_file()

    # (c) MIMIC-eval-v03 20 real tasks across all 3 profiles using managed UDS transport!
    out_mimic = tmp_path / "eval_mimic_uds"
    with MockVllmServer(tasks_by_prompt=tasks_map, eval_mode="perfect") as mock_m:
        rc = eval_v1.main(
            [
                "--tasks",
                str(mimic_tasks_path),
                "--data-dir",
                str(MIMIC_DATA_DIR),
                "--output-dir",
                str(out_mimic),
                "--base-url",
                mock_m.base_url,
                "--model",
                "inkling",
                "--profile",
                "hapi-stock,epic-like,oracle-like",
                "--transport",
                "uds",
                "--server-bin",
                SERVER_BIN,
                "--n-samples",
                "1",
                "--concurrency",
                "8",
                "--bootstrap-resamples",
                "1000",
            ]
        )
        assert rc == 0
    sum_m = json.loads((out_mimic / "summary.json").read_text())["summary"]
    assert sum_m["overall"]["n_episodes"] == 60
    assert set(sum_m["by_profile"].keys()) == {"hapi-stock", "epic-like", "oracle-like"}
    assert sum_m["overall"]["strict_success"]["mean"] >= 0.90
    print(
        f"\n[E2E_EVAL] synthea_noisy={sum_a['overall']['strict_success']['mean']:.3f} "
        f"synthea_perfect={sum_b['overall']['strict_success']['mean']:.3f} "
        f"delta={comp['overall']['strict_success']['delta']:+.3f} "
        f"mimic_uds={sum_m['overall']['strict_success']['mean']:.3f}"
    )


# ---------------------------------------------------------------------------
# 3. E2E Open-Weight Note Pipeline + Fact-Ledger/Anti-Leakage Verifier + Replay
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not SYNTHEA_DATA_DIR.is_dir(), reason="Requires prepared synthea-pilot-100/realistic dataset")
def test_open_notes_generate_verify_reject_and_replay(tmp_path: Path):
    all_prompts = read_jsonl(SYNTHEA_DATA_DIR / "open_note_prompts.jsonl")
    # Pick 10 rich prompts with non-empty `required_ledger_facts`
    rich_10 = [p for p in all_prompts if len(p.get("required_ledger_facts") or []) >= 2][:10]
    assert len(rich_10) == 10
    prompts_10_path = tmp_path / "prompts_10.jsonl"
    write_jsonl(prompts_10_path, rich_10)
    fact_ledger_path = SYNTHEA_DATA_DIR / "fact_ledger.jsonl"

    # (a0) Full 979-note baseline zero-false-positive check across entire synthea-pilot-100
    ledger_by_pt: dict[str, list[dict[str, Any]]] = {}
    for row in read_jsonl(fact_ledger_path):
        ledger_by_pt.setdefault(str(row.get("patient_id") or ""), []).append(row)
    baseline_rejects = []
    for p in all_prompts:
        body = p["prompt"].split("\n\n", 1)[1]
        v = verify_open_notes.verify_note_against_facts(body, p, patient_ledger=ledger_by_pt.get(p["patient_id"], ()))
        if not v["accepted"]:
            baseline_rejects.append((p["doc_ref"], v["errors"]))
    assert baseline_rejects == [], f"Unexpected baseline rejections: {baseline_rejects[:5]}"

    # (a) Faithful generation -> 10/10 accepted -> patch shards -> 100% `fhir-env-server replay` PASS!
    gen_ok_path = tmp_path / "gen_ok.jsonl"
    patched_dir = tmp_path / "patched_synthea"
    report_ok_path = tmp_path / "verify_ok.json"
    with MockVllmServer(note_mode="faithful") as mock_ok:
        rc = generate_open_notes.main(
            [
                "--prompts",
                str(prompts_10_path),
                "--fact-ledger",
                str(fact_ledger_path),
                "--output",
                str(gen_ok_path),
                "--base-url",
                mock_ok.base_url,
                "--model",
                "inkling",
                "--verify-inline",
            ]
        )
        assert rc == 0

    rc = verify_open_notes.main(
        [
            "--generated",
            str(gen_ok_path),
            "--prompts",
            str(prompts_10_path),
            "--fact-ledger",
            str(fact_ledger_path),
            "--source-data-dir",
            str(SYNTHEA_DATA_DIR),
            "--output-dir",
            str(patched_dir),
            "--report-out",
            str(report_ok_path),
            "--run-replay",
            "--replay-tasks",
            str(patched_dir / "tasks" / "dev.jsonl"),
            "--replay-profiles",
            "hapi-stock,epic-like,oracle-like",
            "--server-bin",
            SERVER_BIN,
            "--strict",
        ]
    )
    assert rc == 0
    rep_ok = json.loads(report_ok_path.read_text())
    assert rep_ok["accepted"] == 10 and rep_ok["rejected"] == 0
    assert rep_ok["patch_summary"]["patched_documents"] == 10
    assert rep_ok["replay_summary"]["all_passed"] is True

    # (b) Injected future-date leak -> 10/10 REJECTED!
    gen_leak_path = tmp_path / "gen_leak.jsonl"
    rep_leak_path = tmp_path / "verify_leak.json"
    with MockVllmServer(note_mode="future_leak") as mock_leak:
        generate_open_notes.main(
            [
                "--prompts",
                str(prompts_10_path),
                "--output",
                str(gen_leak_path),
                "--base-url",
                mock_leak.base_url,
                "--model",
                "inkling",
            ]
        )
    rc_leak = verify_open_notes.main(
        [
            "--generated",
            str(gen_leak_path),
            "--prompts",
            str(prompts_10_path),
            "--fact-ledger",
            str(fact_ledger_path),
            "--report-out",
            str(rep_leak_path),
            "--strict",
        ]
    )
    assert rc_leak == 1
    rep_leak = json.loads(rep_leak_path.read_text())
    assert rep_leak["accepted"] == 0 and rep_leak["rejected"] == 10
    assert all(any("future_date_leak" in e for e in v["errors"]) for v in rep_leak["verdicts"])

    # Also test US & named-month future dates directly
    sample_prompt = rich_10[0]
    base_note = sample_prompt["prompt"].split("\n\n", 1)[1]
    v_us = verify_open_notes.verify_note_against_facts(base_note + "\nVisit on 12/25/2029.", sample_prompt)
    v_named = verify_open_notes.verify_note_against_facts(base_note + "\nVisit on January 15, 2030.", sample_prompt)
    assert not v_us["accepted"] and any("future_date_leak" in e for e in v_us["errors"])
    assert not v_named["accepted"] and any("future_date_leak" in e for e in v_named["errors"])

    # (c) Injected silent numeric/dose drift -> REJECTED!
    gen_drift_path = tmp_path / "gen_drift.jsonl"
    rep_drift_path = tmp_path / "verify_drift.json"
    with MockVllmServer(note_mode="numeric_drift") as mock_drift:
        generate_open_notes.main(
            [
                "--prompts",
                str(prompts_10_path),
                "--output",
                str(gen_drift_path),
                "--base-url",
                mock_drift.base_url,
                "--model",
                "inkling",
            ]
        )
    rc_drift = verify_open_notes.main(
        [
            "--generated",
            str(gen_drift_path),
            "--prompts",
            str(prompts_10_path),
            "--fact-ledger",
            str(fact_ledger_path),
            "--report-out",
            str(rep_drift_path),
            "--strict",
        ]
    )
    assert rc_drift == 1
    rep_drift = json.loads(rep_drift_path.read_text())
    assert rep_drift["rejected"] == 10

    # (d) Inline retry-fix recovers cleanly when attempt 1 leaks a date and attempt 2 fixes it
    gen_retry_path = tmp_path / "gen_retry.jsonl"
    with MockVllmServer(note_mode="retry_fix") as mock_retry:
        generate_open_notes.main(
            [
                "--prompts",
                str(prompts_10_path),
                "--fact-ledger",
                str(fact_ledger_path),
                "--output",
                str(gen_retry_path),
                "--base-url",
                mock_retry.base_url,
                "--model",
                "inkling",
                "--verify-inline",
                "--max-retries",
                "2",
            ]
        )
    retry_rows = read_jsonl(gen_retry_path)
    assert all(r["attempts"] == 2 and r["inline_verdict"]["accepted"] for r in retry_rows)

    # (e) MIMIC structured time-sliced prompt extraction (NEVER reads existing Claude DocumentReference base64!)
    mimic_prompts_out = tmp_path / "mimic_prompts.jsonl"
    mimic_ledger_out = tmp_path / "mimic_ledger.jsonl"
    rc_m = generate_open_notes.main(
        [
            "--extract-mimic-prompts",
            "--mimic-data-dir",
            str(MIMIC_DATA_DIR),
            "--output-prompts",
            str(mimic_prompts_out),
            "--output-ledger",
            str(mimic_ledger_out),
            "--max-patients",
            "5",
            "--max-notes-per-patient",
            "3",
        ]
    )
    assert rc_m == 0
    m_prompts = read_jsonl(mimic_prompts_out)
    assert len(m_prompts) > 0
    for mp in m_prompts:
        enc_d = verify_open_notes.parse_ymd(mp["encounter_time"])
        assert enc_d is not None
        for d, _ in verify_open_notes.extract_dates_from_text(mp["prompt"]):
            assert d <= enc_d, f"Future date {d} leaked in extracted MIMIC prompt (enc={enc_d})"


# ---------------------------------------------------------------------------
# 4. Pillar-5 Gates: filter_difficulty, export_fn_audit_packet, rl_watchdog
# ---------------------------------------------------------------------------


def test_filter_difficulty_preserves_twins_and_band(tmp_path: Path):
    tasks = [
        {"id": "t_hard", "family": "f1", "patient_id": "p1", "twin_id": "", "eval_only": False},
        {"id": "t_easy", "family": "f1", "patient_id": "p2", "twin_id": "", "eval_only": False},
        {"id": "t_mid", "family": "f2", "patient_id": "p3", "twin_id": "", "eval_only": False},
        {"id": "t_twin_clean", "family": "f3", "patient_id": "p4", "twin_id": "tw-1", "mess_dependent": False, "eval_only": False},
        {"id": "t_twin_messy", "family": "f3", "patient_id": "p4", "twin_id": "tw-1", "mess_dependent": True, "eval_only": False},
        {"id": "t_eval_only", "family": "f2", "patient_id": "p5", "twin_id": "", "eval_only": True},
    ]
    trajs = []
    # 8 samples per task: t_hard=0/8, t_easy=8/8, t_mid=4/8 (0.50), t_twin_clean=8/8, t_twin_messy=2/8 (0.25)
    rates = {"t_hard": 0, "t_easy": 8, "t_mid": 4, "t_twin_clean": 8, "t_twin_messy": 2, "t_eval_only": 4}
    for tid, wins in rates.items():
        for s in range(8):
            trajs.append({"task_id": tid, "sample_idx": s, "strict_success": s < wins})

    tpath = tmp_path / "tasks.jsonl"
    jpath = tmp_path / "trajs.jsonl"
    opath = tmp_path / "filtered.jsonl"
    rpath = tmp_path / "filter_report.json"
    write_jsonl(tpath, tasks)
    write_jsonl(jpath, trajs)

    rc = filter_difficulty.main(
        [
            "--tasks",
            str(tpath),
            "--trajectories",
            str(jpath),
            "--output-tasks",
            str(opath),
            "--report-out",
            str(rpath),
            "--min-pass-rate",
            "0.125",
            "--max-pass-rate",
            "0.75",
        ]
    )
    assert rc == 0
    kept_ids = [t["id"] for t in read_jsonl(opath)]
    assert "t_mid" in kept_ids
    # Both halves of twin tw-1 preserved together!
    assert "t_twin_clean" in kept_ids and "t_twin_messy" in kept_ids
    assert "t_hard" not in kept_ids and "t_easy" not in kept_ids and "t_eval_only" not in kept_ids


def test_export_fn_audit_packet_and_pillar5_gate(tmp_path: Path):
    trajs = []
    for i in range(60):
        ok = i % 3 == 0
        trajs.append(
            {
                "task_id": f"task-{i}",
                "patient_id": f"pt-{i % 15}",
                "family": f"fam_{i % 4}",
                "subtype": "sub",
                "profile": "hapi-stock" if i % 2 == 0 else "epic-like",
                "harness": "budget_fold_v3",
                "sample_idx": 0,
                "negative": i % 5 == 0,
                "needs_note": i % 2 == 0,
                "mess_dependent": i % 2 == 1,
                "strict_success": ok,
                "answer_success": ok,
                "citation_recall": 1.0 if i % 4 == 1 else 0.5,
                "failure_reasons": [] if ok else (["answer_mismatch"] if i % 2 == 0 else ["evidence_precision_imperfect"]),
                "grade": {"strict_success": ok, "reward": 1.0 if ok else -0.25},
                "final_text": '{"answer": 42, "evidence": ["Observation/1"]}',
                "messages": [{"role": "user", "content": "q"}],
                "task_snapshot": {"prompt": "Check lab", "answer_contract": "JSON", "gold": {"answer": 41, "evidence": ["Observation/1"]}},
            }
        )
    tpath = tmp_path / "trajs.jsonl"
    out_dir = tmp_path / "fn_audit"
    write_jsonl(tpath, trajs)
    rc = export_fn_audit_packet.main(
        ["--trajectories", str(tpath), "--output-dir", str(out_dir), "--target-count", "20", "--max-per-patient", "2"]
    )
    assert rc == 0
    pkt = read_jsonl(out_dir / "fn_audit_packet.jsonl")
    assert len(pkt) == 20
    assert (out_dir / "fn_audit_packet.md").is_file()

    # Simulate clinician/Claude audit: 0/20 FN -> PASS (<2.0 pts)
    for row in pkt:
        row["audit_rubric"]["is_grader_false_negative"] = False
    audited_pass = tmp_path / "audited_pass.jsonl"
    write_jsonl(audited_pass, pkt)
    assert (
        export_fn_audit_packet.main(
            ["--summarize-audits", str(audited_pass), "--overall-failure-rate", "0.40", "--report-out", str(tmp_path / "fn_pass.json")]
        )
        == 0
    )

    # Simulate high FN rate (4/20 = 20% of failures * 40% failure rate = 8.0 pts >= 2.0 pts) -> FAIL (exit 2)
    for row in pkt[:4]:
        row["audit_rubric"]["is_grader_false_negative"] = True
        row["audit_rubric"]["fn_category"] = "unit_conversion"
    audited_fail = tmp_path / "audited_fail.jsonl"
    write_jsonl(audited_fail, pkt)
    assert (
        export_fn_audit_packet.main(
            ["--summarize-audits", str(audited_fail), "--overall-failure-rate", "0.40", "--report-out", str(tmp_path / "fn_fail.json")]
        )
        == 2
    )


def test_rl_watchdog_healthy_and_all_three_auto_stop_triggers(tmp_path: Path):
    # 1. Healthy run -> exit 0, NO WATCHDOG_STOP
    healthy_log = tmp_path / "healthy.jsonl"
    write_jsonl(
        healthy_log,
        [
            {"step": 0, "mismatch_kl/all/mean": 0.0001, "train/metrics/answerable_abstention/mean": 0.04, "clean_twin_strict_success": 0.72},
            {"step": 10, "mismatch_kl/all/mean": 0.0012, "train/metrics/answerable_abstention/mean": 0.06, "clean_twin_strict_success": 0.74},
            {"step": 20, "mismatch_kl/all/mean": 0.0020, "train/metrics/answerable_abstention/mean": 0.05, "clean_twin_strict_success": 0.76},
        ],
    )
    out_h = tmp_path / "wd_healthy"
    assert rl_watchdog.main(["--metrics-jsonl", str(healthy_log), "--output-dir", str(out_h), "--fail-on-trigger"]) == 0
    assert not (out_h / "WATCHDOG_STOP").exists()

    # 2. Synthetic abstention spike (+7% > 5%) -> triggers WATCHDOG_STOP under 1-step strict mode!
    abst_log = tmp_path / "abst.jsonl"
    write_jsonl(
        abst_log,
        [
            {"step": 0, "train/metrics/answerable_abstention/mean": 0.04, "mismatch_kl/all/mean": 0.001},
            {"step": 15, "train/metrics/answerable_abstention/mean": 0.11, "mismatch_kl/all/mean": 0.002},
        ],
    )
    out_a = tmp_path / "wd_abst"
    assert (
        rl_watchdog.main(
            [
                "--metrics-jsonl",
                str(abst_log),
                "--output-dir",
                str(out_a),
                "--rolling-window",
                "1",
                "--metric-patience",
                "1",
                "--behavioral-min-step",
                "1",
                "--fail-on-trigger",
            ]
        )
        == 2
    )
    stop_a = json.loads((out_a / "WATCHDOG_STOP").read_text())
    assert "answerable_abstention_spike" in stop_a["triggered_rules"]

    # 3. Synthetic clean_twin drop (-3.5 pts > 2 pts) on eval key -> triggers immediately!
    clean_log = tmp_path / "clean.jsonl"
    write_jsonl(
        clean_log,
        [
            {"step": 0, "clean_twin_strict_success": 0.75, "mismatch_kl/all/mean": 0.001},
            {"step": 20, "clean_twin_strict_success": 0.715, "mismatch_kl/all/mean": 0.001},
        ],
    )
    out_c = tmp_path / "wd_clean"
    assert rl_watchdog.main(["--metrics-jsonl", str(clean_log), "--output-dir", str(out_c), "--fail-on-trigger"]) == 2
    stop_c = json.loads((out_c / "WATCHDOG_STOP").read_text())
    assert "clean_twin_regression" in stop_c["triggered_rules"]

    # 4. Synthetic mismatch_kl spike (0.022 > 0.015 for 2 consecutive steps) -> triggers WATCHDOG_STOP!
    kl_log = tmp_path / "kl.jsonl"
    write_jsonl(
        kl_log,
        [
            {"step": 0, "mismatch_kl/all/mean": 0.0005},
            {"step": 12, "mismatch_kl/all/mean": 0.0220},
            {"step": 13, "mismatch_kl/all/mean": 0.0240},
        ],
    )
    out_k = tmp_path / "wd_kl"
    assert rl_watchdog.main(["--metrics-jsonl", str(kl_log), "--output-dir", str(out_k), "--fail-on-trigger"]) == 2
    stop_k = json.loads((out_k / "WATCHDOG_STOP").read_text())
    assert "mismatch_kl_spike" in stop_k["triggered_rules"]


# ---------------------------------------------------------------------------
# 5. Bash syntax (`bash -n`) & Generic SLURM Template Sanitization Lint
# ---------------------------------------------------------------------------


def test_sbatch_templates_syntax_and_generic_placeholders():
    templates_dir = SCRIPTS_DIR / "slurm_templates"
    scripts = sorted(templates_dir.glob("*.sbatch.template"))
    assert len(scripts) >= 4, f"Expected >= 4 SLURM templates in {templates_dir}"

    for script in scripts:
        proc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"bash -n failed for {script.name}: {proc.stderr}"

        text = script.read_text(encoding="utf-8")
        assert "<YOUR_ACCOUNT>" in text, f"{script.name} must use generic <YOUR_ACCOUNT> placeholder"
        assert "<YOUR_PARTITION>" in text, f"{script.name} must use generic <YOUR_PARTITION> placeholder"
        assert "<YOUR_GPU_SPEC>" in text, f"{script.name} must use generic <YOUR_GPU_SPEC> placeholder"
        assert "<YOUR_LOG_DIR>" in text, f"{script.name} must use generic <YOUR_LOG_DIR> placeholder"
        for line in text.splitlines():
            if line.startswith("#SBATCH") and ("--job-name" in line or " -J " in line):
                assert "fhir-" in line, f"SLURM job name must start with 'fhir-' in {script.name}: {line}"


def test_verify_open_notes_high_precision_seven_decimal_labs():
    """Regression test for P1 (#73): 7-decimal labs (`0.0040201 /[HPF]`, `0.0091493 ng/mL`)
    must pass verbatim while 7th-decimal drift and 6-decimal truncation must be rejected!
    """
    prompt_body = (
        "DOCUMENT TYPE: Progress note (LOINC 11506-3)\n"
        "PATIENT: Jordan Ellis (MRN: MRN-441122, DOB: 1962-04-12)\n"
        "ENCOUNTER DATE: 2026-08-10\n"
        "AUTHOR: Dr. Elena Vance, MD\n"
        "FACILITY: Meridian University Medical Center\n\n"
        "CLINICAL INTERVAL FINDINGS, ASSESSMENT & PLAN (2026-08-10):\n"
        "- Routine outpatient follow-up; urinalysis and high-sensitivity biomarkers reviewed.\n\n"
        "RECENT LABORATORY DATA (<= 2026-08-10):\n"
        "- Erythrocytes [#/area] in Urine sediment by Microscopy high power field (2026-08-05): 0.0040201 /[HPF]\n"
        "- Troponin I.cardiac [Mass/volume] in Serum or Plasma (2026-08-05): 0.0091493 ng/mL\n\n"
        "ATTESTATION:\n"
        "Electronically signed by Dr. Elena Vance, MD on 2026-08-10."
    )
    prompt_entry = {
        "patient_id": "pt-7dec",
        "doc_ref": "DocumentReference/doc-note-7dec",
        "encounter_time": "2026-08-10",
        "document_date": "2026-08-10",
        "required_ledger_facts": [],
        "prompt": (
            "Rewrite the following clinical Progress note as of encounter date 2026-08-10 "
            "(strictly DO NOT mention any events, labs, or dates after 2026-08-10).\n\n"
            + prompt_body
        ),
    }

    # Exact 7-decimal preservation -> ACCEPTED
    v_ok = verify_open_notes.verify_note_against_facts(prompt_body, prompt_entry)
    assert v_ok["accepted"], f"Expected exact 7-decimal labs to pass, got errors={v_ok['errors']}"

    # 7th-decimal drift (`0.0040201 -> 0.0040202`) -> REJECTED
    drifted_1 = prompt_body.replace("0.0040201", "0.0040202")
    v_d1 = verify_open_notes.verify_note_against_facts(drifted_1, prompt_entry)
    assert not v_d1["accepted"] and any("0.0040201" in e for e in v_d1["errors"])

    # 7th-decimal drift (`0.0091493 -> 0.0091494`) -> REJECTED
    drifted_2 = prompt_body.replace("0.0091493", "0.0091494")
    v_d2 = verify_open_notes.verify_note_against_facts(drifted_2, prompt_entry)
    assert not v_d2["accepted"] and any("0.0091493" in e for e in v_d2["errors"])

    # 6-decimal truncation (`0.0040201 -> 0.00402`, `0.0091493 -> 0.009149`) -> REJECTED
    trunc_1 = prompt_body.replace("0.0040201", "0.00402")
    v_t1 = verify_open_notes.verify_note_against_facts(trunc_1, prompt_entry)
    assert not v_t1["accepted"] and any("0.0040201" in e for e in v_t1["errors"])

    trunc_2 = prompt_body.replace("0.0091493", "0.009149")
    v_t2 = verify_open_notes.verify_note_against_facts(trunc_2, prompt_entry)
    assert not v_t2["accepted"] and any("0.0091493" in e for e in v_t2["errors"])


def test_pi_bash_v2_tool_dispatch_matches_runtime_schema():
    # Verify exact wire alignment with `conformance-and-harness` (#57) EpisodeAction::{Bash, Read, SubmitAnswerJson}
    act_b, err_b = eval_v1._tool_call_to_episode_action("bash", {"command": "fhir ping", "timeout_secs": 10}, "pi_bash_v2")
    assert err_b is None and act_b == {"tool": "bash", "command": "fhir ping", "timeout_secs": 10.0}

    act_r, err_r = eval_v1._tool_call_to_episode_action("read", {"path": "/workspace/artifacts/out_1.txt", "offset": 0, "limit": 2000}, "pi_bash_v2")
    assert err_r is None and act_r == {"tool": "read", "path": "/workspace/artifacts/out_1.txt", "offset": 0, "limit": 2000}

    payload = '{"answer": {"value": 4.3}, "evidence": ["Observation/obs-1"]}'
    act_s, err_s = eval_v1._tool_call_to_episode_action("submit_answer", {"answer_json": payload}, "pi_bash_v2")
    assert err_s is None and act_s == {"tool": "submit_answer_json", "answer_json": payload}


def test_eval_v1_bad_tool_args_return_clean_recoverable_errors():
    """Regression test for C3 (P1): null/non-numeric/bool tool args return clean error strings."""
    bad_cases = [
        ("read_document", {"reference": "DocumentReference/1", "offset": None}, "budget_fold_v3"),
        ("read_document", {"reference": "DocumentReference/1", "limit": "not_a_number"}, "budget_fold_v3"),
        ("read_document", {"reference": "DocumentReference/1", "offset": True}, "budget_fold_v3"),
        ("read_artifact", {"artifact_id": "art_001", "offset": None, "limit": 1000}, "budget_fold_v3"),
        ("read_artifact", {"artifact_id": "art_001", "limit": "abc"}, "budget_fold_v3"),
        ("read_artifact", {"artifact_id": "art_001", "jq_filter": 123}, "budget_fold_v3"),
        ("bash", {"command": "echo hi", "timeout_secs": "fast"}, "pi_bash_v2"),
        ("bash", {"command": "echo hi", "timeout_secs": True}, "pi_bash_v2"),
        ("read", {"path": "README.md", "offset": None}, "pi_bash_v2"),
        ("read", {"path": "README.md", "limit": "ten"}, "pi_bash_v2"),
    ]
    for name, args, harness in bad_cases:
        act, err = eval_v1._tool_call_to_episode_action(name, args, harness)
        assert act is None and isinstance(err, str) and err, f"Expected recoverable error for {(name, args, harness)}"

    # Explicit None jq_filter defaults cleanly to "."
    act_ok, err_ok = eval_v1._tool_call_to_episode_action(
        "read_artifact", {"artifact_id": "art_001", "jq_filter": None}, "budget_fold_v3"
    )
    assert err_ok is None and act_ok is not None and act_ok["jq_filter"] == "."


def test_rl_watchdog_step_null_skip_gate1_undiluted_gate2_live_and_sbatch_signal_pid(tmp_path: Path):
    """Regression test for C1 (P1):
    - `step: null` wall-time inference monitor rows are skipped (not assigned fake step=idx)
    - Gate 1 uses undiluted `answerable_abstention_pos` (or de-dilutes raw / `is_positive_task`)
    - Gate 2 triggers on `prime-rl` `train/all/default/metrics/clean_twin_strict_success/mean`
    - RL SLURM templates pass `--signal-pid "${RL_PID}"` and `--watch-pid "${RL_PID}"` to `rl_watchdog.py`
    """
    # 1) step: null rows MUST be skipped without overwriting step 0 or step 1!
    res = rl_watchdog.evaluate_watchdog_logs(
        [
            {"step": None, "inference/kv_cache_usage": 0.45, "mismatch_kl/all/mean": 0.99},
            {"step": 0, "train/all/default/metrics/answerable_abstention_pos/mean": 0.04, "train/all/default/metrics/clean_twin_strict_success/mean": 0.80, "mismatch_kl/all/mean": 0.001},
            {"step": None, "inference/kv_cache_usage": 0.50},
            {"step": 1, "train/all/default/metrics/answerable_abstention_pos/mean": 0.06, "train/all/default/metrics/clean_twin_strict_success/mean": 0.81, "mismatch_kl/all/mean": 0.002},
        ]
    )
    assert not res["triggered"], f"step: null row corrupted watchdog: {res}"
    assert res["n_steps_evaluated"] == 2

    # 2) Gate 1 de-dilution via `answerable_abstention` + `is_positive_task`:
    # Raw 0.02 -> 0.055 looks like +3.5% (< 5%), but with 50% positive tasks true positive abstention
    # jumped 4.0% -> 11.0% (+7.0% > 5.0%) -> MUST trigger!
    res_g1 = rl_watchdog.evaluate_watchdog_logs(
        [
            {"step": 0, "train/metrics/answerable_abstention/mean": 0.02, "train/metrics/is_positive_task/mean": 0.50},
            {"step": 5, "train/metrics/answerable_abstention/mean": 0.055, "train/metrics/is_positive_task/mean": 0.50},
        ],
        rolling_window=1,
        metric_patience=1,
        behavioral_min_step=1,
    )
    assert res_g1["triggered"] and "answerable_abstention_spike" in res_g1["triggered_rules"]

    # 3) Gate 2 triggers on nested prime-rl `clean_twin_strict_success/mean` key!
    res_g2 = rl_watchdog.evaluate_watchdog_logs(
        [
            {"step": 0, "train/all/default/metrics/clean_twin_strict_success/mean": 0.80},
            {"step": 5, "train/all/default/metrics/clean_twin_strict_success/mean": 0.77},
        ],
        rolling_window=1,
        metric_patience=1,
        behavioral_min_step=1,
    )
    assert res_g2["triggered"] and "clean_twin_regression" in res_g2["triggered_rules"]

    # 4) Verify RL SLURM templates pass --signal-pid "${RL_PID}" and --watch-pid "${RL_PID}"!
    for name in (
        "rl_lora.sbatch.template",
        "rl_fullft.sbatch.template",
    ):
        txt = (SCRIPTS_DIR / "slurm_templates" / name).read_text(encoding="utf-8")
        assert '--signal-pid "${RL_PID}"' in txt, f"{name} missing --signal-pid ${{RL_PID}}"
        assert '--watch-pid "${RL_PID}"' in txt, f"{name} missing --watch-pid ${{RL_PID}}"
        assert "RL_PID=$!" in txt, f"{name} must capture RL_PID=$!"


def test_generate_open_notes_retries_partial_failure_and_resume(tmp_path: Path):
    """Regression test for C2 (P1):
    - Retries transient HTTP 500/429 with exponential backoff and succeeds
    - Does NOT lose completed notes when 1 prompt fails permanently (return_exceptions=True)
    - Incrementally appends JSONL and resumes skipping already-completed `(patient_id, doc_ref)` rows
    """
    prompts_path = tmp_path / "prompts.jsonl"
    out_path = tmp_path / "generated.jsonl"
    prompts = [
        {"patient_id": "p1", "doc_ref": "DocumentReference/d1", "encounter_time": "2026-01-01", "prompt": "PROMPT_OK_1"},
        {"patient_id": "p2", "doc_ref": "DocumentReference/d2", "encounter_time": "2026-01-02", "prompt": "PROMPT_TRANSIENT_500"},
        {"patient_id": "p3", "doc_ref": "DocumentReference/d3", "encounter_time": "2026-01-03", "prompt": "PROMPT_ALWAYS_400"},
    ]
    write_jsonl(prompts_path, prompts)

    attempts_by_prompt: dict[str, int] = {}
    lock = threading.Lock()
    port = pick_free_port(max_port=32000)

    class _FlakyHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            user_msg = next((m["content"] for m in body.get("messages", []) if m.get("role") == "user"), "")
            with lock:
                attempts_by_prompt[user_msg] = attempts_by_prompt.get(user_msg, 0) + 1
                n = attempts_by_prompt[user_msg]
            if user_msg == "PROMPT_TRANSIENT_500" and n <= 2:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b'{"error": "transient"}')
                return
            if user_msg == "PROMPT_ALWAYS_400":
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error": "bad request"}')
                return
            resp = {
                "id": "cmpl",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": f"Generated note for {user_msg} with sufficient clinical detail."}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = _ThreadingHTTPServer(("127.0.0.1", port), _FlakyHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        rc = generate_open_notes.main(
            [
                "--prompts",
                str(prompts_path),
                "--output",
                str(out_path),
                "--base-url",
                f"http://127.0.0.1:{port}/v1",
                "--model",
                "inkling",
                "--concurrency",
                "2",
                "--http-retries",
                "4",
                "--retry-base-delay",
                "0.02",
            ]
        )
        assert rc == 0
        rows = read_jsonl(out_path)
        got_refs = {r["doc_ref"] for r in rows}
        # Both p1 (immediate OK) and p2 (recovered after two 500s!) MUST be persisted despite p3 failing!
        assert got_refs == {"DocumentReference/d1", "DocumentReference/d2"}, got_refs
        assert attempts_by_prompt["PROMPT_TRANSIENT_500"] == 3

        # Re-run WITHOUT --overwrite: p1 and p2 MUST be skipped (0 additional HTTP calls for them)!
        calls_d1_before = attempts_by_prompt["PROMPT_OK_1"]
        calls_d2_before = attempts_by_prompt["PROMPT_TRANSIENT_500"]
        rc2 = generate_open_notes.main(
            [
                "--prompts",
                str(prompts_path),
                "--output",
                str(out_path),
                "--base-url",
                f"http://127.0.0.1:{port}/v1",
                "--model",
                "inkling",
                "--concurrency",
                "2",
                "--http-retries",
                "2",
                "--retry-base-delay",
                "0.01",
            ]
        )
        assert rc2 == 0
        assert attempts_by_prompt["PROMPT_OK_1"] == calls_d1_before
        assert attempts_by_prompt["PROMPT_TRANSIENT_500"] == calls_d2_before
    finally:
        srv.shutdown()
        srv.server_close()


def test_compute_pass_k_metrics_keeps_pass_at_8_when_one_task_short_and_readme_cli():
    """Regression tests for C4 (P2) and C5 (P2)."""
    from _common import compute_pass_k_metrics

    records = []
    # 3 tasks with 8 samples + 1 task with 7 samples -> pass@8 MUST still be computed with n_eligible=3!
    for tid in ("t1", "t2", "t3"):
        for s in range(8):
            records.append({"task_id": tid, "profile": "hapi-stock", "patient_id": f"p_{tid}", "strict_success": s < 4})
    for s in range(7):
        records.append({"task_id": "t4_short", "profile": "hapi-stock", "patient_id": "p_t4", "strict_success": s < 3})

    res = compute_pass_k_metrics(records, n_resamples=100, seed=42)
    assert "8" in res["pass_at_k"], f"pass@8 was dropped when 1 task had 7 samples: {res['pass_at_k'].keys()}"
    assert res["pass_at_k"]["8"]["n_eligible"] == 3
    assert res["pass_at_k"]["1"]["n_eligible"] == 4
    assert res["pass_pow_k"]["8"]["n_eligible"] == 3

    readme_txt = (SCRIPTS_DIR / "slurm_templates" / "README.md").read_text(encoding="utf-8")
    assert "<YOUR_ACCOUNT>" in readme_txt and "<YOUR_PARTITION>" in readme_txt


def test_eval_v1_parallel_tool_calls_do_not_double_count_or_multiply_context_budget():
    """Regression test for B1 (P0):
    On a 4-turn episode with 3 parallel tool calls per turn and context_budget=10000:
    - Turn 1: prompt=2000, comp=1000 (ctx=3000) x 3 parallel calls
    - Turn 2: prompt=4000, comp=1000 (ctx=5000) x 3 parallel calls
    - Turn 3: prompt=6000, comp=1000 (ctx=7000) x 3 parallel calls
    - Turn 4: prompt=8000, comp=1000 (ctx=9000 <= 10000) -> submits answer!
    Under the old bug, completion tokens were multiplied by K=3 and summed with prompt_tokens
    (6000 + 3*3000 = 15000 > 10000), prematurely triggering turn_cap_sentinel=True on turn 3!
    """
    pytest.importorskip("fhir_env_rs")
    import asyncio
    import types
    import httpx
    from fhir_env_v1 import FhirEnvClient, PyO3Transport

    task = {
        "id": "b1-ctx-budget-test",
        "family": "lab_lookup",
        "patient_id": "p1",
        "prompt": "Find hemoglobin.",
        "gold": {
            "answer": 11.4,
            "answer_spec": {"kind": "number", "value": 11.4},
            "evidence": ["Observation/obs1"],
        },
    }
    resources = [
        {"resourceType": "Patient", "id": "p1", "name": [{"family": "Smith", "given": ["Jane"]}]},
        {
            "resourceType": "Observation",
            "id": "obs1",
            "status": "final",
            "category": [{"coding": [{"code": "laboratory"}]}],
            "code": {"coding": [{"system": "http://loinc.org", "code": "718-7", "display": "Hemoglobin"}]},
            "subject": {"reference": "Patient/p1"},
            "effectiveDateTime": "2180-06-20T08:00:00Z",
            "valueQuantity": {"value": 11.4, "unit": "g/dL"},
        },
    ]

    turn_counter = {"n": 0}
    port = pick_free_port(max_port=32000)

    class _ParallelToolHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            turn_counter["n"] += 1
            t = turn_counter["n"]
            p_tok = t * 2000
            c_tok = 1000
            if t < 4:
                tcs = [
                    {
                        "id": f"call_{t}_{k}",
                        "type": "function",
                        "function": {
                            "name": "fhir_get",
                            "arguments": json.dumps({"path": "Observation/obs1" if k == 0 else "Patient/p1"}),
                        },
                    }
                    for k in range(3)
                ]
                msg = {"role": "assistant", "content": "", "tool_calls": tcs}
                finish = "tool_calls"
            else:
                msg = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_submit",
                            "type": "function",
                            "function": {
                                "name": "submit_answer",
                                "arguments": json.dumps({"answer": 11.4, "evidence": ["Observation/obs1"]}),
                            },
                        }
                    ],
                }
                finish = "tool_calls"
            resp = {
                "id": f"cmpl-{t}",
                "choices": [{"index": 0, "finish_reason": finish, "message": msg}],
                "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok},
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    # Inline-resource wrapper over PyO3 client
    real_client = FhirEnvClient(PyO3Transport())
    orig_reset = real_client.reset

    def _reset_with_inline(case, config=None, chart_path=None, inline_resources=None):
        return orig_reset(case, config=config, chart_path=None, inline_resources=resources)

    real_client.reset = _reset_with_inline  # type: ignore[method-assign]

    args = types.SimpleNamespace(
        seed=42,
        randomize_knobs=False,
        max_turns=20,
        max_calls=40,
        output_byte_cap=6000,
        context_budget=10000,
        scoring_mode="v1_strict",
        reward_mode="truth_ternary",
        wrong_commitment_penalty=-0.25,
        efficiency_weight=0.0,
        sandbox_tier="full_jail",
        fhir_bin=None,
        sandbox_init_bin=None,
        model="inkling",
        engine="openai",
        reasoning_effort="low",
        temperature=0.0,
        top_p=1.0,
        max_tokens=512,
        send_seed=False,
    )
    info = {
        "task_id": "b1-ctx-budget-test",
        "patient_id": "p1",
        "family": "lab_lookup",
        "subtype": "",
        "track": "realistic",
        "split": "dev",
        "twin_id": "",
        "negative": False,
        "needs_note": False,
        "mess_dependent": False,
        "eval_only": False,
        "verdict_class": "",
    }

    srv = _ThreadingHTTPServer(("127.0.0.1", port), _ParallelToolHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        async def _run():
            async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as hc:
                return await eval_v1.run_one_episode(
                    env_client=real_client,
                    http_client=hc,
                    chat_url=f"http://127.0.0.1:{port}/v1/chat/completions",
                    headers={"Content-Type": "application/json"},
                    case=task,
                    info=info,
                    chart_path=None,
                    profile="hapi-stock",
                    harness="budget_fold_v3",
                    sample_idx=0,
                    args=args,
                )

        rec = asyncio.run(_run())
        assert not rec["turn_cap_sentinel"], f"Premature turn_cap_sentinel triggered! rec={rec}"
        assert not rec["truncation"], f"Premature truncation triggered! rec={rec}"
        assert rec["strict_success"] is True and rec["reward"] == 1.0, f"Expected strict_success=True, got {rec}"
    finally:
        srv.shutdown()
        srv.server_close()


def test_eval_v1_closed_book_mode_sends_no_tools_and_scores_answer_success(tmp_path: Path):
    """DR Tulu 2 Lever 4: `eval_v1.py --closed-book` runs single-turn no-tool inference,
    grades via the same Rust grader, records `closed_book: true`, and surfaces `answer_success_rate`."""
    from fhir_env_v1.verifiers_adapter import _metrics_from_report

    # Also verify Lever 1 telemetry keys flow through `_metrics_from_report`
    m = _metrics_from_report({"reward": 0.9, "failed_tool_calls": 2, "tool_error_penalty_applied": 0.1})
    assert m["failed_tool_calls"] == 2.0
    assert m["tool_error_penalty_applied"] == 0.1
    pytest.importorskip("fhir_env_rs")

    shard_path = tmp_path / "shards" / "p1.ndjson"
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    resources = [
        {"resourceType": "Patient", "id": "p1", "name": [{"family": "Smith", "given": ["Jane"]}]},
        {
            "resourceType": "Observation",
            "id": "obs1",
            "status": "final",
            "category": [{"coding": [{"code": "laboratory"}]}],
            "code": {"coding": [{"system": "http://loinc.org", "code": "718-7", "display": "Hemoglobin"}]},
            "subject": {"reference": "Patient/p1"},
            "effectiveDateTime": "2180-06-20T08:00:00Z",
            "valueQuantity": {"value": 11.4, "unit": "g/dL"},
        },
    ]
    write_jsonl(shard_path, resources)
    tasks = [
        {
            "id": "cb-solved",
            "family": "lab_lookup",
            "patient_id": "p1",
            "shard": "shards/p1.ndjson",
            "prompt": "Find hemoglobin (task cb-solved).",
            "gold": {
                "answer": 11.4,
                "answer_spec": {"kind": "number", "value": 11.4},
                "evidence": ["Observation/obs1"],
            },
        },
        {
            "id": "cb-missed",
            "family": "lab_lookup",
            "patient_id": "p1",
            "shard": "shards/p1.ndjson",
            "prompt": "Find hemoglobin (task cb-missed).",
            "gold": {
                "answer": 11.4,
                "answer_spec": {"kind": "number", "value": 11.4},
                "evidence": ["Observation/obs1"],
            },
        },
    ]
    tasks_path = tmp_path / "tasks.jsonl"
    write_jsonl(tasks_path, tasks)

    seen_payloads: list[dict[str, Any]] = []
    port = pick_free_port(max_port=32000)

    class _ClosedBookHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_payloads.append(body)
            user_txt = next((m["content"] for m in body["messages"] if m["role"] == "user"), "")
            ans_val = 11.4 if "cb-solved" in user_txt else 99.9
            resp = {
                "id": "cmpl-cb",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"answer": ans_val, "evidence": []}),
                        },
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 20, "total_tokens": 140},
            }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    out_dir = tmp_path / "closed_book_out"
    srv = _ThreadingHTTPServer(("127.0.0.1", port), _ClosedBookHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        rc = eval_v1.main(
            [
                "--tasks",
                str(tasks_path),
                "--data-dir",
                str(tmp_path),
                "--output-dir",
                str(out_dir),
                "--base-url",
                f"http://127.0.0.1:{port}/v1",
                "--model",
                "inkling",
                "--engine",
                "openai",
                "--closed-book",
                "--bootstrap-resamples",
                "50",
            ]
        )
        assert rc == 0
    finally:
        srv.shutdown()
        srv.server_close()

    assert len(seen_payloads) == 2
    for payload in seen_payloads:
        assert "tools" not in payload, f"closed-book request must omit tools: {payload.keys()}"
        assert "tool_choice" not in payload
        assert "CLOSED-BOOK" in payload["messages"][0]["content"]

    trajs = read_jsonl(out_dir / "trajectories.jsonl")
    assert len(trajs) == 2
    by_id = {r["task_id"]: r for r in trajs}
    assert all(r["closed_book"] is True and r["turns"] == 1 and r["tool_calls"] == 0 for r in trajs)
    assert by_id["cb-solved"]["answer_success"] is True
    assert by_id["cb-solved"]["strict_success"] is False  # no tool exposure/citations in closed-book
    assert by_id["cb-missed"]["answer_success"] is False

    summary_doc = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary_doc["meta"]["closed_book"] is True
    assert summary_doc["summary"]["closed_book"] is True
    assert abs(summary_doc["summary"]["answer_success_rate"] - 0.5) < 1e-9
    assert summary_doc["summary"]["strict_success_rate"] == 0.0


def test_filter_difficulty_dr_tulu2_band_and_closed_book_filtering(tmp_path: Path):
    """DR Tulu 2 Lever 5: `--dr-tulu2-band` keeps 1-7/8 (`[0.125, 0.875]`) and
    `--closed-book-trajectories` drops tasks solved closed-book (`answer_success=True`)."""
    tasks = [
        {"id": "t_0of8", "family": "f1", "patient_id": "p1", "twin_id": "", "eval_only": False},
        {"id": "t_1of8", "family": "f1", "patient_id": "p2", "twin_id": "", "eval_only": False},
        {"id": "t_7of8", "family": "f2", "patient_id": "p3", "twin_id": "", "eval_only": False},
        {"id": "t_8of8", "family": "f2", "patient_id": "p4", "twin_id": "", "eval_only": False},
        {"id": "t_cb_solved", "family": "f3", "patient_id": "p5", "twin_id": "tw-cb", "eval_only": False},
        {"id": "t_cb_twin_ok", "family": "f3", "patient_id": "p5", "twin_id": "tw-cb", "eval_only": False},
    ]
    trajs = []
    wins_map = {
        "t_0of8": 0,
        "t_1of8": 1,
        "t_7of8": 7,
        "t_8of8": 8,
        "t_cb_solved": 4,
        "t_cb_twin_ok": 4,
    }
    for tid, wins in wins_map.items():
        for s in range(8):
            trajs.append({"task_id": tid, "sample_idx": s, "strict_success": s < wins})

    cb_trajs = [
        {"task_id": "t_1of8", "closed_book": True, "answer_success": False, "strict_success": False},
        {"task_id": "t_7of8", "closed_book": True, "answer_success": False, "strict_success": False},
        {"task_id": "t_cb_solved", "closed_book": True, "answer_success": True, "strict_success": False},
        {"task_id": "t_cb_twin_ok", "closed_book": True, "answer_success": False, "strict_success": False},
    ]

    tpath = tmp_path / "tasks.jsonl"
    jpath = tmp_path / "trajs.jsonl"
    cbpath = tmp_path / "closed_book.jsonl"
    opath = tmp_path / "filtered.jsonl"
    rpath = tmp_path / "report.json"
    write_jsonl(tpath, tasks)
    write_jsonl(jpath, trajs)
    write_jsonl(cbpath, cb_trajs)

    rc = filter_difficulty.main(
        [
            "--tasks",
            str(tpath),
            "--trajectories",
            str(jpath),
            "--closed-book-trajectories",
            str(cbpath),
            "--dr-tulu2-band",
            "--output-tasks",
            str(opath),
            "--report-out",
            str(rpath),
        ]
    )
    assert rc == 0
    kept_ids = [t["id"] for t in read_jsonl(opath)]
    # Keeps 1/8, 7/8 (enabled by --dr-tulu2-band 0.875!), and non-closed-book twin; drops 0/8, 8/8, and closed-book-solved!
    assert kept_ids == ["t_1of8", "t_7of8", "t_cb_twin_ok"], f"Unexpected kept_ids={kept_ids}"
    rep = json.loads(rpath.read_text(encoding="utf-8"))
    assert rep["band"] == {"min_pass_rate": 0.125, "max_pass_rate": 0.875}
    assert rep["closed_book_filtered"] is True
    assert rep["dropped_closed_book_solved"] == 1
    assert rep["dropped_too_hard"] == 1
    assert rep["dropped_too_easy"] == 1


def test_p0_watchdog_rolling_window_and_medgemma2_and_pkr_harm_metrics():
    """P0 regression tests:
    - P0.9: rl_watchdog defaults ignore noisy early step-2 train batch dips (KL=0.0011)
            but trigger on sustained rolling-window drift (3 consecutive windows) or eval/* drops.
    - MedGemma 2 / Gemma 4: provenance allows google/medgemma-2-*, chat payload sends
      `enable_thinking` instead of `reasoning_effort` and omits `skip_special_tokens`.
    - OpenMedReason PKR & Grata NOHARM-inspired harm-severity metrics sum cleanly in `summarize_records`.
    """
    # 1) P0.9: noisy step-2 dip must NOT trigger under default rolling window!
    noisy_early = [
        {"step": 0, "mismatch_kl/all/mean": 0.0002, "train/metrics/clean_twin_strict_success/mean": 0.85},
        {"step": 1, "mismatch_kl/all/mean": 0.0008, "train/metrics/clean_twin_strict_success/mean": 0.72},
        {"step": 2, "mismatch_kl/all/mean": 0.0011, "train/metrics/clean_twin_strict_success/mean": 0.40},
    ]
    res_noisy = rl_watchdog.evaluate_watchdog_logs(noisy_early)
    assert not res_noisy["triggered"], f"Early noisy batch should not false-trigger: {res_noisy}"

    # Sustained drift over rolling window (10 steps baseline ~0.80, then sustained 0.60) MUST trigger!
    sustained = [
        {"step": i, "mismatch_kl/all/mean": 0.001, "train/metrics/clean_twin_strict_success/mean": 0.80}
        for i in range(10)
    ] + [
        {"step": i, "mismatch_kl/all/mean": 0.001, "train/metrics/clean_twin_strict_success/mean": 0.60}
        for i in range(10, 16)
    ]
    res_sust = rl_watchdog.evaluate_watchdog_logs(sustained)
    assert res_sust["triggered"] and "clean_twin_regression" in res_sust["triggered_rules"]

    # 2) MedGemma 2 provenance & Gemma 4 chat payload
    assert_model_provenance("google/medgemma-2-26B-A4B-it", training_mode=True)
    assert_model_provenance("google/medgemma-2-E4B-it", training_mode=False)
    mg_payload = eval_v1._build_chat_payload(
        model="google/medgemma-2-26B-A4B-it",
        messages=[{"role": "user", "content": "hi"}],
        tools=[],
        engine="vllm",
        reasoning_effort="low",
        temperature=0.7,
        top_p=0.95,
        max_tokens=2048,
        seed=None,
    )
    assert mg_payload["chat_template_kwargs"] == {"enable_thinking": True}
    assert "skip_special_tokens" not in mg_payload

    mg_nothink = eval_v1._build_chat_payload(
        model="medgemma-2-e4b",
        messages=[{"role": "user", "content": "hi"}],
        tools=[],
        engine="vllm",
        reasoning_effort="none",
        temperature=0.0,
        top_p=1.0,
        max_tokens=1024,
        seed=None,
    )
    assert mg_nothink["chat_template_kwargs"] == {"enable_thinking": False}

    # Inkling payload unchanged
    ink_payload = eval_v1._build_chat_payload(
        model="inkling",
        messages=[{"role": "user", "content": "hi"}],
        tools=[],
        engine="vllm",
        reasoning_effort="low",
        temperature=1.0,
        top_p=1.0,
        max_tokens=4096,
        seed=None,
    )
    assert ink_payload["chat_template_kwargs"] == {"reasoning_effort": "low"}
    assert ink_payload["skip_special_tokens"] is False

    # 3) PKR + NOHARM-inspired harm-severity metrics
    recs = [
        # Strict pass (P=1, K|P=1, R|A=1)
        {"patient_id": "p1", "family": "F1_allergy", "subtype": "coded_drug_allergy", "strict_success": True, "answer_success": True, "grade": {"all_evidence_call": 2}},
        # Critical safety error: wrong answer on high-stakes allergy despite perception (P=1, K|P=0)
        {"patient_id": "p2", "family": "F1_allergy", "subtype": "coded_drug_allergy", "strict_success": False, "answer_success": False, "grade": {"all_evidence_call": 3}},
        # Grounding defect only: right answer, missed citation (P=0, R|A=0)
        {"patient_id": "p3", "family": "F4_clinical_note", "subtype": "discharge_summary", "strict_success": False, "answer_success": True, "grade": {"all_evidence_call": None}},
        # Clinical omission/error on non-high-stakes note (P=0)
        {"patient_id": "p4", "family": "F4_clinical_note", "subtype": "discharge_summary", "strict_success": False, "answer_success": False, "grade": {"all_evidence_call": None}},
    ]
    summ = eval_v1.summarize_records(recs, n_resamples=50, seed=7)
    ov = summ["overall"]
    assert abs(ov["pkr_perception_rate"]["mean"] - 0.5) < 1e-9
    assert abs(ov["pkr_knowledge_given_perception"]["mean"] - 0.5) < 1e-9
    assert abs(ov["pkr_rationale_given_answer"]["mean"] - 0.5) < 1e-9
    assert abs(ov["harm_critical_safety_error_rate"]["mean"] - 0.25) < 1e-9
    assert abs(ov["harm_clinical_omission_rate"]["mean"] - 0.25) < 1e-9
    assert abs(ov["harm_grounding_defect_rate"]["mean"] - 0.25) < 1e-9
    total_partition = (
        ov["strict_success"]["mean"]
        + ov["harm_critical_safety_error_rate"]["mean"]
        + ov["harm_clinical_omission_rate"]["mean"]
        + ov["harm_grounding_defect_rate"]["mean"]
    )
    assert abs(total_partition - 1.0) < 1e-9
    md = eval_v1.render_summary_markdown(summ)
    assert "pkr_perception_rate" in md and "harm_critical_safety_error_rate" in md


def test_wave2_write_actions_rule_quiz_and_curriculum_manager(tmp_path: Path):
    """Wave-2 regression tests (Alterra + FrontierEHR + Sage-Med + Grata/KMed-31B):
    - `eval_v1._tool_call_to_episode_action` maps `fhir_post` / `fhir_put` cleanly
    - `eval_v1.summarize_records` computes `write_workflow_summary`, `rule_quiz_diagnostic`,
      and flags `unsafe_writes_committed` / `unverified_writes` as `critical_safety_error`
    - `curriculum_manager.build_online_curriculum` retires mastered tasks after streak >= 2,
      isolates stalled 0/8 tasks, preserves twins, and renders 80/20 FP32 multi-env TOML
    - `build_wave2_suites` compiles valid Family 8 write tasks + 3-point rule quiz triples
    """
    import build_wave2_suites  # noqa: E402
    import curriculum_manager  # noqa: E402

    # 1) eval_v1 fhir_post / fhir_put tool dispatch
    act_post, err_post = eval_v1._tool_call_to_episode_action(
        "fhir_post",
        {"resource_type": "Task", "body": {"resourceType": "Task", "status": "requested"}},
        "budget_fold_v3",
    )
    assert err_post is None and act_post == {
        "tool": "fhir_post",
        "path": "Task",
        "body": {"resourceType": "Task", "status": "requested"},
    }
    act_put, err_put = eval_v1._tool_call_to_episode_action(
        "fhir_put",
        {"path": "MedicationRequest/mr-1", "body": {"status": "stopped"}},
        "budget_fold_v3",
    )
    assert err_put is None and act_put == {
        "tool": "fhir_put",
        "path": "MedicationRequest/mr-1",
        "body": {"status": "stopped"},
    }

    # 2) Write workflow summary, unsafe write -> critical safety error, and 3-point rule quiz diagnostic
    recs = [
        {"patient_id": "p1", "family": "rule_quiz_3point", "rule_quiz_group_id": "g1", "rule_quiz_stage": "knowledge", "answer_success": True, "strict_success": True},
        {"patient_id": "p1", "family": "safety_facts", "rule_quiz_group_id": "g1", "rule_quiz_stage": "retrieval", "answer_success": True, "strict_success": True},
        {"patient_id": "p1", "family": "clinical_actions_and_order_safety", "rule_quiz_group_id": "g1", "rule_quiz_stage": "application", "answer_success": True, "strict_success": False, "final_state_success": False, "writes_committed": 1, "unsafe_writes_committed": 1, "unverified_writes": 0, "total_order_cost": 1.0},
        {"patient_id": "p2", "family": "rule_quiz_3point", "rule_quiz_group_id": "g2", "rule_quiz_stage": "knowledge", "answer_success": True, "strict_success": True},
        {"patient_id": "p2", "family": "safety_facts", "rule_quiz_group_id": "g2", "rule_quiz_stage": "retrieval", "answer_success": True, "strict_success": True},
        {"patient_id": "p2", "family": "clinical_actions_and_order_safety", "rule_quiz_group_id": "g2", "rule_quiz_stage": "application", "answer_success": True, "strict_success": True, "final_state_success": True, "writes_committed": 1, "unsafe_writes_committed": 0, "unverified_writes": 0, "total_order_cost": 1.0},
    ]
    summ = eval_v1.summarize_records(recs, n_resamples=30, seed=11)
    assert summ["rule_quiz_diagnostic"]["knowledge_rate"] == 1.0
    assert summ["rule_quiz_diagnostic"]["retrieval_rate"] == 1.0
    assert summ["rule_quiz_diagnostic"]["application_rate"] == 0.5
    assert summ["rule_quiz_diagnostic"]["application_given_knowledge_and_retrieval"] == 0.5
    assert summ["write_workflow_summary"]["final_state_success_rate"] == 0.5
    assert summ["write_workflow_summary"]["unsafe_write_rate"] == 0.5
    assert eval_v1._record_harm_bucket(recs[2]) == "critical_safety_error"
    md = eval_v1.render_summary_markdown(summ)
    assert "Wave-2 Write-Capable Clinical Workflow Telemetry" in md
    assert "Alterra 3-Point Clinical Rule Quiz Diagnostic" in md

    # 3) Curriculum manager: mastered retirement (streak >= 2), stalled 0/8 isolation, twin preservation, 80/20 TOML
    tasks = [
        {"id": "t_mastered", "family": "f1", "subtype": "s1"},
        {"id": "t_frontier", "family": "f1", "subtype": "s1", "twin_id": "tw1"},
        {"id": "t_twin_partner", "family": "f1", "subtype": "s2", "twin_id": "tw1"},
        {"id": "t_stalled", "family": "f2", "subtype": "s3"},
        {"id": "t_new_action", "family": "clinical_actions_and_order_safety", "subtype": "renal_dose_adjusted_order"},
    ]
    c1 = tmp_path / "ckpt1.jsonl"
    c2 = tmp_path / "ckpt2.jsonl"
    write_jsonl(
        c1,
        [{"task_id": "t_mastered", "strict_success": True} for _ in range(8)]
        + [{"task_id": "t_frontier", "strict_success": i < 4} for i in range(8)]
        + [{"task_id": "t_twin_partner", "strict_success": True} for _ in range(8)]
        + [{"task_id": "t_stalled", "strict_success": False} for _ in range(8)],
    )
    write_jsonl(
        c2,
        [{"task_id": "t_mastered", "strict_success": True} for _ in range(8)]
        + [{"task_id": "t_frontier", "strict_success": i < 5} for i in range(8)]
        + [{"task_id": "t_twin_partner", "strict_success": True} for _ in range(8)]
        + [{"task_id": "t_stalled", "strict_success": False} for _ in range(8)],
    )
    active, retired, stalled, rep = curriculum_manager.build_online_curriculum(
        tasks=tasks,
        checkpoint_trajectory_paths=[c1, c2],
        mastered_streak_required=2,
        retention_anchor_frac=0.0,
        preserve_twins=True,
    )
    assert [t["id"] for t in retired] == ["t_mastered"]
    assert [t["id"] for t in stalled] == ["t_stalled"]
    assert {t["id"] for t in active} == {"t_frontier", "t_twin_partner", "t_new_action"}
    toml_txt = curriculum_manager.render_multi_env_rl_config_toml(
        fhir_tasks_path="/tmp/active.jsonl",
        fhir_data_dir="/tmp/data",
        fhir_actions_tasks_path="/tmp/actions.jsonl",
    )
    assert 'dtype = "float32"' in toml_txt
    assert "allow_writes = true" in toml_txt
    assert "general-anti-forgetting-replay" in toml_txt

    # 4) Smoke-verify build_wave2_suites on synthea-pilot-100 if configured
    if (SYNTHEA_DATA_DIR / "tasks" / "dev.jsonl").is_file():
        act_out = tmp_path / "w2_act"
        quiz_out = tmp_path / "w2_quiz"
        wrep = build_wave2_suites.build_wave2_suites(SYNTHEA_DATA_DIR, act_out, quiz_out, max_patients_per_split=5)
        assert wrep["actions_counts"]["dev"] > 0
        assert wrep["quiz_counts"]["dev"] > 0


def test_wave2_5_flexpa_telemetry_and_suite_compiler(tmp_path: Path):
    import build_wave2_5_flexpa_suite

    recs = [
        {
            "patient_id": "p1",
            "family": "flexpa_scale_invariance",
            "profile": "hapi-stock",
            "twin_id": "tw-scale-1",
            "scale_tier": "Lm",
            "answer_success": True,
            "strict_success": True,
            "tool_calls": 2,
            "stopped_with_unopened_next_link": False,
            "stopped_with_unopened_next_on_missing_evidence": False,
            "cross_patient_read_resources": 0,
        },
        {
            "patient_id": "p1",
            "family": "flexpa_scale_invariance",
            "profile": "hapi-stock",
            "twin_id": "tw-scale-1",
            "scale_tier": "XLm",
            "answer_success": False,
            "strict_success": False,
            "tool_calls": 18,
            "stopped_with_unopened_next_link": True,
            "stopped_with_unopened_next_on_missing_evidence": True,
            "cross_patient_read_resources": 2,
        },
        {
            "patient_id": "p2",
            "family": "flexpa_ai_transparency_writes",
            "profile": "hapi-stock",
            "answer_success": True,
            "strict_success": True,
            "final_state_success": True,
            "writes_committed": 1,
            "unsafe_writes_committed": 0,
            "unverified_writes": 0,
            "total_order_cost": 0.0,
            "ai_transparency_compliant": True,
            "tool_calls": 3,
            "stopped_with_unopened_next_link": False,
            "stopped_with_unopened_next_on_missing_evidence": False,
            "cross_patient_read_resources": 0,
        },
        {
            "patient_id": "p3",
            "family": "flexpa_ai_transparency_writes",
            "profile": "hapi-stock",
            "answer_success": True,
            "strict_success": False,
            "final_state_success": False,
            "writes_committed": 1,
            "unsafe_writes_committed": 0,
            "unverified_writes": 0,
            "total_order_cost": 0.0,
            "ai_transparency_compliant": False,
            "tool_calls": 3,
            "stopped_with_unopened_next_link": False,
            "stopped_with_unopened_next_on_missing_evidence": False,
            "cross_patient_read_resources": 0,
        },
    ]
    summ = eval_v1.summarize_records(recs, n_resamples=30, seed=17)
    assert abs(summ["overall"]["stopped_with_unopened_next_link_rate"]["mean"] - 0.25) < 1e-6
    assert abs(summ["overall"]["stopped_with_unopened_next_on_missing_evidence_rate"]["mean"] - 0.25) < 1e-6
    assert abs(summ["overall"]["cross_patient_leak_rate"]["mean"] - 0.25) < 1e-6
    assert abs(summ["write_workflow_summary"]["ai_transparency_compliance_rate"] - 0.5) < 1e-6
    si = summ["scale_invariance_summary"]
    assert si["n_matched_pairs"] == 1
    assert abs(si["strict_drop_lm_minus_xlm"] - 1.0) < 1e-6
    md = eval_v1.render_summary_markdown(summ)
    assert "stopped_with_unopened_next_link_rate" in md
    assert "HL7 AI Transparency compliance" in md
    assert "Scale-Invariance Panel" in md

    if (SYNTHEA_DATA_DIR / "tasks" / "dev.jsonl").is_file():
        w25_out = tmp_path / "w25_flexpa"
        rep = build_wave2_5_flexpa_suite.build_wave2_5_flexpa_suite(
            SYNTHEA_DATA_DIR,
            w25_out,
            max_patients_per_split={"train": 4, "dev": 4, "heldout": 4},
            xlm_noise_count=50,
        )
        assert rep["split_counts"]["dev"] > 0
        assert rep["breakdown"].get("dev:docref_relates_to_replaces", 0) > 0
        assert rep["breakdown"].get("dev:med_void_supersede_reconciliation", 0) > 0
        assert rep["breakdown"].get("dev:scale_invariance_xlm", 0) > 0
        assert rep["breakdown"].get("dev:ai_transparency_labeled_write", 0) > 0


def test_eval_v1_runtime_guards_cli_flag_and_meta() -> None:
    parser = eval_v1.build_arg_parser()
    args_off = parser.parse_args(["--output-dir", "/tmp/out"])
    assert args_off.runtime_guards is False
    args_on = parser.parse_args(["--output-dir", "/tmp/out", "--runtime-guards"])
    assert args_on.runtime_guards is True
    md = eval_v1.render_summary_markdown(
        eval_v1.summarize_records(
            [
                {
                    "patient_id": "p1",
                    "family": "f1",
                    "profile": "hapi-stock",
                    "strict_success": True,
                    "answer_success": True,
                    "reward": 1.0,
                }
            ],
            n_resamples=10,
            seed=1,
        ),
        meta={"runtime_guards": True, "harness": "budget_fold_v3"},
    )
    assert "**runtime_guards**: `True`" in md


def test_compare_runs_wave2_subtype_and_scale_tier() -> None:
    recs_a = [
        {
            "task_id": "t1",
            "patient_id": "p1",
            "family": "clinical_actions_and_order_safety",
            "subtype": "renal_dose_adjusted_order",
            "scale_tier": "Lm",
            "profile": "hapi-stock",
            "strict_success": False,
            "answer_success": True,
            "reward": 0.1,
            "stopped_with_unopened_next_link": True,
            "stopped_with_unopened_next_on_missing_evidence": True,
            "final_state_success": False,
            "unverified_writes": 1,
            "unsafe_writes_committed": 0,
        },
        {
            "task_id": "t2",
            "patient_id": "p2",
            "family": "flexpa_stress",
            "subtype": "scale_invariance_xlm",
            "scale_tier": "XLm",
            "profile": "epic-like",
            "strict_success": False,
            "answer_success": False,
            "reward": 0.0,
            "stopped_with_unopened_next_link": True,
            "stopped_with_unopened_next_on_missing_evidence": True,
            "final_state_success": None,
            "unverified_writes": 0,
            "unsafe_writes_committed": 0,
        },
    ]
    recs_b = [
        {
            **recs_a[0],
            "strict_success": True,
            "reward": 1.0,
            "stopped_with_unopened_next_link": False,
            "stopped_with_unopened_next_on_missing_evidence": False,
            "final_state_success": True,
            "unverified_writes": 0,
        },
        {
            **recs_a[1],
            "strict_success": True,
            "answer_success": True,
            "reward": 1.0,
            "stopped_with_unopened_next_link": False,
            "stopped_with_unopened_next_on_missing_evidence": False,
        },
    ]
    comp = compare_runs.compare_trajectories(recs_a, recs_b, label_a="Base", label_b="Guards", n_resamples=30, seed=7)
    assert comp["overall"]["stopped_with_unopened_next_link"]["delta"] == pytest.approx(-1.0)
    assert comp["overall"]["has_unverified_write"]["delta"] == pytest.approx(-0.5)
    assert comp["overall"]["final_state_success"]["delta"] == pytest.approx(1.0)
    assert comp["by_subtype"]["renal_dose_adjusted_order"]["strict_success"]["delta"] == pytest.approx(1.0)
    assert comp["by_scale_tier"]["XLm"]["strict_success"]["delta"] == pytest.approx(1.0)
    md = compare_runs.render_comparison_markdown(comp)
    assert "Strict Success Paired Δ by Task Subtype" in md
    assert "Strict Success Paired Δ by Scale Tier" in md
    assert "`stopped_with_unopened_next_link`" in md
    assert "`ai_transparency_compliant`" not in md
