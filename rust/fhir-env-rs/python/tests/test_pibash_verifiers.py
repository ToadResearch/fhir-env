#!/usr/bin/env python3
"""End-to-end `verifiers.v1` `EnvWorker` cross-PID MCP verification for `harness_mode="pi_bash_v2"`
and zero-regression check for `harness_mode="budget_fold_v3"`.

Intended to run on Linux environments with compiled `fhir-env-rs` binaries and prepared datasets
(configure `FHIR_SYNTHEA_DIR` and `FHIR_MIMIC_DIR` environment variables).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import msgpack
from aiohttp import web
from pydantic import TypeAdapter
from verifiers.v1.harnesses.utils.mcp import mcp_client
from verifiers.v1.mcp.launch import _shared_url_for_rollout
from verifiers.v1.trace import AgentInfo, Trace, TraceTask
from verifiers.v1.utils.loaders import import_taskset, load_environment, resolve_env_config

from fhir_env_v1 import FhirV1State

SYNTHEA_DIR = Path(os.environ.get("FHIR_SYNTHEA_DIR", "data/synthea-pilot-100/realistic"))
MIMIC_DIR = Path(os.environ.get("FHIR_MIMIC_DIR", "data/mimic-eval-v03"))
MIMIC_45MB_PATIENT = "77e10fd0-6a1c-5547-a130-fae1341acf36"


def make_trace(task, env) -> Trace:
    return Trace(
        task=TraceTask(type=type(task).__name__, data=task.data, key=task.key),
        agent=AgentInfo(config=env.config.agent),
        state=FhirV1State(),
    )


def list_sandbox_dirs(scratch_root: Path) -> set[str]:
    if not scratch_root.is_dir():
        return set()
    return {
        p.name
        for p in scratch_root.iterdir()
        if p.name.startswith("fhir-ep-") or p.name.startswith("fhir-rpc-")
    }


def list_live_sandbox_init_procs() -> list[str]:
    out = subprocess.check_output(["ps", "-u", str(os.getuid()), "-o", "pid=,comm="], text=True)
    return [line.strip() for line in out.splitlines() if "fhir-sandbox-in" in line]


def shell_single_quote(s: str) -> str:
    return "'" + s.replace("'", "'\"'\"'") + "'"


async def start_state_channel_server(routes: dict[str, tuple[Trace, TypeAdapter, str]]):
    def _check(request: web.Request) -> str | None:
        route_id = (
            request.headers.get("X-Verifiers-State-Route")
            or request.query.get("route")
            or ""
        )
        if route_id not in routes:
            return None
        _, _, secret = routes[route_id]
        if secret and request.headers.get("Authorization") != f"Bearer {secret}":
            return None
        return route_id

    async def handle_get(request: web.Request) -> web.Response:
        route_id = _check(request)
        if route_id is None:
            return web.json_response({"error": "unauthorized"}, status=401)
        trace, adapter, _ = routes[route_id]
        return web.Response(
            body=adapter.dump_json(trace.state),
            content_type="application/json",
        )

    async def handle_put(request: web.Request) -> web.Response:
        route_id = _check(request)
        if route_id is None:
            return web.json_response({"error": "unauthorized"}, status=401)
        trace, adapter, _ = routes[route_id]
        trace.state = adapter.validate_json(await request.read())
        return web.Response(status=204)

    app = web.Application()
    app.router.add_get("/state", handle_get)
    app.router.add_put("/state", handle_put)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"


async def run_reference_steps_via_pi_bash(
    client,
    task,
    *,
    to_dev_null: bool = False,
    verify_spill_and_read: bool = False,
) -> tuple[bool, bool]:
    """Execute a task's reference steps through the MCP `bash` tool using `fhir` CLI + `jq`."""
    case = task.data.case
    pid = case["patient_id"]
    spilled_and_read = False
    used_decode_note = False

    if verify_spill_and_read:
        # Force >6 KB output to test Layer-5 70/30 truncation + RO /workspace/artifacts spill + read()
        for q in (
            f"Observation?patient={pid}&_count=200",
            f"Encounter?patient={pid}&_count=200",
            f"DocumentReference?patient={pid}&_count=200",
        ):
            res = await client.call_tool("bash", {"command": f"fhir GET {shell_single_quote(q)}"})
            txt = "\n".join(getattr(c, "text", str(c)) for c in res.content)
            m = re.search(r"/workspace/artifacts/out_\d+\.txt", txt)
            if m:
                art_path = m.group(0)
                rd = await client.call_tool("read", {"path": art_path, "offset": 0, "limit": 2000})
                rtxt = "\n".join(getattr(c, "text", str(c)) for c in rd.content)
                assert ("resourceType" in rtxt or '"entry"' in rtxt), (
                    f"Unexpected read() output on {art_path}: {rtxt[:200]}"
                )
                # Also verify artifact is strictly read-only inside jail!
                wtry = await client.call_tool(
                    "bash",
                    {"command": f"echo pwn >> {shell_single_quote(art_path)} 2>&1 || echo RO_BLOCKED"},
                )
                wtxt = "\n".join(getattr(c, "text", str(c)) for c in wtry.content)
                assert "RO_BLOCKED" in wtxt or "Read-only" in wtxt or "Permission denied" in wtxt, (
                    f"Artifact write was NOT blocked: {wtxt[:200]}"
                )
                spilled_and_read = True
                break

    for step in case.get("reference_steps", []):
        path = str(step.get("path", ""))
        if not path:
            continue
        if path.startswith("Binary/") and path.endswith("-b0"):
            doc_id = path[len("Binary/") : -len("-b0")]
            cmd = f"fhir decode-note DocumentReference/{doc_id} --text"
            if to_dev_null:
                cmd += " > /dev/null"
            used_decode_note = True
        else:
            q_escaped = shell_single_quote(path)
            if to_dev_null:
                cmd = f"fhir GET {q_escaped} > /dev/null"
            else:
                # Pipe through jq to verify `fhir GET ... | jq ...` pipeline works cleanly!
                cmd = f"fhir GET {q_escaped} | jq -c ."
        res = await client.call_tool("bash", {"command": cmd, "timeout_secs": 15.0})
        txt = "\n".join(getattr(c, "text", str(c)) for c in res.content)
        # If a single search response truncated away a gold record, read each cited ref explicitly via jq
        if (not to_dev_null) and "[TRUNCATED:" in txt:
            pass
    # For huge shards where a multi-resource bundle got truncated at 6 KB, explicitly fetch each
    # gold clinical ref individually via `fhir GET <ref> | jq -c .` or `fhir decode-note`!
    if not to_dev_null:
        for ev_ref in case.get("gold", {}).get("evidence", []):
            if ev_ref.startswith("DocumentReference/"):
                cmd = f"fhir decode-note {shell_single_quote(ev_ref)} --text"
                used_decode_note = True
            else:
                cmd = f"fhir GET {shell_single_quote(ev_ref)} | jq -c ."
            await client.call_tool("bash", {"command": cmd, "timeout_secs": 15.0})

    return spilled_and_read, used_decode_note


async def main() -> None:
    bin_dir = Path(sys.argv[1]).resolve()
    fhir_bin = str(bin_dir / "fhir")
    init_bin = str(bin_dir / "fhir-sandbox-init")
    server_bin = str(bin_dir / "fhir-env-server")
    for p in (fhir_bin, init_bin, server_bin):
        assert os.path.isfile(p), f"Missing binary: {p}"

    scratch_root = Path(os.environ.get("SLURM_TMPDIR") or "/tmp")
    before_dirs = list_sandbox_dirs(scratch_root)

    print("=" * 80)
    print("CHECK 1: verifiers.v1 DISCOVERY & FhirV1TasksetConfig PROPAGATION (pi_bash_v2 + budget_fold_v3)")
    print("=" * 80)
    ts_mod = import_taskset("fhir_env_v1")
    print(f"  import_taskset('fhir_env_v1') -> {ts_mod}")

    # 1a. Verify top-level pi_bash_v2 config propagation onto BOTH task and tools (EnvWorker contract!)
    pi_syn_cfg = resolve_env_config(
        {
            "taskset": {
                "id": "fhir_env_v1",
                "data_dir": str(SYNTHEA_DIR),
                "split": "dev",
                "harness_mode": "pi_bash_v2",
                "sandbox_tier": "full_jail",
                "fhir_bin": fhir_bin,
                "sandbox_init_bin": init_bin,
                "task": {"profile": "hapi-stock", "randomize_knobs": False, "max_turns": 25},
            },
            "agent": {"harness": {"id": "null"}, "runtime": {"type": "subprocess"}},
        }
    )
    pi_syn_env = load_environment(pi_syn_cfg)
    tc = pi_syn_env.config.taskset.task
    sc = pi_syn_env.taskset.toolsets(pi_syn_env.taskset.config)[0].config
    assert tc.harness_mode == sc.harness_mode == "pi_bash_v2", (tc.harness_mode, sc.harness_mode)
    assert tc.sandbox_tier == sc.sandbox_tier == "full_jail", (tc.sandbox_tier, sc.sandbox_tier)
    assert tc.fhir_bin == sc.fhir_bin == fhir_bin
    assert tc.sandbox_init_bin == sc.sandbox_init_bin == init_bin
    print("  [PASS] FhirV1TasksetConfig @model_validator propagated harness_mode/sandbox_tier/bins to task & tools!")

    syn_tasks = list(pi_syn_env.taskset.load())
    assert len(syn_tasks) >= 150, f"Unexpectedly few synthea dev tasks: {len(syn_tasks)}"
    assert "fhir GET" in syn_tasks[0].data.system_prompt
    assert "submit_answer(answer_json)" in syn_tasks[0].data.system_prompt

    # Verify EnvWorker msgpack TaskData round-trip!
    task_cls = type(pi_syn_env.taskset).task_type()
    data_cls = task_cls.data_type()
    rebuilt = task_cls(
        data_cls.model_validate(msgpack.unpackb(msgpack.packb(syn_tasks[0].data.model_dump(mode="python"), use_bin_type=True), raw=False)),
        pi_syn_env.config.taskset.task,
    )
    assert rebuilt.config.harness_mode == "pi_bash_v2"
    print("  [PASS] EnvWorker msgpack TaskData round-trip preserved pi_bash_v2 config!")

    # Pick a Synthea task that requires BOTH structured FHIR + clinical note decoding!
    syn_note_task = next(
        t
        for t in syn_tasks
        if t.data.info["needs_note"]
        and not t.data.info["negative"]
        and any(r.startswith("DocumentReference/") for r in t.data.case["gold"]["evidence"])
    )

    # Load MIMIC-eval-v03 dev tasks in pi_bash_v2 mode and pick a task on the 45.6 MB shard (`77e10fd0-...`)!
    pi_mim_cfg = resolve_env_config(
        {
            "taskset": {
                "id": "fhir_env_v1",
                "data_dir": str(MIMIC_DIR),
                "split": "dev",
                "harness_mode": "pi_bash_v2",
                "sandbox_tier": "full_jail",
                "fhir_bin": fhir_bin,
                "sandbox_init_bin": init_bin,
                "task": {"profile": "hapi-stock", "randomize_knobs": False, "max_turns": 30},
            },
            "agent": {"harness": {"id": "null"}, "runtime": {"type": "subprocess"}},
        }
    )
    pi_mim_env = load_environment(pi_mim_cfg)
    mim_tasks = list(pi_mim_env.taskset.load())
    mim_45mb_note = next(
        (
            t
            for t in mim_tasks
            if t.data.case["patient_id"] == MIMIC_45MB_PATIENT
            and t.data.info["needs_note"]
            and not t.data.info["negative"]
        ),
        next(
            t
            for t in mim_tasks
            if t.data.case["patient_id"] == MIMIC_45MB_PATIENT and not t.data.info["negative"]
        ),
    )
    shard_sz = Path(mim_45mb_note.data.chart_path).stat().st_size
    print(
        f"  Selected tasks: syn_note={syn_note_task.key} | "
        f"mimic_45mb={mim_45mb_note.key} (patient={MIMIC_45MB_PATIENT}, shard={shard_sz / 1e6:.1f} MB)"
    )
    assert shard_sz > 40_000_000, f"Expected ~45.6 MB MIMIC shard, got {shard_sz}"

    print("\n" + "=" * 80)
    print("CHECK 2: LIVE CROSS-PID MCP SUBPROCESS TESTS (pi_bash_v2 FullJail)")
    print("=" * 80)

    routes: dict[str, tuple[Trace, TypeAdapter, str]] = {}
    runner, state_base = await start_state_channel_server(routes)
    try:
        async with pi_syn_env.shared_tools() as shared:
            assert len(shared) == 1
            srv = next(iter(shared.values()))

            async def open_mcp_for_task(task, env):
                trace = make_trace(task, env)
                await task.setup(trace)
                route_id = uuid.uuid4().hex
                routes[route_id] = (trace, TypeAdapter(type(trace.state)), srv.state_secret)
                url = _shared_url_for_rollout(srv, srv.url, state_base, route_id)
                return trace, route_id, url

            # 2a. Synthea task: verify exact 3 MCP tools, jail security, spill+read, decode-note -> reward=1.0!
            trace_s, rid_s, url_s = await open_mcp_for_task(syn_note_task, pi_syn_env)
            try:
                async with mcp_client({"url": url_s}) as client:
                    tool_list = await client.list_tools()
                    tlist = tool_list.tools if hasattr(tool_list, "tools") else tool_list
                    names = {t.name for t in tlist}
                    assert names == {"bash", "read", "submit_answer"}, f"Wrong pi_bash_v2 MCP tools: {names}"
                    sub_tool = next(t for t in tlist if t.name == "submit_answer")
                    sub_schema = getattr(sub_tool, "input_schema", None) or getattr(sub_tool, "inputSchema", {})
                    assert "answer_json" in sub_schema.get("properties", {}), f"Bad submit_answer schema: {sub_schema}"
                    print(f"  [PASS] MCP tools/list in pi_bash_v2 mode = {sorted(names)} (submit_answer takes answer_json)")

                    # Jail security probes inside live cross-PID MCP `bash` and `read`!
                    host_res = await client.call_tool("bash", {"command": "cat /etc/shadow 2>&1; echo EXIT=$?"})
                    host_txt = "\n".join(getattr(c, "text", str(c)) for c in host_res.content)
                    assert "root:" not in host_txt and (
                        "No such file" in host_txt or "Permission denied" in host_txt or "EXIT=1" in host_txt
                    ), (
                        f"/etc/shadow read was NOT blocked: {host_txt[:200]}"
                    )
                    post_res = await client.call_tool("bash", {"command": "fhir POST Observation"})
                    post_txt = "\n".join(getattr(c, "text", str(c)) for c in post_res.content)
                    assert "[exit_code=2]" in post_txt or "read-only" in post_txt.lower() or "GET" in post_txt, (
                        f"POST write was NOT blocked: {post_txt[:200]}"
                    )
                    esc_res = await client.call_tool("read", {"path": "/etc/passwd"})
                    esc_txt = "\n".join(getattr(c, "text", str(c)) for c in esc_res.content)
                    assert "read error" in esc_txt and "root:" not in esc_txt, f"read(/etc/passwd) leak: {esc_txt[:200]}"
                    print("  [PASS] Jail security inside MCP bash/read: /etc/shadow blocked, POST exit=2 blocked, /etc/passwd blocked!")

                    # Legitimate fhir GET | jq + fhir decode-note + spill/read!
                    spilled_ok, decoded_ok = await run_reference_steps_via_pi_bash(
                        client, syn_note_task, to_dev_null=False, verify_spill_and_read=True
                    )
                    assert decoded_ok, "Expected fhir decode-note on Synthea note task"
                    gold = syn_note_task.data.case["gold"]
                    await client.call_tool(
                        "submit_answer",
                        {"answer_json": json.dumps({"answer": gold["answer"], "evidence": gold["evidence"]})},
                    )
                    assert syn_note_task.episode_stopped(trace_s) is True
            finally:
                routes.pop(rid_s, None)

            assert trace_s.state.creator_pid == os.getpid()
            assert trace_s.state.server_pid != 0 and trace_s.state.server_pid != os.getpid()
            await syn_note_task.finalize(trace_s)
            rew_s = await syn_note_task.workflow_reward(trace_s)
            met_s = await syn_note_task.workflow_metrics(trace_s)
            assert rew_s == 1.0 and met_s["strict_success"] == 1.0, f"Synthea pi_bash failed: rew={rew_s} met={met_s} rep={trace_s.info.get('fhir_v1_grade')}"
            print(f"  [PASS] Synthea pi_bash_v2 cross-PID MCP (spilled_read={spilled_ok}, decode_note={decoded_ok}): reward={rew_s} strict={met_s['strict_success']}")

            # 2b. Exposure Parity check: piping output to /dev/null MUST fail citation exposure!
            trace_dn, rid_dn, url_dn = await open_mcp_for_task(syn_note_task, pi_syn_env)
            try:
                async with mcp_client({"url": url_dn}) as client:
                    await run_reference_steps_via_pi_bash(client, syn_note_task, to_dev_null=True)
                    gold = syn_note_task.data.case["gold"]
                    await client.call_tool(
                        "submit_answer",
                        {"answer_json": json.dumps({"answer": gold["answer"], "evidence": gold["evidence"]})},
                    )
            finally:
                routes.pop(rid_dn, None)
            await syn_note_task.finalize(trace_dn)
            rew_dn = await syn_note_task.workflow_reward(trace_dn)
            met_dn = await syn_note_task.workflow_metrics(trace_dn)
            assert met_dn["strict_success"] == 0.0 and rew_dn <= 0.0, (
                f"/dev/null exposure parity FAILED! rew={rew_dn} met={met_dn}"
            )
            print(f"  [PASS] Exposure Parity (/dev/null redirect): strict_success={met_dn['strict_success']} reward={rew_dn} (citation recall={met_dn['citation_recall']})")

            # 2c. 45.6 MB MIMIC-eval-v03 shard task via cross-PID MCP `pi_bash_v2`!
            trace_m, rid_m, url_m = await open_mcp_for_task(mim_45mb_note, pi_mim_env)
            try:
                async with mcp_client({"url": url_m}) as client:
                    spilled_m, decoded_m = await run_reference_steps_via_pi_bash(
                        client, mim_45mb_note, to_dev_null=False, verify_spill_and_read=True
                    )
                    assert spilled_m, "Expected artifact spill & read() on 45.6 MB MIMIC shard!"
                    gold = mim_45mb_note.data.case["gold"]
                    await client.call_tool(
                        "submit_answer",
                        {"answer_json": json.dumps({"answer": gold["answer"], "evidence": gold["evidence"]})},
                    )
                    assert mim_45mb_note.episode_stopped(trace_m) is True
            finally:
                routes.pop(rid_m, None)
            await mim_45mb_note.finalize(trace_m)
            rew_m = await mim_45mb_note.workflow_reward(trace_m)
            met_m = await mim_45mb_note.workflow_metrics(trace_m)
            assert rew_m == 1.0 and met_m["strict_success"] == 1.0, (
                f"MIMIC 45.6 MB pi_bash failed: rew={rew_m} met={met_m} rep={trace_m.info.get('fhir_v1_grade')}"
            )
            print(f"  [PASS] 45.6 MB MIMIC-eval-v03 pi_bash_v2 cross-PID MCP (spilled_read={spilled_m}, decode_note={decoded_m}): reward={rew_m} strict={met_m['strict_success']}")

            # 2d. Turn-cap sentinel test (max_turns=2 -> 3rd bash call ends episode with sentinel 0.0!)
            cap_task = task_cls(
                syn_note_task.data,
                pi_syn_env.config.taskset.task.model_copy(update={"max_turns": 2}),
            )
            trace_c, rid_c, url_c = await open_mcp_for_task(cap_task, pi_syn_env)
            try:
                async with mcp_client({"url": url_c}) as client:
                    r1 = await client.call_tool("bash", {"command": "fhir metadata | jq -r .fhirVersion"})
                    t1 = "\n".join(getattr(c, "text", str(c)) for c in r1.content)
                    assert "SOFT WARNING" in t1, f"Missing soft warning: {t1}"
                    await client.call_tool("bash", {"command": "echo turn2"})
                    r3 = await client.call_tool("bash", {"command": "echo turn3_over_cap"})
                    t3 = "\n".join(getattr(c, "text", str(c)) for c in r3.content)
                    assert "sentinel 0.0" in t3.lower()
                    assert cap_task.episode_stopped(trace_c) is True
                    assert trace_c.state.turn_cap_sentinel is True
            finally:
                routes.pop(rid_c, None)
            await cap_task.finalize(trace_c)
            rew_c = await cap_task.workflow_reward(trace_c)
            met_c = await cap_task.workflow_metrics(trace_c)
            assert rew_c == 0.0 and met_c["strict_success"] == 0.0
            print(f"  [PASS] Turn-cap sentinel (max_turns=2): reward={rew_c} strict={met_c['strict_success']}")

        # 2e. Live EnvWorker UDS (`0600`) cross-PID MCP rollout in `pi_bash_v2` mode!
        with tempfile.TemporaryDirectory(prefix="fhir-pibash-uds-") as td:
            sock_path = str(Path(td) / "env.sock")
            proc = subprocess.Popen(
                [server_bin, "serve-uds", "--socket", sock_path, "--data-dir", str(SYNTHEA_DIR)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            try:
                for _ in range(50):
                    if os.path.exists(sock_path):
                        break
                    time.sleep(0.05)
                assert os.path.exists(sock_path)
                uds_cfg = resolve_env_config(
                    {
                        "taskset": {
                            "id": "fhir_env_v1",
                            "data_dir": str(SYNTHEA_DIR),
                            "split": "dev",
                            "transport": "uds",
                            "uds_socket": sock_path,
                            "harness_mode": "pi_bash_v2",
                            "sandbox_tier": "full_jail",
                            "fhir_bin": fhir_bin,
                            "sandbox_init_bin": init_bin,
                            "task": {"profile": "hapi-stock", "randomize_knobs": False, "max_turns": 25},
                        },
                        "agent": {"harness": {"id": "null"}, "runtime": {"type": "subprocess"}},
                    }
                )
                uds_env = load_environment(uds_cfg)
                # Build task directly via EnvWorker wire pattern (NO load()!)
                uds_task = task_cls(syn_note_task.data, uds_env.config.taskset.task)
                async with uds_env.shared_tools() as shared_uds:
                    srv_u = next(iter(shared_uds.values()))
                    trace_u = make_trace(uds_task, uds_env)
                    await uds_task.setup(trace_u)
                    rid_u = uuid.uuid4().hex
                    routes[rid_u] = (trace_u, TypeAdapter(type(trace_u.state)), srv_u.state_secret)
                    url_u = _shared_url_for_rollout(srv_u, srv_u.url, state_base, rid_u)
                    try:
                        async with mcp_client({"url": url_u}) as client:
                            await run_reference_steps_via_pi_bash(client, uds_task)
                            gold = uds_task.data.case["gold"]
                            await client.call_tool(
                                "submit_answer",
                                {"answer_json": json.dumps({"answer": gold["answer"], "evidence": gold["evidence"]})},
                            )
                    finally:
                        routes.pop(rid_u, None)
                    await uds_task.finalize(trace_u)
                    rew_u = await uds_task.workflow_reward(trace_u)
                    met_u = await uds_task.workflow_metrics(trace_u)
                    assert rew_u == 1.0 and met_u["strict_success"] == 1.0, (rew_u, met_u)
                    print(f"  [PASS] EnvWorker UDS (0600) cross-PID MCP pi_bash_v2: reward={rew_u} strict={met_u['strict_success']}")
            finally:
                proc.terminate()
                proc.wait(timeout=5)

        # 2f. Zero-regression check: default `budget_fold_v3` mode still exposes exact 4 tools & scores 1.0!
        bf_cfg = resolve_env_config(
            {
                "taskset": {
                    "id": "fhir_env_v1",
                    "data_dir": str(SYNTHEA_DIR),
                    "split": "dev",
                    "task": {"profile": "hapi-stock", "randomize_knobs": False},
                },
                "agent": {"harness": {"id": "null"}, "runtime": {"type": "subprocess"}},
            }
        )
        bf_env = load_environment(bf_cfg)
        assert bf_env.config.taskset.harness_mode == "budget_fold_v3"
        bf_task = task_cls(syn_note_task.data, bf_env.config.taskset.task)
        async with bf_env.shared_tools() as shared_bf:
            srv_bf = next(iter(shared_bf.values()))
            trace_bf = make_trace(bf_task, bf_env)
            await bf_task.setup(trace_bf)
            rid_bf = uuid.uuid4().hex
            routes[rid_bf] = (trace_bf, TypeAdapter(type(trace_bf.state)), srv_bf.state_secret)
            url_bf = _shared_url_for_rollout(srv_bf, srv_bf.url, state_base, rid_bf)
            try:
                async with mcp_client({"url": url_bf}) as client:
                    tlist_bf = await client.list_tools()
                    bf_tools = tlist_bf.tools if hasattr(tlist_bf, "tools") else tlist_bf
                    names_bf = {t.name for t in bf_tools}
                    assert names_bf == {"fhir_get", "read_document", "read_artifact", "submit_answer"}, names_bf
                    for step in bf_task.data.case.get("reference_steps", []):
                        path = step.get("path", "")
                        if path.startswith("Binary/") and path.endswith("-b0"):
                            doc_id = path[len("Binary/") : -len("-b0")]
                            await client.call_tool("read_document", {"reference": f"DocumentReference/{doc_id}"})
                        else:
                            await client.call_tool("fhir_get", {"path": path})
                    gold = bf_task.data.case["gold"]
                    await client.call_tool("submit_answer", {"answer": gold["answer"], "evidence": gold["evidence"]})
            finally:
                routes.pop(rid_bf, None)
            await bf_task.finalize(trace_bf)
            rew_bf = await bf_task.workflow_reward(trace_bf)
            met_bf = await bf_task.workflow_metrics(trace_bf)
            assert rew_bf == 1.0 and met_bf["strict_success"] == 1.0, (rew_bf, met_bf)
            # Verify C1 Gate 1 / Gate 2 metric keys emitted cleanly based on task metadata!
            assert "is_positive_task" in met_bf
            if not bf_task.data.info.get("negative"):
                assert "answerable_abstention_pos" in met_bf
            else:
                assert "answerable_abstention_pos" not in met_bf
            if not bf_task.data.info.get("mess_dependent"):
                assert "clean_twin_strict_success" in met_bf
            else:
                assert "clean_twin_strict_success" not in met_bf
            print(f"  [PASS] Zero-regression budget_fold_v3 cross-PID MCP: tools={sorted(names_bf)} reward={rew_bf}")

            # 2g. Regression test (B4 + B5): 2 parallel tool calls on the SAME cross-PID MCP
            # episode MUST NOT roll back Call 1's exposure/call-count/artifacts!
            trace_par = make_trace(bf_task, bf_env)
            await bf_task.setup(trace_par)
            rid_par = uuid.uuid4().hex
            routes[rid_par] = (trace_par, TypeAdapter(type(trace_par.state)), srv_bf.state_secret)
            url_par = _shared_url_for_rollout(srv_bf, srv_bf.url, state_base, rid_par)
            try:
                async with mcp_client({"url": url_par}) as client:
                    pid_par = bf_task.data.case["patient_id"]
                    r1, r2 = await asyncio.gather(
                        client.call_tool("fhir_get", {"path": f"Patient/{pid_par}"}),
                        client.call_tool("fhir_get", {"path": f"Observation?patient={pid_par}&_count=5"}),
                    )
                    assert r1 and r2
            finally:
                routes.pop(rid_par, None)
            # Both calls MUST survive in snapshot_turn (>=2) and session call_count (>=2)!
            assert trace_par.state.snapshot_turn >= 2, (
                f"Parallel tool call rolled back state! snapshot_turn={trace_par.state.snapshot_turn}"
            )
            sess_calls = int((trace_par.state.delta_snapshot.get("session") or {}).get("call_count", 0))
            assert sess_calls >= 2, f"Parallel tool call lost call_count: {sess_calls}"
            await bf_task.finalize(trace_par)
            print(
                f"  [PASS] Parallel tool calls preserved both calls: turn={trace_par.state.snapshot_turn} calls={sess_calls}"
            )

        # 2h. Regression test (B3): Plain-text exit (NO submit_answer!) in pi_bash_v2 MUST close
        # the MCP subprocess episode and delete $SLURM_TMPDIR dirs IMMEDIATELY on task.finalize()!
        async with pi_syn_env.shared_tools() as shared_cleanup:
            srv_c = next(iter(shared_cleanup.values()))
            dirs_before_c = list_sandbox_dirs(scratch_root)
            trace_c = make_trace(syn_note_task, pi_syn_env)
            await syn_note_task.setup(trace_c)
            rid_c = uuid.uuid4().hex
            routes[rid_c] = (trace_c, TypeAdapter(type(trace_c.state)), srv_c.state_secret)
            url_c = _shared_url_for_rollout(srv_c, srv_c.url, state_base, rid_c)
            try:
                async with mcp_client({"url": url_c}) as client:
                    await client.call_tool("bash", {"command": "echo PLAIN_TEXT_EXIT_PROBE"})
            finally:
                routes.pop(rid_c, None)
            assert trace_c.state.mcp_close_url, "Expected mcp_close_url recorded for live subprocess episode"
            # Finalize WITHOUT ever calling submit_answer -> MUST immediately reap subprocess dirs
            # WHILE shared_tools() MCP server is STILL RUNNING!
            await syn_note_task.finalize(trace_c)
            dirs_after_finalize = list_sandbox_dirs(scratch_root)
            leaked_while_running = sorted(dirs_after_finalize - dirs_before_c)
            assert not leaked_while_running, (
                f"Subprocess episode dirs leaked after finalize() on plain-text exit: {leaked_while_running}"
            )
            print("  [PASS] Non-terminal plain-text exit reaped MCP subprocess sandbox dirs immediately on finalize()!")

        # 2i. Regression test (B6): Token usage forwarding & context_token_budget enforcement in verifiers.v1!
        from verifiers.v1.types import AssistantMessage, Response, ToolCall, Usage

        budget_task_cfg = bf_env.config.taskset.task.model_copy(
            update={"context_token_budget": 5000}
        )
        budget_task = task_cls(syn_note_task.data, budget_task_cfg)
        trace_bud = make_trace(budget_task, bf_env)
        await budget_task.setup(trace_bud)
        try:
            # Turn 1: 2000 prompt + 500 completion = 2500 <= 5000 -> NOT stopped
            resp1 = Response(
                id="r1",
                created=0,
                model="test",
                message=AssistantMessage(
                    content="",
                    tool_calls=[ToolCall(id="tc1", name="fhir_get", arguments='{"path":"metadata"}')],
                ),
                finish_reason="tool_calls",
                usage=Usage(prompt_tokens=2000, completion_tokens=500),
            )
            assert budget_task.track_response_usage(resp1, trace_bud) is False
            assert budget_task.episode_stopped(trace_bud) is False
            assert trace_bud.state.last_prompt_tokens == 2000
            assert trace_bud.state.last_completion_tokens == 500

            # Turn 2: 4000 prompt (includes prior completion!) + 500 completion = 4500 <= 5000 -> NOT stopped!
            resp2 = Response(
                id="r2",
                created=0,
                model="test",
                message=AssistantMessage(
                    content="",
                    tool_calls=[ToolCall(id="tc2", name="fhir_get", arguments='{"path":"metadata"}')],
                ),
                finish_reason="tool_calls",
                usage=Usage(prompt_tokens=3000, cached_input_tokens=1000, completion_tokens=500),
            )
            assert budget_task.track_response_usage(resp2, trace_bud) is False
            assert budget_task.episode_stopped(trace_bud) is False
            assert trace_bud.state.last_prompt_tokens == 4000

            # Turn 3: 4800 prompt + 500 completion = 5300 > 5000 -> STOPPED with turn_cap_sentinel=True & 0.0 reward!
            resp3 = Response(
                id="r3",
                created=0,
                model="test",
                message=AssistantMessage(
                    content="",
                    tool_calls=[ToolCall(id="tc3", name="fhir_get", arguments='{"path":"metadata"}')],
                ),
                finish_reason="tool_calls",
                usage=Usage(prompt_tokens=4800, completion_tokens=500),
            )
            assert budget_task.track_response_usage(resp3, trace_bud) is True
            assert trace_bud.state.turn_cap_sentinel is True
            assert budget_task.episode_stopped(trace_bud) is True
            await budget_task.finalize(trace_bud)
            rew_bud = await budget_task.workflow_reward(trace_bud)
            assert rew_bud == 0.0, f"Expected sentinel 0.0 reward over context_token_budget, got {rew_bud}"
            print("  [PASS] verifiers.v1 context_token_budget enforced accurately without double-counting!")
        finally:
            await budget_task.finalize(trace_bud)
    finally:
        await runner.cleanup()

    # Verify ZERO leaked $SLURM_TMPDIR/fhir-ep-* / fhir-rpc-* dirs and ZERO leaked child processes!
    after_dirs = list_sandbox_dirs(scratch_root)
    leaked_dirs = sorted(after_dirs - before_dirs)
    leaked_procs = list_live_sandbox_init_procs()
    print(f"\n[CLEANUP CHECK] leaked_dirs={leaked_dirs} | leaked_sandbox_procs={leaked_procs}")
    assert not leaked_dirs, f"Leaked sandbox dirs in {scratch_root}: {leaked_dirs}"
    assert not leaked_procs, f"Leaked fhir-sandbox-init procs: {leaked_procs}"
    print("\nALL VERIFIERS.V1 PI-BASH V2 CROSS-PID MCP TESTS PASSED!")


if __name__ == "__main__":
    asyncio.run(main())
