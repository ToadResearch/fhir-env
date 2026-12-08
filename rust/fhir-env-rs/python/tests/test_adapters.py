"""End-to-end smoke test for PyO3, UDS JSON-RPC, OpenEnv HTTP, WebSocket /ws, and MCP /mcp.
Intended to run on Linux environments with `fhir-env-rs` compiled and Landlock/seccomp available.
"""

from __future__ import annotations

import base64
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from fhir_env_v1 import (
    FhirEnvClient,
    FhirMcpClient,
    HttpOpenEnvTransport,
    OpenEnvFhirEnvironment,
    PyO3Transport,
    UdsRpcTransport,
)


def make_fixture():
    note_b64 = base64.b64encode(
        b"Cardiology note: metoprolol 25 mg BID was held on 2180-06-27 due to HR 48."
    ).decode("ascii")
    resources = [
        {"resourceType": "Patient", "id": "p1", "name": [{"family": "Smith", "given": ["Jane"]}]},
        {
            "resourceType": "DocumentReference",
            "id": "doc1",
            "status": "current",
            "type": {"coding": [{"system": "http://loinc.org", "code": "11488-4", "display": "Consult note"}]},
            "category": [{"coding": [{"code": "clinical-note"}]}],
            "subject": {"reference": "Patient/p1"},
            "date": "2180-06-27T11:00:00-04:00",
            "content": [{"attachment": {"contentType": "text/plain", "data": note_b64}}],
        },
        {
            "resourceType": "MedicationRequest",
            "id": "mr1",
            "status": "active",
            "intent": "order",
            "subject": {"reference": "Patient/p1"},
            "authoredOn": "2180-06-25T10:00:00-04:00",
            "medicationCodeableConcept": {
                "coding": [{"system": "http://www.nlm.nih.gov/research/umls/rxnorm", "code": "866924", "display": "Metoprolol"}]
            },
        },
        {
            "resourceType": "Observation",
            "id": "obs-err",
            "status": "entered-in-error",
            "category": [{"coding": [{"code": "laboratory"}]}],
            "code": {"coding": [{"system": "http://loinc.org", "code": "718-7", "display": "Hemoglobin"}]},
            "subject": {"reference": "Patient/p1"},
            "effectiveDateTime": "2180-06-26T08:00:00-04:00",
            "valueQuantity": {"value": 4.2, "unit": "g/dL"},
        },
    ]
    for i in range(30):
        resources.append(
            {
                "resourceType": "Observation",
                "id": f"obs-{i:03d}",
                "status": "final",
                "category": [{"coding": [{"code": "laboratory"}]}],
                "code": {"coding": [{"system": "http://loinc.org", "code": "718-7", "display": "Hemoglobin"}]},
                "subject": {"reference": "Patient/p1"},
                "effectiveDateTime": f"2180-06-{(i % 20) + 1:02d}T08:00:00-04:00",
                "valueQuantity": {"value": round(10.0 + i * 0.1, 1), "unit": "g/dL"},
            }
        )

    task = {
        "id": "py-smoke-conflict-1",
        "family": "medication_history",
        "track": "natural-v1",
        "patient_id": "p1",
        "prompt": "Reconcile metoprolol order status vs clinical notes as of 2180-06-28.",
        "as_of": "2180-06-28",
        "gold": {
            "answer": {
                "kind": "source_conflict",
                "per_source": [
                    {"source": "orders", "status": "active", "refs": ["MedicationRequest/mr1"], "as_of": "2180-06-25"},
                    {"source": "notes", "status": "held", "refs": ["DocumentReference/doc1"], "as_of": "2180-06-27"},
                ],
                "verdict": "sources_disagree",
                "conflict_type": "status_conflict",
                "most_recent_source": "notes",
                "excluded": [{"ref": "Observation/obs-err", "reason": "entered-in-error"}],
            },
            "evidence": ["MedicationRequest/mr1", "DocumentReference/doc1"],
            "evidence_fields": {
                "MedicationRequest/mr1": ["status"],
                "DocumentReference/doc1": ["content"],
            },
            "excluded_evidence": ["Observation/obs-err"],
        },
    }
    return task, resources


def run_episode_flow(client: FhirEnvClient, label: str):
    task, resources = make_fixture()
    reset = client.reset(
        task,
        config={"profile": "hapi-stock", "output_byte_cap": 2500, "randomize_knobs": False},
        inline_resources=resources,
    )
    ep_id = reset["episode_id"]
    assert reset["active_profile"] == "hapi-stock"

    # Large Observation query spills -> inspect via in-process jq!
    s1 = client.fhir_get(ep_id, "Observation?patient=p1&_count=50")
    assert s1["truncated"] is True
    art_id = s1["artifact_id"]
    assert art_id
    s2 = client.read_artifact(
        ep_id,
        art_id,
        jq_filter='[.entry[].resource | select(.status == "entered-in-error") | .id]',
    )
    assert "obs-err" in s2["tool_output"]

    # Read medication order + consult note
    s3 = client.fhir_get(ep_id, "MedicationRequest?patient=p1")
    assert s3["status"] == 200
    s4 = client.read_document(ep_id, "DocumentReference/doc1")
    assert "HR 48" in s4["tool_output"]

    # Submit exact per-source conflict answer -> strict_success=True, reward=1.0
    s5 = client.submit_answer(
        ep_id,
        task["gold"]["answer"],
        ["MedicationRequest/mr1", "DocumentReference/doc1"],
    )
    assert s5["done"] is True
    rep = client.grade(ep_id)
    assert rep["strict_success"] is True, f"{label} grade failed: {rep}"
    assert rep["reward"] == 1.0, f"{label} unexpected reward: {rep}"

    # Verify compact delta snapshot (KB-sized returned/exposed state, never the full 31 MB chart!)
    snap = client.snapshot(ep_id)
    snap_size = len(json.dumps(snap))
    assert snap_size < 131_072, f"snapshot too large: {snap_size}"
    assert client.close(ep_id) is True
    print(f"[PASS] {label}: strict_success=True reward=1.0 snap={snap_size}B")


def test_websocket(host: str, port: int):
    sock = socket.create_connection((host, port), timeout=5)
    try:
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET /ws HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        )
        sock.sendall(req.encode("ascii"))
        resp = b""
        while b"\r\n\r\n" not in resp:
            resp += sock.recv(4096)
        assert b"101 Switching Protocols" in resp, f"WS upgrade failed: {resp!r}"

        # Send masked RFC 6455 text frame: {"jsonrpc":"2.0","id":1,"method":"health","params":{}}
        payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "health", "params": {}}).encode()
        mask = b"\x12\x34\x56\x78"
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        header = bytes([0x81, 0x80 | len(payload)]) + mask
        sock.sendall(header + masked)

        hdr = sock.recv(2)
        assert (hdr[0] & 0x0F) == 1
        length = hdr[1] & 0x7F
        if length == 126:
            length = struct.unpack("!H", sock.recv(2))[0]
        body = b""
        while len(body) < length:
            body += sock.recv(length - len(body))
        msg = json.loads(body.decode("utf-8"))
        assert msg["result"]["ok"] is True
        print(f"[PASS] WebSocket /ws: {msg['result']}")
    finally:
        sock.close()


def run_pi_bash_flow(
    client: FhirEnvClient,
    label: str,
    *,
    fhir_bin: str,
    init_bin: str,
    scratch_root: str,
):
    task, resources = make_fixture()
    cfg = {
        "profile": "hapi-stock",
        "harness_mode": "pi_bash_v2",
        "sandbox_tier": "full_jail",
        "fhir_bin": fhir_bin,
        "sandbox_init_bin": init_bin,
        "scratch_root": scratch_root,
        "output_byte_cap": 2500,
        "randomize_knobs": False,
        "max_turns": 12,
    }
    reset = client.reset(task, config=cfg, inline_resources=resources)
    ep_id = reset["episode_id"]
    assert reset["active_profile"] == "hapi-stock"
    tool_names = [t["function"]["name"] for t in reset["tools_schema"]]
    assert tool_names == ["bash", "read", "submit_answer"], f"Unexpected pi tools: {tool_names}"

    # Budget-fold tool MUST be rejected in pi_bash_v2 mode
    bad_tool = client.fhir_get(ep_id, "Patient/p1")
    assert bad_tool["status"] == 400 and "disabled" in bad_tool["tool_output"].lower()

    # Hostile host-filesystem read & POST write blocked inside FullJail
    hostile = client.bash(ep_id, "cat /etc/shadow 2>&1 || true")
    assert "root:" not in hostile["tool_output"]
    write_try = client.bash(ep_id, "fhir POST Observation")
    assert write_try["status"] != 200

    # Large search spills read-only artifact under /workspace/artifacts/out_*.txt -> inspect via read()
    spilled = client.bash(ep_id, "fhir GET 'Observation?patient=p1&_count=50'")
    assert spilled["truncated"] is True
    art_path = spilled["artifact_id"]
    assert art_path and art_path.startswith("/workspace/artifacts/")
    rd = client.read(ep_id, art_path, offset=0, limit=1500)
    assert rd["status"] == 200 and "Observation" in rd["tool_output"]

    # B2 regression: sequential read() pagination MUST preserve 100% of bytes with ZERO skipped chunks
    # and MUST clamp limit to configured output_byte_cap (2500)!
    ws_write = client.bash(
        ep_id,
        "python3 -c 'open(\"/workspace/page_test.txt\",\"w\").write(\"\".join(f\"LINE_{i:04d}_DATA\\n\" for i in range(400)))'",
    )
    assert ws_write["status"] == 200
    expected_text = "".join(f"LINE_{i:04d}_DATA\n" for i in range(400))
    offset = 0
    reassembled = ""
    for _ in range(30):
        pg = client.read(ep_id, "/workspace/page_test.txt", offset=offset, limit=99999)
        assert pg["status"] == 200
        body = pg["tool_output"].split("\n[TRUNCATED:")[0].split("\n[budget:")[0]
        assert len(body.encode("utf-8")) <= 2500, f"read() ignored output_byte_cap=2500: {len(body)}"
        reassembled += body
        if not pg["truncated"]:
            break
        import re as _re
        m_off = _re.search(r"offset=(\d+)", pg["tool_output"])
        assert m_off, f"missing offset hint in read(): {pg['tool_output'][-200:]}"
        next_off = int(m_off.group(1))
        assert next_off > offset
        offset = next_off
    assert reassembled == expected_text, "pi_bash_v2 read() pagination skipped or corrupted bytes!"

    # Exposure Parity: piping to /dev/null MUST NOT expose MedicationRequest/mr1!
    hidden = client.bash(ep_id, "fhir GET 'MedicationRequest?patient=p1' > /dev/null")
    assert "MedicationRequest/mr1" not in hidden["exposed_delta"]
    bad_grade = client.grade(
        ep_id,
        final_text=json.dumps(
            {
                "answer": task["gold"]["answer"],
                "evidence": ["MedicationRequest/mr1", "DocumentReference/doc1"],
            }
        ),
    )
    assert bad_grade["strict_success"] is False, f"{label} /dev/null exposure bypass!"

    # Legitimate fhir GET | jq + fhir decode-note -> exposes records cleanly!
    med = client.bash(ep_id, "fhir GET 'MedicationRequest?patient=p1' | jq -c '.entry[0].resource'")
    assert med["status"] == 200 and "MedicationRequest/mr1" in med["exposed_delta"]
    note = client.bash(ep_id, "fhir decode-note DocumentReference/doc1 --text")
    assert note["status"] == 200 and "HR 48" in note["tool_output"]
    assert "DocumentReference/doc1" in note["exposed_delta"]

    # Submit via submit_answer(answer_json) -> strict_success=True, reward=1.0!
    ans_json = json.dumps(
        {
            "answer": task["gold"]["answer"],
            "evidence": ["MedicationRequest/mr1", "DocumentReference/doc1"],
        }
    )
    sub = client.submit_answer_json(ep_id, ans_json)
    assert sub["done"] is True
    rep = client.grade(ep_id)
    assert rep["strict_success"] is True, f"{label} grade failed: {rep}"
    assert rep["reward"] == 1.0, f"{label} unexpected reward: {rep}"
    assert client.close(ep_id) is True

    # Turn-cap sentinel test (max_turns=2 -> 3rd non-submit turn ends with sentinel 0.0!)
    cfg_cap = {**cfg, "max_turns": 2}
    r2 = client.reset(task, config=cfg_cap, inline_resources=resources)
    ep2 = r2["episode_id"]
    t1 = client.bash(ep2, "fhir metadata | jq -r .fhirVersion")
    assert t1["soft_warning"] is not None
    t2 = client.bash(ep2, "echo turn2")
    assert t2["done"] is False
    t3 = client.bash(ep2, "echo over_cap")
    assert t3["done"] is True and t3["turn_cap_sentinel"] is True
    rep2 = client.grade(ep2)
    assert rep2["reward"] == 0.0 and rep2["strict_success"] is False
    assert client.close(ep2) is True

    # Verify ZERO leaked fhir-ep-* or fhir-rpc-* directories!
    leaked = [
        p.name
        for p in Path(scratch_root).iterdir()
        if p.name.startswith("fhir-ep-") or p.name.startswith("fhir-rpc-")
    ]
    assert not leaked, f"{label} leaked sandbox dirs: {leaked}"
    print(f"[PASS] {label} (pi_bash_v2 FullJail): strict_success=True reward=1.0 turn_cap=0.0 leaks=0")


def main():
    server_bin = sys.argv[1]
    bin_dir = Path(server_bin).resolve().parent
    fhir_bin = str(bin_dir / "fhir")
    init_bin = str(bin_dir / "fhir-sandbox-init")
    has_pi_bins = sys.platform.startswith("linux") and os.path.isfile(fhir_bin) and os.path.isfile(init_bin)

    # 1. Native PyO3 transport + direct MCP
    pyo3_t = PyO3Transport()
    run_episode_flow(FhirEnvClient(pyo3_t), "PyO3Transport")
    mcp = FhirMcpClient(pyo3_t)
    init = mcp.initialize()
    assert init["serverInfo"]["name"] == "fhir-env-rs"
    tools = mcp.list_tools()
    assert {t["name"] for t in tools} == {"fhir_get", "read_document", "read_artifact", "submit_answer"}
    pi_tools = mcp.list_tools(harness_mode="pi_bash_v2")
    assert {t["name"] for t in pi_tools} == {"bash", "read", "submit_answer"}
    print(f"[PASS] PyO3 MCP: budget_fold={len(tools)} tools, pi_bash_v2={len(pi_tools)} tools")

    if has_pi_bins:
        with tempfile.TemporaryDirectory(prefix="fhir-pi-pyo3-") as td:
            run_pi_bash_flow(
                FhirEnvClient(pyo3_t),
                "PyO3Transport",
                fhir_bin=fhir_bin,
                init_bin=init_bin,
                scratch_root=td,
            )
            # Direct Rust /mcp tools/call in pi_bash_v2 mode!
            task, resources = make_fixture()
            r_mcp = pyo3_t.reset(
                task,
                config={
                    "profile": "hapi-stock",
                    "harness_mode": "pi_bash_v2",
                    "sandbox_tier": "full_jail",
                    "fhir_bin": fhir_bin,
                    "sandbox_init_bin": init_bin,
                    "scratch_root": td,
                    "randomize_knobs": False,
                },
                inline_resources=resources,
            )
            ep_mcp = r_mcp["episode_id"]
            listed = mcp.list_tools(episode_id=ep_mcp)
            assert {t["name"] for t in listed} == {"bash", "read", "submit_answer"}
            c1 = mcp.call_tool("bash", {"episode_id": ep_mcp, "command": "fhir GET 'MedicationRequest?patient=p1' | jq -c '.entry[0].resource'"})
            assert not c1["isError"]
            c2 = mcp.call_tool("bash", {"episode_id": ep_mcp, "command": "fhir decode-note DocumentReference/doc1 --text"})
            assert not c2["isError"] and "HR 48" in c2["content"][0]["text"]
            c2b = mcp.call_tool("bash", {"episode_id": ep_mcp, "command": "fhir GET 'Observation/obs-err' | jq -c ."})
            assert not c2b["isError"] and "obs-err" in c2b["content"][0]["text"]
            c3 = mcp.call_tool(
                "submit_answer",
                {
                    "episode_id": ep_mcp,
                    "answer_json": json.dumps(
                        {
                            "answer": task["gold"]["answer"],
                            "evidence": ["MedicationRequest/mr1", "DocumentReference/doc1"],
                        }
                    ),
                },
            )
            assert not c3["isError"]
            g_mcp = pyo3_t.grade(ep_mcp)
            assert g_mcp["strict_success"] is True and g_mcp["reward"] == 1.0
            pyo3_t.close(ep_mcp)
            print("[PASS] PyO3 MCP pi_bash_v2 (bash/read/submit_answer): reward=1.0")

    # 2. Zero-port UDS JSON-RPC server
    with tempfile.TemporaryDirectory(prefix="fhir-uds-") as td:
        sock_path = str(Path(td) / "env.sock")
        proc = subprocess.Popen(
            [server_bin, "serve-uds", "--socket", sock_path],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        try:
            for _ in range(50):
                if os.path.exists(sock_path):
                    break
                time.sleep(0.05)
            assert os.path.exists(sock_path), "UDS socket did not appear"
            mode = os.stat(sock_path).st_mode & 0o777
            assert mode == 0o600, f"Expected chmod 0600 on UDS, got {oct(mode)}"
            env = OpenEnvFhirEnvironment(mode="uds", endpoint=sock_path)
            run_episode_flow(env.client, "UdsRpcTransport (mode 0600)")
            if has_pi_bins:
                pi_td = str(Path(td) / "pi-scratch")
                os.makedirs(pi_td, exist_ok=True)
                run_pi_bash_flow(
                    env.client,
                    "UdsRpcTransport (mode 0600)",
                    fhir_bin=fhir_bin,
                    init_bin=init_bin,
                    scratch_root=pi_td,
                )
        finally:
            proc.terminate()
            proc.wait(timeout=5)

    # 3. OpenEnv HTTP + WebSocket /ws + /mcp server
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen(
        [server_bin, "serve-http", "--bind", f"127.0.0.1:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        http_t = HttpOpenEnvTransport(f"http://127.0.0.1:{port}")
        for _ in range(50):
            try:
                if http_t.health().get("ok"):
                    break
            except Exception:
                time.sleep(0.05)
        run_episode_flow(FhirEnvClient(http_t), "HttpOpenEnvTransport")
        if has_pi_bins:
            with tempfile.TemporaryDirectory(prefix="fhir-pi-http-") as td:
                run_pi_bash_flow(
                    FhirEnvClient(http_t),
                    "HttpOpenEnvTransport",
                    fhir_bin=fhir_bin,
                    init_bin=init_bin,
                    scratch_root=td,
                )
        http_mcp = FhirMcpClient(http_t)
        assert http_mcp.initialize()["serverInfo"]["name"] == "fhir-env-rs"
        assert {t["name"] for t in http_mcp.list_tools(harness_mode="pi_bash_v2")} == {
            "bash",
            "read",
            "submit_answer",
        }
        print("[PASS] HTTP /mcp initialize + pi_bash_v2 tools/list")
        test_websocket("127.0.0.1", port)
    finally:
        proc.terminate()
        proc.wait(timeout=5)

    print("ALL PYTHON ADAPTER SMOKE TESTS PASSED!")


if __name__ == "__main__":
    main()
