"""Unified Python transport clients for `fhir-env-rs` (PyO3, UDS JSON-RPC, OpenEnv HTTP)."""

from __future__ import annotations

import json
import socket
import urllib.request
from typing import Any


class PyO3Transport:
    """Zero-IPC, GIL-releasing native Rust transport via compiled `fhir_env_rs` abi3 extension."""

    def __init__(self, data_dir: str | None = None, cache_capacity: int = 128):
        import fhir_env_rs  # compiled abi3-py39 shared library

        self._pool = fhir_env_rs.FhirEnvPool(data_dir=data_dir, cache_capacity=cache_capacity)

    def health(self) -> dict[str, Any]:
        return json.loads(self._pool.health_json())

    def schema(self) -> dict[str, Any]:
        return json.loads(self._pool.schema_json())

    def reset(
        self,
        task: dict[str, Any],
        config: dict[str, Any] | None = None,
        chart_path: str | None = None,
        inline_resources: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return json.loads(
            self._pool.reset(
                json.dumps(task),
                json.dumps(config) if config is not None else None,
                chart_path,
                json.dumps(inline_resources) if inline_resources is not None else None,
            )
        )

    def step(
        self,
        episode_id: str,
        action: dict[str, Any],
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> dict[str, Any]:
        return json.loads(
            self._pool.step(
                episode_id,
                json.dumps(action),
                prompt_tokens,
                completion_tokens,
            )
        )

    def grade(self, episode_id: str, final_text: str | None = None) -> dict[str, Any]:
        return json.loads(self._pool.grade(episode_id, final_text))

    def snapshot(self, episode_id: str) -> dict[str, Any]:
        return json.loads(self._pool.snapshot(episode_id))

    def restore(
        self,
        task: dict[str, Any],
        snapshot: dict[str, Any],
        chart_path: str | None = None,
    ) -> str:
        return self._pool.restore(json.dumps(task), json.dumps(snapshot), chart_path)

    def close(self, episode_id: str) -> bool:
        return bool(self._pool.close(episode_id))

    def close_all(self) -> int:
        return int(self._pool.close_all())

    def mcp(self, payload: dict[str, Any]) -> dict[str, Any]:
        return json.loads(self._pool.handle_mcp_json(json.dumps(payload)))


class UdsRpcTransport:
    """Zero-TCP-port Unix Domain Socket JSON-RPC 2.0 client (ideal for SLURM multi-worker prime-rl)."""

    def __init__(self, socket_path: str, timeout: float = 30.0):
        self.socket_path = socket_path
        self.timeout = timeout
        self._req_id = 0

    def _call(self, method: str, params: dict[str, Any]) -> Any:
        self._req_id += 1
        req = {"jsonrpc": "2.0", "id": self._req_id, "method": method, "params": params}
        wire = (json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(self.timeout)
            sock.connect(self.socket_path)
            sock.sendall(wire)
            chunks = []
            while True:
                buf = sock.recv(65536)
                if not buf:
                    break
                chunks.append(buf)
                if b"\n" in buf:
                    break
        raw = b"".join(chunks).split(b"\n", 1)[0]
        reply = json.loads(raw.decode("utf-8"))
        if "error" in reply and reply["error"] is not None:
            raise RuntimeError(f"UDS RPC error ({method}): {reply['error']}")
        return reply["result"]

    def health(self) -> dict[str, Any]:
        return self._call("health", {})

    def schema(self) -> dict[str, Any]:
        return self._call("schema", {})

    def reset(
        self,
        task: dict[str, Any],
        config: dict[str, Any] | None = None,
        chart_path: str | None = None,
        inline_resources: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"task": task}
        if config is not None:
            payload["config"] = config
        if chart_path is not None:
            payload["chart_path"] = chart_path
        if inline_resources is not None:
            payload["inline_resources"] = inline_resources
        return self._call("reset", payload)

    def step(
        self,
        episode_id: str,
        action: dict[str, Any],
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"episode_id": episode_id, "action": action}
        if prompt_tokens is not None:
            payload["prompt_tokens"] = prompt_tokens
        if completion_tokens is not None:
            payload["completion_tokens"] = completion_tokens
        return self._call("step", payload)

    def grade(self, episode_id: str, final_text: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"episode_id": episode_id}
        if final_text is not None:
            payload["final_text"] = final_text
        return self._call("grade", payload)

    def snapshot(self, episode_id: str) -> dict[str, Any]:
        return self._call("snapshot", {"episode_id": episode_id})

    def restore(
        self,
        task: dict[str, Any],
        snapshot: dict[str, Any],
        chart_path: str | None = None,
    ) -> str:
        payload: dict[str, Any] = {"task": task, "snapshot": snapshot}
        if chart_path is not None:
            payload["chart_path"] = chart_path
        return self._call("restore", payload)["episode_id"]

    def close(self, episode_id: str) -> bool:
        return bool(self._call("close", {"episode_id": episode_id})["closed"])

    def close_all(self) -> int:
        return int(self._call("close_all", {})["closed_count"])


class HttpOpenEnvTransport:
    """OpenEnv HTTP JSON transport client (`fhir-env-server serve-http`) for TRL/Unsloth/NeMo Gym."""

    def __init__(self, base_url: str, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _get(self, path: str) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}{path}", method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health(self) -> dict[str, Any]:
        return self._get("/health")

    def schema(self) -> dict[str, Any]:
        return self._get("/schema")

    def reset(
        self,
        task: dict[str, Any],
        config: dict[str, Any] | None = None,
        chart_path: str | None = None,
        inline_resources: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"task": task}
        if config is not None:
            payload["config"] = config
        if chart_path is not None:
            payload["chart_path"] = chart_path
        if inline_resources is not None:
            payload["inline_resources"] = inline_resources
        return self._post("/reset", payload)

    def step(
        self,
        episode_id: str,
        action: dict[str, Any],
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"episode_id": episode_id, "action": action}
        if prompt_tokens is not None:
            payload["prompt_tokens"] = prompt_tokens
        if completion_tokens is not None:
            payload["completion_tokens"] = completion_tokens
        return self._post("/step", payload)

    def grade(self, episode_id: str, final_text: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {"episode_id": episode_id}
        if final_text is not None:
            payload["final_text"] = final_text
        return self._post("/grade", payload)

    def snapshot(self, episode_id: str) -> dict[str, Any]:
        return self._post("/snapshot", {"episode_id": episode_id})

    def restore(
        self,
        task: dict[str, Any],
        snapshot: dict[str, Any],
        chart_path: str | None = None,
    ) -> str:
        payload: dict[str, Any] = {"task": task, "snapshot": snapshot}
        if chart_path is not None:
            payload["chart_path"] = chart_path
        return self._post("/restore", payload)["episode_id"]

    def close(self, episode_id: str) -> bool:
        return bool(self._post("/close", {"episode_id": episode_id})["closed"])

    def close_all(self) -> int:
        return int(self._post("/close_all", {})["closed_count"])

    def mcp(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._post("/mcp", payload)


class FhirEnvClient:
    """Ergonomic facade over PyO3, UDS, or OpenEnv HTTP transport."""

    def __init__(self, transport: PyO3Transport | UdsRpcTransport | HttpOpenEnvTransport):
        self.transport = transport

    def health(self) -> dict[str, Any]:
        return self.transport.health()

    def schema(self) -> dict[str, Any]:
        return self.transport.schema()

    def reset(
        self,
        task: dict[str, Any],
        config: dict[str, Any] | None = None,
        chart_path: str | None = None,
        inline_resources: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return self.transport.reset(task, config=config, chart_path=chart_path, inline_resources=inline_resources)

    def fhir_get(
        self,
        episode_id: str,
        path: str,
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> dict[str, Any]:
        return self.transport.step(
            episode_id,
            {"tool": "fhir_get", "path": path},
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def fhir_post(
        self,
        episode_id: str,
        resource_type: str,
        body: dict[str, Any],
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> dict[str, Any]:
        return self.transport.step(
            episode_id,
            {"tool": "fhir_post", "path": resource_type, "body": body},
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def fhir_put(
        self,
        episode_id: str,
        path: str,
        body: dict[str, Any],
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> dict[str, Any]:
        return self.transport.step(
            episode_id,
            {"tool": "fhir_put", "path": path, "body": body},
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def read_document(
        self,
        episode_id: str,
        reference: str,
        offset: int = 0,
        limit: int = 4000,
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> dict[str, Any]:
        return self.transport.step(
            episode_id,
            {"tool": "read_document", "reference": reference, "offset": offset, "limit": limit},
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def read_artifact(
        self,
        episode_id: str,
        artifact_id: str,
        jq_filter: str = ".",
        offset: int = 0,
        limit: int = 6000,
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> dict[str, Any]:
        return self.transport.step(
            episode_id,
            {
                "tool": "read_artifact",
                "artifact_id": artifact_id,
                "jq_filter": jq_filter,
                "offset": offset,
                "limit": limit,
            },
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def submit_answer(
        self,
        episode_id: str,
        answer: Any,
        evidence: list[str],
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> dict[str, Any]:
        return self.transport.step(
            episode_id,
            {"tool": "submit_answer", "answer": answer, "evidence": evidence},
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def bash(
        self,
        episode_id: str,
        command: str,
        timeout_secs: float | None = 15.0,
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> dict[str, Any]:
        action: dict[str, Any] = {"tool": "bash", "command": command}
        if timeout_secs is not None:
            action["timeout_secs"] = float(timeout_secs)
        return self.transport.step(
            episode_id,
            action,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def read(
        self,
        episode_id: str,
        path: str,
        offset: int = 0,
        limit: int = 6000,
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> dict[str, Any]:
        return self.transport.step(
            episode_id,
            {"tool": "read", "path": path, "offset": offset, "limit": limit},
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def submit_answer_json(
        self,
        episode_id: str,
        answer_json: str,
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> dict[str, Any]:
        return self.transport.step(
            episode_id,
            {"tool": "submit_answer_json", "answer_json": answer_json},
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def step(
        self,
        episode_id: str,
        action: dict[str, Any],
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> dict[str, Any]:
        return self.transport.step(
            episode_id,
            action,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def grade(self, episode_id: str, final_text: str | None = None) -> dict[str, Any]:
        return self.transport.grade(episode_id, final_text=final_text)

    def snapshot(self, episode_id: str) -> dict[str, Any]:
        return self.transport.snapshot(episode_id)

    def restore(
        self,
        task: dict[str, Any],
        snapshot: dict[str, Any],
        chart_path: str | None = None,
    ) -> str:
        return self.transport.restore(task, snapshot, chart_path=chart_path)

    def close(self, episode_id: str) -> bool:
        return self.transport.close(episode_id)

    def close_all(self) -> int:
        return self.transport.close_all()
