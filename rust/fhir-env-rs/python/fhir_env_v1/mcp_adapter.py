"""MCP JSON-RPC 2.0 client adapter for `fhir-env-rs` (`/mcp` HTTP or direct PyO3)."""

from __future__ import annotations

from typing import Any

from .client import HttpOpenEnvTransport, PyO3Transport


class FhirMcpClient:
    """Thin MCP JSON-RPC 2.0 client supporting Epic MCP / clinical ecosystem interop."""

    def __init__(self, transport: PyO3Transport | HttpOpenEnvTransport):
        self.transport = transport
        self._id = 0

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._id += 1
        req: dict[str, Any] = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            req["params"] = params
        resp = self.transport.mcp(req)
        if "error" in resp and resp["error"] is not None:
            raise RuntimeError(f"MCP error ({method}): {resp['error']}")
        return resp["result"]

    def initialize(self) -> dict[str, Any]:
        return self._rpc("initialize", {})

    def list_tools(
        self,
        *,
        harness_mode: str | None = None,
        episode_id: str | None = None,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {}
        if harness_mode is not None:
            params["harness_mode"] = harness_mode
        if episode_id is not None:
            params["episode_id"] = episode_id
        return self._rpc("tools/list", params)["tools"]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return self._rpc("tools/call", {"name": name, "arguments": arguments})
