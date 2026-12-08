"""OpenEnv / TRL / NeMo RL thin adapter over `fhir-env-rs`."""

from __future__ import annotations

from typing import Any

from .client import FhirEnvClient, HttpOpenEnvTransport, PyO3Transport, UdsRpcTransport


class OpenEnvFhirEnvironment:
    """Gym/OpenEnv-compatible multi-turn FHIR R4 search environment.

    Works identically over in-process PyO3 (`mode="pyo3"`), zero-port UDS (`mode="uds"`),
    or OpenEnv HTTP (`mode="http"`). Zero chart copying; deterministic grading on close/done.
    """

    def __init__(
        self,
        *,
        mode: str = "pyo3",
        data_dir: str | None = None,
        endpoint: str | None = None,
        cache_capacity: int = 128,
        default_config: dict[str, Any] | None = None,
    ):
        if mode == "pyo3":
            transport = PyO3Transport(data_dir=data_dir, cache_capacity=cache_capacity)
        elif mode == "uds":
            if not endpoint:
                raise ValueError("mode='uds' requires endpoint=<unix socket path>")
            transport = UdsRpcTransport(endpoint)
        elif mode == "http":
            if not endpoint:
                raise ValueError("mode='http' requires endpoint='http://host:port'")
            transport = HttpOpenEnvTransport(endpoint)
        else:
            raise ValueError(f"Unsupported mode: {mode!r}")

        self.client = FhirEnvClient(transport)
        self.default_config = dict(default_config or {})
        self.episode_id: str | None = None

    def reset(
        self,
        task: dict[str, Any],
        config: dict[str, Any] | None = None,
        chart_path: str | None = None,
        inline_resources: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if self.episode_id is not None:
            self.client.close(self.episode_id)
        merged = {**self.default_config, **(config or {})}
        obs = self.client.reset(
            task,
            config=merged or None,
            chart_path=chart_path,
            inline_resources=inline_resources,
        )
        self.episode_id = obs["episode_id"]
        return obs

    def step(
        self,
        action: dict[str, Any],
        *,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
    ) -> dict[str, Any]:
        if self.episode_id is None:
            raise RuntimeError("Call reset() before step()")
        return self.client.step(
            self.episode_id,
            action,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    def grade(self, final_text: str | None = None) -> dict[str, Any]:
        if self.episode_id is None:
            raise RuntimeError("No active episode to grade")
        return self.client.grade(self.episode_id, final_text=final_text)

    def state(self) -> dict[str, Any]:
        if self.episode_id is None:
            raise RuntimeError("No active episode")
        return self.client.snapshot(self.episode_id)

    def close(self) -> None:
        if self.episode_id is not None:
            self.client.close(self.episode_id)
            self.episode_id = None
