"""Framework-agnostic thin Python adapters over the single `fhir-env-rs` Rust core.

Supports:
- In-process PyO3 native extension (`fhir_env_rs`, ~20 us step, GIL-released, shared Arc<ChartIndex>)
- Zero-TCP-port Unix Domain Socket JSON-RPC (`fhir-env-server serve-uds`, for prime-rl / verifiers.v1)
- OpenEnv HTTP/WebSocket (`fhir-env-server serve-http`, for TRL / Unsloth / SkyRL / NeMo Gym)
- MCP JSON-RPC 2.0 (`/mcp` or direct PyO3 `handle_mcp_json`, for Epic MCP / clinical ecosystem interop)
- PrimeRL `verifiers.v1` Taskset plugin (`env.taskset.id = "fhir_env_v1"` -> `FhirV1Taskset`)
"""

from .client import FhirEnvClient, HttpOpenEnvTransport, PyO3Transport, UdsRpcTransport
from .mcp_adapter import FhirMcpClient
from .openenv_adapter import OpenEnvFhirEnvironment
from .verifiers_adapter import (
    _HAS_VERIFIERS_V1,
    build_verifiers_v1_classes,
    get_shared_client,
    make_client,
)

__all__ = [
    "FhirEnvClient",
    "PyO3Transport",
    "UdsRpcTransport",
    "HttpOpenEnvTransport",
    "OpenEnvFhirEnvironment",
    "FhirMcpClient",
    "make_client",
    "get_shared_client",
    "build_verifiers_v1_classes",
]

if _HAS_VERIFIERS_V1:
    from .verifiers_adapter import (
        FhirV1State,
        FhirV1Task,
        FhirV1TaskConfig,
        FhirV1TaskData,
        FhirV1Taskset,
        FhirV1TasksetConfig,
        FhirV1ToolConfig,
        FhirV1Toolset,
    )

    __all__ += [
        "FhirV1State",
        "FhirV1TaskData",
        "FhirV1TaskConfig",
        "FhirV1ToolConfig",
        "FhirV1TasksetConfig",
        "FhirV1Toolset",
        "FhirV1Task",
        "FhirV1Taskset",
    ]
