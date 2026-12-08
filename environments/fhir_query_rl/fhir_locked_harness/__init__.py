"""Native local harness: run Verifiers' chat tool loop with the locked interpreter.

Verifiers 0.3.x ships the loop as ``harnesses/null/program.py``. Verifiers 0.4.x
bundles it as ``CHAT_PROGRAM_SOURCE`` and its ``null`` harness installs the
script's PEP 723 dependencies with ``uv sync --script``, which needs PyPI access.
This harness writes the unchanged upstream program into the rollout runtime and
runs it with ``sys.executable`` instead: no uv bootstrap and no network. The
interpreter itself must provide the program's declared dependencies.
"""

import importlib.util
import json
import re
import sys

from pydantic import model_validator
from verifiers.v1.configs.harness import HarnessConfig
from verifiers.v1.dialects.chat import message_to_wire
from verifiers.v1.harness import Harness

try:  # verifiers >= 0.4
    from verifiers.v1.harnesses.utils.launch import CHAT_PROGRAM_SOURCE as PROGRAM
    from verifiers.v1.runtimes.backends.subprocess import (
        SubprocessBackend as LocalRuntime,
    )
except ImportError:  # verifiers 0.3.x
    from verifiers.v1.harnesses.null.harness import PROGRAM_SOURCE as PROGRAM
    from verifiers.v1.runtimes.subprocess import SubprocessRuntime as LocalRuntime

__all__ = ["FhirLockedHarness"]

# Distribution names in the program's PEP 723 header, e.g. "mcp==2.3.0" -> "mcp".
DEPENDENCIES = [
    re.split(r"[\s<>=!~;\[]", requirement, maxsplit=1)[0]
    for requirement in json.loads(
        re.search(r"^# dependencies = (\[.*\])$", PROGRAM, re.MULTILINE).group(1)
    )
]


class FhirLockedHarnessConfig(HarnessConfig):
    id: str = "fhir-locked-harness"

    @model_validator(mode="before")
    @classmethod
    def _explicit_id(cls, data):
        # 0.4.x re-resolves a harness config from its set fields only; an unset
        # id there falls back to the "bash" harness.
        if isinstance(data, dict) and not data.get("id"):
            data = {**data, "id": "fhir-locked-harness"}
        return data


class FhirLockedHarness(Harness[FhirLockedHarnessConfig]):
    APPENDS_SYSTEM_PROMPT = True
    SUPPORTS_MCP = True
    SUPPORTS_RESUME = True
    EXECUTES_CODE = False
    NEEDS_CONTAINER = False

    async def setup(self, runtime):
        # 0.4.x hands harnesses a Runtime view over the provisioned backend.
        if not isinstance(getattr(runtime, "backend", runtime), LocalRuntime):
            raise TypeError(
                "The locked FHIR harness requires the local subprocess runtime"
            )
        missing = [
            name
            for name in DEPENDENCIES
            if importlib.util.find_spec(name.replace("-", "_")) is None
        ]
        if missing:
            raise RuntimeError(
                f"{sys.executable} lacks the tool-loop dependencies "
                + ", ".join(missing)
            )

    async def launch(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data):
        system_prompt, prompt = self.resolve_prompt(data)
        args = [
            f"--base-url={endpoint}",
            f"--api-key={secret}",
            f"--model={ctx.model}",
        ]
        if system_prompt:
            args.append(f"--system-prompt={system_prompt}")
        if mcp_urls:
            args.append(
                "--mcp-config="
                + json.dumps(
                    {
                        "mcpServers": {
                            name: {"url": url, "timeout": self.config.tool_timeout}
                            for name, url in mcp_urls.items()
                        }
                    }
                )
            )
        if isinstance(prompt, str):
            args.append(f"--prompt={prompt}")
        elif prompt is not None:
            path = f".vf-initial-messages-{trace.id}.json"
            await runtime.write(
                path, json.dumps([message_to_wire(m) for m in prompt]).encode()
            )
            args.append(f"--initial-messages-file={path}")
        # One file per rollout, so a shared runtime never reads a half-written one.
        program = f".vf-fhir-tool-loop-{trace.id}.py"
        await runtime.write(program, PROGRAM.encode())
        # 0.3.x runs the rollout's main program through run_program; 0.4.x has run.
        run = getattr(runtime, "run_program", None) or runtime.run
        return await run([sys.executable, program, *args], self.config.resolved_env)
