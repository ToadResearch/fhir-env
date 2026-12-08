"""vLLM plugin (load with --tool-parser-plugin): unfuse Harmony channel words.

gpt-oss sometimes writes `to=functions.NAME` followed by `commentary` without the
<|channel|> token. vLLM 0.31.0 then names the tool call `NAMEcommentary`, the
client rejects it as unknown, and the episode loses a turn (13% of gpt-oss calls
in our v0.5 matched cohort). This strips such a fused suffix from function names.
"""

import re
import sys

_FUSED = re.compile(r"(?:commentary|analysis|final)(?:json)?$")


def strip_fused_channel(name):
    stripped = _FUSED.sub("", name)
    return stripped or name


def install():
    from vllm.entrypoints.openai.parser import harmony_utils

    original = harmony_utils.extract_function_from_recipient

    def extract_function_from_recipient(recipient):
        return strip_fused_channel(original(recipient))

    # Modules that imported the function by name (vllm.parser.harmony) keep their
    # own binding, so replace every reference to the original.
    for module in list(sys.modules.values()):
        if getattr(module, "extract_function_from_recipient", None) is original:
            module.extract_function_from_recipient = extract_function_from_recipient


try:
    install()
except ImportError:  # imported outside the serving container, e.g. in tests
    pass
