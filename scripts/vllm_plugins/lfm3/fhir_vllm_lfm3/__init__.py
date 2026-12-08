"""vLLM general plugin: serve LiquidAI LFM3 (Lfm3ForCausalLM) on vLLM 0.31.0.

Released vLLM lacks LFM3 until vllm-project/vllm#64959 merges. That PR is pure
Python and Triton: lfm3.py and width 5-7 support in the causal-conv1d kernels.
This overlay vendors the PR at head 5f67fbcbb2336b0e551c0df2b4c0eb51b030c553 and
applies it to the installed vLLM at plugin load, in every vLLM process.
"""

LFM3 = "Lfm3ForCausalLM"


def register():
    from vllm import ModelRegistry
    from vllm.model_executor.layers.mamba.ops import causal_conv1d as installed

    from . import causal_conv1d as patched

    # The wrappers look the kernels up as module globals at call time.
    installed._causal_conv1d_fwd_kernel = patched._causal_conv1d_fwd_kernel
    installed._causal_conv1d_update_kernel = patched._causal_conv1d_update_kernel
    if LFM3 not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(LFM3, "fhir_vllm_lfm3.lfm3:Lfm3ForCausalLM")
