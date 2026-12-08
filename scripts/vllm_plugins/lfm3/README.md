# LFM3 overlay for vLLM 0.31.0

Released vLLM (0.32.0, 2026-10-18) cannot serve `LiquidAI/LFM3-1.7B`. Support is in
[vllm-project/vllm#64959](https://github.com/vllm-project/vllm/pull/64959), open as
of 2026-11-01, and SGLang's is in review as well. The PR is Python and Triton only,
so this directory vendors it, unchanged except for absolute imports:

- `fhir_vllm_lfm3/lfm3.py`: the PR's model at head `5f67fbcb`.
- `fhir_vllm_lfm3/causal_conv1d.py`: vLLM v0.31.0's kernel module with the PR's
  width 5–7 kernel hunks applied (`patch -p1` applies cleanly to v0.31.0 and v0.32.0).
- `fhir_vllm_lfm3-0.1.dist-info/entry_points.txt`: a `vllm.general_plugins` entry,
  discovered on `PYTHONPATH`, so every vLLM process registers the model and swaps in
  the patched kernels before loading weights.

The `lfm3-1.7b` preset puts this directory on the container's `PYTHONPATH`. Remove
the overlay once a vLLM release includes LFM3. vLLM is Apache-2.0; the vendored
files keep their SPDX headers.
