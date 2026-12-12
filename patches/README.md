# `prime-rl` Patch: Inkling-2-Mini LoRA Merge-on-Broadcast & Adapter Checkpointing

This directory provides the `prime-rl` patch and offline merge utility developed for training Inkling-2-Mini with LoRA over `fhir_env_v1` (built on top of `PrimeIntellect-ai/prime-rl` PR #4669).

## Contents

- [`prime-rl-inkling2-lora-merge-broadcast.patch`](prime-rl-inkling2-lora-merge-broadcast.patch):
  - Adds `merge_on_broadcast = true` for LoRA weight broadcasts (merges LoRA adapters on the fly into BF16 HF tensors per layer during NCCL/filesystem broadcast, avoiding vLLM LoRA adapter overhead without mutating trainer weights or optimizer state).
  - Adds `save_only_adapter = true` for compact adapter-only DCP checkpoints (~6 GB at `rank=16` vs full FP32 model checkpoints).
  - Extends MoE `GroupedExperts` LoRA support and 48-layer-visit router replay warmup compatibility.
- [`merge_lora_to_bf16.py`](merge_lora_to_bf16.py):
  - Standalone script to merge a saved LoRA-only DCP checkpoint into a base BF16 Hugging Face checkpoint for offline evaluation or quantization.

## Usage

```bash
# 1. Apply the patch to a prime-rl PR #4669 checkout
cd /path/to/prime-rl
git apply /path/to/fhir-env/patches/prime-rl-inkling2-lora-merge-broadcast.patch

# 2. Launch LoRA RL with configs/rl/fhir-v1-lora-rl.toml (set model/data/GPU overrides for your hardware)
# 3. Merge a saved LoRA checkpoint back to BF16 for standalone evaluation
python /path/to/fhir-env/patches/merge_lora_to_bf16.py --help
```
