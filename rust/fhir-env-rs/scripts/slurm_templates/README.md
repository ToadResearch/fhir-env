# Generic SLURM Templates for `fhir-env-rs`

These template files show how to run `fhir-env-rs` evaluation, open-note generation,
and reinforcement learning jobs on any SLURM-managed HPC cluster.

## Quick Start

1. Copy the template(s) you need into an untracked local directory (for example, `local/slurm/`):
   ```bash
   mkdir -p local/slurm
   cp rust/fhir-env-rs/scripts/slurm_templates/eval_v1.sbatch.template local/slurm/eval_v1.sbatch
   ```
2. Replace the `#SBATCH` placeholders (`<YOUR_ACCOUNT>`, `<YOUR_PARTITION>`, `<YOUR_GPU_SPEC>`, `<YOUR_LOG_DIR>`)
   with your cluster's values.
3. Pass your paths and model settings via `--export=ALL,...`:
   ```bash
   sbatch --export=ALL,FHIR_ENV_ROOT=/path/to/fhir-env,MODEL_PATH=/path/to/model,TASKS_PATH=/path/to/tasks.jsonl,DATA_DIR=/path/to/data,OUTPUT_DIR=/path/to/out \
     local/slurm/eval_v1.sbatch
   ```

## Included Templates

- `eval_v1.sbatch.template`: Starts a local OpenAI-compatible vLLM server (either from a container image or Python venv) and runs `scripts/eval_v1.py` across FHIR server profiles (`hapi-stock`, `epic-like`, `oracle-like`) with optional `--runtime-guards`.
- `gen_notes.sbatch.template`: Generates and deterministically verifies open clinical notes via `generate_open_notes.py` and `verify_open_notes.py`.
- `rl_lora.sbatch.template`: Runs `prime-rl` LoRA RL training alongside `rl_watchdog.py` for automated stall/collapse monitoring.
- `rl_fullft.sbatch.template`: Runs `prime-rl` full fine-tuning RL alongside `rl_watchdog.py`.
