"""Merge a saved PrimeRL LoRA DCP checkpoint with its base HF model into a standalone BF16 (or FP32) HF directory.

Streams weights layer-by-layer on CPU so even large MoE models (e.g. 26.5B Inkling-2-Mini) merge in a few GB of RAM,
producing a standard HF safetensors directory ready for vLLM evaluation or Unsloth NVFP4/GGUF export.

Usage:
    python tools/merge_lora_to_bf16.py <ckpt_dir> <output_dir> [--base-model <hf_dir>] [--dtype bfloat16|float32] [--overwrite]
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor
from torch.distributed.checkpoint import FileSystemReader
from torch.distributed.checkpoint.state_dict_loader import load as dcp_load
from transformers import AutoConfig
from transformers.utils import SAFE_WEIGHTS_INDEX_NAME

from prime_rl.configs.trainer import LoRAConfig, ModelConfig, TokenizerConfig
from prime_rl.trainer.ckpt import LORA_CHECKPOINT_METADATA_FILE
from prime_rl.trainer.lora import (
    apply_lora_to_model,
    is_lora_key,
    iter_lora_modules,
    merge_lora_into_state_dict,
)
from prime_rl.trainer.models import AutoModelForCausalLMPrimeRL, PreTrainedModelPrimeRL
from prime_rl.utils.logger import get_logger, setup_logger
from prime_rl.utils.weights import resolve_wire_dtype

try:
    from convert_dcp_to_bf16 import (
        _export_config,
        publish_export,
        resolve_dcp_dir,
        resolve_run_configs,
    )
except ImportError:
    from tools.convert_dcp_to_bf16 import (
        _export_config,
        publish_export,
        resolve_dcp_dir,
        resolve_run_configs,
    )

_LAYER_IDX_RE = re.compile(r"\blayers\.(\d+)\.")

_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float32": torch.float32,
    "fp32": torch.float32,
}


def _layer_bucket(key: str) -> int | None:
    match = _LAYER_IDX_RE.search(key)
    return int(match.group(1)) if match is not None else None


def _index_safetensors_dir(model_dir: Path) -> dict[str, Path]:
    """Map every tensor key in ``model_dir`` to its safetensors file without reading tensor data."""
    index_path = model_dir / SAFE_WEIGHTS_INDEX_NAME
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text())["weight_map"]
        return {key: model_dir / filename for key, filename in weight_map.items()}
    key_to_file: dict[str, Path] = {}
    for st_path in sorted(model_dir.glob("*.safetensors")):
        with safe_open(st_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                key_to_file[key] = st_path
    if not key_to_file:
        raise FileNotFoundError(f"No .safetensors files found in base model directory {model_dir}")
    return key_to_file


def _load_keys_from_files(keys: list[str], key_to_file: dict[str, Path]) -> dict[str, Tensor]:
    by_file: dict[Path, list[str]] = defaultdict(list)
    for key in keys:
        by_file[key_to_file[key]].append(key)
    loaded: dict[str, Tensor] = {}
    for st_path, file_keys in by_file.items():
        with safe_open(st_path, framework="pt", device="cpu") as f:
            for key in file_keys:
                loaded[key] = f.get_tensor(key)
    return loaded


def _resolve_lora_and_base(
    dcp_dir: Path,
    base_model_dir: Path | None,
) -> tuple[Path, LoRAConfig, dict[str, Any]]:
    meta_path = dcp_dir / LORA_CHECKPOINT_METADATA_FILE
    lora_meta: dict[str, Any] = json.loads(meta_path.read_text()) if meta_path.is_file() else {}

    run_model_config: ModelConfig | None = None
    try:
        run_model_config, _ = resolve_run_configs(dcp_dir.parent)
    except FileNotFoundError:
        pass

    resolved_base = base_model_dir
    if resolved_base is None:
        candidate = lora_meta.get("base_model_name_or_path") or (
            run_model_config.name if run_model_config is not None else ""
        )
        if candidate:
            resolved_base = Path(candidate)
    if resolved_base is None or not resolved_base.is_dir():
        raise FileNotFoundError(
            f"Could not locate base HF model directory (resolved={resolved_base!r}); pass --base-model <hf_dir>."
        )

    if run_model_config is not None and run_model_config.lora is not None:
        lora_config = run_model_config.lora
    elif lora_meta.get("rank") is not None and (lora_meta.get("modules") or lora_meta.get("target_modules")):
        modules_map = lora_meta.get("modules")
        if isinstance(modules_map, dict) and modules_map:
            # Use exact anchored FQN regexes from `lora_checkpoint.json` so layer-scoped regex
            # targets never over-match untargeted layers when `trainer.json` is absent.
            target_modules = [f"^{re.escape(str(fqn))}$" for fqn in sorted(modules_map.keys())]
        else:
            target_modules = list(lora_meta["target_modules"])
        lora_config = LoRAConfig(
            rank=int(lora_meta["rank"]),
            alpha=float(lora_meta["alpha"]),
            dropout=float(lora_meta.get("dropout", 0.0)),
            target_modules=target_modules,
        )
    else:
        raise ValueError(
            f"Could not determine LoRA configuration from {meta_path} or run configs under {dcp_dir.parent.parent}."
        )

    return resolved_base, lora_config, lora_meta


def _load_dcp_lora_tensors(dcp_dir: Path) -> dict[str, Tensor]:
    """Read all ``app.model.*lora_{A,B}*`` tensors from a DCP checkpoint on CPU in float32."""
    reader = FileSystemReader(dcp_dir)
    metadata = reader.read_metadata()
    lora_template: dict[str, Tensor] = {}
    for fqn, tensor_meta in metadata.state_dict_metadata.items():
        if not fqn.startswith("app.model."):
            continue
        model_key = fqn.removeprefix("app.model.")
        if not is_lora_key(model_key):
            continue
        lora_template[model_key] = torch.empty(tensor_meta.size, dtype=torch.float32)

    if not lora_template:
        raise ValueError(f"No LoRA adapter tensors (lora_A / lora_B) found in DCP checkpoint {dcp_dir}")

    dcp_load(
        {"app": {"model": lora_template}},
        storage_reader=reader,
        no_dist=True,
    )
    return lora_template


def _copy_base_assets(base_model_dir: Path, step_dir: Path, output_dir: Path, dtype: torch.dtype) -> None:
    """Copy config, tokenizer, generation config, and custom code files to the merged export directory."""
    asset_files = (
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
        "special_tokens_map.json",
        "chat_template.jinja",
        "generation_config.json",
        "preprocessor_config.json",
        "processor_config.json",
    )
    for src_dir in (base_model_dir, step_dir):
        if not src_dir.is_dir():
            continue
        for filename in asset_files:
            src = src_dir / filename
            if src.is_file():
                shutil.copyfile(src, output_dir / filename)
        for py_file in src_dir.glob("*.py"):
            shutil.copyfile(py_file, output_dir / py_file.name)

    config_src = base_model_dir / "config.json"
    if config_src.is_file():
        raw = json.loads(config_src.read_text())
        raw["dtype"] = "bfloat16" if dtype == torch.bfloat16 else "float32"
        raw.pop("quantization_config", None)
        if isinstance(raw.get("text_config"), dict):
            raw["text_config"]["dtype"] = raw["dtype"]
            raw["text_config"].pop("quantization_config", None)
        (output_dir / "config.json").write_text(json.dumps(raw, indent=2, sort_keys=True) + "\n")
    else:
        cfg = AutoConfig.from_pretrained(base_model_dir, trust_remote_code=True)
        _export_config(cfg)
        cfg.save_pretrained(output_dir)


def merge_lora_checkpoint_to_hf(
    ckpt_dir: Path,
    output_dir: Path | None = None,
    *,
    base_model_dir: Path | None = None,
    dtype: torch.dtype = torch.bfloat16,
    overwrite: bool = False,
) -> Path:
    """Merge a saved PrimeRL LoRA DCP checkpoint with ``base_model_dir`` into a standalone HF directory."""
    logger = get_logger()
    dcp_dir = resolve_dcp_dir(ckpt_dir)
    step_dir = dcp_dir.parent
    resolved_base, lora_config, _ = _resolve_lora_and_base(dcp_dir, base_model_dir)

    default_out = step_dir / ("weights-merged-bf16" if dtype == torch.bfloat16 else "weights-merged-fp32")
    out_dir = Path(output_dir) if output_dir is not None else default_out
    if out_dir.exists() and any(out_dir.iterdir()) and out_dir.resolve() != default_out.resolve() and not overwrite:
        raise ValueError(f"{out_dir} exists and is non-empty; pass --overwrite to replace it")
    out_dir.parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading LoRA adapters from {dcp_dir}")
    lora_tensors = _load_dcp_lora_tensors(dcp_dir)
    lora_by_bucket: dict[int | None, dict[str, Tensor]] = defaultdict(dict)
    for key, tensor in lora_tensors.items():
        lora_by_bucket[_layer_bucket(key)][key] = tensor

    logger.info(f"Building meta model from {resolved_base} to apply LoRA & HF conversion rules")
    hf_config = AutoConfig.from_pretrained(resolved_base, trust_remote_code=True)
    with torch.device("meta"):
        meta_model = AutoModelForCausalLMPrimeRL.from_config(hf_config, dtype=dtype)
        apply_lora_to_model(meta_model, lora_config)

    keep_in_fp32 = getattr(meta_model, "keep_in_fp32_for_weight_transfer", None)
    key_to_file = _index_safetensors_dir(resolved_base)
    all_base_keys = dict.fromkeys(key_to_file.keys())
    base_is_hf = (
        isinstance(meta_model, PreTrainedModelPrimeRL)
        and meta_model.is_hf_state_dict(all_base_keys)
        and not meta_model.is_prime_state_dict(all_base_keys)
    )

    base_by_bucket: dict[int | None, list[str]] = defaultdict(list)
    for key in key_to_file:
        base_by_bucket[_layer_bucket(key)].append(key)

    ordered_buckets: list[int | None] = [None] + sorted(b for b in base_by_bucket if b is not None)
    consumed_lora_keys: set[str] = set()

    with tempfile.TemporaryDirectory(prefix=f".{out_dir.name}-", dir=out_dir.parent) as tmp:
        staging_dir = Path(tmp)
        _copy_base_assets(resolved_base, step_dir, staging_dir, dtype)

        lora_module_prefixes = [prefix for prefix, _ in iter_lora_modules(meta_model)]
        written_tmp: list[tuple[str, dict[str, int]]] = []
        for bucket in ordered_buckets:
            hf_keys = base_by_bucket.get(bucket, [])
            if not hf_keys:
                continue
            layer_sd = _load_keys_from_files(hf_keys, key_to_file)
            bucket_lora = lora_by_bucket.get(bucket, {})

            # Preserve exact original FP32 base HF tensors (e.g. Inkling-2-Mini `model.llm.attn_res.*`
            # and `model.llm.middle_cycle_cross_pass_*`) bit-for-bit whenever untouched by LoRA,
            # avoiding precision loss from `convert_to_prime` casting FP32 -> BF16 -> FP32!
            preserved_hf_fp32: dict[str, Tensor] = {}
            if base_is_hf:
                active_prefixes = {
                    prefix
                    for prefix in lora_module_prefixes
                    if any(lk.startswith(f"{prefix}.") for lk in bucket_lora)
                }
                for k, v in layer_sd.items():
                    if v.dtype != torch.float32:
                        continue
                    if not active_prefixes:
                        preserved_hf_fp32[k] = v
                    else:
                        probe = {k: torch.empty(v.shape, dtype=v.dtype, device="meta")}
                        meta_model.convert_to_prime(probe)
                        if probe and not any(
                            pk.startswith(f"{p}.") for pk in probe for p in active_prefixes
                        ):
                            preserved_hf_fp32[k] = v

            if base_is_hf:
                meta_model.convert_to_prime(layer_sd)
            if not layer_sd:
                continue
            layer_sd.update(bucket_lora)
            consumed_lora_keys.update(bucket_lora.keys())

            merge_lora_into_state_dict(
                meta_model,
                layer_sd,
                keep_in_fp32=keep_in_fp32,
                default_dtype=dtype,
            )
            for key, value in list(layer_sd.items()):
                if value.is_floating_point():
                    target = resolve_wire_dtype(keep_in_fp32, key, dtype)
                    layer_sd[key] = value.to(target)

            if isinstance(meta_model, PreTrainedModelPrimeRL):
                meta_model.convert_to_hf(layer_sd)

            for key, orig_fp32 in preserved_hf_fp32.items():
                if key in layer_sd and layer_sd[key].dtype == torch.float32:
                    layer_sd[key] = orig_fp32

            tmp_name = f"tmp-shard-{len(written_tmp) + 1:05d}.safetensors"
            contiguous = {key: tensor.contiguous() for key, tensor in layer_sd.items()}
            save_file(contiguous, staging_dir / tmp_name, metadata={"format": "pt"})
            written_tmp.append((tmp_name, {key: tensor.nbytes for key, tensor in contiguous.items()}))
            del contiguous, layer_sd, preserved_hf_fp32

        unconsumed = set(lora_tensors.keys()) - consumed_lora_keys
        if unconsumed:
            raise RuntimeError(f"Some LoRA keys were not matched to any base model layer: {sorted(unconsumed)[:5]}")

        num_shards = len(written_tmp)
        weight_map: dict[str, str] = {}
        total_size = 0
        for idx, (tmp_name, key_sizes) in enumerate(written_tmp, start=1):
            filename = f"model-{idx:05d}-of-{num_shards:05d}.safetensors"
            (staging_dir / tmp_name).rename(staging_dir / filename)
            for key, nbytes in key_sizes.items():
                weight_map[key] = filename
                total_size += nbytes

        index_json = {"metadata": {"total_size": total_size}, "weight_map": weight_map}
        (staging_dir / SAFE_WEIGHTS_INDEX_NAME).write_text(json.dumps(index_json, indent=2, sort_keys=True) + "\n")
        publish_export(staging_dir, out_dir)

    logger.info(f"Exported merged HF model ({len(weight_map)} tensors, {total_size / 1e9:.2f} GB) to {out_dir}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "ckpt_dir",
        type=Path,
        help="LoRA DCP checkpoint directory (<run>/checkpoints/step_<N> or .../step_<N>/trainer)",
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        nargs="?",
        default=None,
        help="Output HF model directory (default: <step_dir>/weights-merged-bf16)",
    )
    parser.add_argument(
        "--base-model",
        type=Path,
        default=None,
        help="Base HF model directory (auto-detected from lora_checkpoint.json or trainer.json when omitted)",
    )
    parser.add_argument(
        "--dtype",
        choices=sorted(_DTYPE_MAP.keys()),
        default="bfloat16",
        help="Export dtype for non-FP32 weights (default: bfloat16)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing non-default output_dir",
    )
    args = parser.parse_args()
    setup_logger("info")
    merge_lora_checkpoint_to_hf(
        args.ckpt_dir,
        args.output_dir,
        base_model_dir=args.base_model,
        dtype=_DTYPE_MAP[args.dtype],
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
