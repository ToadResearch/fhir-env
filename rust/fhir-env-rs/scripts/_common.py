"""Shared utilities, provenance guards, and patient-clustered bootstrap statistics
for the Phase B Inkling-2-Mini FHIR v1 evaluation, open-note, and RL launch kit.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import re
import shutil
import socket
import sys
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

_SCRIPTS_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = os.environ.get("FHIR_DATA_DIR", "data")
DEFAULT_BIN_DIR = os.environ.get("FHIR_BIN_DIR", str(_SCRIPTS_REPO_ROOT / "target" / "release"))
DEFAULT_SYNTHEA_PILOT = os.environ.get(
    "FHIR_SYNTHEA_PILOT_DIR", f"{DEFAULT_DATA_ROOT}/synthea-pilot-100/realistic"
)
DEFAULT_SYNTHEA_2K = os.environ.get(
    "FHIR_SYNTHEA_2K_DIR", f"{DEFAULT_DATA_ROOT}/synthea-v1-2k/realistic"
)
DEFAULT_SYNTHEA_2K_RAW = os.environ.get(
    "FHIR_SYNTHEA_2K_RAW_DIR", f"{DEFAULT_DATA_ROOT}/synthea-v1-2k/raw-baseline"
)
DEFAULT_MIMIC_V03 = os.environ.get("FHIR_MIMIC_DIR", f"{DEFAULT_DATA_ROOT}/mimic-eval-v03")
DEFAULT_SERVER_BIN = (
    os.environ.get("FHIR_SERVER_BIN")
    or (
        str(Path(DEFAULT_BIN_DIR) / "fhir-env-server")
        if (Path(DEFAULT_BIN_DIR) / "fhir-env-server").is_file()
        else None
    )
    or shutil.which("fhir-env-server")
    or f"{DEFAULT_BIN_DIR}/fhir-env-server"
)

# Explicitly prohibited Chinese-origin model families (project provenance policy).
_DISALLOWED_MODEL_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?:^|[^a-z0-9])qwen(?:[0-9]|[^a-z]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[^a-z0-9])deepseek(?:[^a-z]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[^a-z0-9])(?:chat)?glm(?:[-_0-9]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[^a-z0-9])zhipu(?:[^a-z]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[^a-z0-9])zai-org(?:[^a-z]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[^a-z0-9])baichuan(?:[^a-z]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[^a-z0-9])internlm(?:[^a-z]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[^a-z0-9])minimax(?:[^a-z]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[^a-z0-9])(?:kimi|moonshot)(?:[^a-z]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[^a-z0-9])(?:yi-1\.5|yi-34b|yi-6b|01-ai)(?:[^a-z]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[^a-z0-9])(?:doubao|seed-oss|bytedance)(?:[^a-z]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[^a-z0-9])(?:ernie|baidu|hunyuan|stepfun|sensenova|abab)(?:[^a-z]|$)", re.IGNORECASE),
    re.compile(r"(?:^|[^a-z0-9])(?:alibaba|tencent|antgroup|inclusionai)(?:[^a-z]|$)", re.IGNORECASE),
)

# Commercial API hosts prohibited in training/open-note generation mode.
_COMMERCIAL_API_HOST_SUFFIXES: tuple[str, ...] = (
    "api.openai.com",
    "openai.azure.com",
    "api.anthropic.com",
    "generativelanguage.googleapis.com",
    "aiplatform.googleapis.com",
    "bedrock-runtime.amazonaws.com",
    "openrouter.ai",
    "api.together.xyz",
    "api.fireworks.ai",
    "api.groq.com",
    "api.mistral.ai",
    "api.cohere.com",
    "api.x.ai",
    "api.perplexity.ai",
    "api.deepseek.com",
    "dashscope.aliyuncs.com",
    "open.bigmodel.cn",
)

_COMMERCIAL_MODEL_PREFIXES: tuple[str, ...] = (
    "claude-",
    "gpt-4",
    "gpt-5",
    "gpt-3.5",
    "o1-",
    "o3-",
    "o4-",
    "gemini-",
)


def bootstrap_fhir_env_paths() -> None:
    """Ensure `fhir_env_v1` and compiled `fhir_env_rs*.so` are importable."""
    here = Path(__file__).resolve()
    # Layout: <repo>/scripts/_common.py -> <repo>/python
    repo_root = here.parents[1] if len(here.parents) >= 2 else here.parent
    py_candidates = [
        repo_root / "python",
    ]
    for cand in py_candidates:
        if cand.is_dir():
            s = str(cand)
            if s not in sys.path:
                sys.path.insert(0, s)
            break

    lib_candidates: list[Path] = []
    if env_lib := os.environ.get("FHIR_ENV_RS_LIB_DIR"):
        lib_candidates.append(Path(env_lib))
    if env_bin := os.environ.get("FHIR_BIN_DIR"):
        lib_candidates.append(Path(env_bin))
    lib_candidates.append(repo_root / "target" / "release")
    if len(here.parents) >= 3:
        lib_candidates.append(here.parents[2] / "bin")
    for cand in lib_candidates:
        if cand.is_dir() and any(cand.glob("fhir_env_rs*.so")):
            s = str(cand)
            if s not in sys.path:
                sys.path.insert(0, s)
            break


def assert_model_provenance(model_name: str, *, training_mode: bool = False) -> None:
    """Enforce project model-provenance rules: ZERO Chinese-origin models anywhere;
    ZERO commercial closed API models in training/open-note generation mode.
    """
    name = (model_name or "").strip()
    if not name:
        raise ValueError("Model name must be non-empty.")
    for pat in _DISALLOWED_MODEL_PATTERNS:
        if pat.search(name):
            raise ValueError(
                f"PROVENANCE POLICY VIOLATION: model {name!r} matches disallowed Chinese-origin "
                f"pattern {pat.pattern!r}. Use Inkling-2-Mini, GPT-OSS-120B, or another approved open model."
            )
    if training_mode:
        lower = name.lower()
        for pref in _COMMERCIAL_MODEL_PREFIXES:
            if lower.startswith(pref) or f"/{pref}" in lower:
                raise ValueError(
                    f"PROVENANCE POLICY VIOLATION: commercial model {name!r} is strictly prohibited "
                    "in training / synthetic note generation mode (eval/audit only)."
                )


def assert_open_training_endpoint(
    model_name: str,
    base_url: str,
    *,
    training_mode: bool = True,
    allow_remote_open_endpoint: bool = False,
) -> None:
    """Validate both model provenance and endpoint locality for open-weight vLLM calls."""
    assert_model_provenance(model_name, training_mode=training_mode)
    parsed = urlparse(base_url)
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError(f"Invalid endpoint URL (missing host): {base_url!r}")

    for suffix in _COMMERCIAL_API_HOST_SUFFIXES:
        if host == suffix or host.endswith(f".{suffix}"):
            if training_mode:
                raise ValueError(
                    f"PROVENANCE POLICY VIOLATION: commercial API endpoint {base_url!r} (host={host!r}) "
                    "is forbidden in training / open-note generation mode. Serve an open-weight model locally via vLLM."
                )

    if training_mode and not allow_remote_open_endpoint:
        is_local = host in ("127.0.0.1", "localhost", "::1", "0.0.0.0")
        is_private_ip = (
            host.startswith("10.")
            or host.startswith("192.168.")
            or bool(re.match(r"^172\.(1[6-9]|2[0-9]|3[0-1])\.", host))
        )
        if not (is_local or is_private_ip):
            raise ValueError(
                f"PROVENANCE POLICY VIOLATION: non-local endpoint {base_url!r} rejected in training mode. "
                "Use a localhost or private-network vLLM server (or pass --allow-remote-open-endpoint for a verified self-hosted open server)."
            )


def pick_free_port(max_port: int = 32000, min_port: int = 10000) -> int:
    """Allocate an available localhost TCP port strictly below `max_port`."""
    for _ in range(128):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = int(s.getsockname()[1])
            if min_port <= port < max_port:
                return port
    # Deterministic fallback scan in [min_port, max_port)
    for port in range(min_port, max_port):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError(f"Could not allocate free localhost port in [{min_port}, {max_port})")


def iter_jsonl(path: Path | str) -> Iterator[dict[str, Any]]:
    """Stream JSON objects from a `.jsonl`, `.ndjson`, `.jsonl.gz`, or `.ndjson.gz` file."""
    p = Path(path)
    opener = gzip.open if p.name.endswith(".gz") else open
    with opener(p, "rt", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                yield json.loads(s)


def read_jsonl(path: Path | str, limit: int | None = None) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for row in iter_jsonl(path):
        out.append(row)
        if limit is not None and len(out) >= limit:
            break
    return out


def write_jsonl(path: Path | str, rows: Iterable[dict[str, Any]]) -> int:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if p.name.endswith(".gz") else open
    n = 0
    with opener(p, "wt", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def atomic_write_text(path: Path | str, text: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(p)


def atomic_write_json(path: Path | str, payload: Any) -> None:
    atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Patient-clustered bootstrap & multi-sample reliability statistics (no scipy)
# ---------------------------------------------------------------------------


def patient_cluster_bootstrap(
    values: Sequence[float],
    patient_ids: Sequence[str],
    *,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Compute mean and patient-clustered bootstrap 95% CI over arbitrary scalar observations.

    Resamples `patient_id` clusters with replacement (preserving within-patient correlation),
    computing the weighted mean across all observations belonging to sampled clusters.
    """
    if len(values) != len(patient_ids):
        raise ValueError("values and patient_ids must have equal length")
    n_obs = len(values)
    if n_obs == 0:
        return {
            "mean": None,
            "ci_low": None,
            "ci_high": None,
            "std": None,
            "n_obs": 0,
            "n_patients": 0,
            "n_resamples": n_resamples,
        }

    clusters: dict[str, list[float]] = defaultdict(list)
    for v, pid in zip(values, patient_ids):
        clusters[str(pid or "__unknown__")].append(float(v))

    cluster_sums = np.array([sum(vs) for vs in clusters.values()], dtype=np.float64)
    cluster_counts = np.array([len(vs) for vs in clusters.values()], dtype=np.float64)
    n_patients = len(clusters)
    point = float(cluster_sums.sum() / cluster_counts.sum())

    if n_patients <= 1 or n_resamples <= 0:
        return {
            "mean": point,
            "ci_low": point,
            "ci_high": point,
            "std": 0.0,
            "n_obs": n_obs,
            "n_patients": n_patients,
            "n_resamples": n_resamples,
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_patients, size=(n_resamples, n_patients))
    boot_sums = cluster_sums[idx].sum(axis=1)
    boot_counts = cluster_counts[idx].sum(axis=1)
    boot_means = boot_sums / np.maximum(boot_counts, 1.0)

    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    std = float(np.std(boot_means, ddof=1)) if n_resamples > 1 else 0.0
    return {
        "mean": point,
        "ci_low": lo,
        "ci_high": hi,
        "std": std,
        "n_obs": n_obs,
        "n_patients": n_patients,
        "n_resamples": n_resamples,
    }


def paired_patient_cluster_bootstrap(
    values_a: Sequence[float],
    values_b: Sequence[float],
    patient_ids: Sequence[str],
    *,
    n_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Paired patient-clustered bootstrap for Δ = mean(B) - mean(A) with 95% CI and two-sided p."""
    if not (len(values_a) == len(values_b) == len(patient_ids)):
        raise ValueError("values_a, values_b, and patient_ids must have equal length")
    n_pairs = len(values_a)
    if n_pairs == 0:
        return {
            "mean_a": None,
            "mean_b": None,
            "delta": None,
            "ci_low": None,
            "ci_high": None,
            "std": None,
            "p_two_sided": None,
            "n_pairs": 0,
            "n_patients": 0,
            "n_resamples": n_resamples,
        }

    clusters_a: dict[str, list[float]] = defaultdict(list)
    clusters_b: dict[str, list[float]] = defaultdict(list)
    for va, vb, pid in zip(values_a, values_b, patient_ids):
        key = str(pid or "__unknown__")
        clusters_a[key].append(float(va))
        clusters_b[key].append(float(vb))

    keys = sorted(clusters_a.keys())
    sums_a = np.array([sum(clusters_a[k]) for k in keys], dtype=np.float64)
    sums_b = np.array([sum(clusters_b[k]) for k in keys], dtype=np.float64)
    counts = np.array([len(clusters_a[k]) for k in keys], dtype=np.float64)
    n_patients = len(keys)
    total_n = float(counts.sum())
    mean_a = float(sums_a.sum() / total_n)
    mean_b = float(sums_b.sum() / total_n)
    delta = mean_b - mean_a

    if n_patients <= 1 or n_resamples <= 0:
        return {
            "mean_a": mean_a,
            "mean_b": mean_b,
            "delta": delta,
            "ci_low": delta,
            "ci_high": delta,
            "std": 0.0,
            "p_two_sided": 1.0,
            "n_pairs": n_pairs,
            "n_patients": n_patients,
            "n_resamples": n_resamples,
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_patients, size=(n_resamples, n_patients))
    boot_counts = np.maximum(counts[idx].sum(axis=1), 1.0)
    boot_delta = (sums_b[idx].sum(axis=1) - sums_a[idx].sum(axis=1)) / boot_counts

    lo = float(np.quantile(boot_delta, alpha / 2.0))
    hi = float(np.quantile(boot_delta, 1.0 - alpha / 2.0))
    std = float(np.std(boot_delta, ddof=1)) if n_resamples > 1 else 0.0
    # Two-sided bootstrap p-value: 2 * min(P(boot <= 0), P(boot >= 0)), floor at 1/(B+1)
    frac_le = float((np.sum(boot_delta <= 0.0) + 1) / (n_resamples + 1))
    frac_ge = float((np.sum(boot_delta >= 0.0) + 1) / (n_resamples + 1))
    p_two_sided = min(1.0, 2.0 * min(frac_le, frac_ge))
    return {
        "mean_a": mean_a,
        "mean_b": mean_b,
        "delta": delta,
        "ci_low": lo,
        "ci_high": hi,
        "std": std,
        "p_two_sided": p_two_sided,
        "n_pairs": n_pairs,
        "n_patients": n_patients,
        "n_resamples": n_resamples,
    }


def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    """Exact unbiased pass@k estimator: 1 - C(n - c, k) / C(n, k)."""
    if n < k or k <= 0:
        raise ValueError(f"Invalid (n={n}, c={c}, k={k})")
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def pass_power_k_unbiased(n: int, c: int, k: int) -> float:
    """Exact unbiased pass^k reliability estimator (tau-bench): C(c, k) / C(n, k)."""
    if n < k or k <= 0:
        raise ValueError(f"Invalid (n={n}, c={c}, k={k})")
    if c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


def compute_pass_k_metrics(
    records: Sequence[dict[str, Any]],
    *,
    success_field: str = "strict_success",
    n_resamples: int = 1000,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Compute pass@1, pass@k, pass^k across tasks grouped by `(task_id, profile)`."""
    by_unit: dict[tuple[str, str], list[bool]] = defaultdict(list)
    unit_patient: dict[tuple[str, str], str] = {}
    for r in records:
        key = (str(r.get("task_id", "")), str(r.get("profile", "")))
        by_unit[key].append(bool(r.get(success_field, False)))
        unit_patient[key] = str(r.get("patient_id") or "")

    if not by_unit:
        return {"max_samples_per_task": 0, "pass_at_k": {}, "pass_pow_k": {}}

    sample_counts = [len(v) for v in by_unit.values()]
    min_n = min(sample_counts)
    max_n = max(sample_counts)
    ks = sorted({k for k in (1, 2, 4, 8, 16, max_n) if 1 <= k <= max_n})

    pass_at: dict[str, dict[str, Any]] = {}
    pass_pow: dict[str, dict[str, Any]] = {}
    for k in ks:
        at_vals: list[float] = []
        pow_vals: list[float] = []
        pids: list[str] = []
        for unit, outcomes in sorted(by_unit.items()):
            n = len(outcomes)
            if n < k:
                continue
            c = sum(1 for ok in outcomes if ok)
            at_vals.append(pass_at_k_unbiased(n, c, k))
            pow_vals.append(pass_power_k_unbiased(n, c, k))
            pids.append(unit_patient[unit])
        if not at_vals:
            continue
        at_boot = patient_cluster_bootstrap(at_vals, pids, n_resamples=n_resamples, seed=seed + k)
        at_boot["n_eligible"] = len(at_vals)
        pow_boot = patient_cluster_bootstrap(pow_vals, pids, n_resamples=n_resamples, seed=seed + 100 + k)
        pow_boot["n_eligible"] = len(pow_vals)
        pass_at[str(k)] = at_boot
        pass_pow[str(k)] = pow_boot

    return {
        "min_samples_per_task": min_n,
        "max_samples_per_task": max_n,
        "n_task_profile_units": len(by_unit),
        "pass_at_k": pass_at,
        "pass_pow_k": pass_pow,
    }


def compute_clean_vs_messy_twin_gap(
    records: Sequence[dict[str, Any]],
    *,
    success_field: str = "strict_success",
    n_resamples: int = 1000,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Compute paired clean-vs-messy twin gap (`clean - messy`) grouped by `(twin_id, profile)`."""
    clean_by_twin: dict[tuple[str, str], list[float]] = defaultdict(list)
    messy_by_twin: dict[tuple[str, str], list[float]] = defaultdict(list)
    twin_patient: dict[tuple[str, str], str] = {}

    for r in records:
        tid = str(r.get("twin_id") or "").strip()
        if not tid:
            continue
        key = (tid, str(r.get("profile") or ""))
        twin_patient[key] = str(r.get("patient_id") or "")
        val = 1.0 if r.get(success_field) else 0.0
        if r.get("mess_dependent"):
            messy_by_twin[key].append(val)
        else:
            clean_by_twin[key].append(val)

    paired_keys = sorted(set(clean_by_twin.keys()) & set(messy_by_twin.keys()))
    if not paired_keys:
        return {
            "n_paired_twins": 0,
            "n_patients": 0,
            "clean_strict_success": None,
            "messy_strict_success": None,
            "gap_clean_minus_messy": None,
            "ci_low": None,
            "ci_high": None,
            "p_two_sided": None,
        }

    clean_vals = [float(np.mean(clean_by_twin[k])) for k in paired_keys]
    messy_vals = [float(np.mean(messy_by_twin[k])) for k in paired_keys]
    pids = [twin_patient[k] for k in paired_keys]
    # Note: paired_patient_cluster_bootstrap computes delta = mean_b - mean_a;
    # pass (messy, clean) so delta = clean - messy!
    res = paired_patient_cluster_bootstrap(
        messy_vals,
        clean_vals,
        pids,
        n_resamples=n_resamples,
        seed=seed + 777,
    )
    return {
        "n_paired_twins": len(paired_keys),
        "n_patients": res["n_patients"],
        "clean_strict_success": res["mean_b"],
        "messy_strict_success": res["mean_a"],
        "gap_clean_minus_messy": res["delta"],
        "ci_low": res["ci_low"],
        "ci_high": res["ci_high"],
        "p_two_sided": res["p_two_sided"],
    }


def fmt_pct(val: float | None, digits: int = 1) -> str:
    if val is None or math.isnan(val):
        return "n/a"
    return f"{val * 100.0:.{digits}f}%"


def fmt_pct_ci(stat: dict[str, Any] | None, digits: int = 1) -> str:
    if not stat or stat.get("mean") is None:
        return "n/a"
    m = stat["mean"] * 100.0
    lo = stat["ci_low"] * 100.0
    hi = stat["ci_high"] * 100.0
    return f"{m:.{digits}f}% [{lo:.{digits}f}, {hi:.{digits}f}]"


def fmt_num_ci(stat: dict[str, Any] | None, digits: int = 2) -> str:
    if not stat or stat.get("mean") is None:
        return "n/a"
    return f"{stat['mean']:.{digits}f} [{stat['ci_low']:.{digits}f}, {stat['ci_high']:.{digits}f}]"
