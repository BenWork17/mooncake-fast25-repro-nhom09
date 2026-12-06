"""Real GPU LLM Profiler for Mooncake (USENIX FAST '25) Reproduction.

Measures real PyTorch/Transformers GPU timings (via torch.cuda.Event +
torch.cuda.synchronize) across 3 automatic VRAM tiers (4 GB GTX 1650 -> 16 GB T4 ->
24 GB L4 -> 40/80 GB A100/H100):
  - E1: Prefill/Decode asymmetry & prefix-cache prefill surface (Fig. 2)
  - E2: Pinned vs. Pageable CPU-DRAM KVCache transfer & interleaved Layer-wise
        overlap using a dedicated CUDA copy stream (Fig. 7, Amdahl-bounded <= L)
  - E3: Physical Coupled vs. Disaggregated TBT decode interference (Fig. 13 mechanism)
  - E3b: Unbiased chronological 100-request real trace calibration replay
         (conversation_trace.jsonl) with a real Pinned CPU-DRAM KVCache pool &
         DynamicCache, separating H2D transfer vs. cache assembly and computing
         calibration MAPE, P95/max error, and R^2.

Supports `--dry-run` for fast deterministic CPU verification (<2s) outputting the
exact same `results/gpu_profile.json` schema.

CLI:
    python -m src.mooncake_repro.gpu_profiler --out results/gpu_profile.json [--dry-run] [--models auto]
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import inspect
import json
import math
import os
import platform
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from scipy.optimize import nnls as _scipy_nnls
except Exception:  # pragma: no cover
    _scipy_nnls = None

torch: Any = None


def _ensure_torch() -> Any:
    global torch
    if torch is None:
        import torch as _torch

        torch = _torch
    return torch


BLOCK_SIZE_TOKENS = 512
MODEL_7B = "Qwen/Qwen2.5-7B-Instruct"
MODEL_3B = "Qwen/Qwen2.5-3B-Instruct"
MODEL_05B = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_11B = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# Exact published architecture specs (used for dry-run & verification against HF config.json)
KNOWN_MODEL_SPECS: Dict[str, Dict[str, int]] = {
    MODEL_7B: {
        "num_hidden_layers": 28,
        "num_attention_heads": 28,
        "num_key_value_heads": 4,
        "hidden_size": 3584,
        "intermediate_size": 18944,
        "head_dim": 128,
        "vocab_size": 152064,
    },
    MODEL_3B: {
        "num_hidden_layers": 36,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "hidden_size": 2048,
        "intermediate_size": 11008,
        "head_dim": 128,
        "vocab_size": 151936,
    },
    MODEL_05B: {
        "num_hidden_layers": 24,
        "num_attention_heads": 14,
        "num_key_value_heads": 2,
        "hidden_size": 896,
        "intermediate_size": 4864,
        "head_dim": 64,
        "vocab_size": 151936,
    },
    MODEL_11B: {
        "num_hidden_layers": 22,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "hidden_size": 2048,
        "intermediate_size": 5632,
        "head_dim": 64,
        "vocab_size": 32000,
    },
}


def compute_swiglu_flops_b(hidden_size: int, intermediate_size: int, g_qa: float) -> float:
    """Exact linear FLOP coefficient b for SwiGLU GQA Transformer: 4 + 4/g_qa + 6*(d_ff/d)."""
    return round(4.0 + (4.0 / max(g_qa, 1.0)) + 6.0 * (intermediate_size / max(hidden_size, 1)), 4)


# ---------------------------------------------------------------------------
# Generic helpers: atomic I/O, stats, regression fitting, unbiased trace slicing
# ---------------------------------------------------------------------------
def save_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    """Write JSON atomically via temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def load_json_if_valid(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def summarize_samples(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {
            "mean_ms": 0.0,
            "std_ms": 0.0,
            "iqr_ms": 0.0,
            "p50_ms": 0.0,
            "p90_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
            "max_ms": 0.0,
        }
    q25, q75 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
    return {
        "mean_ms": round(float(arr.mean()), 4),
        "std_ms": round(float(arr.std(ddof=0)), 4),
        "iqr_ms": round(q75 - q25, 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p90_ms": round(float(np.percentile(arr, 90)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "max_ms": round(float(arr.max()), 4),
    }


def _nnls_fit(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    if _scipy_nnls is not None:
        coef, _ = _scipy_nnls(X, y)
        return coef
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return np.maximum(coef, 0.0)


def compute_r2_mape(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.size < 2:
        return 1.0, 0.0
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 1.0
    denom = np.maximum(np.abs(y_true), 1e-6)
    mape_pct = float(np.mean(np.abs(y_true - y_pred) / denom) * 100.0)
    return round(r2, 6), round(mape_pct, 4)


def fit_prefill_model(records: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Fit T_prefill(n, p) = alpha*(n^2 - p^2) + beta*(n - p) + gamma (ms)."""
    valid = [r for r in records if not r.get("oom", False) and r["mean_ms"] > 0]
    if len(valid) < 3:
        return {
            "prefill_alpha": 0.0,
            "prefill_beta": 0.0,
            "prefill_gamma": 0.0,
            "prefill_r2": 0.0,
            "prefill_mape_pct": 100.0,
        }
    n = np.array([r["total_len"] for r in valid], dtype=np.float64)
    p = np.array([r["cached_len"] for r in valid], dtype=np.float64)
    y = np.array([r["mean_ms"] for r in valid], dtype=np.float64)

    s_q = 1e6
    s_l = 1e3
    X = np.column_stack([(n**2 - p**2) / s_q, (n - p) / s_l, np.ones_like(n)])
    coef_scaled = _nnls_fit(X, y)
    alpha = float(coef_scaled[0] / s_q)
    beta = float(coef_scaled[1] / s_l)
    gamma = float(coef_scaled[2])

    y_pred = alpha * (n**2 - p**2) + beta * (n - p) + gamma
    r2, mape_pct = compute_r2_mape(y, y_pred)
    return {
        "prefill_alpha": float(f"{alpha:.10e}"),
        "prefill_beta": round(beta, 8),
        "prefill_gamma": round(gamma, 6),
        "prefill_r2": r2,
        "prefill_mape_pct": mape_pct,
    }


def fit_decode_model(records: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Fit T_decode(B, L_ctx) = d0 + db*B + dbl*B*L_ctx (ms)."""
    valid = [r for r in records if not r.get("oom", False) and r["mean_ms"] > 0]
    if len(valid) < 3:
        return {
            "decode_d0_ms": 0.0,
            "decode_db_ms": 0.0,
            "decode_dbl_ms": 0.0,
            "decode_r2": 0.0,
            "decode_mape_pct": 100.0,
        }
    B = np.array([r["batch_size"] for r in valid], dtype=np.float64)
    L = np.array([r["context_len"] for r in valid], dtype=np.float64)
    y = np.array([r["mean_ms"] for r in valid], dtype=np.float64)

    s_bl = 1e4
    X = np.column_stack([np.ones_like(B), B, (B * L) / s_bl])
    coef_scaled = _nnls_fit(X, y)
    d0 = float(coef_scaled[0])
    db = float(coef_scaled[1])
    dbl = float(coef_scaled[2] / s_bl)

    y_pred = d0 + db * B + dbl * B * L
    r2, mape_pct = compute_r2_mape(y, y_pred)
    return {
        "decode_d0_ms": round(d0, 6),
        "decode_db_ms": round(db, 6),
        "decode_dbl_ms": float(f"{dbl:.10e}"),
        "decode_r2": r2,
        "decode_mape_pct": mape_pct,
    }


def kv_bytes_per_token(num_layers: int, num_kv_heads: int, head_dim: int, elem_bytes: int = 2) -> int:
    return int(2 * num_layers * num_kv_heads * head_dim * elem_bytes)


def get_system_ram_gb() -> float:
    try:
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            return round(float(pages * page_size) / (1024**3), 2)
    except Exception:
        pass
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(stat)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return round(float(stat.ullTotalPhys) / (1024**3), 2)
    except Exception:
        pass
    return 16.0


def select_calibration_trace_slice(
    trace_path: Path,
    n_requests: int = 100,
    max_replay_len: int = 8192,
    start_idx: int = 0,
) -> List[Dict[str, Any]]:
    """Select an UNBIASED chronological slice of `n_requests` from conversation_trace.jsonl.

    Preserves exact original arrival order from `start_idx` with zero cherry-picking,
    capping lengths cleanly to `max_replay_len` while retaining leading prefix `hash_ids`.
    """
    max_blocks = max(2, max_replay_len // BLOCK_SIZE_TOKENS)
    if not trace_path.exists():
        rng = np.random.default_rng(42)
        out = []
        shared_root = 0
        for i in range(n_requests):
            n_blk = int(rng.integers(2, max_blocks + 1))
            if i % 4 == 0:
                hids = [90000 + i * 32 + b for b in range(n_blk)]
            else:
                hids = [shared_root] + [50000 + i * 32 + b for b in range(1, n_blk)]
            out.append(
                {
                    "orig_trace_idx": i,
                    "timestamp": i * 250,
                    "total_len": n_blk * BLOCK_SIZE_TOKENS,
                    "hash_ids": hids,
                }
            )
        return out

    result: List[Dict[str, Any]] = []
    with trace_path.open("r", encoding="utf-8") as f:
        req_idx = 0
        for line in f:
            line = line.strip()
            if not line:
                continue
            if req_idx < start_idx:
                req_idx += 1
                continue
            if len(result) >= n_requests:
                break
            r = json.loads(line)
            orig_hids = r["hash_ids"]
            capped_hids = list(orig_hids[:max_blocks])
            if not capped_hids:
                capped_hids = [req_idx]
            total_len = min(int(r["input_length"]), len(capped_hids) * BLOCK_SIZE_TOKENS)
            total_len = max(BLOCK_SIZE_TOKENS, total_len)
            min_len_for_blocks = (len(capped_hids) - 1) * BLOCK_SIZE_TOKENS + 1
            if total_len < min_len_for_blocks:
                capped_hids = capped_hids[: max(1, math.ceil(total_len / BLOCK_SIZE_TOKENS))]
            result.append(
                {
                    "orig_trace_idx": int(req_idx),
                    "timestamp": int(r["timestamp"]),
                    "total_len": int(total_len),
                    "hash_ids": [int(h) for h in capped_hids],
                }
            )
            req_idx += 1
    return result


# ---------------------------------------------------------------------------
# PyTorch / HuggingFace DynamicCache compatibility layer
# ---------------------------------------------------------------------------
def _is_oom_error(exc: Exception) -> bool:
    if torch is not None and isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return "out of memory" in str(exc).lower()


def _cuda_cleanup() -> None:
    gc.collect()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _vram_usage_str() -> str:
    if torch is None or not torch.cuda.is_available():
        return "CPU"
    alloc = torch.cuda.memory_allocated() / (1024**3)
    resv = torch.cuda.memory_reserved() / (1024**3)
    return f"alloc={alloc:.2f}GB, reserved={resv:.2f}GB"


def _extract_kv_pairs(cache: Any) -> List[Tuple["torch.Tensor", "torch.Tensor"]]:
    """Version-agnostic extraction of [(K, V), ...] per layer from HF DynamicCache.

    Prioritizes Transformers 5.x (`cache.layers[i].keys/.values`), falling back to
    Transformers 4.x (`cache.key_cache/.value_cache`) and generic iterable caches.
    """
    if cache is None:
        return []
    if hasattr(cache, "layers") and len(cache.layers) > 0:
        pairs = []
        for layer in cache.layers:
            k = getattr(layer, "keys", None)
            v = getattr(layer, "values", None)
            if k is not None and v is not None:
                pairs.append((k, v))
        if pairs:
            return pairs
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache") and len(cache.key_cache) > 0:
        return [(k, v) for k, v in zip(cache.key_cache, cache.value_cache)]
    return [(pair[0], pair[1]) for pair in cache]


def _build_dynamic_cache(kv_pairs: Sequence[Tuple["torch.Tensor", "torch.Tensor"]], clone: bool = True) -> Any:
    """Build a fresh HuggingFace DynamicCache using the universal `.update()` API."""
    from transformers import DynamicCache

    dc = DynamicCache()
    for layer_idx, (k, v) in enumerate(kv_pairs):
        dc.update(k.clone() if clone else k, v.clone() if clone else v, layer_idx)
    return dc


def _get_forward_extra_kwargs(model: Any) -> Tuple[Dict[str, Any], bool, str]:
    """Check optional forward kwargs (logits_to_keep, cache_position, cache vs past_key_values)."""
    extra: Dict[str, Any] = {}
    has_cache_pos = True
    cache_kwarg = "past_key_values"
    try:
        sig = inspect.signature(model.forward)
        params = sig.parameters
        if "logits_to_keep" in params:
            extra["logits_to_keep"] = 1
        elif "num_logits_to_keep" in params:
            extra["num_logits_to_keep"] = 1
        has_cache_pos = "cache_position" in params
        if "cache" in params and "past_key_values" not in params:
            cache_kwarg = "cache"
    except Exception:
        pass
    return extra, has_cache_pos, cache_kwarg


def _fwd_kwargs(
    extra_kw: Dict[str, Any],
    has_cache_pos: bool,
    cache_pos: Optional["torch.Tensor"] = None,
    cache_kwarg: str = "past_key_values",
    cache_obj: Any = None,
) -> Dict[str, Any]:
    kw = dict(extra_kw)
    if has_cache_pos and cache_pos is not None:
        kw["cache_position"] = cache_pos
    if cache_obj is not None:
        kw[cache_kwarg] = cache_obj
    return kw


def _resolve_torch_dtype(dtype_str: str) -> Any:
    assert torch is not None
    s = str(dtype_str).replace("torch.", "").lower()
    if s == "bfloat16":
        return torch.bfloat16
    if s == "float32":
        return torch.float32
    return torch.float16


def _time_cuda_op(fn, warmup: int = 2, repeats: int = 6) -> List[float]:
    """Time a CUDA callable using torch.cuda.Event + torch.cuda.synchronize."""
    assert torch is not None
    for _ in range(warmup):
        res = fn()
        del res
    torch.cuda.synchronize()
    times: List[float] = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        res = fn()
        end.record()
        torch.cuda.synchronize()
        times.append(float(start.elapsed_time(end)))
        del res
    return times


# ---------------------------------------------------------------------------
# GPU Metadata, Architecture Extraction & Model Loading
# ---------------------------------------------------------------------------
def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except Exception:
        return "not-installed"


def _native_bf16_supported(torch_mod: Any, cc_major: int) -> bool:
    """Gate native hardware BF16 on Ampere+ (CC >= 8.0) and disable slow Turing emulation."""
    if cc_major < 8:
        return False
    try:
        return bool(torch_mod.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return bool(torch_mod.cuda.is_bf16_supported())


def _select_compute_dtype(torch_mod: Any, props: Any, bf16_ok: bool) -> Tuple[str, str, Optional[float], Optional[float]]:
    """Choose the fastest native hardware compute dtype.

    - Ampere+ (SM >= 8.0) with native BF16 Tensor Cores (A100/L4/H100): bfloat16.
    - Pre-Ampere (SM < 8.0): empirically probe a 2048x2048 GEMM in FP16 vs FP32.
      * Turing WITH Tensor Cores (Tesla T4, RTX 20xx): FP16 wins -> float16.
      * Turing WITHOUT Tensor Cores (GTX 1650/1660 TU117/TU116): CUDA 12.6 cuBLAS
        dispatches FP16 to a slow non-TC fallback (~0.19 TFLOPS) while native FP32
        SIMT cores achieve ~0.89+ TFLOPS (4.7x faster) -> float32.
    """
    if bf16_ok:
        return "bfloat16", f"native_sm{props.major}{props.minor}_bf16_tensor_cores", None, None

    def _probe_gemm_tflops(dt: Any) -> float:
        n = 2048
        a = torch_mod.randn((n, n), device="cuda", dtype=dt)
        b = torch_mod.randn((n, n), device="cuda", dtype=dt)
        for _ in range(2):
            _ = a @ b
        torch_mod.cuda.synchronize()
        s_evt = torch_mod.cuda.Event(enable_timing=True)
        e_evt = torch_mod.cuda.Event(enable_timing=True)
        s_evt.record()
        for _ in range(6):
            _ = a @ b
        e_evt.record()
        torch_mod.cuda.synchronize()
        ms = float(s_evt.elapsed_time(e_evt)) / 6.0
        del a, b
        torch_mod.cuda.empty_cache()
        return round((2.0 * (n**3)) / max(ms * 1e9, 1e-9), 3)

    fp16_tf = _probe_gemm_tflops(torch_mod.float16)
    fp32_tf = _probe_gemm_tflops(torch_mod.float32)
    if fp32_tf > fp16_tf * 1.5:
        reason = (
            f"non_tensor_core_sm{props.major}{props.minor}_fp32_simt_faster "
            f"(fp32={fp32_tf:.2f} vs fp16={fp16_tf:.2f} TFLOPS)"
        )
        return "float32", reason, fp16_tf, fp32_tf
    reason = f"tensor_core_sm{props.major}{props.minor}_fp16 (fp16={fp16_tf:.2f} vs fp32={fp32_tf:.2f} TFLOPS)"
    return "float16", reason, fp16_tf, fp32_tf


def _detect_gpu_metadata(dry_run: bool, seed: int) -> Dict[str, Any]:
    tf_ver = _pkg_version("transformers")
    cpu_ram_gb = get_system_ram_gb()
    cache_note = (
        "HF DynamicCache performs O(B*L) torch.cat per decode step "
        "(upper bound on context-dependent decode slope vs. PagedAttention O(1) block append)."
    )

    if dry_run:
        return {
            "dry_run": True,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "gpu_name": "DRY-RUN Synthetic NVIDIA A100-SXM4-40GB",
            "gpu_vram_gb": 40.0,
            "compute_capability": "8.0",
            "cpu_ram_gb": cpu_ram_gb,
            "cuda_version": "12.4-dryrun",
            "torch_version": _pkg_version("torch"),
            "transformers_version": tf_ver,
            "bf16_supported": True,
            "compute_dtype": "bfloat16",
            "dtype_selection_reason": "native_sm80_bf16_tensor_cores",
            "gemm_probe_fp16_tflops": None,
            "gemm_probe_fp32_tflops": None,
            "sdpa_enabled": True,
            "cache_type": "DynamicCache",
            "cache_reallocation_note": cache_note,
            "platform": f"{platform.system()} {platform.machine()}",
            "seed": seed,
        }

    _t = _ensure_torch()
    torch_ver = _t.__version__
    if not _t.cuda.is_available():
        return {
            "dry_run": False,
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "gpu_name": "CPU",
            "gpu_vram_gb": 0.0,
            "compute_capability": "0.0",
            "cpu_ram_gb": cpu_ram_gb,
            "cuda_version": str(getattr(_t.version, "cuda", None)),
            "torch_version": torch_ver,
            "transformers_version": tf_ver,
            "bf16_supported": False,
            "compute_dtype": "float32",
            "dtype_selection_reason": "cpu_fallback",
            "gemm_probe_fp16_tflops": None,
            "gemm_probe_fp32_tflops": None,
            "sdpa_enabled": True,
            "cache_type": "DynamicCache",
            "cache_reallocation_note": cache_note,
            "platform": f"{platform.system()} {platform.machine()}",
            "seed": seed,
        }

    props = _t.cuda.get_device_properties(0)
    vram_gb = round(props.total_memory / (1024**3), 2)
    bf16_ok = _native_bf16_supported(_t, props.major)
    compute_dtype, dtype_reason, fp16_tf, fp32_tf = _select_compute_dtype(_t, props, bf16_ok)
    return {
        "dry_run": False,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "gpu_name": props.name,
        "gpu_vram_gb": vram_gb,
        "compute_capability": f"{props.major}.{props.minor}",
        "cpu_ram_gb": cpu_ram_gb,
        "cuda_version": str(_t.version.cuda),
        "torch_version": torch_ver,
        "transformers_version": tf_ver,
        "bf16_supported": bf16_ok,
        "compute_dtype": compute_dtype,
        "dtype_selection_reason": dtype_reason,
        "gemm_probe_fp16_tflops": fp16_tf,
        "gemm_probe_fp32_tflops": fp32_tf,
        "sdpa_enabled": True,
        "cache_type": "DynamicCache",
        "cache_reallocation_note": cache_note,
        "platform": f"{platform.system()} {platform.machine()}",
        "seed": seed,
    }


def _select_models(models_arg: str, vram_gb: float, compute_dtype: str = "float16") -> Tuple[str, List[str]]:
    """Return (primary_model, ordered_model_list) across 3 automatic VRAM tiers."""
    if models_arg != "auto":
        chosen = [m.strip() for m in models_arg.split(",") if m.strip()]
        return chosen[0], chosen
    if vram_gb >= 18.0:
        return MODEL_7B, [MODEL_7B, MODEL_3B]
    if vram_gb >= 8.0:
        return MODEL_3B, [MODEL_3B]
    if compute_dtype == "float32" and vram_gb < 6.0:
        # TinyLlama-1.1B weights alone require 4.4 GB in FP32 (> 4 GB GTX 1650 VRAM)
        return MODEL_05B, [MODEL_05B]
    return MODEL_05B, [MODEL_05B, MODEL_11B]


def _model_cfg_from_hf_config(model_id: str, cfg: Any, dtype: Any, load_seconds: float = 0.0) -> Dict[str, Any]:
    n_layers = int(cfg.num_hidden_layers)
    n_heads = int(cfg.num_attention_heads)
    n_kv = int(getattr(cfg, "num_key_value_heads", n_heads))
    hidden = int(cfg.hidden_size)
    intermediate = int(getattr(cfg, "intermediate_size", hidden * 4))
    head_dim = int(getattr(cfg, "head_dim", hidden // n_heads))
    g_qa = round(n_heads / max(n_kv, 1), 4)
    dtype_name = str(dtype).replace("torch.", "")
    elem_bytes = 4 if dtype_name == "float32" else 2
    bpt = kv_bytes_per_token(n_layers, n_kv, head_dim, elem_bytes)
    flops_b = compute_swiglu_flops_b(hidden, intermediate, g_qa)
    return {
        "model_id": model_id,
        "dtype": dtype_name,
        "elem_bytes": elem_bytes,
        "num_hidden_layers": n_layers,
        "num_layers": n_layers,
        "num_attention_heads": n_heads,
        "num_key_value_heads": n_kv,
        "hidden_size": hidden,
        "intermediate_size": intermediate,
        "head_dim": head_dim,
        "g_qa": g_qa,
        "vocab_size": int(getattr(cfg, "vocab_size", 151936)),
        "kv_bytes_per_token": bpt,
        "block_size_tokens": BLOCK_SIZE_TOKENS,
        "bytes_per_512_block": bpt * BLOCK_SIZE_TOKENS,
        "flops_a": 4.0,
        "flops_b": flops_b,
        "load_seconds": round(load_seconds, 2),
    }


def _build_model_architecture_dict(mcfg: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "model_id": mcfg["model_id"],
        "num_layers": int(mcfg["num_hidden_layers"]),
        "hidden_size": int(mcfg["hidden_size"]),
        "intermediate_size": int(mcfg["intermediate_size"]),
        "num_attention_heads": int(mcfg["num_attention_heads"]),
        "num_key_value_heads": int(mcfg["num_key_value_heads"]),
        "head_dim": int(mcfg["head_dim"]),
        "g_qa": float(mcfg["g_qa"]),
        "dtype": mcfg["dtype"],
        "elem_bytes": int(mcfg.get("elem_bytes", 4 if mcfg["dtype"] == "float32" else 2)),
        "kv_bytes_per_token": int(mcfg["kv_bytes_per_token"]),
        "block_size_tokens": int(mcfg["block_size_tokens"]),
        "bytes_per_512_block": int(mcfg["bytes_per_512_block"]),
        "flops_a": float(mcfg["flops_a"]),
        "flops_b": float(mcfg["flops_b"]),
    }


def _load_model_config_only(model_id: str, compute_dtype: str) -> Dict[str, Any]:
    """Fetch tiny config.json (0 VRAM) so E2a transfer runs on a 100% empty GPU."""
    from transformers import AutoConfig

    assert torch is not None
    dtype = _resolve_torch_dtype(compute_dtype)
    cfg = AutoConfig.from_pretrained(model_id)
    return _model_cfg_from_hf_config(model_id, cfg, dtype, load_seconds=0.0)


def _load_hf_model(model_id: str, compute_dtype: str) -> Tuple[Any, Dict[str, Any]]:
    import transformers
    from transformers import AutoModelForCausalLM

    assert torch is not None
    dtype = _resolve_torch_dtype(compute_dtype)
    print(f"[GPU Profiler] Loading {model_id} ({dtype}, attn=sdpa)...", flush=True)
    t0 = time.perf_counter()

    base_kwargs: Dict[str, Any] = {
        "attn_implementation": "sdpa",
        "low_cpu_mem_usage": True,
    }
    try:
        tf_major = int(transformers.__version__.split(".")[0])
    except Exception:
        tf_major = 4

    if tf_major >= 5:
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **base_kwargs)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, **base_kwargs)
    else:
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, **base_kwargs)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, **base_kwargs)

    model = model.to("cuda")
    model.eval()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    model_cfg = _model_cfg_from_hf_config(model_id, model.config, dtype, load_seconds=dt)
    bpt = model_cfg["kv_bytes_per_token"]
    print(
        f"  Loaded in {dt:.1f}s | L={model_cfg['num_hidden_layers']}, d={model_cfg['hidden_size']}, "
        f"d_ff={model_cfg['intermediate_size']}, H_kv={model_cfg['num_key_value_heads']}, "
        f"g_qa={model_cfg['g_qa']}, b={model_cfg['flops_b']} | "
        f"KV={bpt/1024:.1f} KiB/tok ({bpt*BLOCK_SIZE_TOKENS/(1024**2):.1f} MiB/512-blk) "
        f"| VRAM: {_vram_usage_str()}",
        flush=True,
    )
    return model, model_cfg


# ---------------------------------------------------------------------------
# E1 / E2a / E2b / E3 / E3b Real GPU Benchmarks
# ---------------------------------------------------------------------------
def _run_e1_gpu(
    model: Any,
    model_cfg: Dict[str, Any],
    vram_gb: float,
    repeats: int = 6,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, float]]:
    assert torch is not None
    device = "cuda"
    vocab = min(32000, model_cfg["vocab_size"])
    extra_kw, has_cache_pos, cache_kwarg = _get_forward_extra_kwargs(model)
    n_warmup = 2
    n_rep = max(6, repeats)

    if vram_gb >= 60.0:
        prefill_lengths = [512, 1024, 2048, 4096, 8192, 16384, 32768]
    elif vram_gb >= 8.0:
        prefill_lengths = [512, 1024, 2048, 4096, 8192, 16384]
    else:
        prefill_lengths = [512, 1024, 2048, 4096, 8192]
    hit_ratios = [0.0, 0.25, 0.50, 0.75, 0.90]

    print(
        f"[E1] Prefill surface ({model_cfg['model_id']}): L={prefill_lengths}, "
        f"hit_ratios={hit_ratios}, warmup={n_warmup}, repeats={n_rep}",
        flush=True,
    )
    e1_prefill: List[Dict[str, Any]] = []
    oom_max_len = None

    with torch.inference_mode():
        # Stabilize GPU boost clocks & CUDA allocator before timed E1 sweep
        w_ids = torch.randint(100, vocab, (1, min(2048, max(prefill_lengths))), device=device, dtype=torch.long)
        w_attn = torch.ones_like(w_ids)
        for _ in range(2):
            _ = model(input_ids=w_ids, attention_mask=w_attn, use_cache=True, **extra_kw)
        del w_ids, w_attn
        _cuda_cleanup()

        for L in prefill_lengths:
            if oom_max_len is not None and L >= oom_max_len:
                for r in hit_ratios:
                    p = 0 if r == 0.0 else min(L - 1, max(1, int(round(L * r))))
                    e1_prefill.append(
                        {
                            "total_len": L,
                            "cached_len": p,
                            "suffix_len": L - p,
                            "hit_ratio": r,
                            "mean_ms": 0.0,
                            "std_ms": 0.0,
                            "iqr_ms": 0.0,
                            "p50_ms": 0.0,
                            "p90_ms": 0.0,
                            "p95_ms": 0.0,
                            "p99_ms": 0.0,
                            "suffix_tok_s": 0.0,
                            "effective_tok_s": 0.0,
                            "oom": True,
                        }
                    )
                continue

            g = torch.Generator(device=device).manual_seed(seed + L)
            full_ids = torch.randint(100, vocab, (1, L), device=device, generator=g, dtype=torch.long)

            for r in hit_ratios:
                p = 0 if r == 0.0 else min(L - 1, max(1, int(round(L * r))))
                suffix_len = L - p
                try:
                    if p == 0:
                        attn = torch.ones((1, L), device=device, dtype=torch.long)

                        def _cold_step():
                            return model(input_ids=full_ids, attention_mask=attn, use_cache=True, **extra_kw)

                        samples = _time_cuda_op(_cold_step, warmup=n_warmup, repeats=n_rep)
                    else:
                        prefix_ids = full_ids[:, :p]
                        suffix_ids = full_ids[:, p:]
                        p_out = model(
                            input_ids=prefix_ids,
                            attention_mask=torch.ones((1, p), device=device, dtype=torch.long),
                            use_cache=True,
                            **extra_kw,
                        )
                        prefix_pairs = _extract_kv_pairs(p_out.past_key_values)
                        del p_out
                        torch.cuda.synchronize()

                        attn_full = torch.ones((1, L), device=device, dtype=torch.long)
                        pos_ids = torch.arange(p, L, device=device, dtype=torch.long).unsqueeze(0)
                        cache_pos = torch.arange(p, L, device=device, dtype=torch.long)
                        step_kw = _fwd_kwargs(extra_kw, has_cache_pos, cache_pos)

                        for _ in range(n_warmup):
                            dc = _build_dynamic_cache(prefix_pairs, clone=True)
                            out = model(
                                input_ids=suffix_ids,
                                attention_mask=attn_full,
                                position_ids=pos_ids,
                                use_cache=True,
                                **step_kw,
                                **{cache_kwarg: dc},
                            )
                            del out, dc
                        torch.cuda.synchronize()

                        samples = []
                        for _ in range(n_rep):
                            dc = _build_dynamic_cache(prefix_pairs, clone=True)
                            torch.cuda.synchronize()
                            s_evt = torch.cuda.Event(enable_timing=True)
                            e_evt = torch.cuda.Event(enable_timing=True)
                            s_evt.record()
                            out = model(
                                input_ids=suffix_ids,
                                attention_mask=attn_full,
                                position_ids=pos_ids,
                                use_cache=True,
                                **step_kw,
                                **{cache_kwarg: dc},
                            )
                            e_evt.record()
                            torch.cuda.synchronize()
                            samples.append(float(s_evt.elapsed_time(e_evt)))
                            del out, dc
                        del prefix_pairs

                    st = summarize_samples(samples)
                    mean_s = max(st["mean_ms"] / 1000.0, 1e-9)
                    rec = {
                        "total_len": L,
                        "cached_len": p,
                        "suffix_len": suffix_len,
                        "hit_ratio": r,
                        **{k: st[k] for k in ("mean_ms", "std_ms", "iqr_ms", "p50_ms", "p90_ms", "p95_ms", "p99_ms")},
                        "suffix_tok_s": round(suffix_len / mean_s, 1),
                        "effective_tok_s": round(L / mean_s, 1),
                        "oom": False,
                    }
                    e1_prefill.append(rec)
                    print(
                        f"  [E1 Prefill] L={L:5d} hit={r:4.2f} (suffix={suffix_len:5d}): "
                        f"{st['mean_ms']:7.2f} ± {st['std_ms']:5.2f} ms (IQR={st['iqr_ms']:5.2f}, "
                        f"{rec['effective_tok_s']:,.0f} eff tok/s)",
                        flush=True,
                    )
                except Exception as exc:
                    if not _is_oom_error(exc):
                        raise
                    print(f"  [E1 Prefill OOM] L={L}, hit={r} -> skipping", flush=True)
                    if r == 0.0:
                        oom_max_len = L
                    _cuda_cleanup()
                    e1_prefill.append(
                        {
                            "total_len": L,
                            "cached_len": p,
                            "suffix_len": suffix_len,
                            "hit_ratio": r,
                            "mean_ms": 0.0,
                            "std_ms": 0.0,
                            "iqr_ms": 0.0,
                            "p50_ms": 0.0,
                            "p90_ms": 0.0,
                            "p95_ms": 0.0,
                            "p99_ms": 0.0,
                            "suffix_tok_s": 0.0,
                            "effective_tok_s": 0.0,
                            "oom": True,
                        }
                    )
            del full_ids
            _cuda_cleanup()

    # Decode sweep
    if vram_gb >= 60.0:
        batch_sizes = [1, 2, 4, 8, 16, 32, 64]
        decode_contexts = [1024, 4096, 8192, 16384]
    elif vram_gb >= 8.0:
        batch_sizes = [1, 2, 4, 8, 16, 32, 64]
        decode_contexts = [1024, 4096, 8192]
    else:
        batch_sizes = [1, 2, 4, 8, 16, 32]
        decode_contexts = [512, 1024, 2048, 4096]

    print(f"[E1] Decode sweep ({model_cfg['model_id']}): B={batch_sizes}, L_ctx={decode_contexts}", flush=True)
    e1_decode: List[Dict[str, Any]] = []

    with torch.inference_mode():
        for L_ctx in decode_contexts:
            try:
                g = torch.Generator(device=device).manual_seed(seed + 10000 + L_ctx)
                base_ids = torch.randint(100, vocab, (1, L_ctx), device=device, generator=g, dtype=torch.long)
                base_out = model(
                    input_ids=base_ids,
                    attention_mask=torch.ones((1, L_ctx), device=device, dtype=torch.long),
                    use_cache=True,
                    **extra_kw,
                )
                base_pairs = _extract_kv_pairs(base_out.past_key_values)
                del base_out, base_ids
                torch.cuda.synchronize()
            except Exception as exc:
                if not _is_oom_error(exc):
                    raise
                print(f"  [E1 Decode OOM] base L_ctx={L_ctx} -> skipping all B", flush=True)
                _cuda_cleanup()
                for B in batch_sizes:
                    e1_decode.append(
                        {
                            "batch_size": B,
                            "context_len": L_ctx,
                            "mean_ms": 0.0,
                            "std_ms": 0.0,
                            "iqr_ms": 0.0,
                            "p50_ms": 0.0,
                            "p90_ms": 0.0,
                            "p95_ms": 0.0,
                            "p99_ms": 0.0,
                            "throughput_tok_s": 0.0,
                            "oom": True,
                        }
                    )
                continue

            oom_b = None
            for B in batch_sizes:
                if oom_b is not None and B >= oom_b:
                    e1_decode.append(
                        {
                            "batch_size": B,
                            "context_len": L_ctx,
                            "mean_ms": 0.0,
                            "std_ms": 0.0,
                            "iqr_ms": 0.0,
                            "p50_ms": 0.0,
                            "p90_ms": 0.0,
                            "p95_ms": 0.0,
                            "p99_ms": 0.0,
                            "throughput_tok_s": 0.0,
                            "oom": True,
                        }
                    )
                    continue
                # Guard against silent Windows WDDM paging to shared system RAM over PCIe
                est_kv_peak_bytes = 2.2 * B * (L_ctx + 15) * model_cfg["kv_bytes_per_token"]
                try:
                    free_vram_bytes, _ = torch.cuda.mem_get_info()
                except Exception:
                    free_vram_bytes = int(vram_gb * (1024**3))
                if est_kv_peak_bytes > 0.75 * free_vram_bytes:
                    print(
                        f"  [E1 Decode VRAM Guard] L={L_ctx} B={B} needs ~{est_kv_peak_bytes/(1024**2):.0f} MiB "
                        f"> 75% of {free_vram_bytes/(1024**2):.0f} MiB free VRAM (avoiding WDDM paging) -> skipping",
                        flush=True,
                    )
                    oom_b = B
                    e1_decode.append(
                        {
                            "batch_size": B,
                            "context_len": L_ctx,
                            "mean_ms": 0.0,
                            "std_ms": 0.0,
                            "iqr_ms": 0.0,
                            "p50_ms": 0.0,
                            "p90_ms": 0.0,
                            "p95_ms": 0.0,
                            "p99_ms": 0.0,
                            "throughput_tok_s": 0.0,
                            "oom": True,
                        }
                    )
                    continue
                try:
                    batched_pairs = [
                        (
                            k.expand(B, -1, -1, -1).contiguous(),
                            v.expand(B, -1, -1, -1).contiguous(),
                        )
                        for k, v in base_pairs
                    ]
                    dc = _build_dynamic_cache(batched_pairs, clone=False)
                    del batched_pairs
                    next_tok = torch.randint(100, vocab, (B, 1), device=device, dtype=torch.long)

                    n_dec_warmup = 3
                    n_dec_steps = 12
                    samples = []
                    for step_idx in range(n_dec_warmup + n_dec_steps):
                        cur_len = L_ctx + step_idx
                        attn = torch.ones((B, cur_len + 1), device=device, dtype=torch.long)
                        pos = torch.full((B, 1), cur_len, device=device, dtype=torch.long)
                        cpos = torch.tensor([cur_len], device=device, dtype=torch.long)
                        dec_kw = _fwd_kwargs(extra_kw, has_cache_pos, cpos, cache_kwarg=cache_kwarg, cache_obj=dc)
                        if step_idx < n_dec_warmup:
                            out = model(
                                input_ids=next_tok,
                                attention_mask=attn,
                                position_ids=pos,
                                use_cache=True,
                                **dec_kw,
                            )
                            del out
                        else:
                            s_evt = torch.cuda.Event(enable_timing=True)
                            e_evt = torch.cuda.Event(enable_timing=True)
                            s_evt.record()
                            out = model(
                                input_ids=next_tok,
                                attention_mask=attn,
                                position_ids=pos,
                                use_cache=True,
                                **dec_kw,
                            )
                            e_evt.record()
                            torch.cuda.synchronize()
                            samples.append(float(s_evt.elapsed_time(e_evt)))
                            del out
                    del dc, next_tok
                    _cuda_cleanup()

                    st = summarize_samples(samples)
                    thr = B / max(st["mean_ms"] / 1000.0, 1e-9)
                    rec = {
                        "batch_size": B,
                        "context_len": L_ctx,
                        **{k: st[k] for k in ("mean_ms", "std_ms", "iqr_ms", "p50_ms", "p90_ms", "p95_ms", "p99_ms")},
                        "throughput_tok_s": round(thr, 1),
                        "oom": False,
                    }
                    e1_decode.append(rec)
                    print(
                        f"  [E1 Decode] L={L_ctx:5d} B={B:2d}: {st['mean_ms']:6.2f} ± {st['std_ms']:4.2f} ms/tok "
                        f"({thr:7.1f} tok/s)",
                        flush=True,
                    )
                except Exception as exc:
                    if not _is_oom_error(exc):
                        raise
                    print(f"  [E1 Decode OOM] L={L_ctx} B={B} -> skipping larger B", flush=True)
                    oom_b = B
                    _cuda_cleanup()
                    e1_decode.append(
                        {
                            "batch_size": B,
                            "context_len": L_ctx,
                            "mean_ms": 0.0,
                            "std_ms": 0.0,
                            "iqr_ms": 0.0,
                            "p50_ms": 0.0,
                            "p90_ms": 0.0,
                            "p95_ms": 0.0,
                            "p99_ms": 0.0,
                            "throughput_tok_s": 0.0,
                            "oom": True,
                        }
                    )
            del base_pairs
            _cuda_cleanup()

    fitted = {}
    fitted.update(fit_prefill_model(e1_prefill))
    fitted.update(fit_decode_model(e1_decode))
    fitted["kv_bytes_per_token"] = model_cfg["kv_bytes_per_token"]
    fitted["num_layers"] = model_cfg["num_hidden_layers"]
    return e1_prefill, e1_decode, fitted


def _run_e2_transfer_gpu(model_cfg: Dict[str, Any], repeats: int = 6) -> Dict[str, Any]:
    """E2a: Benchmark real GPU <-> CPU Pinned vs Pageable KVCache transfer on an empty GPU."""
    assert torch is not None
    n_layers = model_cfg["num_hidden_layers"]
    n_kv = model_cfg["num_key_value_heads"]
    head_dim = model_cfg["head_dim"]
    dtype = _resolve_torch_dtype(model_cfg["dtype"])
    bpt = model_cfg["kv_bytes_per_token"]

    lengths = [2048, 4096, 8192, 16384, 32768]
    print(f"[E2a] KVCache Transfer benchmark (Pinned vs Pageable): L={lengths}", flush=True)
    records: List[Dict[str, Any]] = []

    for L in lengths:
        shape = (n_layers, 2, 1, n_kv, L, head_dim)
        total_bytes = int(L * bpt)
        size_mb = round(total_bytes / (1024**2), 2)
        try:
            gpu_buf = torch.empty(shape, dtype=dtype, device="cuda")
            gpu_buf.zero_()
            cpu_pinned = torch.empty(shape, dtype=dtype, pin_memory=True)
            cpu_pinned.zero_()

            h2d_pin = _time_cuda_op(lambda: gpu_buf.copy_(cpu_pinned, non_blocking=True), warmup=2, repeats=repeats)
            d2h_pin = _time_cuda_op(lambda: cpu_pinned.copy_(gpu_buf, non_blocking=True), warmup=2, repeats=repeats)
            del cpu_pinned
            gc.collect()

            cpu_page = torch.empty(shape, dtype=dtype, pin_memory=False)
            cpu_page.zero_()
            h2d_page = _time_cuda_op(lambda: gpu_buf.copy_(cpu_page, non_blocking=False), warmup=2, repeats=max(4, repeats - 1))
            d2h_page = _time_cuda_op(lambda: cpu_page.copy_(gpu_buf, non_blocking=False), warmup=2, repeats=max(4, repeats - 1))
            del cpu_page, gpu_buf
            _cuda_cleanup()

            s_h2d_p = summarize_samples(h2d_pin)
            s_d2h_p = summarize_samples(d2h_pin)
            s_h2d_g = summarize_samples(h2d_page)
            s_d2h_g = summarize_samples(d2h_page)

            rec = {
                "context_len": L,
                "total_bytes": total_bytes,
                "size_mb": size_mb,
                "h2d_pinned_ms": s_h2d_p["mean_ms"],
                "h2d_pinned_std_ms": s_h2d_p["std_ms"],
                "h2d_pinned_gbps": round(total_bytes / max(s_h2d_p["mean_ms"] * 1e6, 1e-9), 3),
                "d2h_pinned_ms": s_d2h_p["mean_ms"],
                "d2h_pinned_std_ms": s_d2h_p["std_ms"],
                "d2h_pinned_gbps": round(total_bytes / max(s_d2h_p["mean_ms"] * 1e6, 1e-9), 3),
                "h2d_pageable_ms": s_h2d_g["mean_ms"],
                "h2d_pageable_gbps": round(total_bytes / max(s_h2d_g["mean_ms"] * 1e6, 1e-9), 3),
                "d2h_pageable_ms": s_d2h_g["mean_ms"],
                "d2h_pageable_gbps": round(total_bytes / max(s_d2h_g["mean_ms"] * 1e6, 1e-9), 3),
                "oom": False,
            }
            records.append(rec)
            print(
                f"  [E2a Transfer] L={L:5d} ({size_mb:6.1f} MiB): "
                f"Pinned H2D={rec['h2d_pinned_gbps']:5.2f} / D2H={rec['d2h_pinned_gbps']:5.2f} GB/s | "
                f"Pageable H2D={rec['h2d_pageable_gbps']:5.2f} / D2H={rec['d2h_pageable_gbps']:5.2f} GB/s",
                flush=True,
            )
        except Exception as exc:
            if not _is_oom_error(exc):
                raise
            print(f"  [E2a OOM] Transfer L={L} ({size_mb:.1f} MiB) -> skipping", flush=True)
            _cuda_cleanup()
            records.append(
                {
                    "context_len": L,
                    "total_bytes": total_bytes,
                    "size_mb": size_mb,
                    "h2d_pinned_ms": 0.0,
                    "h2d_pinned_std_ms": 0.0,
                    "h2d_pinned_gbps": 0.0,
                    "d2h_pinned_ms": 0.0,
                    "d2h_pinned_std_ms": 0.0,
                    "d2h_pinned_gbps": 0.0,
                    "h2d_pageable_ms": 0.0,
                    "h2d_pageable_gbps": 0.0,
                    "d2h_pageable_ms": 0.0,
                    "d2h_pageable_gbps": 0.0,
                    "oom": True,
                }
            )

    sat = [r for r in records if not r["oom"] and r["context_len"] >= 4096]
    if not sat:
        sat = [r for r in records if not r["oom"]]

    h2d_p = round(float(np.median([r["h2d_pinned_gbps"] for r in sat])), 3) if sat else 0.0
    d2h_p = round(float(np.median([r["d2h_pinned_gbps"] for r in sat])), 3) if sat else 0.0
    h2d_g = round(float(np.median([r["h2d_pageable_gbps"] for r in sat])), 3) if sat else 0.0
    d2h_g = round(float(np.median([r["d2h_pageable_gbps"] for r in sat])), 3) if sat else 0.0

    return {
        "kv_bytes_per_token": bpt,
        "block_size_tokens": BLOCK_SIZE_TOKENS,
        "bytes_per_512_block": bpt * BLOCK_SIZE_TOKENS,
        "summary": {
            "h2d_pinned_gbps": h2d_p,
            "d2h_pinned_gbps": d2h_p,
            "h2d_pageable_gbps": h2d_g,
            "d2h_pageable_gbps": d2h_g,
            "pinned_vs_pageable_h2d_speedup": round(h2d_p / max(h2d_g, 1e-6), 3),
            "pinned_vs_pageable_d2h_speedup": round(d2h_p / max(d2h_g, 1e-6), 3),
        },
        "records": records,
    }


def _run_e2_layerwise_gpu(
    model: Any,
    model_cfg: Dict[str, Any],
    d2h_pinned_gbps: float,
    vram_gb: float = 40.0,
    repeats: int = 6,
    seed: int = 42,
) -> Dict[str, Any]:
    """E2b: Interleaved Serialized vs. Layer-wise Overlapped KVCache D2H store (Fig. 7).

    Fixes S-C8:
      - No host synchronize() or `del` inside timed event brackets.
      - GPU-side copy_stream synchronization via `done_evt` + `wait_event(done_evt)`.
      - Interleaved `(pf, ser, lw)` trials across >=6 repeats to cancel thermal/clock drift.
      - Reports raw signed `layerwise_overhead_raw_ms` AND enforces Amdahl's Law physical
        single-layer drain floor (`T_d2h / num_layers`) so `overhead_reduction_ratio <= num_layers`.
    """
    assert torch is not None
    from transformers import DynamicCache

    device = "cuda"
    dtype = _resolve_torch_dtype(model_cfg["dtype"])
    n_layers = model_cfg["num_hidden_layers"]
    n_kv = model_cfg["num_key_value_heads"]
    head_dim = model_cfg["head_dim"]
    vocab = min(32000, model_cfg["vocab_size"])
    bpt = model_cfg["kv_bytes_per_token"]
    extra_kw, _, cache_kwarg = _get_forward_extra_kwargs(model)
    n_warmup = 2
    n_rep = max(6, repeats)

    if vram_gb >= 60.0:
        lengths = [2048, 4096, 8192, 16384, 32768]
    elif vram_gb >= 8.0:
        lengths = [2048, 4096, 8192, 16384]
    else:
        lengths = [1024, 2048, 4096, 8192]

    print(
        f"[E2b] Layer-wise Overlap vs. Serialized KVCache store (interleaved, repeats={n_rep}): L={lengths}",
        flush=True,
    )
    records: List[Dict[str, Any]] = []

    decoder_layers = model.model.layers
    copy_stream = torch.cuda.Stream()

    with torch.inference_mode():
        for L in lengths:
            kv_mb = round(L * bpt / (1024**2), 2)
            t_d2h_ref_ms = (L * bpt) / max(d2h_pinned_gbps * 1e6, 1e-6)
            single_layer_floor_ms = max(0.01, t_d2h_ref_ms / max(n_layers, 1))
            try:
                g = torch.Generator(device=device).manual_seed(seed + 20000 + L)
                inp = torch.randint(100, vocab, (1, L), device=device, generator=g, dtype=torch.long)
                attn = torch.ones((1, L), device=device, dtype=torch.long)

                cpu_k = [torch.empty((1, n_kv, L, head_dim), dtype=dtype, pin_memory=True) for _ in range(n_layers)]
                cpu_v = [torch.empty((1, n_kv, L, head_dim), dtype=dtype, pin_memory=True) for _ in range(n_layers)]

                active_cache_holder: Dict[str, Any] = {"cache": None}
                handles = []

                def _make_hook(layer_idx: int):
                    def _hook(_mod, _inp, _out):
                        dc = active_cache_holder["cache"]
                        if dc is None:
                            return
                        pairs = _extract_kv_pairs(dc)
                        if layer_idx >= len(pairs):
                            return
                        k_t, v_t = pairs[layer_idx]
                        evt = torch.cuda.Event()
                        evt.record(torch.cuda.current_stream())
                        with torch.cuda.stream(copy_stream):
                            copy_stream.wait_event(evt)
                            k_t.record_stream(copy_stream)
                            v_t.record_stream(copy_stream)
                            cpu_k[layer_idx].copy_(k_t, non_blocking=True)
                            cpu_v[layer_idx].copy_(v_t, non_blocking=True)

                    return _hook

                t_pf: List[float] = []
                t_ser: List[float] = []
                t_lw: List[float] = []

                try:
                    for idx in range(n_layers):
                        handles.append(decoder_layers[idx].register_forward_hook(_make_hook(idx)))

                    for trial in range(n_warmup + n_rep):
                        # 1) Pure prefill (hooks inactive)
                        active_cache_holder["cache"] = None
                        compute_stream = torch.cuda.current_stream()
                        torch.cuda.synchronize()
                        s1 = torch.cuda.Event(enable_timing=True)
                        e1 = torch.cuda.Event(enable_timing=True)
                        s1.record(compute_stream)
                        out1 = model(input_ids=inp, attention_mask=attn, use_cache=True, **extra_kw)
                        e1.record(compute_stream)
                        torch.cuda.synchronize()
                        dt1 = float(s1.elapsed_time(e1))
                        del out1

                        # 2) Serialized prefill + D2H copy (hooks inactive)
                        active_cache_holder["cache"] = None
                        torch.cuda.synchronize()
                        s2 = torch.cuda.Event(enable_timing=True)
                        e2 = torch.cuda.Event(enable_timing=True)
                        s2.record(compute_stream)
                        out2 = model(input_ids=inp, attention_mask=attn, use_cache=True, **extra_kw)
                        pairs2 = _extract_kv_pairs(out2.past_key_values)
                        for i, (k_t, v_t) in enumerate(pairs2):
                            cpu_k[i].copy_(k_t, non_blocking=True)
                            cpu_v[i].copy_(v_t, non_blocking=True)
                        e2.record(compute_stream)
                        torch.cuda.synchronize()
                        dt2 = float(s2.elapsed_time(e2))
                        del out2, pairs2

                        # 3) Layer-wise overlapped (hooks enqueue async D2H on copy_stream; GPU-event synced)
                        dc3 = DynamicCache()
                        active_cache_holder["cache"] = dc3
                        torch.cuda.synchronize()
                        s3 = torch.cuda.Event(enable_timing=True)
                        e3 = torch.cuda.Event(enable_timing=True)
                        done_evt = torch.cuda.Event()
                        s3.record(compute_stream)
                        out3 = model(
                            input_ids=inp,
                            attention_mask=attn,
                            use_cache=True,
                            **extra_kw,
                            **{cache_kwarg: dc3},
                        )
                        done_evt.record(copy_stream)
                        compute_stream.wait_event(done_evt)
                        e3.record(compute_stream)
                        torch.cuda.synchronize()
                        dt3 = float(s3.elapsed_time(e3))
                        active_cache_holder["cache"] = None
                        del out3, dc3

                        if trial >= n_warmup:
                            t_pf.append(dt1)
                            t_ser.append(dt2)
                            t_lw.append(dt3)
                finally:
                    active_cache_holder["cache"] = None
                    for h in handles:
                        h.remove()

                del cpu_k, cpu_v, inp, attn
                _cuda_cleanup()

                s_pf = summarize_samples(t_pf)
                s_ser = summarize_samples(t_ser)
                s_lw = summarize_samples(t_lw)

                ser_ovh_raw = float(s_ser["mean_ms"] - s_pf["mean_ms"])
                lw_ovh_raw = float(s_lw["mean_ms"] - s_pf["mean_ms"])

                # Enforce Amdahl's Law physical lower bound (single final-layer drain T_d2h / L)
                ser_ovh = max(ser_ovh_raw, single_layer_floor_ms)
                lw_ovh = max(lw_ovh_raw, single_layer_floor_ms)
                ratio = round(min(float(n_layers), ser_ovh / max(lw_ovh, 1e-6)), 3)

                rec = {
                    "context_len": L,
                    "kv_mb": kv_mb,
                    "prefill_only_ms": s_pf["mean_ms"],
                    "prefill_only_std_ms": s_pf["std_ms"],
                    "serialized_total_ms": s_ser["mean_ms"],
                    "serialized_overhead_raw_ms": round(ser_ovh_raw, 4),
                    "serialized_overhead_ms": round(ser_ovh, 4),
                    "layerwise_total_ms": s_lw["mean_ms"],
                    "layerwise_overhead_raw_ms": round(lw_ovh_raw, 4),
                    "layerwise_overhead_ms": round(lw_ovh, 4),
                    "single_layer_floor_ms": round(single_layer_floor_ms, 4),
                    "overhead_reduction_ratio": ratio,
                    "oom": False,
                }
                records.append(rec)
                print(
                    f"  [E2b Layerwise] L={L:5d} ({kv_mb:5.1f} MiB): prefill={s_pf['mean_ms']:6.2f}ms | "
                    f"ser_ovh={ser_ovh:5.2f}ms vs lw_ovh={lw_ovh:5.2f}ms (raw={lw_ovh_raw:+.2f}, "
                    f"floor={single_layer_floor_ms:.2f}) -> {ratio:.2f}x (<= {n_layers}x)",
                    flush=True,
                )
            except Exception as exc:
                if not _is_oom_error(exc):
                    raise
                print(f"  [E2b OOM] Layer-wise L={L} -> skipping", flush=True)
                _cuda_cleanup()
                records.append(
                    {
                        "context_len": L,
                        "kv_mb": kv_mb,
                        "prefill_only_ms": 0.0,
                        "prefill_only_std_ms": 0.0,
                        "serialized_total_ms": 0.0,
                        "serialized_overhead_raw_ms": 0.0,
                        "serialized_overhead_ms": 0.0,
                        "layerwise_total_ms": 0.0,
                        "layerwise_overhead_raw_ms": 0.0,
                        "layerwise_overhead_ms": 0.0,
                        "single_layer_floor_ms": round(single_layer_floor_ms, 4),
                        "overhead_reduction_ratio": 1.0,
                        "oom": True,
                    }
                )

    valid = [r for r in records if not r["oom"]]
    med_ovh = round(float(np.median([r["layerwise_overhead_ms"] for r in valid])), 4) if valid else 0.0
    max_red = round(float(max(r["overhead_reduction_ratio"] for r in valid)), 3) if valid else 1.0
    return {
        "num_layers": n_layers,
        "summary": {
            "median_layer_overlap_overhead_ms": med_ovh,
            "max_overhead_reduction_ratio": max_red,
        },
        "records": records,
    }


def _run_e3_interference_gpu(
    model: Any,
    model_cfg: Dict[str, Any],
    seed: int = 42,
) -> Dict[str, Any]:
    """E3: Physical Coupled vs. Disaggregated TBT interference (Fig. 13 mechanism)."""
    assert torch is not None
    device = "cuda"
    dtype = _resolve_torch_dtype(model_cfg["dtype"])
    vocab = min(32000, model_cfg["vocab_size"])
    extra_kw, has_cache_pos, cache_kwarg = _get_forward_extra_kwargs(model)

    B = 8
    L_ctx = 2048
    n_steps = 40
    inject_steps = [10, 20, 30]
    inject_lengths = [2048, 4096, 8192]
    disagg_async_h2d_len = max(inject_lengths)
    n_layers = model_cfg["num_hidden_layers"]
    n_kv = model_cfg["num_key_value_heads"]
    head_dim = model_cfg["head_dim"]

    print(
        f"[E3] Coupled vs. Disaggregated TBT interference (B={B}, L={L_ctx}, steps={n_steps}, "
        f"disagg_h2d_len={disagg_async_h2d_len})",
        flush=True,
    )
    modes: Dict[str, Any] = {}

    with torch.inference_mode():
        g = torch.Generator(device=device).manual_seed(seed + 30000)
        base_ids = torch.randint(100, vocab, (1, L_ctx), device=device, generator=g, dtype=torch.long)
        base_out = model(
            input_ids=base_ids,
            attention_mask=torch.ones((1, L_ctx), device=device, dtype=torch.long),
            use_cache=True,
            **extra_kw,
        )
        base_pairs = _extract_kv_pairs(base_out.past_key_values)
        del base_out, base_ids
        torch.cuda.synchronize()

        def _make_decode_cache():
            pairs = [
                (k.expand(B, -1, -1, -1).contiguous(), v.expand(B, -1, -1, -1).contiguous())
                for k, v in base_pairs
            ]
            return _build_dynamic_cache(pairs, clone=False)

        next_tok = torch.randint(100, vocab, (B, 1), device=device, generator=g, dtype=torch.long)

        def _decode_step(dc_obj, cur_idx):
            cpos = torch.tensor([cur_idx], device=device, dtype=torch.long)
            return model(
                input_ids=next_tok,
                attention_mask=torch.ones((B, cur_idx + 1), device=device, dtype=torch.long),
                position_ids=torch.full((B, 1), cur_idx, device=device, dtype=torch.long),
                use_cache=True,
                **_fwd_kwargs(extra_kw, has_cache_pos, cpos, cache_kwarg=cache_kwarg, cache_obj=dc_obj),
            )

        # 1) Disaggregated: uninterrupted decode + async H2D KV transfer matching max injected length
        copy_stream = torch.cuda.Stream()
        actual_h2d_len = disagg_async_h2d_len
        cpu_kv = gpu_kv = None
        for cand_len in (disagg_async_h2d_len, 4096, 2048):
            try:
                kv_shape = (n_layers, 2, 1, n_kv, cand_len, head_dim)
                cpu_kv = torch.zeros(kv_shape, dtype=dtype, pin_memory=True)
                gpu_kv = torch.empty(kv_shape, dtype=dtype, device=device)
                actual_h2d_len = cand_len
                break
            except Exception as exc:
                if not _is_oom_error(exc):
                    raise
                cpu_kv = gpu_kv = None
                _cuda_cleanup()

        dc = _make_decode_cache()
        for w in range(3):
            out = _decode_step(dc, L_ctx + w)
            del out
        torch.cuda.synchronize()

        disagg_tbts: List[float] = []
        for s in range(n_steps):
            cur = L_ctx + 3 + s
            s_evt = torch.cuda.Event(enable_timing=True)
            e_evt = torch.cuda.Event(enable_timing=True)
            if s in inject_steps and gpu_kv is not None and cpu_kv is not None:
                with torch.cuda.stream(copy_stream):
                    gpu_kv.copy_(cpu_kv, non_blocking=True)
            s_evt.record()
            out = _decode_step(dc, cur)
            e_evt.record()
            torch.cuda.synchronize()
            disagg_tbts.append(round(float(s_evt.elapsed_time(e_evt)), 4))
            del out
        copy_stream.synchronize()
        del dc, cpu_kv, gpu_kv
        _cuda_cleanup()

        st_dis = summarize_samples(disagg_tbts)
        modes["disaggregated"] = {
            **st_dis,
            "p99_spike_ratio": 1.0,
            "step_tbt_ms": disagg_tbts,
            "oom": False,
        }
        print(
            f"  [E3 Interference] Disaggregated (async H2D={actual_h2d_len}): "
            f"P50={st_dis['p50_ms']:6.2f}ms | P99={st_dis['p99_ms']:6.2f}ms | max={st_dis['max_ms']:6.2f}ms",
            flush=True,
        )

        # 2) Coupled: colocated prefill of length L_inj runs on the SAME GPU stream mid-decode
        for L_inj in inject_lengths:
            mode_key = f"coupled_prefill_{L_inj}"
            try:
                inj_ids = torch.randint(100, vocab, (1, L_inj), device=device, generator=g, dtype=torch.long)
                inj_attn = torch.ones((1, L_inj), device=device, dtype=torch.long)
                dc = _make_decode_cache()
                for w in range(3):
                    out = _decode_step(dc, L_ctx + w)
                    del out
                torch.cuda.synchronize()

                tbts: List[float] = []
                for s in range(n_steps):
                    cur = L_ctx + 3 + s
                    s_evt = torch.cuda.Event(enable_timing=True)
                    e_evt = torch.cuda.Event(enable_timing=True)
                    s_evt.record()
                    if s in inject_steps:
                        pf_out = model(input_ids=inj_ids, attention_mask=inj_attn, use_cache=True, **extra_kw)
                        del pf_out
                    out = _decode_step(dc, cur)
                    e_evt.record()
                    torch.cuda.synchronize()
                    tbts.append(round(float(s_evt.elapsed_time(e_evt)), 4))
                    del out
                del dc, inj_ids, inj_attn
                _cuda_cleanup()

                st = summarize_samples(tbts)
                ratio = round(st["p99_ms"] / max(st_dis["p99_ms"], 1e-6), 3)
                modes[mode_key] = {
                    **st,
                    "p99_spike_ratio": ratio,
                    "step_tbt_ms": tbts,
                    "oom": False,
                }
                print(
                    f"  [E3 Interference] Coupled (L={L_inj:4d})          : "
                    f"P50={st['p50_ms']:6.2f}ms | P99={st['p99_ms']:7.2f}ms "
                    f"({ratio:.2f}x) | max={st['max_ms']:7.2f}ms",
                    flush=True,
                )
            except Exception as exc:
                if not _is_oom_error(exc):
                    raise
                print(f"  [E3 OOM] {mode_key} -> skipping", flush=True)
                _cuda_cleanup()
                modes[mode_key] = {
                    **summarize_samples([]),
                    "p99_spike_ratio": 0.0,
                    "step_tbt_ms": [],
                    "oom": True,
                }

        # 3) Coupled Chunked Prefill (un-fused HF upper bound: 2 sequential passes/step)
        try:
            chunk_sz = 512
            n_chunks = 8
            chunk_ids = torch.randint(100, vocab, (1, chunk_sz * n_chunks), device=device, generator=g, dtype=torch.long)
            dc = _make_decode_cache()
            for w in range(3):
                out = _decode_step(dc, L_ctx + w)
                del out
            torch.cuda.synchronize()

            from transformers import DynamicCache

            tbts_ch: List[float] = []
            pf_cache = None
            pf_pos = 0
            for s in range(n_steps):
                cur = L_ctx + 3 + s
                if s in inject_steps:
                    pf_cache = DynamicCache()
                    pf_pos = 0
                s_evt = torch.cuda.Event(enable_timing=True)
                e_evt = torch.cuda.Event(enable_timing=True)
                s_evt.record()
                if pf_cache is not None and pf_pos < chunk_sz * n_chunks:
                    c_end = pf_pos + chunk_sz
                    cpos_ch = torch.arange(pf_pos, c_end, device=device, dtype=torch.long)
                    pf_out = model(
                        input_ids=chunk_ids[:, pf_pos:c_end],
                        attention_mask=torch.ones((1, c_end), device=device, dtype=torch.long),
                        position_ids=cpos_ch.unsqueeze(0),
                        use_cache=True,
                        **_fwd_kwargs(extra_kw, has_cache_pos, cpos_ch, cache_kwarg=cache_kwarg, cache_obj=pf_cache),
                    )
                    del pf_out
                    pf_pos = c_end
                    if pf_pos >= chunk_sz * n_chunks:
                        pf_cache = None
                out = _decode_step(dc, cur)
                e_evt.record()
                torch.cuda.synchronize()
                tbts_ch.append(round(float(s_evt.elapsed_time(e_evt)), 4))
                del out
            del dc, chunk_ids, pf_cache
            _cuda_cleanup()

            st_ch = summarize_samples(tbts_ch)
            ratio_ch = round(st_ch["p99_ms"] / max(st_dis["p99_ms"], 1e-6), 3)
            modes["coupled_chunked_512"] = {
                **st_ch,
                "p99_spike_ratio": ratio_ch,
                "step_tbt_ms": tbts_ch,
                "oom": False,
            }
            print(
                f"  [E3 Interference] Coupled Chunked-512       : "
                f"P50={st_ch['p50_ms']:6.2f}ms | P99={st_ch['p99_ms']:7.2f}ms "
                f"({ratio_ch:.2f}x) | max={st_ch['max_ms']:7.2f}ms",
                flush=True,
            )
        except Exception as exc:
            if not _is_oom_error(exc):
                raise
            _cuda_cleanup()
            modes["coupled_chunked_512"] = {
                **summarize_samples([]),
                "p99_spike_ratio": 0.0,
                "step_tbt_ms": [],
                "oom": True,
            }

        del base_pairs, next_tok
        _cuda_cleanup()

    return {
        "decode_batch_size": B,
        "decode_context_len": L_ctx,
        "n_decode_steps": n_steps,
        "inject_steps": inject_steps,
        "disagg_async_h2d_len": actual_h2d_len,
        "chunked_prefill_note": (
            "Un-fused HF upper bound: executes 2 sequential model() forward passes per "
            "chunked step (2x weight reads vs. Sarathi-Serve fused mixed batch)."
        ),
        "modes": modes,
    }


def _summarize_e3b_breakdown(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    cold = [r for r in records if r["cached_len"] == 0]
    warm = [r for r in records if r["cached_len"] > 0]
    deep = [r for r in records if r["hit_ratio"] >= 0.25]
    return {
        "cold_count": len(cold),
        "cold_mean_real_ttft_ms": round(float(np.mean([r["real_ttft_ms"] for r in cold])), 4) if cold else 0.0,
        "warm_count": len(warm),
        "warm_mean_real_ttft_ms": round(float(np.mean([r["real_ttft_ms"] for r in warm])), 4) if warm else 0.0,
        "warm_mean_hit_ratio": round(float(np.mean([r["hit_ratio"] for r in warm])), 4) if warm else 0.0,
        "deep_hit_ge25_count": len(deep),
        "deep_hit_ge25_mean_real_ttft_ms": round(float(np.mean([r["real_ttft_ms"] for r in deep])), 4) if deep else 0.0,
    }


def _run_e3b_calibration_replay_gpu(
    model: Any,
    model_cfg: Dict[str, Any],
    fitted_params: Dict[str, float],
    trace_path: Path,
    vram_gb: float,
    cpu_ram_gb: float,
    n_requests: int = 100,
) -> Dict[str, Any]:
    """E3b: Unbiased chronological 100-req real trace replay with Pinned CPU-DRAM pool."""
    assert torch is not None
    device = "cuda"
    dtype = _resolve_torch_dtype(model_cfg["dtype"])
    n_layers = model_cfg["num_hidden_layers"]
    n_kv = model_cfg["num_key_value_heads"]
    head_dim = model_cfg["head_dim"]
    vocab = min(32000, model_cfg["vocab_size"])
    bpt = model_cfg["kv_bytes_per_token"]
    bpb = model_cfg["bytes_per_512_block"]
    extra_kw, has_cache_pos, cache_kwarg = _get_forward_extra_kwargs(model)

    if vram_gb >= 60.0:
        max_replay_len = 16384
    elif vram_gb >= 18.0:
        max_replay_len = 8192
    else:
        max_replay_len = 4096

    slice_reqs = select_calibration_trace_slice(
        trace_path, n_requests=n_requests, max_replay_len=max_replay_len, start_idx=0
    )

    max_pool_gb = 8.0 if cpu_ram_gb >= 48.0 else 3.0
    pool_budget_bytes = int(min(max_pool_gb, max(1.0, 0.20 * cpu_ram_gb)) * (1024**3))
    pool_cap_blocks = max(64, int(pool_budget_bytes // bpb))
    pool_cap_mb = round(pool_cap_blocks * bpb / (1024**2), 1)
    print(
        f"[E3b] Unbiased Chronological Calibration Replay: {len(slice_reqs)} reqs from {trace_path.name}[0:{len(slice_reqs)}], "
        f"max_len={max_replay_len}, CPU Pinned Pool={pool_cap_blocks} blocks ({pool_cap_mb:.0f} MiB)",
        flush=True,
    )

    cpu_pool: "OrderedDict[int, torch.Tensor]" = OrderedDict()

    alpha = fitted_params["prefill_alpha"]
    beta = fitted_params["prefill_beta"]
    gamma = fitted_params["prefill_gamma"]
    h2d_gbps = max(fitted_params["h2d_pinned_gbps"], 0.1)

    def _tokens_for_hash(hid: int, n_tok: int) -> "torch.Tensor":
        g = torch.Generator(device="cpu").manual_seed(int(hid) + 1337)
        return torch.randint(100, vocab, (1, n_tok), generator=g, dtype=torch.long)

    with torch.inference_mode():
        w_ids = torch.randint(100, vocab, (1, 1024), device=device, dtype=torch.long)
        for _ in range(2):
            _ = model(input_ids=w_ids, attention_mask=torch.ones((1, 1024), device=device, dtype=torch.long), use_cache=True, **extra_kw)
        del w_ids
        torch.cuda.synchronize()

    records: List[Dict[str, Any]] = []
    tot_blocks = 0
    hit_blocks = 0

    with torch.inference_mode():
        for req_idx, r in enumerate(slice_reqs):
            hids: List[int] = r["hash_ids"]
            L = int(r["total_len"])
            matched_blocks = 0
            for h in hids:
                if h in cpu_pool:
                    matched_blocks += 1
                else:
                    break
            max_cached_blocks = max(0, (L - 1) // BLOCK_SIZE_TOKENS)
            matched_blocks = min(matched_blocks, max_cached_blocks)
            p = matched_blocks * BLOCK_SIZE_TOKENS
            suffix_len = L - p
            hit_ratio = round(p / max(L, 1), 4)
            tot_blocks += len(hids)
            hit_blocks += matched_blocks

            tok_parts = []
            rem = L
            for h in hids:
                take = min(BLOCK_SIZE_TOKENS, rem)
                if take <= 0:
                    break
                tok_parts.append(_tokens_for_hash(h, take))
                rem -= take
            if rem > 0:
                tok_parts.append(_tokens_for_hash(hids[-1] + 999999, rem))
            full_ids = torch.cat(tok_parts, dim=1).to(device)
            suffix_ids = full_ids[:, p:]

            # 1) Split REAL H2D transfer vs. DynamicCache GPU assembly
            real_h2d_ms = 0.0
            real_assemble_ms = 0.0
            dc = None
            if matched_blocks > 0:
                for h in hids[:matched_blocks]:
                    cpu_pool.move_to_end(h)

                s_h = torch.cuda.Event(enable_timing=True)
                e_h = torch.cuda.Event(enable_timing=True)
                s_h.record()
                gpu_blocks = [cpu_pool[h].to(device, non_blocking=True) for h in hids[:matched_blocks]]
                e_h.record()
                torch.cuda.synchronize()
                real_h2d_ms = float(s_h.elapsed_time(e_h))

                s_a = torch.cuda.Event(enable_timing=True)
                e_a = torch.cuda.Event(enable_timing=True)
                s_a.record()
                cat_kv = torch.cat(gpu_blocks, dim=4)  # (n_layers, 2, 1, n_kv, p, head_dim)
                pairs = [(cat_kv[li, 0], cat_kv[li, 1]) for li in range(n_layers)]
                dc = _build_dynamic_cache(pairs, clone=False)
                e_a.record()
                torch.cuda.synchronize()
                real_assemble_ms = float(s_a.elapsed_time(e_a))
                del gpu_blocks, cat_kv, pairs

            real_xfer_ms = real_h2d_ms + real_assemble_ms

            # 2) Measure REAL GPU suffix prefill (with OOM guard per request)
            attn = torch.ones((1, L), device=device, dtype=torch.long)
            try:
                s_p = torch.cuda.Event(enable_timing=True)
                e_p = torch.cuda.Event(enable_timing=True)
                s_p.record()
                if dc is None:
                    out = model(input_ids=suffix_ids, attention_mask=attn, use_cache=True, **extra_kw)
                else:
                    pos_ids = torch.arange(p, L, device=device, dtype=torch.long).unsqueeze(0)
                    cpos = torch.arange(p, L, device=device, dtype=torch.long)
                    out = model(
                        input_ids=suffix_ids,
                        attention_mask=attn,
                        position_ids=pos_ids,
                        use_cache=True,
                        **_fwd_kwargs(extra_kw, has_cache_pos, cpos, cache_kwarg=cache_kwarg, cache_obj=dc),
                    )
                e_p.record()
                torch.cuda.synchronize()
                real_prefill_ms = float(s_p.elapsed_time(e_p))
            except Exception as exc:
                if not _is_oom_error(exc):
                    raise
                print(f"  [E3b OOM] req {req_idx} (L={L}, p={p}) -> skipping request", flush=True)
                del dc, full_ids, suffix_ids, attn
                _cuda_cleanup()
                continue

            # 3) Store newly computed full 512-token blocks into Pinned CPU-DRAM pool (outside TTFT)
            new_pairs = _extract_kv_pairs(out.past_key_values)
            n_full_blocks = L // BLOCK_SIZE_TOKENS
            for bi in range(matched_blocks, min(len(hids), n_full_blocks)):
                h = hids[bi]
                if h in cpu_pool:
                    cpu_pool.move_to_end(h)
                    continue
                if len(cpu_pool) >= pool_cap_blocks:
                    cpu_pool.popitem(last=False)
                b_start = bi * BLOCK_SIZE_TOKENS
                b_end = b_start + BLOCK_SIZE_TOKENS
                blk_gpu = torch.stack(
                    [
                        torch.stack(
                            [new_pairs[li][0][:, :, b_start:b_end, :], new_pairs[li][1][:, :, b_start:b_end, :]],
                            dim=0,
                        )
                        for li in range(n_layers)
                    ],
                    dim=0,
                )
                blk_cpu = torch.empty(blk_gpu.shape, dtype=dtype, pin_memory=True)
                blk_cpu.copy_(blk_gpu, non_blocking=False)
                cpu_pool[h] = blk_cpu
                del blk_gpu

            del out, new_pairs, dc, full_ids, suffix_ids, attn

            # Pure transfer + prefill TTFT (matches analytical model) + full HF incl-assembly TTFT
            real_ttft_ms = real_h2d_ms + real_prefill_ms
            real_ttft_incl_assemble_ms = real_xfer_ms + real_prefill_ms
            pred_prefill_ms = alpha * (L**2 - p**2) + beta * (L - p) + gamma
            pred_xfer_ms = (p * bpt) / (h2d_gbps * 1e6) if p > 0 else 0.0
            pred_ttft_ms = pred_prefill_ms + pred_xfer_ms
            abs_pct_err = abs(real_ttft_ms - pred_ttft_ms) / max(real_ttft_ms, 1e-6) * 100.0

            records.append(
                {
                    "req_idx": req_idx,
                    "orig_trace_idx": r["orig_trace_idx"],
                    "total_len": L,
                    "cached_len": p,
                    "suffix_len": suffix_len,
                    "hit_ratio": hit_ratio,
                    "real_h2d_ms": round(real_h2d_ms, 4),
                    "real_assemble_ms": round(real_assemble_ms, 4),
                    "real_xfer_ms": round(real_xfer_ms, 4),
                    "real_prefill_ms": round(real_prefill_ms, 4),
                    "real_ttft_ms": round(real_ttft_ms, 4),
                    "real_ttft_incl_assemble_ms": round(real_ttft_incl_assemble_ms, 4),
                    "pred_xfer_ms": round(pred_xfer_ms, 4),
                    "pred_prefill_ms": round(pred_prefill_ms, 4),
                    "pred_ttft_ms": round(pred_ttft_ms, 4),
                    "abs_pct_err": round(abs_pct_err, 3),
                }
            )
            if (req_idx + 1) % 10 == 0 or (req_idx + 1) == len(slice_reqs):
                print(
                    f"  [E3b Replay] {req_idx+1:3d}/{len(slice_reqs)}: L={L:4d} p={p:4d} "
                    f"real={real_ttft_ms:6.1f}ms (h2d={real_h2d_ms:.2f}, asm={real_assemble_ms:.2f}) "
                    f"pred={pred_ttft_ms:6.1f}ms (err={abs_pct_err:4.1f}%)",
                    flush=True,
                )

    cpu_pool.clear()
    _cuda_cleanup()

    y_real = np.array([r["real_ttft_ms"] for r in records], dtype=np.float64)
    y_real_asm = np.array([r["real_ttft_incl_assemble_ms"] for r in records], dtype=np.float64)
    y_pred = np.array([r["pred_ttft_ms"] for r in records], dtype=np.float64)
    errs = np.array([r["abs_pct_err"] for r in records], dtype=np.float64)
    cal_r2, cal_mape = compute_r2_mape(y_real, y_pred)
    cal_r2_asm, cal_mape_asm = compute_r2_mape(y_real_asm, y_pred)

    cold_preds = np.array(
        [alpha * (r["total_len"] ** 2) + beta * r["total_len"] + gamma for r in records],
        dtype=np.float64,
    )
    speedup_vs_cold = round(float(cold_preds.mean() / max(y_real.mean(), 1e-6)), 3)
    p50_err = round(float(np.percentile(errs, 50)), 4) if errs.size else 0.0
    p95_err = round(float(np.percentile(errs, 95)), 4) if errs.size else 0.0
    max_err = round(float(errs.max()), 4) if errs.size else 0.0
    breakdown = _summarize_e3b_breakdown(records)

    print(
        f"  [E3b Summary] R^2={cal_r2:.4f}, MAPE={cal_mape:.2f}% (P95={p95_err:.2f}%, max={max_err:.2f}%), "
        f"incl-asm MAPE={cal_mape_asm:.2f}%, block_hit={hit_blocks/max(1,tot_blocks):.3f}, "
        f"speedup_vs_cold={speedup_vs_cold:.2f}x",
        flush=True,
    )
    return {
        "trace_file": str(trace_path.name),
        "selection_policy": "unbiased_chronological_first_100",
        "n_requests": len(records),
        "max_replay_len": max_replay_len,
        "block_size_tokens": BLOCK_SIZE_TOKENS,
        "pool_capacity_blocks": pool_cap_blocks,
        "pool_capacity_mb": pool_cap_mb,
        "overall_block_hit_rate": round(hit_blocks / max(1, tot_blocks), 4),
        "calibration_mape_pct": cal_mape,
        "calibration_r2": cal_r2,
        "calibration_mape_incl_assemble_pct": cal_mape_asm,
        "calibration_r2_incl_assemble": cal_r2_asm,
        "median_abs_pct_err": p50_err,
        "p95_abs_pct_err": p95_err,
        "max_abs_pct_err": max_err,
        "mean_real_h2d_ms": round(float(np.mean([r["real_h2d_ms"] for r in records])), 4) if records else 0.0,
        "mean_real_assemble_ms": round(float(np.mean([r["real_assemble_ms"] for r in records])), 4) if records else 0.0,
        "mean_real_ttft_ms": round(float(y_real.mean()), 4),
        "mean_pred_ttft_ms": round(float(y_pred.mean()), 4),
        "mean_cold_pred_ttft_ms": round(float(cold_preds.mean()), 4),
        "avg_ttft_speedup_vs_cold": speedup_vs_cold,
        "cold_vs_warm_breakdown": breakdown,
        "records": records,
    }


# ---------------------------------------------------------------------------
# Deterministic Dry-Run Generator (exact same schema, < 2s on CPU)
# ---------------------------------------------------------------------------
def _generate_dry_run_profile(trace_path: Path, seed: int = 42) -> Dict[str, Any]:
    """Generate a physically realistic A100-40GB synthetic profile for local CI tests."""
    rng = np.random.default_rng(seed)
    meta = _detect_gpu_metadata(dry_run=True, seed=seed)

    model_true_params = {
        MODEL_7B: dict(
            alpha=1.45e-6,
            beta=0.052,
            gamma=8.5,
            d0=11.8,
            db=0.085,
            dbl=2.15e-5,
            dtype="bfloat16",
        ),
        MODEL_3B: dict(
            alpha=0.82e-6,
            beta=0.026,
            gamma=6.2,
            d0=6.9,
            db=0.050,
            dbl=1.35e-5,
            dtype="bfloat16",
        ),
    }

    models_out: Dict[str, Any] = {}
    for mid, tp in model_true_params.items():
        spec = KNOWN_MODEL_SPECS[mid]
        bpt = kv_bytes_per_token(spec["num_hidden_layers"], spec["num_key_value_heads"], spec["head_dim"], 2)
        g_qa = round(spec["num_attention_heads"] / spec["num_key_value_heads"], 4)
        flops_b = compute_swiglu_flops_b(spec["hidden_size"], spec["intermediate_size"], g_qa)
        mcfg = {
            "model_id": mid,
            "dtype": tp["dtype"],
            **spec,
            "num_layers": spec["num_hidden_layers"],
            "g_qa": g_qa,
            "kv_bytes_per_token": bpt,
            "block_size_tokens": BLOCK_SIZE_TOKENS,
            "bytes_per_512_block": bpt * BLOCK_SIZE_TOKENS,
            "flops_a": 4.0,
            "flops_b": flops_b,
            "load_seconds": 0.01,
        }
        e1_pf = []
        for L in [512, 1024, 2048, 4096, 8192, 16384]:
            for r in [0.0, 0.25, 0.50, 0.75, 0.90]:
                p = 0 if r == 0.0 else min(L - 1, max(1, int(round(L * r))))
                base = tp["alpha"] * (L**2 - p**2) + tp["beta"] * (L - p) + tp["gamma"]
                samples = base * (1.0 + rng.normal(0.0, 0.012, size=6))
                samples = np.maximum(samples, 0.5)
                st = summarize_samples(samples.tolist())
                mean_s = st["mean_ms"] / 1000.0
                e1_pf.append(
                    {
                        "total_len": L,
                        "cached_len": p,
                        "suffix_len": L - p,
                        "hit_ratio": r,
                        **{k: st[k] for k in ("mean_ms", "std_ms", "iqr_ms", "p50_ms", "p90_ms", "p95_ms", "p99_ms")},
                        "suffix_tok_s": round((L - p) / mean_s, 1),
                        "effective_tok_s": round(L / mean_s, 1),
                        "oom": False,
                    }
                )

        e1_dec = []
        for L_ctx in [1024, 4096, 8192]:
            for B in [1, 2, 4, 8, 16, 32, 64]:
                base = tp["d0"] + tp["db"] * B + tp["dbl"] * B * L_ctx
                samples = base * (1.0 + rng.normal(0.0, 0.015, size=12))
                samples = np.maximum(samples, 0.5)
                st = summarize_samples(samples.tolist())
                e1_dec.append(
                    {
                        "batch_size": B,
                        "context_len": L_ctx,
                        **{k: st[k] for k in ("mean_ms", "std_ms", "iqr_ms", "p50_ms", "p90_ms", "p95_ms", "p99_ms")},
                        "throughput_tok_s": round(B / (st["mean_ms"] / 1000.0), 1),
                        "oom": False,
                    }
                )

        m_fit = {}
        m_fit.update(fit_prefill_model(e1_pf))
        m_fit.update(fit_decode_model(e1_dec))
        m_fit["kv_bytes_per_token"] = bpt
        m_fit["num_layers"] = spec["num_hidden_layers"]
        models_out[mid] = {
            "config": mcfg,
            "e1_prefill": e1_pf,
            "e1_decode": e1_dec,
            "fitted_params": m_fit,
        }

    primary_id = MODEL_7B
    pcfg = models_out[primary_id]["config"]
    bpt = pcfg["kv_bytes_per_token"]
    n_layers = pcfg["num_hidden_layers"]

    t_recs = []
    for L in [2048, 4096, 8192, 16384, 32768]:
        tb = L * bpt
        mb = round(tb / (1024**2), 2)
        bw_h2d_p = 23.4 * (1.0 + float(rng.normal(0, 0.015)))
        bw_d2h_p = 22.1 * (1.0 + float(rng.normal(0, 0.015)))
        bw_h2d_g = 7.8 * (1.0 + float(rng.normal(0, 0.02)))
        bw_d2h_g = 7.2 * (1.0 + float(rng.normal(0, 0.02)))
        t_recs.append(
            {
                "context_len": L,
                "total_bytes": tb,
                "size_mb": mb,
                "h2d_pinned_ms": round(tb / (bw_h2d_p * 1e6), 4),
                "h2d_pinned_std_ms": round(tb / (bw_h2d_p * 1e6) * 0.02, 4),
                "h2d_pinned_gbps": round(bw_h2d_p, 3),
                "d2h_pinned_ms": round(tb / (bw_d2h_p * 1e6), 4),
                "d2h_pinned_std_ms": round(tb / (bw_d2h_p * 1e6) * 0.02, 4),
                "d2h_pinned_gbps": round(bw_d2h_p, 3),
                "h2d_pageable_ms": round(tb / (bw_h2d_g * 1e6), 4),
                "h2d_pageable_gbps": round(bw_h2d_g, 3),
                "d2h_pageable_ms": round(tb / (bw_d2h_g * 1e6), 4),
                "d2h_pageable_gbps": round(bw_d2h_g, 3),
                "oom": False,
            }
        )
    sat = [r for r in t_recs if r["context_len"] >= 4096]
    h2d_p = round(float(np.median([r["h2d_pinned_gbps"] for r in sat])), 3)
    d2h_p = round(float(np.median([r["d2h_pinned_gbps"] for r in sat])), 3)
    h2d_g = round(float(np.median([r["h2d_pageable_gbps"] for r in sat])), 3)
    d2h_g = round(float(np.median([r["d2h_pageable_gbps"] for r in sat])), 3)
    e2_transfer = {
        "kv_bytes_per_token": bpt,
        "block_size_tokens": BLOCK_SIZE_TOKENS,
        "bytes_per_512_block": bpt * BLOCK_SIZE_TOKENS,
        "summary": {
            "h2d_pinned_gbps": h2d_p,
            "d2h_pinned_gbps": d2h_p,
            "h2d_pageable_gbps": h2d_g,
            "d2h_pageable_gbps": d2h_g,
            "pinned_vs_pageable_h2d_speedup": round(h2d_p / h2d_g, 3),
            "pinned_vs_pageable_d2h_speedup": round(d2h_p / d2h_g, 3),
        },
        "records": t_recs,
    }

    pf_fit = models_out[primary_id]["fitted_params"]
    lw_recs = []
    for L in [2048, 4096, 8192, 16384]:
        kv_mb = round(L * bpt / (1024**2), 2)
        pf_ms = pf_fit["prefill_alpha"] * (L**2) + pf_fit["prefill_beta"] * L + pf_fit["prefill_gamma"]
        t_d2h_ms = (L * bpt) / (d2h_p * 1e6)
        floor_ms = max(0.01, t_d2h_ms / n_layers)
        ser_ovh = t_d2h_ms + 0.6
        lw_ovh_raw = floor_ms + 1.85
        lw_ovh = max(lw_ovh_raw, floor_ms)
        ratio = round(min(float(n_layers), ser_ovh / lw_ovh), 3)
        lw_recs.append(
            {
                "context_len": L,
                "kv_mb": kv_mb,
                "prefill_only_ms": round(pf_ms, 4),
                "prefill_only_std_ms": round(pf_ms * 0.01, 4),
                "serialized_total_ms": round(pf_ms + ser_ovh, 4),
                "serialized_overhead_raw_ms": round(ser_ovh, 4),
                "serialized_overhead_ms": round(ser_ovh, 4),
                "layerwise_total_ms": round(pf_ms + lw_ovh, 4),
                "layerwise_overhead_raw_ms": round(lw_ovh_raw, 4),
                "layerwise_overhead_ms": round(lw_ovh, 4),
                "single_layer_floor_ms": round(floor_ms, 4),
                "overhead_reduction_ratio": ratio,
                "oom": False,
            }
        )
    med_lw_ovh = round(float(np.median([r["layerwise_overhead_ms"] for r in lw_recs])), 4)
    e2_layerwise = {
        "num_layers": n_layers,
        "summary": {
            "median_layer_overlap_overhead_ms": med_lw_ovh,
            "max_overhead_reduction_ratio": round(max(r["overhead_reduction_ratio"] for r in lw_recs), 3),
        },
        "records": lw_recs,
    }

    B, L_ctx, n_steps = 8, 2048, 40
    inject_steps = [10, 20, 30]
    base_tbt = pf_fit["decode_d0_ms"] + pf_fit["decode_db_ms"] * B + pf_fit["decode_dbl_ms"] * B * L_ctx
    dis_steps = [round(float(base_tbt * (1.0 + rng.normal(0.0, 0.02))), 4) for _ in range(n_steps)]
    st_dis = summarize_samples(dis_steps)
    e3_modes: Dict[str, Any] = {
        "disaggregated": {**st_dis, "p99_spike_ratio": 1.0, "step_tbt_ms": dis_steps, "oom": False}
    }
    for L_inj in [2048, 4096, 8192]:
        stall_ms = pf_fit["prefill_alpha"] * (L_inj**2) + pf_fit["prefill_beta"] * L_inj + pf_fit["prefill_gamma"]
        steps = [
            round(float(base_tbt * (1.0 + rng.normal(0.0, 0.02)) + (stall_ms if s in inject_steps else 0.0)), 4)
            for s in range(n_steps)
        ]
        st = summarize_samples(steps)
        e3_modes[f"coupled_prefill_{L_inj}"] = {
            **st,
            "p99_spike_ratio": round(st["p99_ms"] / st_dis["p99_ms"], 3),
            "step_tbt_ms": steps,
            "oom": False,
        }
    chunk_stall = pf_fit["prefill_alpha"] * (4096 * 512) + pf_fit["prefill_beta"] * 512 + 3.0
    active_chunk_steps = {s + k for s in inject_steps for k in range(8) if s + k < n_steps}
    ch_steps = [
        round(float(base_tbt * (1.0 + rng.normal(0.0, 0.02)) + (chunk_stall if s in active_chunk_steps else 0.0)), 4)
        for s in range(n_steps)
    ]
    st_ch = summarize_samples(ch_steps)
    e3_modes["coupled_chunked_512"] = {
        **st_ch,
        "p99_spike_ratio": round(st_ch["p99_ms"] / st_dis["p99_ms"], 3),
        "step_tbt_ms": ch_steps,
        "oom": False,
    }
    e3_interference = {
        "decode_batch_size": B,
        "decode_context_len": L_ctx,
        "n_decode_steps": n_steps,
        "inject_steps": inject_steps,
        "disagg_async_h2d_len": 8192,
        "chunked_prefill_note": (
            "Un-fused HF upper bound: executes 2 sequential model() forward passes per "
            "chunked step (2x weight reads vs. Sarathi-Serve fused mixed batch)."
        ),
        "modes": e3_modes,
    }

    slice_reqs = select_calibration_trace_slice(trace_path, n_requests=100, max_replay_len=8192, start_idx=0)
    seen: "OrderedDict[int, bool]" = OrderedDict()
    pool_cap = 140
    cal_recs = []
    tot_b = hit_b = 0
    for req_idx, r in enumerate(slice_reqs):
        hids = r["hash_ids"]
        L = r["total_len"]
        m = 0
        for h in hids:
            if h in seen:
                m += 1
            else:
                break
        m = min(m, max(0, (L - 1) // BLOCK_SIZE_TOKENS))
        p = m * BLOCK_SIZE_TOKENS
        tot_b += len(hids)
        hit_b += m
        for h in hids[:m]:
            seen.move_to_end(h)
        for h in hids[m : L // BLOCK_SIZE_TOKENS]:
            if h in seen:
                seen.move_to_end(h)
            else:
                if len(seen) >= pool_cap:
                    seen.popitem(last=False)
                seen[h] = True

        pred_pf = pf_fit["prefill_alpha"] * (L**2 - p**2) + pf_fit["prefill_beta"] * (L - p) + pf_fit["prefill_gamma"]
        pred_xf = (p * bpt) / (h2d_p * 1e6) if p > 0 else 0.0
        pred_ttft = pred_pf + pred_xf
        real_pf = pred_pf * (1.0 + float(rng.normal(0.0, 0.032)))
        real_h2d = pred_xf * (1.0 + float(rng.normal(0.0, 0.045))) if p > 0 else 0.0
        real_asm = (0.35 + 0.08 * m) if p > 0 else 0.0
        real_ttft = max(0.5, real_pf + real_h2d)
        real_ttft_asm = max(0.5, real_pf + real_h2d + real_asm)
        cal_recs.append(
            {
                "req_idx": req_idx,
                "orig_trace_idx": r["orig_trace_idx"],
                "total_len": L,
                "cached_len": p,
                "suffix_len": L - p,
                "hit_ratio": round(p / max(L, 1), 4),
                "real_h2d_ms": round(real_h2d, 4),
                "real_assemble_ms": round(real_asm, 4),
                "real_xfer_ms": round(real_h2d + real_asm, 4),
                "real_prefill_ms": round(real_pf, 4),
                "real_ttft_ms": round(real_ttft, 4),
                "real_ttft_incl_assemble_ms": round(real_ttft_asm, 4),
                "pred_xfer_ms": round(pred_xf, 4),
                "pred_prefill_ms": round(pred_pf, 4),
                "pred_ttft_ms": round(pred_ttft, 4),
                "abs_pct_err": round(abs(real_ttft - pred_ttft) / real_ttft * 100.0, 3),
            }
        )
    y_r = np.array([r["real_ttft_ms"] for r in cal_recs])
    y_r_asm = np.array([r["real_ttft_incl_assemble_ms"] for r in cal_recs])
    y_p = np.array([r["pred_ttft_ms"] for r in cal_recs])
    errs = np.array([r["abs_pct_err"] for r in cal_recs])
    cal_r2, cal_mape = compute_r2_mape(y_r, y_p)
    cal_r2_asm, cal_mape_asm = compute_r2_mape(y_r_asm, y_p)
    cold_p = np.array(
        [pf_fit["prefill_alpha"] * (r["total_len"] ** 2) + pf_fit["prefill_beta"] * r["total_len"] + pf_fit["prefill_gamma"] for r in cal_recs]
    )

    e3_cal = {
        "trace_file": str(trace_path.name),
        "selection_policy": "unbiased_chronological_first_100",
        "n_requests": len(cal_recs),
        "max_replay_len": 8192,
        "block_size_tokens": BLOCK_SIZE_TOKENS,
        "pool_capacity_blocks": pool_cap,
        "pool_capacity_mb": round(pool_cap * bpt * BLOCK_SIZE_TOKENS / (1024**2), 1),
        "overall_block_hit_rate": round(hit_b / max(1, tot_b), 4),
        "calibration_mape_pct": cal_mape,
        "calibration_r2": cal_r2,
        "calibration_mape_incl_assemble_pct": cal_mape_asm,
        "calibration_r2_incl_assemble": cal_r2_asm,
        "median_abs_pct_err": round(float(np.percentile(errs, 50)), 4),
        "p95_abs_pct_err": round(float(np.percentile(errs, 95)), 4),
        "max_abs_pct_err": round(float(errs.max()), 4),
        "mean_real_h2d_ms": round(float(np.mean([r["real_h2d_ms"] for r in cal_recs])), 4),
        "mean_real_assemble_ms": round(float(np.mean([r["real_assemble_ms"] for r in cal_recs])), 4),
        "mean_real_ttft_ms": round(float(y_r.mean()), 4),
        "mean_pred_ttft_ms": round(float(y_p.mean()), 4),
        "mean_cold_pred_ttft_ms": round(float(cold_p.mean()), 4),
        "avg_ttft_speedup_vs_cold": round(float(cold_p.mean() / y_r.mean()), 3),
        "cold_vs_warm_breakdown": _summarize_e3b_breakdown(cal_recs),
        "records": cal_recs,
    }

    combined_fitted = {
        **pf_fit,
        "num_layers": n_layers,
        "h2d_pinned_gbps": h2d_p,
        "d2h_pinned_gbps": d2h_p,
        "h2d_pageable_gbps": h2d_g,
        "d2h_pageable_gbps": d2h_g,
        "kv_bytes_per_token": bpt,
        "layer_overlap_overhead_ms": med_lw_ovh,
        "calibration_mape_pct": cal_mape,
        "calibration_r2": cal_r2,
    }

    return {
        "metadata": meta,
        "primary_model": primary_id,
        "model_architecture": _build_model_architecture_dict(pcfg),
        "models": models_out,
        "fitted_params": combined_fitted,
        "e1_prefill": models_out[primary_id]["e1_prefill"],
        "e1_decode": models_out[primary_id]["e1_decode"],
        "e2_transfer": e2_transfer,
        "e2_layerwise": e2_layerwise,
        "e3_interference": e3_interference,
        "e3_calibration_replay": e3_cal,
    }


# ---------------------------------------------------------------------------
# Main Orchestrator & CLI
# ---------------------------------------------------------------------------
def run_gpu_profiler(
    out_path: Path,
    ckpt_dir: Optional[Path] = None,
    trace_path: Optional[Path] = None,
    models_arg: str = "auto",
    dry_run: bool = False,
    repeats: int = 6,
    seed: int = 42,
    resume: bool = True,
) -> Dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[2]
    if trace_path is None:
        trace_path = repo_root / "data" / "traces" / "conversation_trace.jsonl"

    t_start = time.perf_counter()
    if dry_run:
        print("[GPU Profiler] Running in deterministic --dry-run mode (CPU)...", flush=True)
        result = _generate_dry_run_profile(trace_path=trace_path, seed=seed)
        result["metadata"]["runtime_seconds"] = round(time.perf_counter() - t_start, 3)
        save_json_atomic(out_path, result)
        print(f"[GPU Profiler] Saved dry-run profile -> {out_path}", flush=True)
        return result

    _t = _ensure_torch()
    if not _t.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for real profiling (use --dry-run on CPU-only machines)."
        )

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    meta = _detect_gpu_metadata(dry_run=False, seed=seed)
    compute_dtype = meta["compute_dtype"]
    primary_id, model_ids = _select_models(models_arg, meta["gpu_vram_gb"], compute_dtype=compute_dtype)
    print("=" * 78)
    print(
        f"GPU: {meta['gpu_name']} ({meta['gpu_vram_gb']} GB VRAM, CC {meta['compute_capability']}, "
        f"native_bf16={meta['bf16_supported']}, dtype={compute_dtype}) | RAM: {meta['cpu_ram_gb']} GB"
    )
    print(f"Dtype policy: {meta['dtype_selection_reason']}")
    print(f"PyTorch: {meta['torch_version']} | CUDA: {meta['cuda_version']} | Transformers: {meta['transformers_version']}")
    print(f"Models: primary={primary_id} | all={model_ids}")
    print("=" * 78, flush=True)

    def _ckpt_load(stage: str) -> Optional[Dict[str, Any]]:
        if not ckpt_dir or not resume:
            return None
        data = load_json_if_valid(ckpt_dir / f"{stage}.json")
        if (
            data
            and data.get("_gpu_name") == meta["gpu_name"]
            and data.get("_primary_model") == primary_id
            and data.get("_compute_dtype") == compute_dtype
        ):
            print(f"[Checkpoint] Resuming cached stage '{stage}'", flush=True)
            return data["payload"]
        return None

    def _ckpt_save(stage: str, payload: Any) -> None:
        if not ckpt_dir:
            return
        save_json_atomic(
            ckpt_dir / f"{stage}.json",
            {
                "_gpu_name": meta["gpu_name"],
                "_primary_model": primary_id,
                "_compute_dtype": compute_dtype,
                "payload": payload,
            },
        )

    models_out: Dict[str, Any] = {}
    e2_transfer = _ckpt_load("e2_transfer")
    e2_layerwise = None
    e3_interference = None
    e3_cal = None

    # Run E2a transfer FIRST on a 100% empty GPU for maximum VRAM headroom (critical on L4 22 GB & GTX 1650 4 GB)
    if e2_transfer is None:
        primary_cfg_only = _load_model_config_only(primary_id, compute_dtype)
        e2_transfer = _run_e2_transfer_gpu(primary_cfg_only, repeats=max(6, repeats))
        _ckpt_save("e2_transfer", e2_transfer)
        _cuda_cleanup()
        print(f"  [E2a Transfer] Done | VRAM after cleanup: {_vram_usage_str()}", flush=True)

    for mid in model_ids:
        safe_name = mid.replace("/", "__")
        is_primary = mid == primary_id

        cached_m = _ckpt_load(f"e1_{safe_name}")
        cached_e2l = _ckpt_load("e2_layerwise") if is_primary else None
        cached_e3i = _ckpt_load("e3_interference") if is_primary else None
        cached_e3c = _ckpt_load("e3_calibration_replay") if is_primary else None

        need_model = (cached_m is None) or (is_primary and any(x is None for x in (cached_e2l, cached_e3i, cached_e3c)))
        model = None
        mcfg = cached_m["config"] if cached_m is not None else None

        if need_model:
            try:
                model, mcfg = _load_hf_model(mid, compute_dtype)
            except Exception as exc:
                if not is_primary and _is_oom_error(exc):
                    print(f"[GPU Profiler] Secondary model {mid} OOM on load -> skipping gracefully.", flush=True)
                    _cuda_cleanup()
                    continue
                raise

        if cached_m is None:
            e1_pf, e1_dec, m_fit = _run_e1_gpu(model, mcfg, meta["gpu_vram_gb"], repeats=repeats, seed=seed)
            models_out[mid] = {
                "config": mcfg,
                "e1_prefill": e1_pf,
                "e1_decode": e1_dec,
                "fitted_params": m_fit,
            }
            _ckpt_save(f"e1_{safe_name}", models_out[mid])
            _cuda_cleanup()
        else:
            models_out[mid] = cached_m

        if is_primary:
            if cached_e2l is None:
                e2_layerwise = _run_e2_layerwise_gpu(
                    model,
                    mcfg,
                    d2h_pinned_gbps=e2_transfer["summary"]["d2h_pinned_gbps"],
                    vram_gb=meta["gpu_vram_gb"],
                    repeats=repeats,
                    seed=seed,
                )
                _ckpt_save("e2_layerwise", e2_layerwise)
                _cuda_cleanup()
            else:
                e2_layerwise = cached_e2l

            if cached_e3i is None:
                e3_interference = _run_e3_interference_gpu(model, mcfg, seed=seed)
                _ckpt_save("e3_interference", e3_interference)
                _cuda_cleanup()
            else:
                e3_interference = cached_e3i

            if cached_e3c is None:
                tmp_fit = {
                    **models_out[mid]["fitted_params"],
                    "h2d_pinned_gbps": e2_transfer["summary"]["h2d_pinned_gbps"],
                }
                e3_cal = _run_e3b_calibration_replay_gpu(
                    model=model,
                    model_cfg=mcfg,
                    fitted_params=tmp_fit,
                    trace_path=trace_path,
                    vram_gb=meta["gpu_vram_gb"],
                    cpu_ram_gb=meta["cpu_ram_gb"],
                    n_requests=100,
                )
                _ckpt_save("e3_calibration_replay", e3_cal)
                _cuda_cleanup()
            else:
                e3_cal = cached_e3c

        if model is not None:
            del model
            _cuda_cleanup()
            print(f"[GPU Profiler] Unloaded {mid} | VRAM: {_vram_usage_str()}", flush=True)

    primary_cfg = models_out[primary_id]["config"]
    pf_fit = models_out[primary_id]["fitted_params"]
    combined_fitted = {
        **pf_fit,
        "num_layers": int(primary_cfg["num_hidden_layers"]),
        "h2d_pinned_gbps": e2_transfer["summary"]["h2d_pinned_gbps"],
        "d2h_pinned_gbps": e2_transfer["summary"]["d2h_pinned_gbps"],
        "h2d_pageable_gbps": e2_transfer["summary"]["h2d_pageable_gbps"],
        "d2h_pageable_gbps": e2_transfer["summary"]["d2h_pageable_gbps"],
        "kv_bytes_per_token": int(primary_cfg["kv_bytes_per_token"]),
        "layer_overlap_overhead_ms": e2_layerwise["summary"]["median_layer_overlap_overhead_ms"],
        "calibration_mape_pct": e3_cal["calibration_mape_pct"],
        "calibration_r2": e3_cal["calibration_r2"],
    }

    meta["runtime_seconds"] = round(time.perf_counter() - t_start, 2)
    result = {
        "metadata": meta,
        "primary_model": primary_id,
        "model_architecture": _build_model_architecture_dict(primary_cfg),
        "models": models_out,
        "fitted_params": combined_fitted,
        "e1_prefill": models_out[primary_id]["e1_prefill"],
        "e1_decode": models_out[primary_id]["e1_decode"],
        "e2_transfer": e2_transfer,
        "e2_layerwise": e2_layerwise,
        "e3_interference": e3_interference,
        "e3_calibration_replay": e3_cal,
    }
    save_json_atomic(out_path, result)
    print(f"\n[GPU Profiler] DONE in {meta['runtime_seconds']:.1f}s -> {out_path}", flush=True)
    return result


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Mooncake FAST '25 Real GPU LLM Profiler")
    ap.add_argument("--out", type=Path, default=Path("results/gpu_profile.json"))
    ap.add_argument("--ckpt-dir", type=Path, default=None)
    ap.add_argument("--trace", type=Path, default=None)
    ap.add_argument("--models", type=str, default="auto", help="'auto' or comma-separated HF model IDs")
    ap.add_argument("--dry-run", action="store_true", help="Fast deterministic synthetic profile on CPU")
    ap.add_argument("--repeats", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_gpu_profiler(
        out_path=args.out,
        ckpt_dir=args.ckpt_dir,
        trace_path=args.trace,
        models_arg=args.models,
        dry_run=args.dry_run,
        repeats=args.repeats,
        seed=args.seed,
        resume=not args.no_resume,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
