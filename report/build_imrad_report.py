"""Data-driven IMRaD Scientific Paper Builder for Group 09 (Mooncake FAST '25).

Generates the official DUT final-exam IMRaD report (.docx + optional .pdf via
Word COM), strictly adhering to:
  1. Typography, A4 margins (T=2.5, B=2.5, L=3.5, R=2.0 cm), Times New Roman
     monochrome palette, header/footer, and 2-logo DUT cover aesthetics from
     reference file 22Nh15-DSS-BaoCao-102220265-102220267.docx.
  2. International IMRaD paper structure (vojs.vn):
     Title/Authors/Abstract/Keywords -> 1. Introduction -> 2. Methods (8 core
     OMML equations, strictly within 5-10 cap) -> 3. Results (strictly objective
     data + side-by-side comparison vs. Mooncake 2407.00079v5 / FAST '25) ->
     4. Discussion & Conclusion (quantitative delta explanation) -> References
     -> Appendix (overflow math, pseudocode, detailed tables, reproducibility,
     member contributions).
  3. Professor's hard length & integrity constraints:
     - Main IMRaD paper (excluding cover): 12-15 pages (target 13-14 pages).
     - Appendix: <= 20 pages.
     - Binding rule: total > 15 pages -> soft-bound; <= 15 -> corner-stapled.
     - `--strict` HARD-FAILS if any required JSON is missing, `dry_run == True`,
       any `exp_*.json` has `fast_mode == True`, or `n_seeds < 5`.

Usage:
  # Smoke-test report infrastructure (cover, OMML, tables, page budget):
  python report/build_imrad_report.py --smoke-test

  # Build real final report from GPU + Trace simulation outputs:
  python report/build_imrad_report.py --results-dir results --fig-dir figures \
      --out report/BaoCao_IMRaD_Mooncake_Nhom09.docx \
      --pdf report/BaoCao_IMRaD_Mooncake_Nhom09.pdf --strict
"""

from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
import math
import sys
from pathlib import Path
from typing import Any, Optional

REPORT_DIR = Path(__file__).resolve().parent
REPO_ROOT = REPORT_DIR.parent
for _p in (str(REPORT_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from docx.enum.text import WD_ALIGN_PARAGRAPH
from PIL import Image, ImageDraw

import omml_helper as OM
from style_tokens import (
    DEFAULT_BODY_PT,
    DEFAULT_LINE_SPACING,
    IMRaDReportDoc,
    PaperMeta,
    export_pdf_and_measure_pages,
)

# ---------------------------------------------------------------------
# Formatting & Sign-Aware Prose Helpers (Vietnamese academic conventions)
# ---------------------------------------------------------------------
def _rhu(val: float, dec: int) -> Decimal:
    """Decimal ROUND_HALF_UP for 0.1-unit parity across Report, Slides, Demo & Docs (D2-C4)."""
    q = Decimal("1") if dec <= 0 else Decimal("1." + "0" * dec)
    rv = Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP)
    if rv == 0:
        return Decimal("0").quantize(q)
    return rv


def fi(val: Any) -> str:
    if val is None or val == "—":
        return "—"
    try:
        v = float(val)
        if math.isnan(v) or math.isinf(v):
            return "—"
        return f"{int(_rhu(v, 0)):,}".replace(",", ".")
    except (ValueError, TypeError):
        return str(val)


def ff(val: Any, dec: int = 2) -> str:
    if val is None or val == "—":
        return "—"
    try:
        v = float(val)
        if math.isnan(v) or math.isinf(v):
            return "—"
        rv = _rhu(v, dec)
        if abs(rv) >= Decimal("1000"):
            return f"{rv:,.{dec}f}".replace(",", "_").replace(".", ",").replace("_", ".")
        return f"{rv:.{dec}f}".replace(".", ",")
    except (ValueError, TypeError):
        return str(val)


def fsci_vi(val: Any, dec: int = 2) -> str:
    """Format scientific notation in Vietnamese using rich superscript syntax,
    e.g. 1.85e-6 -> '1,85×10^{-6}' (zero raw ASCII 'e-06' or dot decimals).
    """
    if val is None or val == "—":
        return "—"
    try:
        v = float(val)
        if math.isnan(v) or math.isinf(v):
            return "—"
        if v == 0.0:
            return "0"
        exp = int(math.floor(math.log10(abs(v))))
        mant = v / (10.0 ** exp)
        if -2 <= exp <= 2:
            return ff(v, dec + 1)
        mant_s = f"{_rhu(mant, dec):.{dec}f}".replace(".", ",")
        return f"{mant_s}×10^{{{exp}}}"
    except (ValueError, TypeError):
        return str(val)


def fpct(val: Any, dec: int = 2, already_pct: bool = False) -> str:
    if val is None or val == "—":
        return "—"
    try:
        v = float(val) if already_pct else float(val) * 100.0
        if math.isnan(v) or math.isinf(v):
            return "—"
        rv = _rhu(v, dec)
        return f"{rv:.{dec}f}%".replace(".", ",")
    except (ValueError, TypeError):
        return str(val)


def fdelta(val: Any, dec: int = 2, suffix: str = "%") -> str:
    if val is None or val == "—":
        return "—"
    try:
        v = float(val)
        if math.isnan(v) or math.isinf(v):
            return "—"
        rv = _rhu(v, dec)
        sign = "+" if rv > 0 else ""
        return f"{sign}{rv:.{dec}f}{suffix}".replace(".", ",")
    except (ValueError, TypeError):
        return str(val)


def fmt_p_vi(p: Any) -> str:
    """Honest p-value string — NEVER falsely claims p < 0,05 when p >= 0.05."""
    if p is None or p == "—":
        return "—"
    try:
        pv = float(p)
        if math.isnan(pv):
            return "—"
        if pv < 0.001:
            return "p < 0,001"
        return f"p = {ff(pv, 3)}"
    except (ValueError, TypeError):
        return str(p)


def sign_phrase(
    delta_pct: Optional[float],
    verb_down: str = "giảm",
    verb_up: str = "tăng",
    verb_same: str = "giữ tương đương",
    tol: float = 0.05,
    dec: int = 2,
    suffix: str = "%",
) -> str:
    """Sign-aware Vietnamese directional phrase — impossible to invert sign."""
    if delta_pct is None:
        return "chưa ghi nhận"
    try:
        v = float(delta_pct)
    except (ValueError, TypeError):
        return "chưa ghi nhận"
    if abs(v) < tol:
        return f"{verb_same} ({fdelta(v, dec, suffix)})"
    if v < 0:
        return f"{verb_down} {ff(abs(v), dec)}{suffix}"
    return f"{verb_up} {ff(v, dec)}{suffix}"


def fmt_transition_vi(
    old_val: Optional[float],
    new_val: Optional[float],
    unit: str = "",
    dec: int = 2,
    is_int: bool = False,
    tol_rel: float = 1e-3,
) -> str:
    """Format a factual transition 'giảm từ A xuống B' / 'tăng từ A lên B' / 'giữ ở mức A'."""
    if old_val is None or new_val is None:
        return "—"
    a = float(old_val)
    b = float(new_val)
    u = unit if unit == "%" else (f" {unit}" if unit else "")
    fa = fi(a) if is_int else ff(a, dec)
    fb = fi(b) if is_int else ff(b, dec)
    if abs(b - a) <= max(1e-9, abs(a) * tol_rel):
        return f"giữ ở mức {fb}{u} (tương đương {fa}{u})"
    if b < a:
        return f"giảm từ {fa}{u} xuống {fb}{u}"
    return f"tăng từ {fa}{u} lên {fb}{u}"


def dig(obj: Any, *keys: str, default: Any = None) -> Any:
    cur = obj
    for k in keys:
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return default
    return cur


def _short_model_name(model_id: str) -> str:
    return model_id.split("/")[-1] if "/" in model_id else model_id


def _dtype_short(dtype_str: str) -> str:
    s = str(dtype_str or "").lower()
    if "bfloat16" in s or "bf16" in s:
        return "BF16"
    if "float16" in s or "fp16" in s:
        return "FP16"
    if "float32" in s or "fp32" in s:
        return "FP32"
    return dtype_str.upper() if dtype_str else "FP16"


def _infer_arch_dict(gpu: dict[str, Any]) -> dict[str, Any]:
    """Extract normalized model_architecture dict dynamically from gpu_profile.json."""
    arch = dict(gpu.get("model_architecture") or {})
    meta = gpu.get("metadata") or {}
    fp = gpu.get("fitted_params") or {}
    model_id = str(arch.get("model_id") or gpu.get("primary_model") or "Qwen/Qwen2.5-7B-Instruct")
    ml = model_id.lower()

    if not arch or "num_layers" not in arch:
        # Infer cleanly from model_id if older JSON omitted model_architecture
        if "0.5b" in ml:
            arch = {
                "model_id": model_id,
                "num_layers": 24,
                "hidden_size": 896,
                "intermediate_size": 4864,
                "num_attention_heads": 14,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "g_qa": 7.0,
                "dtype": "bfloat16" if meta.get("bf16_supported") else "float16",
                "kv_bytes_per_token": 12288,
                "block_size_tokens": 512,
                "bytes_per_512_block": 12288 * 512,
                "flops_a": 4.0,
                "flops_b": 37.1429,
            }
        elif "1.1b" in ml or "tinyllama" in ml:
            arch = {
                "model_id": model_id,
                "num_layers": 22,
                "hidden_size": 2048,
                "intermediate_size": 5632,
                "num_attention_heads": 32,
                "num_key_value_heads": 4,
                "head_dim": 64,
                "g_qa": 8.0,
                "dtype": "bfloat16" if meta.get("bf16_supported") else "float16",
                "kv_bytes_per_token": 22528,
                "block_size_tokens": 512,
                "bytes_per_512_block": 22528 * 512,
                "flops_a": 4.0,
                "flops_b": 21.0,
            }
        elif "3b" in ml:
            arch = {
                "model_id": model_id,
                "num_layers": 36,
                "hidden_size": 2048,
                "intermediate_size": 11008,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "g_qa": 8.0,
                "dtype": "bfloat16" if meta.get("bf16_supported", True) else "float16",
                "kv_bytes_per_token": 36864,
                "block_size_tokens": 512,
                "bytes_per_512_block": 36864 * 512,
                "flops_a": 4.0,
                "flops_b": 36.75,
            }
        else:
            arch = {
                "model_id": model_id,
                "num_layers": 28,
                "hidden_size": 3584,
                "intermediate_size": 18944,
                "num_attention_heads": 28,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "g_qa": 7.0,
                "dtype": "bfloat16" if meta.get("bf16_supported", True) else "float16",
                "kv_bytes_per_token": int(fp.get("kv_bytes_per_token") or 57344),
                "block_size_tokens": 512,
                "bytes_per_512_block": int(fp.get("kv_bytes_per_token") or 57344) * 512,
                "flops_a": 4.0,
                "flops_b": 36.2857,
            }

    kv_b = int(arch.get("kv_bytes_per_token") or fp.get("kv_bytes_per_token") or 57344)
    arch["kv_bytes_per_token"] = kv_b
    arch["kv_kib_per_token"] = round(kv_b / 1024.0, 2)
    arch["mib_per_512_block"] = round((kv_b * 512) / (1024.0 * 1024.0), 2)
    arch["dtype_short"] = _dtype_short(arch.get("dtype", "float16"))
    return arch


# ---------------------------------------------------------------------
# Verified Data Loader (Real JSONs or Isolated Smoke-Test Fixtures)
# ---------------------------------------------------------------------
def load_json_opt(path: Path) -> Optional[dict[str, Any]]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def _compute_reuse_thresholds_fallback(gpu_profile: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Compute exact Eq. (3) reuse thresholds via paper_benchmarks when missing from JSON."""
    try:
        from src.mooncake_repro.paper_benchmarks import compute_all_reuse_thresholds
        return compute_all_reuse_thresholds(prefix_len=8192, live_gpu_profile=gpu_profile)
    except Exception:
        return {}


def make_smoke_fixtures(smoke_dir: Path) -> tuple[dict[str, Any], Path]:
    """Create Wave-1 schema-aligned smoke-test fixtures (strictly for pipeline QA)."""
    fig_dir = smoke_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig_specs = [
        ("fig1_gpu_profiling.png", "SMOKE PREVIEW: Fig 1 - Real GPU Microbenchmarks (E1-E3)", (1600, 960)),
        ("fig2_cache_eviction_table1.png", "SMOKE PREVIEW: Fig 2 - Prefix Cache Eviction vs Table 1 (E4)", (1600, 740)),
        ("fig3_scheduling_fig8.png", "SMOKE PREVIEW: Fig 3 - Prefill Scheduling TTFT vs Fig 8 (E5)", (1600, 740)),
        ("fig4_e2e_goodput_figs11_13.png", "SMOKE PREVIEW: Fig 4 - E2E Goodput & TTFT/TBT CDFs (E6)", (1600, 960)),
        ("fig5_early_rejection_fig9.png", "SMOKE PREVIEW: Fig 5 - Early Rejection & P/D Oscillation (E7)", (1600, 920)),
        ("fig6_ablations_sensitivity.png", "SMOKE PREVIEW: Fig 6 - P:D Ratio, Bandwidth & Calibration", (1600, 680)),
    ]
    for fn, label, size in fig_specs:
        p = fig_dir / fn
        im = Image.new("RGB", size, color=(248, 248, 248))
        dr = ImageDraw.Draw(im)
        dr.rectangle([16, 16, size[0] - 16, size[1] - 16], outline=(40, 40, 40), width=3)
        dr.text((60, size[1] // 2 - 12), label, fill=(20, 20, 20))
        im.save(p)

    manifest = load_json_opt(REPO_ROOT / "data" / "traces" / "MANIFEST.json") or {}

    gpu_profile = {
        "metadata": {
            "dry_run": False,
            "gpu_name": "NVIDIA H100 80GB HBM3 (SMOKE FIXTURE)",
            "vram_gb": 80.0,
            "cuda_version": "12.4",
            "torch_version": "2.6.0+cu124",
            "bf16_supported": True,
            "cache_type": "DynamicCache",
        },
        "primary_model": "Qwen/Qwen2.5-7B-Instruct",
        "secondary_model": "Qwen/Qwen2.5-3B-Instruct",
        "model_architecture": {
            "model_id": "Qwen/Qwen2.5-7B-Instruct",
            "num_layers": 28,
            "hidden_size": 3584,
            "intermediate_size": 18944,
            "num_attention_heads": 28,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "g_qa": 7.0,
            "dtype": "bfloat16",
            "kv_bytes_per_token": 57344,
            "block_size_tokens": 512,
            "bytes_per_512_block": 57344 * 512,
            "flops_a": 4.0,
            "flops_b": 36.2857,
        },
        "fitted_params": {
            "prefill_alpha": 1.85e-6,
            "prefill_beta": 0.0412,
            "prefill_gamma": 8.40,
            "prefill_r2": 0.9964,
            "prefill_mape_pct": 4.18,
            "decode_d0_ms": 11.20,
            "decode_db_ms": 0.34,
            "decode_dbl_ms": 4.2e-5,
            "decode_r2": 0.9891,
            "h2d_pinned_gbps": 24.8,
            "d2h_pinned_gbps": 23.6,
            "h2d_pageable_gbps": 11.4,
            "d2h_pageable_gbps": 10.9,
            "kv_bytes_per_token": 57344,
            "layer_overlap_overhead_ms": 9.8,
            "layer_overlap_speedup_max": 3.42,
            "calibration_mape_pct": 6.35,
            "calibration_r2": 0.9812,
            "prefix_hit_90_ttft_speedup": 5.84,
            "coupled_tbt_p99_ms": 184.5,
            "disagg_tbt_p99_ms": 18.7,
        },
        "e3_calibration_replay": {
            "selection_policy": "unbiased_chronological_first_100",
            "n_requests": 100,
            "calibration_mape_pct": 6.35,
            "calibration_r2": 0.9812,
            "median_abs_pct_err": 4.92,
            "p95_abs_pct_err": 13.80,
            "max_abs_pct_err": 19.40,
            "mean_real_h2d_ms": 12.40,
            "mean_real_assemble_ms": 6.80,
            "records": [
                {
                    "req_idx": i,
                    "input_len": 1024 + (i % 8) * 1024,
                    "prefix_hit_tokens": 512 * (i % 5),
                    "real_ttft_ms": 48.0 + (i % 8) * 32.0,
                    "pred_ttft_ms": 46.5 + (i % 8) * 31.4,
                    "real_h2d_ms": 4.2 + (i % 5) * 2.1,
                    "real_assemble_ms": 2.1 + (i % 5) * 1.0,
                    "abs_pct_err": 3.5 + (i % 6) * 1.4,
                }
                for i in range(25)
            ],
        },
    }

    reuse_bw = _compute_reuse_thresholds_fallback(gpu_profile)

    data: dict[str, Any] = {
        "is_smoke": True,
        "manifest": manifest,
        "gpu_profile": gpu_profile,
        "exp_e4_cache": {
            "fast_mode": False,
            "toolagent": {
                "LRU": {"inf": 0.5525, "100000": 0.5512, "50000": 0.5480, "30000": 0.5361, "10000": 0.4590, "5859": 0.4285, "1000": 0.3385},
                "LFU": {"inf": 0.5525, "100000": 0.5495, "50000": 0.5410, "30000": 0.4980, "10000": 0.4012, "5859": 0.3760, "1000": 0.3360},
                "LengthAware": {"inf": 0.5525, "100000": 0.5430, "50000": 0.5290, "30000": 0.4970, "10000": 0.3995, "5859": 0.3742, "1000": 0.3350},
                "local_3m": 0.3790,
                "global_3m": 0.4285,
                "cap_3m_blocks": 5859,
            },
            "conversation": {
                "LRU": {"inf": 0.3664, "100000": 0.3658, "50000": 0.3615, "30000": 0.3490, "10000": 0.2890, "5859": 0.2640, "1000": 0.1910},
                "LFU": {"inf": 0.3664, "100000": 0.3640, "50000": 0.3540, "30000": 0.3220, "10000": 0.2510, "5859": 0.2280, "1000": 0.1840},
                "LengthAware": {"inf": 0.3664, "100000": 0.3610, "50000": 0.3480, "30000": 0.3180, "10000": 0.2480, "5859": 0.2255, "1000": 0.1810},
                "local_3m": 0.1040,
                "global_3m": 0.2640,
                "cap_3m_blocks": 5859,
            },
            "synthetic": {
                "LRU": {"inf": 0.6396, "100000": 0.6390, "50000": 0.6320, "30000": 0.6140, "10000": 0.5210, "5859": 0.4680, "1000": 0.3120},
                "LFU": {"inf": 0.6396, "100000": 0.6380, "50000": 0.6250, "30000": 0.5880, "10000": 0.4740, "5859": 0.4310, "1000": 0.3050},
                "LengthAware": {"inf": 0.6396, "100000": 0.6360, "50000": 0.6210, "30000": 0.5850, "10000": 0.4700, "5859": 0.4290, "1000": 0.3030},
                "local_3m": 0.2620,
                "global_3m": 0.4680,
                "cap_3m_blocks": 5859,
            },
        },
        "exp_e5_scheduling": {
            "fast_mode": False,
            "fast25_ref": {
                "ttft_slo_s": 30.0,
                "test_unit": "paired_requests",
                "random": {"mean_ttft_s": 88.40, "p50_ttft_s": 31.20, "p90_ttft_s": 212.5, "p99_ttft_s": 284.1, "slo_pct": 48.2},
                "load_balancing": {"mean_ttft_s": 58.12, "p50_ttft_s": 22.40, "p90_ttft_s": 146.8, "p99_ttft_s": 216.0, "slo_pct": 63.4},
                "cache_aware": {"mean_ttft_s": 14.95, "p50_ttft_s": 7.80, "p90_ttft_s": 34.2, "p99_ttft_s": 62.5, "slo_pct": 87.9},
                "kvcache_centric": {"mean_ttft_s": 6.48, "p50_ttft_s": 3.92, "p90_ttft_s": 14.8, "p99_ttft_s": 24.6, "slo_pct": 99.4},
                "kvcache_adaptive": {"mean_ttft_s": 5.91, "p50_ttft_s": 3.65, "p90_ttft_s": 13.1, "p99_ttft_s": 21.8, "slo_pct": 99.7, "wilcoxon_p": 0.0004},
            },
            "gpu_calibrated": {
                "ttft_slo_s": 15.0,
                "test_unit": "paired_requests",
                "random": {"mean_ttft_s": 12.64, "p50_ttft_s": 5.10, "p90_ttft_s": 31.4, "p99_ttft_s": 44.2, "slo_pct": 86.1},
                "load_balancing": {"mean_ttft_s": 7.95, "p50_ttft_s": 3.45, "p90_ttft_s": 19.6, "p99_ttft_s": 28.9, "slo_pct": 94.3},
                "cache_aware": {"mean_ttft_s": 2.48, "p50_ttft_s": 1.38, "p90_ttft_s": 5.7, "p99_ttft_s": 9.4, "slo_pct": 99.2},
                "kvcache_centric": {"mean_ttft_s": 1.24, "p50_ttft_s": 0.78, "p90_ttft_s": 2.8, "p99_ttft_s": 4.9, "slo_pct": 99.9},
                "kvcache_adaptive": {"mean_ttft_s": 1.13, "p50_ttft_s": 0.72, "p90_ttft_s": 2.5, "p99_ttft_s": 4.3, "slo_pct": 100.0, "wilcoxon_p": 0.0008},
            },
        },
        "exp_e6_e2e": {
            "fast_mode": False,
            "n_seeds_synthetic": 8,
            "e6a_arxiv_gain_pct": 21.4,
            "e6a_leval_gain_pct": 42.8,
            "e6b_long_ctx_min_gain_pct": 54.0,
            "e6b_long_ctx_max_gain_pct": 486.0,
            "e6c_real_trace": {
                "test_unit": "paired_requests",
                "vllm_coupled": {"ttft_slo_pct": 99.1, "tbt_slo_pct": 58.4, "goodput_rps": 3.86},
                "vllm_chunked": {"ttft_slo_pct": 96.4, "tbt_slo_pct": 84.2, "goodput_rps": 5.41},
                "mooncake_disagg": {"ttft_slo_pct": 99.8, "tbt_slo_pct": 99.6, "goodput_rps": 6.64},
                "goodput_gain_vs_vllm_pct": 72.0,
                "goodput_gain_vs_chunked_pct": 22.7,
                "wilcoxon_p": 0.0001,
            },
            "e6c_gpu_calibrated": {
                "vllm_coupled": {"ttft_slo_pct": 99.4, "tbt_slo_pct": 64.2, "goodput_rps": 4.24},
                "vllm_chunked": {"ttft_slo_pct": 97.6, "tbt_slo_pct": 88.5, "goodput_rps": 5.79},
                "mooncake_disagg": {"ttft_slo_pct": 99.9, "tbt_slo_pct": 99.8, "goodput_rps": 6.66},
                "goodput_gain_vs_vllm_pct": 57.1,
                "goodput_gain_vs_chunked_pct": 15.0,
            },
        },
        "exp_e7_early_rejection": {
            "fast_mode": False,
            "overload_2x": {
                "window_min": 20.0,
                "test_unit": "mcnemar_z_test",
                "none": {"rejected": 4218, "wasted_gpu_s": 1842.5, "goodput_rps": 9.12},
                "naive_er": {"rejected": 3804, "wasted_gpu_s": 512.0, "goodput_rps": 10.18, "oscillation_std": 0.284},
                "predictive_er": {"rejected": 3612, "wasted_gpu_s": 94.3, "goodput_rps": 10.69, "oscillation_std": 0.089},
                "rej_reduction_vs_none_pct": -14.37,
                "rej_reduction_vs_naive_pct": -5.05,
                "p_value": 0.0001,
            },
        },
        "exp_ablations": {
            "fast_mode": False,
            "pd_ratio": [
                {"config": "1P+7D", "goodput_rps": 2.94, "ttft_p90_s": 42.6, "tbt_p90_ms": 21.4, "bottleneck": "Prefill"},
                {"config": "2P+6D", "goodput_rps": 5.18, "ttft_p90_s": 18.2, "tbt_p90_ms": 23.1, "bottleneck": "Prefill"},
                {"config": "4P+4D", "goodput_rps": 6.58, "ttft_p90_s": 8.4, "tbt_p90_ms": 27.6, "bottleneck": "Cân bằng"},
                {"config": "6P+2D", "goodput_rps": 6.62, "ttft_p90_s": 5.1, "tbt_p90_ms": 48.9, "bottleneck": "Decode"},
                {"config": "7P+1D", "goodput_rps": 4.05, "ttft_p90_s": 4.4, "tbt_p90_ms": 116.2, "bottleneck": "Decode"},
            ],
            "bandwidth_gbps": [
                {"bw_gbps": 1.0, "label": "1 GB/s (Rất thấp)", "ttft_mean_s": 7.82, "goodput_rps": 4.42},
                {"bw_gbps": 2.5, "label": "2,5 GB/s (Dưới ngưỡng)", "ttft_mean_s": 4.65, "goodput_rps": 5.21},
                {"bw_gbps": 5.0, "label": "5 GB/s (Ngưỡng cắt)", "ttft_mean_s": 3.04, "goodput_rps": 5.74},
                {"bw_gbps": 12.5, "label": "PCIe Gen3 (12,5 GB/s)", "ttft_mean_s": 1.88, "goodput_rps": 6.22},
                {"bw_gbps": 25.0, "label": "PCIe Gen4 (25 GB/s)", "ttft_mean_s": 1.24, "goodput_rps": 6.51},
                {"bw_gbps": 50.0, "label": "PCIe Gen5 / 400G", "ttft_mean_s": 0.98, "goodput_rps": 6.61},
                {"bw_gbps": 87.0, "label": "4×200G RDMA (FAST '25)", "ttft_mean_s": 0.91, "goodput_rps": 6.64},
                {"bw_gbps": 190.0, "label": "8×400G RDMA (FAST '25)", "ttft_mean_s": 0.89, "goodput_rps": 6.65},
            ],
            "reuse_bw_thresholds": reuse_bw,
        },
        "comparison_vs_paper": {"rows": []},
        "summary_all": {
            "fast_mode": False,
            "n_seeds": 8,
            "seeds": [42, 101, 202, 303, 404, 505, 606, 707],
        },
    }
    return normalize_results_bundle(data), fig_dir


def _mean_val(x: Any, default: Any = None) -> Any:
    if isinstance(x, dict) and "mean" in x:
        return x["mean"]
    return default if x is None else x


def _compute_e4_mae_pp(e4_tool: dict[str, Any]) -> dict[str, Optional[float]]:
    """Compute exact Table 1 MAE (percentage points) for LRU, LFU, and LengthAware."""
    paper_t1 = {
        "LRU": {"inf": 0.55, "100000": 0.55, "50000": 0.55, "30000": 0.54, "10000": 0.46, "1000": 0.34},
        "LFU": {"inf": 0.55, "100000": 0.55, "50000": 0.55, "30000": 0.50, "10000": 0.40, "1000": 0.34},
        "LengthAware": {"inf": 0.55, "100000": 0.54, "50000": 0.53, "30000": 0.50, "10000": 0.40, "1000": 0.34},
    }
    res: dict[str, Optional[float]] = {}
    for pol, pmap in paper_t1.items():
        diffs = []
        for ck, pv in pmap.items():
            rv = dig(e4_tool, pol, ck)
            if rv is not None:
                diffs.append(abs(float(rv) - pv) * 100.0)
        res[pol] = round(sum(diffs) / len(diffs), 2) if diffs else None
    return res


def build_vietnamese_comparison_rows(norm: dict[str, Any]) -> list[dict[str, str]]:
    """Build Table 4 & Demo Tab 5 comparison rows 100% in concise, untruncated
    Vietnamese directly from normalized metrics with an explicit numeric Delta column.
    """
    gpu = norm.get("gpu_profile", {})
    fp = gpu.get("fitted_params", {})
    arch = _infer_arch_dict(gpu)
    short_m = _short_model_name(arch.get("model_id", "LLM"))
    e4 = norm.get("exp_e4_cache", {})
    e4_tool = e4.get("toolagent", {})
    e5 = norm.get("exp_e5_scheduling", {})
    e5_ref = e5.get("fast25_ref", {})
    e6 = norm.get("exp_e6_e2e", {})
    e6c = e6.get("e6c_real_trace", {})
    e7_ov = dig(norm, "exp_e7_early_rejection", "overload_2x", default={})

    # E1
    pf_r2 = fp.get("prefill_r2")
    dec_r2 = fp.get("decode_r2")
    dec_mape = fp.get("decode_mape_pct")
    pf_mape = fp.get("prefill_mape_pct")

    # E2
    lw_ratio = fp.get("layer_overlap_speedup_max")
    d2h_pin = fp.get("d2h_pinned_gbps")
    h2d_pin = fp.get("h2d_pinned_gbps")
    e2_delta = (
        f"{fdelta(float(lw_ratio) - 8.6, 2, '×')} (giới hạn L={arch.get('num_layers')})"
        if lw_ratio is not None
        else "—"
    )

    # E3
    c_tbt = fp.get("coupled_tbt_p99_ms")
    d_tbt = fp.get("disagg_tbt_p99_ms")
    tbt_ratio = (float(c_tbt) / max(0.01, float(d_tbt))) if (c_tbt and d_tbt) else None

    # E4
    maes = _compute_e4_mae_pp(e4_tool)
    lru_inf = dig(e4_tool, "LRU", "inf")
    lru_30k = dig(e4_tool, "LRU", "30000")
    lru_10k = dig(e4_tool, "LRU", "10000")
    lru_1k = dig(e4_tool, "LRU", "1000")
    e4_delta_parts = []
    if maes.get("LRU") is not None:
        e4_delta_parts.append(f"LRU MAE {ff(maes['LRU'], 2)} đ%")
    if maes.get("LFU") is not None:
        e4_delta_parts.append(f"LFU {ff(maes['LFU'], 2)} đ%")
    if maes.get("LengthAware") is not None:
        e4_delta_parts.append(f"LA {ff(maes['LengthAware'], 2)} đ%")
    e4_delta = "; ".join(e4_delta_parts) if e4_delta_parts else "—"

    # E5
    kvc_ref = dig(e5_ref, "kvcache_centric", "mean_ttft_s")
    adp_ref = dig(e5_ref, "kvcache_adaptive", "mean_ttft_s")
    lb_ref = dig(e5_ref, "load_balancing", "mean_ttft_s")
    rnd_ref = dig(e5_ref, "random", "mean_ttft_s")
    e5_rel = ((float(kvc_ref) - 6.26) / 6.26 * 100.0) if kvc_ref is not None else None
    adp_rel = ((float(adp_ref) - float(kvc_ref)) / max(1e-6, float(kvc_ref)) * 100.0) if (kvc_ref and adp_ref) else None
    e5_delta = (
        f"KVC {fdelta(e5_rel, 1)} vs gốc; Adp {fdelta(adp_rel, 1)} vs KVC"
        if e5_rel is not None and adp_rel is not None
        else "—"
    )

    # E6
    arxiv_g = e6.get("e6a_arxiv_gain_pct")
    leval_g = e6.get("e6a_leval_gain_pct")
    long_min = e6.get("e6b_long_ctx_min_gain_pct")
    long_max = e6.get("e6b_long_ctx_max_gain_pct")
    real_g = e6c.get("goodput_gain_vs_vllm_pct")
    mc_tbt = dig(e6c, "mooncake_disagg", "tbt_slo_pct")
    vc_tbt = dig(e6c, "vllm_coupled", "tbt_slo_pct")
    e6_delta = (
        f"E6c {fdelta(float(real_g) - 75.0, 1, ' đ%')} vs +75%"
        if real_g is not None
        else "—"
    )

    # E7
    r_none = dig(e7_ov, "none", "rejected")
    r_naive = dig(e7_ov, "naive_er", "rejected")
    r_pred = dig(e7_ov, "predictive_er", "rejected")
    er_red = e7_ov.get("rej_reduction_vs_none_pct")
    e7_delta = (
        f"{fdelta(float(er_red) - (-14.20), 2, ' đ%')} vs -14,20%"
        if er_red is not None
        else "—"
    )

    return [
        {
            "exp": "E1: Bất đối xứng P/D",
            "paper_ref": "§2, Hình 2 [1]",
            "paper_val": "Prefill bậc hai; Decode tăng nhẹ theo lô (70B)",
            "repro_val": (
                f"{short_m} ({arch['dtype_short']}): Prefill R² = {ff(pf_r2, 4)}, "
                f"Decode MAPE = {ff(dec_mape, 2)}% (R² = {ff(dec_r2, 4)})"
                if dec_mape is not None
                else f"{short_m} ({arch['dtype_short']}): Prefill R² = {ff(pf_r2, 4)} (MAPE {ff(pf_mape, 2)}%), Decode R² = {ff(dec_r2, 4)}"
            ),
            "delta": f"Khớp định tính (Decode MAPE {ff(dec_mape, 2)}%)" if dec_mape is not None else f"Khớp định tính (Prefill R² = {ff(pf_r2, 4)})",
        },
        {
            "exp": "E2: Chồng lấp theo lớp",
            "paper_ref": "§5.2, Hình 7 [1]",
            "paper_val": "Giảm phụ phí 8,60× tại 128k (RDMA 400–800 Gbps)",
            "repro_val": f"Giảm {ff(lw_ratio, 2)}×; PCIe ghim {ff(h2d_pin, 1)}/{ff(d2h_pin, 1)} GB/s (H2D/D2H)",
            "delta": e2_delta,
        },
        {
            "exp": "E3: Nhiễu đuôi TBT",
            "paper_ref": "§8.1.3, Hình 13 [1]",
            "paper_val": "vLLM ghép chung đuôi TBT > 2–3 s khi prefill xen ngang",
            "repro_val": f"TBT P99 GPU: {ff(c_tbt, 1)} ms (ghép) vs {ff(d_tbt, 1)} ms (tách)",
            "delta": f"Giảm {ff(tbt_ratio, 2)}× đuôi TBT P99" if tbt_ratio else "—",
        },
        {
            "exp": "E4: Đẩy khối Cache",
            "paper_ref": "§4.2, Bảng 1 [1]",
            "paper_val": "LRU 55%→54%→46%→34% (∞/30k/10k/1k); LFU 50% @30k",
            "repro_val": f"LRU {fpct(lru_inf, 1)}→{fpct(lru_30k, 1)}→{fpct(lru_10k, 1)}→{fpct(lru_1k, 1)}; LFU {fpct(dig(e4_tool,'LFU','30000'), 1)} @30k",
            "delta": e4_delta,
        },
        {
            "exp": "E5: Lập lịch Prefill",
            "paper_ref": "§6.2, Hình 8 [1]",
            "paper_val": "TTFT TB: KVC 6,26 s vs LB 60,41 s vs Rnd 92,07 s",
            "repro_val": f"KVC {ff(kvc_ref, 2)} s / Adp {ff(adp_ref, 2)} s vs LB {ff(lb_ref, 2)} s vs Rnd {ff(rnd_ref, 2)} s",
            "delta": e5_delta,
        },
        {
            "exp": "E6: Đầu–cuối (E2E)",
            "paper_ref": "§8.1, Hình 11–13 [1, 6]",
            "paper_val": "ArXiv +20%, L-Eval +40%, 16k–128k +50–525%, Thực +75%",
            "repro_val": f"ArXiv {fdelta(arxiv_g, 1)}, L-Eval {fdelta(leval_g, 1)}, Dài {fdelta(long_min, 0)}–{fdelta(long_max, 0)}, Thực {fdelta(real_g, 1)} (TBT {ff(mc_tbt, 1)}% vs {ff(vc_tbt, 1)}%)",
            "delta": e6_delta,
        },
        {
            "exp": "E7: Từ chối sớm (2×)",
            "paper_ref": "§7–8.2, Bảng 3 [1]",
            "paper_val": "Từ chối: 4.183 → 3.771 (-9,85%) → 3.589 (-14,20%)",
            "repro_val": f"Từ chối: {fi(r_none)} → {fi(r_naive)} → {fi(r_pred)} ({fdelta(er_red, 2)})",
            "delta": e7_delta,
        },
    ]


def normalize_results_bundle(raw: dict[str, Any]) -> dict[str, Any]:
    """Adapt real `@compute-env` + `@paper-audit` JSON schemas into unified keys
    consumed by Report, Slides, and Web Demo builders (idempotent on smoke fixtures).
    """
    out = dict(raw)

    # 1. GPU profile enrichment (always attach normalized model_architecture + E3b error metrics)
    gpu = dict(raw.get("gpu_profile", {}))
    fp = dict(gpu.get("fitted_params", {}))
    lw_sum = dig(gpu, "e2_layerwise", "summary", default={})
    if "layer_overlap_speedup_max" not in fp and lw_sum.get("max_overhead_reduction_ratio") is not None:
        fp["layer_overlap_speedup_max"] = lw_sum["max_overhead_reduction_ratio"]
    if "layer_overlap_overhead_ms" not in fp and lw_sum.get("median_layer_overlap_overhead_ms") is not None:
        fp["layer_overlap_overhead_ms"] = lw_sum["median_layer_overlap_overhead_ms"]

    e3_modes = dig(gpu, "e3_interference", "modes", default={})
    if "disagg_tbt_p99_ms" not in fp and isinstance(e3_modes.get("disaggregated"), dict):
        fp["disagg_tbt_p99_ms"] = e3_modes["disaggregated"].get("p99_ms")
    if "chunked_tbt_p99_ms" not in fp and isinstance(e3_modes.get("coupled_chunked_512"), dict):
        fp["chunked_tbt_p99_ms"] = e3_modes["coupled_chunked_512"].get("p99_ms")
    if "coupled_tbt_p99_ms" not in fp and e3_modes:
        coupled_p99s = [
            m.get("p99_ms")
            for k, m in e3_modes.items()
            if k.startswith("coupled_prefill_") and isinstance(m, dict) and m.get("p99_ms") is not None
        ]
        if coupled_p99s:
            fp["coupled_tbt_p99_ms"] = max(coupled_p99s)

    e1_dec = [r for r in (gpu.get("e1_decode") or []) if isinstance(r, dict) and not r.get("oom") and r.get("context_len") == 1024]
    if e1_dec:
        e1_dec_sorted = sorted(e1_dec, key=lambda r: int(r.get("batch_size", 0)))
        fp.setdefault("decode_b1_ms", e1_dec_sorted[0].get("mean_ms"))
        fp.setdefault("decode_bmax_bs", e1_dec_sorted[-1].get("batch_size"))
        fp.setdefault("decode_bmax_ms", e1_dec_sorted[-1].get("mean_ms"))
        fp.setdefault("decode_bmax_tok_s", e1_dec_sorted[-1].get("throughput_tok_s"))

    e3_cal = gpu.get("e3_calibration_replay", {}) or {}
    if "calibration_mape_pct" not in fp and e3_cal.get("calibration_mape_pct") is not None:
        fp["calibration_mape_pct"] = e3_cal["calibration_mape_pct"]
    if "calibration_r2" not in fp and e3_cal.get("calibration_r2") is not None:
        fp["calibration_r2"] = e3_cal["calibration_r2"]
    for ek in ("p95_abs_pct_err", "max_abs_pct_err", "median_abs_pct_err", "mean_real_h2d_ms", "mean_real_assemble_ms"):
        if ek not in fp and e3_cal.get(ek) is not None:
            fp[ek] = e3_cal[ek]

    if "prefix_hit_90_ttft_speedup" not in fp:
        e1_pre = gpu.get("e1_prefill", [])
        spd = None
        if isinstance(e1_pre, list) and e1_pre:
            by_len: dict[int, dict[float, float]] = {}
            for r in e1_pre:
                if not r.get("oom") and r.get("mean_ms"):
                    by_len.setdefault(int(r["total_len"]), {})[round(float(r["hit_ratio"]), 2)] = float(r["mean_ms"])
            for L in sorted(by_len.keys(), reverse=True):
                if 0.0 in by_len[L] and 0.9 in by_len[L]:
                    spd = by_len[L][0.0] / max(0.01, by_len[L][0.9])
                    break
        fp["prefix_hit_90_ttft_speedup"] = spd or e3_cal.get("avg_ttft_speedup_vs_cold")

    gpu["fitted_params"] = fp
    gpu["model_architecture"] = _infer_arch_dict(gpu)
    if not gpu.get("secondary_model"):
        models_obj = gpu.get("models")
        primary_id = str(gpu["model_architecture"].get("model_id") or gpu.get("primary_model") or "")
        if isinstance(models_obj, dict) and len(models_obj) > 1:
            others = [k for k in models_obj.keys() if k != primary_id]
            if others:
                gpu["secondary_model"] = others[0]
        elif isinstance(models_obj, list) and len(models_obj) > 1:
            gpu["secondary_model"] = models_obj[1]
    out["gpu_profile"] = gpu

    if raw.get("is_smoke"):
        if not dig(out, "exp_ablations", "reuse_bw_thresholds"):
            out.setdefault("exp_ablations", {})["reuse_bw_thresholds"] = _compute_reuse_thresholds_fallback(gpu)
        out["comparison_vs_paper"] = {"rows": build_vietnamese_comparison_rows(out)}
        return out

    # 2. E4 Cache eviction: traces.{toolagent,conversation,synthetic}.global.{lru,lfu,length_aware}
    raw_e4 = raw.get("exp_e4_cache", {})
    if "traces" in raw_e4:
        norm_e4: dict[str, Any] = {"fast_mode": bool(raw_e4.get("fast_mode", False))}
        pol_map = {"lru": "LRU", "lfu": "LFU", "length_aware": "LengthAware"}
        for tr_name in ("toolagent", "conversation", "synthetic"):
            tr_obj = dig(raw_e4, "traces", tr_name, default={})
            if not tr_obj:
                continue
            entry: dict[str, Any] = {}
            for pk, out_pk in pol_map.items():
                recs = dig(tr_obj, "global", pk, default=[])
                cap_d: dict[str, float] = {}
                for r in recs:
                    ck = str(r.get("capacity_blocks"))
                    cap_d[ck] = float(r.get("prefix_hit_rate", r.get("block_hit_rate", 0.0)))
                entry[out_pk] = cap_d
            # Prefer exact 5,859 blocks (= 3.00M tokens at B=512) from global_vs_local_3m_tokens or local.lru_8nodes
            gvl_3m = dig(raw_e4, "global_vs_local_3m_tokens", tr_name, default={})
            loc_recs = dig(tr_obj, "local", "lru_8nodes", default=[])
            loc_by_cap = {str(r.get("capacity_blocks")): float(r.get("prefix_hit_rate", 0.0)) for r in loc_recs}
            if isinstance(gvl_3m, dict) and gvl_3m.get("global_3m_hit_rate") is not None:
                entry["cap_3m_blocks"] = int(gvl_3m.get("capacity_blocks", 5859))
                entry["local_3m"] = float(gvl_3m.get("local_3m_hit_rate", loc_by_cap.get("5859", 0.0)))
                entry["global_3m"] = float(gvl_3m.get("global_3m_hit_rate"))
            elif "5859" in entry.get("LRU", {}):
                entry["cap_3m_blocks"] = 5859
                entry["local_3m"] = loc_by_cap.get("5859", loc_by_cap.get("inf"))
                entry["global_3m"] = entry.get("LRU", {}).get("5859", entry.get("LRU", {}).get("inf"))
            else:
                cap_3m_key = "10000" if "10000" in entry.get("LRU", {}) else "inf"
                entry["cap_3m_blocks"] = 10000 if cap_3m_key == "10000" else None
                entry["local_3m"] = loc_by_cap.get(cap_3m_key, loc_by_cap.get("inf"))
                entry["global_3m"] = entry.get("LRU", {}).get(cap_3m_key, entry.get("LRU", {}).get("inf"))
            norm_e4[tr_name] = entry
        if "table1_alignment" in raw_e4:
            norm_e4["table1_alignment"] = raw_e4["table1_alignment"]
        out["exp_e4_cache"] = norm_e4

    # 3. E5 Scheduling: profiles.{fast25_reference,gpu_calibrated,congested_pcie}.traces.toolagent.policies
    raw_e5 = raw.get("exp_e5_scheduling", {})
    if "profiles" in raw_e5:
        norm_e5: dict[str, Any] = {"fast_mode": bool(raw_e5.get("fast_mode", False))}
        for src_p, dst_p in (
            ("fast25_reference", "fast25_ref"),
            ("gpu_calibrated", "gpu_calibrated"),
            ("congested_pcie", "congested_pcie"),
        ):
            prof_obj = dig(raw_e5, "profiles", src_p, default={})
            if not prof_obj:
                continue
            tr_obj = dig(prof_obj, "traces", "toolagent", default={})
            pols = tr_obj.get("policies", {})
            sig = tr_obj.get("significance", {})
            adp_sig = sig.get("kvcache_adaptive_vs_kvcache_centric", {})
            kvc_sig = sig.get("kvcache_centric_vs_load_balancing", {})
            p_out: dict[str, Any] = {
                "ttft_slo_s": tr_obj.get("ttft_slo_s") or prof_obj.get("ttft_slo_s") or (30.0 if dst_p == "fast25_ref" else 15.0),
                "transfer_bw_gbps": prof_obj.get("transfer_bw_gbps") or tr_obj.get("transfer_bw_gbps") or (5.0 if dst_p == "congested_pcie" else None),
                "test_unit": adp_sig.get("test_unit") or kvc_sig.get("test_unit") or "paired_requests",
            }
            for pk, pv in pols.items():
                p_out[pk] = {
                    "mean_ttft_s": _mean_val(pv.get("ttft_mean_s")),
                    "p50_ttft_s": _mean_val(pv.get("ttft_p50_s")),
                    "p90_ttft_s": _mean_val(pv.get("ttft_p90_s")),
                    "p99_ttft_s": _mean_val(pv.get("ttft_p99_s")),
                    "slo_pct": _mean_val(pv.get("ttft_slo_pct")),
                }
            if "kvcache_adaptive" in p_out:
                p_out["kvcache_adaptive"]["wilcoxon_p"] = adp_sig.get(
                    "wilcoxon_p",
                    adp_sig.get("paired_t_p"),
                )
                p_out["kvcache_adaptive"]["test_unit"] = adp_sig.get("test_unit", p_out["test_unit"])
            norm_e5[dst_p] = p_out
            if dst_p == "gpu_calibrated":
                conv_obj = dig(prof_obj, "traces", "conversation", default={})
                if conv_obj and conv_obj.get("policies"):
                    c_pols = conv_obj.get("policies", {})
                    c_sig = dig(conv_obj, "significance", "kvcache_adaptive_vs_kvcache_centric", default={})
                    c_out: dict[str, Any] = {
                        "ttft_slo_s": conv_obj.get("ttft_slo_s") or p_out["ttft_slo_s"],
                        "transfer_bw_gbps": p_out["transfer_bw_gbps"],
                        "test_unit": c_sig.get("test_unit", "paired_requests"),
                    }
                    for pk, pv in c_pols.items():
                        c_out[pk] = {
                            "mean_ttft_s": _mean_val(pv.get("ttft_mean_s")),
                            "p50_ttft_s": _mean_val(pv.get("ttft_p50_s")),
                            "p90_ttft_s": _mean_val(pv.get("ttft_p90_s")),
                            "p99_ttft_s": _mean_val(pv.get("ttft_p99_s")),
                            "slo_pct": _mean_val(pv.get("ttft_slo_pct")),
                        }
                    if "kvcache_adaptive" in c_out:
                        c_out["kvcache_adaptive"]["wilcoxon_p"] = c_sig.get("wilcoxon_p", c_sig.get("paired_t_p"))
                    norm_e5["gpu_calibrated_conv"] = c_out
        out["exp_e5_scheduling"] = norm_e5

    # 4. E6 End-to-End (preserve BOTH fast25_reference AND gpu_calibrated E6c)
    raw_e6 = raw.get("exp_e6_e2e", {})
    if "e6a_public" in raw_e6:
        def _pack_e6c(tr_obj: dict[str, Any]) -> dict[str, Any]:
            syss = tr_obj.get("systems", {})
            vc = syss.get("vllm_coupled_20m", {})
            vch = syss.get("vllm_chunked_20m", {})
            mc = syss.get("mooncake_10p10d", {})
            mc_gp = float(_mean_val(mc.get("goodput_rps"), 0.0) or 0.0)
            vc_gp = float(_mean_val(vc.get("goodput_rps"), 0.0) or 0.0)
            vch_gp = float(_mean_val(vch.get("goodput_rps"), 0.0) or 0.0)
            gain_vc = tr_obj.get("goodput_gain_vs_vllm_pct")
            if gain_vc is None and vc_gp > 0:
                gain_vc = round((mc_gp / vc_gp - 1.0) * 100.0, 2)
            gain_ch = round(((mc_gp / vch_gp) - 1.0) * 100.0, 2) if vch_gp > 0 else 0.0
            sig = tr_obj.get("significance", {})
            mc_vs_vc = (
                tr_obj.get("significance_mc_vs_vllm")
                or tr_obj.get("significance_mc_vs_vllm_tbt")
                or (sig.get("mooncake_vs_vllm_coupled", {}) if isinstance(sig, dict) else {})
            ) or {}
            return {
                "vllm_coupled": {
                    "ttft_slo_pct": _mean_val(vc.get("ttft_slo_pct")),
                    "tbt_slo_pct": _mean_val(vc.get("tbt_slo_pct")),
                    "goodput_rps": _mean_val(vc.get("goodput_rps")),
                },
                "vllm_chunked": {
                    "ttft_slo_pct": _mean_val(vch.get("ttft_slo_pct")),
                    "tbt_slo_pct": _mean_val(vch.get("tbt_slo_pct")),
                    "goodput_rps": _mean_val(vch.get("goodput_rps")),
                },
                "mooncake_disagg": {
                    "ttft_slo_pct": _mean_val(mc.get("ttft_slo_pct")),
                    "tbt_slo_pct": _mean_val(mc.get("tbt_slo_pct")),
                    "goodput_rps": _mean_val(mc.get("goodput_rps")),
                },
                "goodput_gain_vs_vllm_pct": gain_vc,
                "goodput_gain_vs_chunked_pct": gain_ch,
                "wilcoxon_p": mc_vs_vc.get("wilcoxon_p", mc_vs_vc.get("mcnemar_p", mc_vs_vc.get("p_value"))),
                "test_unit": mc_vs_vc.get("test_unit", "mcnemar_paired_requests"),
            }

        e6c_ref = dig(raw_e6, "e6c_real_trace", "fast25_reference", "toolagent", default={})
        e6c_gpu = dig(raw_e6, "e6c_real_trace", "gpu_calibrated", "toolagent", default={})
        out["exp_e6_e2e"] = {
            "fast_mode": bool(raw_e6.get("fast_mode", False)),
            "n_seeds_synthetic": (
                raw_e6.get("n_poisson_seeds")
                or raw_e6.get("n_seeds_synthetic")
                or dig(raw_e6, "e6a_public", "n_seeds")
                or dig(raw, "summary_all", "n_seeds", default=8)
            ),
            "e6a_arxiv_gain_pct": dig(raw_e6, "e6a_public", "arxiv", "mooncake_3p1d_gain_vs_vllm_pct"),
            "e6a_leval_gain_pct": dig(raw_e6, "e6a_public", "leval", "mooncake_3p1d_gain_vs_vllm_pct"),
            "e6b_long_ctx_min_gain_pct": dig(raw_e6, "e6b_long_context", "gain_min_pct"),
            "e6b_long_ctx_max_gain_pct": dig(raw_e6, "e6b_long_context", "gain_max_pct"),
            "e6c_real_trace": _pack_e6c(e6c_ref),
            "e6c_gpu_calibrated": _pack_e6c(e6c_gpu) if e6c_gpu else {},
        }

    # 5. E7 Early Rejection (fast25_reference 2.0x + 1.5x, AND gpu_calibrated 2.0x)
    raw_e7 = raw.get("exp_e7_early_rejection", {})
    if "profiles" in raw_e7:
        def _pack_e7_slice(
            ov_obj: dict[str, Any],
            n_prefill: Optional[int] = None,
            n_decode: Optional[int] = None,
        ) -> dict[str, Any]:
            if not isinstance(ov_obj, dict) or not ov_obj:
                return {}
            pols = ov_obj.get("policies", {})
            sig = ov_obj.get("significance_pred_vs_none_goodput") or dig(ov_obj, "significance", "predictive_er_vs_none", default={}) or {}
            sig_naive = ov_obj.get("significance_pred_vs_naive_goodput") or {}
            ov_out: dict[str, Any] = {
                "test_unit": sig.get("test_unit", "mcnemar_paired_requests"),
                "p_value": sig.get("p_value", sig.get("mcnemar_p")),
                "p_value_vs_naive": sig_naive.get("p_value", sig_naive.get("mcnemar_p")),
                "wasted_prefill_saved_pct": ov_obj.get("wasted_prefill_saved_pct"),
            }
            if n_prefill is not None:
                ov_out["n_prefill"] = int(n_prefill)
            if n_decode is not None:
                ov_out["n_decode"] = int(n_decode)
            ts_out: dict[str, Any] = {}
            window_min = 20.0
            for pk in ("none", "naive_er", "predictive_er"):
                pv = pols.get(pk, {})
                ov_out[pk] = {
                    "rejected": _mean_val(pv.get("n_rejected")),
                    "wasted_gpu_s": _mean_val(pv.get("wasted_prefill_gpu_s")),
                    "goodput_rps": _mean_val(pv.get("goodput_rps")),
                    "oscillation_std": pv.get("pd_imbalance_std"),
                }
                ts = pv.get("timeseries_20min") or pv.get("timeseries") or {}
                if ts and ts.get("prefill_load"):
                    mins = [round(t / 60.0, 2) for t in ts.get("time_s", [])]
                    if mins:
                        window_min = round(float(ts.get("window_s", max(ts.get("time_s", [1200.0])))) / 60.0, 1)
                    ts_out["minutes"] = mins
                    ts_out[pk] = {
                        "p_load": ts.get("prefill_load", []),
                        "d_load": ts.get("decode_load", []),
                    }
            rej_none = float(ov_out.get("none", {}).get("rejected") or 0)
            rej_naive = float(ov_out.get("naive_er", {}).get("rejected") or 0)
            rej_pred = float(ov_out.get("predictive_er", {}).get("rejected") or 0)
            ov_out["rej_reduction_vs_none_pct"] = ov_obj.get(
                "pred_er_vs_baseline_rej_delta_pct",
                round((rej_pred - rej_none) / max(1.0, rej_none) * 100.0, 2),
            )
            ov_out["rej_reduction_vs_naive_pct"] = ov_obj.get(
                "pred_er_vs_naive_rej_delta_pct",
                round((rej_pred - rej_naive) / max(1.0, rej_naive) * 100.0, 2) if rej_naive > 0 else 0.0,
            )
            ov_out["window_min"] = window_min
            if "minutes" in ts_out and all(k in ts_out for k in ("none", "naive_er", "predictive_er")):
                ov_out["timeseries"] = ts_out
            return ov_out

        ref_e7 = dig(raw_e7, "profiles", "fast25_reference", default={})
        gpu_e7 = dig(raw_e7, "profiles", "gpu_calibrated", default={})
        out["exp_e7_early_rejection"] = {
            "fast_mode": bool(raw_e7.get("fast_mode", False)),
            "overload_2x": _pack_e7_slice(ref_e7.get("2.0x", {}), n_prefill=8, n_decode=8),
            "overload_15x": _pack_e7_slice(ref_e7.get("1.5x", {}), n_prefill=8, n_decode=8),
            "gpu_calibrated_2x": _pack_e7_slice(
                gpu_e7.get("2.0x", {}),
                n_prefill=gpu_e7.get("n_prefill"),
                n_decode=gpu_e7.get("n_decode"),
            ),
        }

    # 6. Ablations (P:D ratio, extended bandwidth sweep, exact reuse_bw_thresholds, theta_sweep)
    raw_abl = raw.get("exp_ablations", {})
    if "pd_ratio_sweep" in raw_abl:
        pd_list = dig(raw_abl, "pd_ratio_sweep", "toolagent", default=[])
        pd_rows = []
        best_gp = max((float(r.get("goodput_rps", 0)) for r in pd_list), default=0.0)
        for r in pd_list:
            gp = float(r.get("goodput_rps", 0))
            ttft90 = float(r.get("ttft_p90_s", 0))
            tbt90_ms = float(r.get("tbt_p90_s", 0)) * 1000.0
            if best_gp > 0 and gp >= 0.95 * best_gp:
                bn = "Cân bằng"
            elif ttft90 > 30.0:
                bn = "Prefill"
            else:
                bn = "Decode"
            pd_rows.append({
                "config": r.get("ratio", ""),
                "goodput_rps": gp,
                "ttft_p90_s": ttft90,
                "tbt_p90_ms": tbt90_ms,
                "bottleneck": bn,
            })
        # Prefer fast25_reference for bandwidth sweep so the Eq. (3) crossover knee (5.86 GB/s) is clearly visible
        bw_list = dig(raw_abl, "bandwidth_sweep", "fast25_reference", default=[]) or dig(raw_abl, "bandwidth_sweep", "gpu_calibrated", default=[])
        bw_labels = {
            1.0: "1 GB/s (Rất thấp)",
            2.5: "2,5 GB/s (Dưới ngưỡng)",
            5.0: "5 GB/s (Ngưỡng thấp)",
            12.5: "PCIe Gen3 (12,5 GB/s)",
            25.0: "PCIe Gen4 (25 GB/s)",
            50.0: "PCIe Gen5 / 400G",
            87.0: "4×200G RDMA (FAST '25)",
            190.0: "8×400G RDMA (FAST '25)",
        }
        bw_rows = [
            {
                "bw_gbps": float(r.get("bw_gbps", 0)),
                "label": bw_labels.get(float(r.get("bw_gbps", 0)), f"{ff(r.get('bw_gbps'), 1)} GB/s"),
                "ttft_mean_s": float(r.get("ttft_mean_s", 0)),
                "goodput_rps": float(r.get("goodput_rps", 0)),
            }
            for r in bw_list
        ]
        bw_gpu_raw = dig(raw_abl, "bandwidth_sweep", "gpu_calibrated", default=[])
        bw_gpu_rows = [
            {
                "bw_gbps": float(r.get("bw_gbps", 0)),
                "ttft_mean_s": float(r.get("ttft_mean_s", 0)),
                "goodput_rps": float(r.get("goodput_rps", 0)),
            }
            for r in bw_gpu_raw
        ]
        reuse_bw = raw_abl.get("reuse_bw_thresholds") or _compute_reuse_thresholds_fallback(gpu)
        out["exp_ablations"] = {
            "fast_mode": bool(raw_abl.get("fast_mode", False)),
            "pd_ratio": pd_rows,
            "bandwidth_gbps": bw_rows,
            "bandwidth_gpu_gbps": bw_gpu_rows,
            "reuse_bw_thresholds": reuse_bw,
            "layerwise_vs_serialized": raw_abl.get("layerwise_vs_serialized", []),
            "theta_sweep": raw_abl.get("theta_sensitivity_sweep") or raw_abl.get("theta_sweep", []),
            "er_guard_sweep": raw_abl.get("er_guard_sensitivity_sweep") or raw_abl.get("er_guard_sweep", []),
        }
    elif not dig(out, "exp_ablations", "reuse_bw_thresholds"):
        out.setdefault("exp_ablations", {})["reuse_bw_thresholds"] = _compute_reuse_thresholds_fallback(gpu)

    # 7. Summary seeds count
    raw_sum = raw.get("summary_all", {})
    if "seeds" in raw_sum and "n_seeds" not in raw_sum:
        out["summary_all"] = {**raw_sum, "n_seeds": len(raw_sum["seeds"])}

    # 8. Always synthesize clean, untruncated Vietnamese Table 4 / Demo Tab 5 rows
    out["comparison_vs_paper"] = {"rows": build_vietnamese_comparison_rows(out)}

    return out


def validate_strict_real_results(raw: dict[str, Any]) -> None:
    """Enforce D-C3 / A-C1 strict production checks before generating final deliverables."""
    errors: list[str] = []
    gpu_meta = dig(raw, "gpu_profile", "metadata", default={}) or {}
    gpu_name = str(gpu_meta.get("gpu_name", ""))
    if gpu_meta.get("dry_run") is True or "DRY-RUN" in gpu_name.upper() or "SMOKE FIXTURE" in gpu_name.upper():
        errors.append(
            f"gpu_profile.json is synthetic/dry-run (dry_run={gpu_meta.get('dry_run')}, gpu_name='{gpu_name}')"
        )
    for k in (
        "exp_e4_cache",
        "exp_e5_scheduling",
        "exp_e6_e2e",
        "exp_e7_early_rejection",
        "exp_ablations",
        "summary_all",
    ):
        obj = raw.get(k) or {}
        if isinstance(obj, dict) and obj.get("fast_mode") is True:
            errors.append(f"{k}.json was generated with fast_mode=True (full trace run required)")
    sum_all = raw.get("summary_all") or {}
    seeds = sum_all.get("seeds")
    n_seeds = sum_all.get("n_seeds") if sum_all.get("n_seeds") is not None else (len(seeds) if isinstance(seeds, list) else None)
    if n_seeds is not None and int(n_seeds) < 5:
        errors.append(f"summary_all.json has n_seeds={n_seeds} < 5 (need >= 5 independent seeds)")
    if errors:
        raise ValueError(
            "Strict mode rejected non-production artifacts:\n  - " + "\n  - ".join(errors)
        )


def load_real_results(results_dir: Path, strict: bool = False) -> dict[str, Any]:
    files = {
        "gpu_profile": results_dir / "gpu_profile.json",
        "exp_e4_cache": results_dir / "exp_e4_cache.json",
        "exp_e5_scheduling": results_dir / "exp_e5_scheduling.json",
        "exp_e6_e2e": results_dir / "exp_e6_e2e.json",
        "exp_e7_early_rejection": results_dir / "exp_e7_early_rejection.json",
        "exp_ablations": results_dir / "exp_ablations.json",
        "comparison_vs_paper": results_dir / "comparison_vs_paper.json",
        "summary_all": results_dir / "summary_all.json",
    }
    data: dict[str, Any] = {
        "is_smoke": False,
        "manifest": load_json_opt(REPO_ROOT / "data" / "traces" / "MANIFEST.json") or {},
    }
    missing = []
    for key, fp in files.items():
        obj = load_json_opt(fp)
        if obj is None:
            missing.append(str(fp))
            data[key] = {}
        else:
            data[key] = obj
    if strict:
        if missing:
            raise FileNotFoundError(
                "Strict mode enabled, missing required result JSON files:\n  - "
                + "\n  - ".join(missing)
            )
        validate_strict_real_results(data)
    return normalize_results_bundle(data)


# ---------------------------------------------------------------------
# Modular IMRaD Document Assembly
# ---------------------------------------------------------------------
def build_report(
    data: dict[str, Any],
    fig_dir: Path,
    out_docx: Path,
    meta: Optional[PaperMeta] = None,
    body_pt: float = DEFAULT_BODY_PT,
    line_spacing: float = DEFAULT_LINE_SPACING,
) -> IMRaDReportDoc:
    meta = meta or PaperMeta()
    assets_dir = REPORT_DIR / "assets"
    doc = IMRaDReportDoc(
        meta=meta,
        assets_dir=assets_dir,
        body_pt=body_pt,
        line_spacing=line_spacing,
    )

    is_smoke = bool(data.get("is_smoke", False))

    # Pull structured metrics dynamically (zero hardcoded 7B/BF16/56 KiB/H100)
    manifest = data.get("manifest", {})
    traces = manifest.get("traces", {})
    tr_conv = traces.get("conversation", {})
    tr_tool = traces.get("toolagent", {})
    tr_synth = traces.get("synthetic", {})

    gpu = data.get("gpu_profile", {})
    gpu_meta = gpu.get("metadata", {})
    fp = gpu.get("fitted_params", {})
    arch = _infer_arch_dict(gpu)
    e3_cal = gpu.get("e3_calibration_replay", {}) or {}

    gpu_name = str(gpu_meta.get("gpu_name", "GPU CUDA"))
    vram_gb = gpu_meta.get("gpu_vram_gb") or gpu_meta.get("vram_gb")
    cache_type = str(gpu_meta.get("cache_type", "DynamicCache"))
    gemm_fp32 = gpu_meta.get("gemm_probe_fp32_tflops")
    gemm_fp16 = gpu_meta.get("gemm_probe_fp16_tflops")
    primary_model = str(arch.get("model_id", gpu.get("primary_model", "Qwen/Qwen2.5-7B-Instruct")))
    primary_short = _short_model_name(primary_model)
    secondary_model = gpu.get("secondary_model")
    has_secondary = bool(secondary_model and str(secondary_model) != primary_model)

    n_layers = int(arch.get("num_layers", 28))
    hidden_d = int(arch.get("hidden_size", 3584))
    d_ff = int(arch.get("intermediate_size", 18944))
    h_q = int(arch.get("num_attention_heads", 28))
    h_kv = int(arch.get("num_key_value_heads", 4))
    g_qa = float(arch.get("g_qa", h_q / max(1, h_kv)))
    dtype_short = str(arch.get("dtype_short", "FP16"))
    kv_kib = float(arch.get("kv_kib_per_token", 56.0))
    blk_mib = float(arch.get("mib_per_512_block", 28.0))
    flops_b = float(arch.get("flops_b", 36.29))

    e4 = data.get("exp_e4_cache", {})
    e5 = data.get("exp_e5_scheduling", {})
    e6 = data.get("exp_e6_e2e", {})
    e7 = data.get("exp_e7_early_rejection", {})
    abl = data.get("exp_ablations", {})
    comp_rows = dig(data, "comparison_vs_paper", "rows", default=[]) or build_vietnamese_comparison_rows(data)
    n_seeds_synth = int(e6.get("n_seeds_synthetic") or dig(data, "summary_all", "n_seeds", default=8))

    # Headline numbers for Abstract / Results / Discussion
    e4_tool = e4.get("toolagent", {})
    e4_conv = e4.get("conversation", {})
    e4_maes = _compute_e4_mae_pp(e4_tool)
    lru_mae_pp = e4_maes.get("LRU")
    lfu_mae_pp = e4_maes.get("LFU")
    la_mae_pp = e4_maes.get("LengthAware")

    e5_ref = e5.get("fast25_ref", {})
    e5_gpu = e5.get("gpu_calibrated", {})
    slo_ref_s = float(e5_ref.get("ttft_slo_s", 30.0))
    slo_gpu_s = float(e5_gpu.get("ttft_slo_s", 15.0))
    kvc_ttft_ref = dig(e5_ref, "kvcache_centric", "mean_ttft_s")
    adp_ttft_ref = dig(e5_ref, "kvcache_adaptive", "mean_ttft_s")
    adp_p_ref = dig(e5_ref, "kvcache_adaptive", "wilcoxon_p")
    kvc_ttft_gpu = dig(e5_gpu, "kvcache_centric", "mean_ttft_s")
    adp_ttft_gpu = dig(e5_gpu, "kvcache_adaptive", "mean_ttft_s")

    e6c = e6.get("e6c_real_trace", {})
    gain_real = e6c.get("goodput_gain_vs_vllm_pct")
    gain_chunked = e6c.get("goodput_gain_vs_chunked_pct")

    e7_ov = e7.get("overload_2x", {})
    er_red = e7_ov.get("rej_reduction_vs_none_pct")
    er_red_naive = e7_ov.get("rej_reduction_vs_naive_pct")
    e7_win_min = float(e7_ov.get("window_min", 20.0))
    r_none = dig(e7_ov, "none", "rejected")
    r_naive = dig(e7_ov, "naive_er", "rejected")
    r_pred = dig(e7_ov, "predictive_er", "rejected")
    w_none = dig(e7_ov, "none", "wasted_gpu_s")
    w_naive = dig(e7_ov, "naive_er", "wasted_gpu_s")
    w_pred = dig(e7_ov, "predictive_er", "wasted_gpu_s")
    osc_naive = dig(e7_ov, "naive_er", "oscillation_std")
    osc_pred = dig(e7_ov, "predictive_er", "oscillation_std")

    h2d_pin = fp.get("h2d_pinned_gbps")
    d2h_pin = fp.get("d2h_pinned_gbps")
    h2d_pag = fp.get("h2d_pageable_gbps")
    d2h_pag = fp.get("d2h_pageable_gbps")
    lw_ratio = fp.get("layer_overlap_speedup_max")
    cal_mape = fp.get("calibration_mape_pct")
    cal_r2 = fp.get("calibration_r2")
    cal_p95 = fp.get("p95_abs_pct_err") or e3_cal.get("p95_abs_pct_err")
    cal_max = fp.get("max_abs_pct_err") or e3_cal.get("max_abs_pct_err")
    coupled_tbt = fp.get("coupled_tbt_p99_ms")
    disagg_tbt = fp.get("disagg_tbt_p99_ms")

    # Dynamic sign-aware clauses for Abstract (ZERO bracketed citations & ZERO nested triple parens!)
    tbt_abs_clause = fmt_transition_vi(coupled_tbt, disagg_tbt, unit="ms", dec=1)
    adp_delta_ref_pct = (
        (float(adp_ttft_ref) - float(kvc_ttft_ref)) / max(1e-6, float(kvc_ttft_ref)) * 100.0
        if (kvc_ttft_ref is not None and adp_ttft_ref is not None)
        else None
    )
    if adp_ttft_ref is not None and adp_delta_ref_pct is not None:
        if abs(adp_delta_ref_pct) < 0.05:
            adp_abs_clause = f"biến thể thích nghi đạt {ff(adp_ttft_ref, 2)} s — tương đương KVCache-centric"
        elif adp_delta_ref_pct < 0:
            adp_abs_clause = f"biến thể thích nghi đạt {ff(adp_ttft_ref, 2)} s, giảm {ff(abs(adp_delta_ref_pct), 1)}%"
        else:
            adp_abs_clause = f"biến thể thích nghi đạt {ff(adp_ttft_ref, 2)} s, tăng {ff(adp_delta_ref_pct, 1)}%"
    else:
        adp_abs_clause = ""

    if er_red is not None and float(er_red) < -0.05:
        er_rej_phrase = f"giảm {ff(abs(float(er_red)), 2)}% số yêu cầu bị từ chối"
    elif er_red is not None and float(er_red) > 0.05:
        er_rej_phrase = f"tăng {ff(float(er_red), 2)}% số yêu cầu bị từ chối"
    else:
        er_rej_phrase = "giữ tương đương số yêu cầu bị từ chối"
    er_abs_clause = (
        f"từ chối sớm dự đoán {er_rej_phrase} "
        f"(so với -14,20% gốc) và {fmt_transition_vi(w_none, w_pred, unit='GPU-giây', dec=1)} công prefill lãng phí"
    )

    # =================================================================
    # SECTION 0: DUT COVER PAGE
    # =================================================================
    doc.build_dut_cover_page()

    # =================================================================
    # SECTION 1: MAIN IMRaD PAPER (TARGET: 13-14 PAGES INSIDE 12-15 CAP)
    # =================================================================
    doc.start_paper_section()

    abstract_text = (
        f"Phục vụ mô hình ngôn ngữ lớn (LLM) ngữ cảnh dài dưới ràng buộc đồng thời về thời gian tới "
        f"token đầu tiên (TTFT) và thời gian giữa các token (TBT) gặp nút cổ chai do xung đột tài "
        f"nguyên giữa pha prefill và pha decode. Nghiên cứu này tiến hành tái lập thực nghiệm độc lập "
        f"kiến trúc phân tách lấy KVCache làm trung tâm Mooncake (USENIX FAST '25) theo quy trình hai "
        f"tầng: (i) đo vi chuẩn trực tiếp trên phần cứng {gpu_name} với mô hình mã nguồn mở "
        f"{primary_model} ({dtype_short}, {ff(kv_kib, 1)} KiB/token) nhằm hiệu chuẩn hàm trễ "
        f"prefill/decode, băng thông truyền KVCache qua bộ nhớ ghim PCIe ({ff(h2d_pin, 1)} GB/s H2D, "
        f"{ff(d2h_pin, 1)} GB/s D2H), cơ chế chồng lấp theo lớp và nhiễu đuôi TBT; và (ii) mô phỏng "
        f"sự kiện rời rạc hiệu chuẩn GPU trên ba tập dấu vết công khai chính thức của FAST '25 gồm "
        f"{fi(tr_tool.get('n_requests', 23608))} yêu cầu tác nhân công cụ và "
        f"{fi(tr_conv.get('n_requests', 12031))} yêu cầu hội thoại ({n_seeds_synth} hạt giống cho tải "
        f"Poisson tổng hợp; kiểm định ghép cặp theo từng yêu cầu và block-bootstrap 60 giây trên dấu "
        f"vết thực). Mô hình hiệu chuẩn đạt MAPE = {ff(cal_mape, 2)}% (R² = {ff(cal_r2, 4)}), ghi nhận "
        f"TBT P99 trên GPU {tbt_abs_clause} khi phân tách, năng lực phục vụ đạt chuẩn trên dấu vết "
        f"thực thay đổi {fdelta(gain_real, 1)} so với vLLM ghép chung (so với +75% gốc), lập lịch "
        f"KVCache-centric đạt TTFT trung bình {ff(kvc_ttft_ref, 2)} s (so với 6,26 s gốc; "
        f"{adp_abs_clause}), và {er_abs_clause}. Các sai khác định lượng so với bản tiền in và bản "
        f"hội nghị gốc được lý giải qua năm trục phần cứng, quy mô mô hình và liên kết mạng."
    )
    keywords = [
        "Phục vụ mô hình ngôn ngữ lớn (LLM Serving)",
        "Phân tách Prefill–Decode",
        "Lập lịch nhận biết KVCache",
        "Từ chối sớm dự đoán",
        "Tái lập thực nghiệm Mooncake (USENIX FAST '25)",
    ]
    doc.build_imrad_title_abstract(abstract_text, keywords)

    # -----------------------------------------------------------------
    # 1. GIỚI THIỆU (Introduction)
    # -----------------------------------------------------------------
    doc.h1("1. GIỚI THIỆU")
    doc.p(
        "Các ứng dụng tác nhân công cụ, truy xuất tăng cường ngữ cảnh (RAG) và hội thoại đa lượt "
        "đã mở rộng độ dài chuỗi đầu vào của hệ thống phục vụ mô hình ngôn ngữ lớn (Large Language "
        "Model — LLM) lên mức hàng chục tới hàng trăm nghìn token [1, 7, 8]. Trong vận hành thực tế, "
        "chất lượng dịch vụ bị ràng buộc đồng thời bởi hai mục tiêu mức dịch vụ (Service Level "
        "Objective — SLO): thời gian tới token đầu tiên (Time To First Token — TTFT) phản ánh độ trễ "
        "pha nạp ngữ cảnh (prefill) và thời gian giữa các token liên tiếp (Time Between Tokens — TBT) "
        "phản ánh độ mượt của pha sinh chuỗi (decode) [2, 3]. Trên kiến trúc phục vụ ghép chung như "
        "vLLM [2], dù PagedAttention loại bỏ phân mảnh bộ nhớ nội bộ, một yêu cầu prefill dài giới "
        "hạn tính toán vẫn làm đình trệ toàn bộ lô decode vốn giới hạn băng thông bộ nhớ, trong khi "
        "VRAM cục bộ của từng nút GPU không đủ giữ lại KVCache tiền tố dùng chung giữa các yêu cầu "
        "nối tiếp [1, 4]."
    )
    doc.p(
        "Hai hướng tiếp cận chính đã được đề xuất để tháo gỡ nút cổ chai này. Hướng thứ nhất chia "
        "nhỏ pha prefill thành từng đoạn (Chunked Prefill) như Sarathi-Serve [5] nhằm thu hẹp khoảng "
        "gián đoạn decode trên cùng máy chủ, song vẫn chia sẻ tài nguyên tính toán và bộ nhớ đệm cục "
        "bộ. Hướng thứ hai phân tách vật lý cụm prefill và cụm decode (Prefill–Decode Disaggregation) "
        "như DistServe [3] và Splitwise [4], trước khi Mooncake [1, 6] tổ chức lại toàn bộ hạ tầng "
        "quanh hồ KVCache phân tán tận dụng CPU-DRAM/SSD nhàn rỗi, bộ điều phối nhận biết cache "
        "(Conductor) và cơ chế từ chối sớm dự đoán khi quá tải. Tuy nhiên, các đánh giá gốc của "
        "Mooncake được tiến hành trên cụm sản xuất quy mô lớn (hàng chục tới hàng trăm máy chủ "
        "8×A800/H800 liên kết RDMA 400–800 Gbps) với mô hình 70 tỷ tham số [1, 6]. Từ đó phát sinh "
        "khoảng trống kiểm chứng quan trọng: các quy luật định lượng của Mooncake bảo toàn tới mức "
        "nào trên phần cứng GPU đơn phổ thông có băng thông PCIe thấp hơn RDMA nhiều lần, và sai khác "
        "giữa hai mốc công bố (bản tiền in arXiv `2407.00079v5` dùng LLaMA2-70B, khối 512 token [1] "
        "so với bản hội nghị USENIX FAST '25 dùng LLaMA3-70B, khối 256 token [6]) tác động ra sao "
        "tới các chỉ số đánh giá?"
    )
    doc.p(
        "Bài báo này thực hiện tái lập thực nghiệm độc lập, đo đạc hiệu chuẩn trực tiếp trên GPU "
        "thực và đối chiếu định lượng với công bố gốc [1, 6] trên toàn bộ ba tập dấu vết sản xuất "
        "công khai của USENIX FAST '25 [9], tập trung giải đáp ba câu hỏi nghiên cứu:"
    )
    doc.bullet(
        "**RQ1 (Đặc tính phần cứng và độ chính xác hiệu chuẩn):** Bất đối xứng prefill–decode, hiệu "
        "quả chồng lấp truyền KVCache theo lớp và hiệu ứng tăng đột biến đuôi TBT khi ghép chung có "
        "tái hiện trên GPU đơn với mô hình GQA mã nguồn mở hay không, và sai số hiệu chuẩn khi phát "
        "lại dấu vết thực đạt mức nào?"
    )
    doc.bullet(
        "**RQ2 (Độ trung thực tái lập trên dấu vết FAST '25):** Khi tái lập bốn thí nghiệm trọng tâm "
        "của Mooncake (đẩy khối cache Bảng 1, lập lịch prefill Hình 8, đánh giá đầu–cuối Hình 11–13 "
        "và từ chối sớm quá tải Bảng 3/Hình 9) trên dấu vết `toolagent` và `conversation`, độ lệch "
        "định lượng so với số liệu gốc [1, 6] là bao nhiêu?"
    )
    doc.bullet(
        "**RQ3 (Lý giải sai khác và mở rộng ngưỡng thích nghi):** Những yếu tố kỹ thuật nào chi phối "
        "sai khác giữa môi trường GPU đơn và cụm RDMA sản xuất, và việc thay ngưỡng di chuyển cố định "
        "bằng quy tắc thích nghi theo độ nghẽn mạng (chú thích 1 trong [1]) tác động thế nào tới TTFT?"
    )
    doc.p(
        "Đóng góp chính của bài báo gồm: (1) xây dựng bộ mã tái lập mở hai tầng kết hợp đo đạc "
        "PyTorch thực trên GPU CUDA với bộ mô phỏng sự kiện rời rạc hiệu chuẩn; (2) đối chiếu chặt "
        "chẽ điều kiện tỷ số băng thông trên tính toán giữa tốc độ đỉnh (Peak 100%) với MFU 45% và "
        "hệ số tuyến tính SwiGLU chính xác cho họ mô hình Qwen2.5 [8]; (3) cung cấp bảng đối chiếu "
        "trực tiếp E1–E7 với số liệu gốc [1, 6] kèm kiểm định thống kê hợp lệ; và (4) lượng hóa năm "
        "nguyên nhân sai khác cùng đánh giá chính sách ngưỡng di chuyển thích nghi."
    )

    # -----------------------------------------------------------------
    # 2. PHƯƠNG PHÁP NGHIÊN CỨU (Methods — STRICTLY 8 CORE OMML EQ)
    # -----------------------------------------------------------------
    doc.h1("2. PHƯƠNG PHÁP NGHIÊN CỨU")

    doc.h2("2.1. Thiết kế tái lập hai tầng và ánh xạ quy mô phần cứng")
    doc.p(
        "Để bảo đảm đồng thời tính chân thực vật lý trên GPU và khả năng đối chiếu ở quy mô cụm "
        "4–20 nút như Mooncake [1, 6], nghiên cứu áp dụng kiến trúc tái lập hai tầng. Ở **Tầng 1 "
        "(Đo vi chuẩn GPU thực)**, nhóm thực thi suy luận LLM bằng PyTorch và HuggingFace "
        "`transformers` (hạt nhân SDPA) trên phần cứng "
        f"{gpu_name} ({ff(vram_gb, 1) + ' GB VRAM, ' if vram_gb else ''}chính xác {dtype_short}), "
        "đo độ trễ bằng sự kiện phần cứng CUDA (`torch.cuda.Event`), xây dựng hồ KVCache ghim trên "
        "CPU-DRAM (`pin_memory=True`) và khớp tham số thực nghiệm. Ở **Tầng 2 (Mô phỏng cụm hiệu "
        "chuẩn trên dấu vết thực)**, bộ tham số đo được nạp vào bộ mô phỏng sự kiện rời rạc đa nút "
        "(`HardwareProfile.from_gpu_profile`) song song với hồ sơ tham chiếu bài báo gốc "
        "(`HardwareProfile.fast25_reference`) nhằm tách bạch tác động của thuật toán với phần cứng. "
        "Bảng 1 tổng hợp ánh xạ thiết lập giữa hai phiên bản gốc và nghiên cứu tái lập."
    )

    model_cell = f"{primary_short} ({dtype_short}, {ff(kv_kib, 1)} KiB/tok)"
    if has_secondary:
        model_cell += f" & {_short_model_name(str(secondary_model))}"

    doc.table(
        caption="Ánh xạ cấu hình thực nghiệm giữa hai phiên bản bài báo gốc Mooncake [1, 6] và thiết lập tái lập hai tầng",
        headers=["Hạng mục", "arXiv 2407.00079v5 [1]", "USENIX FAST '25 [6]", "Tái lập Nhóm 09 (GPU + Sim)"],
        rows=[
            ["Phần cứng GPU", "Cụm 8×A800-80GB (4–20 nút)", "Cụm 8×A800 & 8×H800 (Kimi)", f"Tầng 1: {gpu_name}; Tầng 2: cụm 4–20 nút hiệu chuẩn"],
            ["Liên kết truyền KV", "RDMA lên tới 800 Gbps", "4×200G (87 GB/s) / 8×400G (190 GB/s)", f"Tầng 1: PCIe ghim ({ff(h2d_pin,1)}/{ff(d2h_pin,1)} GB/s); Tầng 2: quét 1–190 GB/s"],
            ["Mô hình LLM", "LLaMA2-70B (dummy, BF16)", "LLaMA3-70B (g_{qa}=8, 320 KB/tok)", model_cell],
            ["Kích thước khối B_{blk}", "512 token", "256 token (80 MB/khối)", "512 token (khớp hash_ids của dấu vết công khai [9])"],
            ["Dữ liệu thực nghiệm", "ArXiv, L-Eval, 1h trace (23k)", "3 dấu vết công khai FAST '25", "Đủ 3 dấu vết FAST '25 [9] + ArXiv/L-Eval/16k–128k"],
            ["Kiểm định thống kê", "Điểm đo đơn trên cụm thật", "Điểm đo sản xuất Kimi", f"{n_seeds_synth} hạt giống Poisson; ghép cặp theo yêu cầu & bootstrap 60 s"],
        ],
        widths_cm=[2.9, 3.8, 4.1, 4.7],
        font_size=9.2,
        col_alignments=[WD_ALIGN_PARAGRAPH.LEFT] * 4,
        pad_tb=34,
        keep_together_rows=True,
    )

    doc.h2("2.2. Tầng 1: Giao thức đo vi chuẩn trên GPU thực")
    sec_clause = (
        f" kèm mô hình kiểm chứng mở rộng `{secondary_model}`"
        if has_secondary
        else ""
    )
    dtype_note = ""
    if dtype_short == "FP32" and gemm_fp32 and gemm_fp16:
        dtype_note = (
            f" (kiểm định vi chuẩn GEMM tự động chọn FP32 SIMT đạt {ff(gemm_fp32, 2)} TFLOPS so với "
            f"{ff(gemm_fp16, 2)} TFLOPS ở FP16 trên nhân Turing không có Tensor Core)"
        )
    doc.p(
        f"Mô hình chính ở Tầng 1 là `{primary_model}` [8] (kiến trúc GQA gồm L_{{layer}} = {n_layers} "
        f"lớp, chiều ẩn d = {fi(hidden_d)}, lớp trung gian SwiGLU d_{{ff}} = {fi(d_ff)}, "
        f"{h_q} đầu truy vấn, {h_kv} đầu KV, g_{{qa}} = {ff(g_qa, 1)}, độ chính xác {dtype_short}"
        f"{dtype_note}, tương ứng {ff(kv_kib, 1)} KiB/token và {ff(blk_mib, 2)} MiB mỗi khối "
        f"512 token){sec_clause}. "
        f"Bộ lưu trữ KVCache trong suy luận dùng `{cache_type}` với ít nhất 2 vòng làm nóng và từ 6 "
        "lần lặp đo trở lên qua sự kiện CUDA. Bốn phép đo vật lý gồm: "
        "(1) **E1 — Bất đối xứng P/D**: quét độ dài ngữ cảnh theo khả năng VRAM (có bảo vệ OOM) tại "
        "năm tỷ lệ trúng tiền tố {0%, 25%, 50%, 75%, 90%} nhờ tái sử dụng thực KVCache và quét kích "
        "thước lô decode để khớp hồi quy bình phương tối thiểu; "
        "(2) **E2 — Truyền KVCache và chồng lấp theo lớp**: so sánh băng thông H2D/D2H giữa bộ nhớ "
        "ghim (`pin_memory=True, non_blocking=True`) với bộ nhớ phân trang, đồng thời chạy xen kẽ "
        "ba nhánh `(prefill, tuần tự, chồng lấp theo lớp)` trên cùng lượt lặp (đồng bộ sự kiện CUDA "
        "giữa luồng sao chép và luồng tính toán để loại trôi nhiệt); "
        "(3) **E3 — Nhiễu đuôi TBT**: đo phân bố TBT từng token trên lô decode đang chạy ở chế độ "
        "phân tách cô lập so với ghép chung khi chèn xen pha prefill dài trên cùng GPU; và "
        "(4) **E3b — Hiệu chuẩn phát lại dấu vết**: phát lại lát cắt không thiên lệch 100 yêu cầu "
        "liên tiếp đầu tiên theo thời gian thực từ `conversation_trace.jsonl` qua hồ KVCache ghim "
        "CPU-DRAM, tách riêng thời gian sao chép H2D và thời gian ghép tensor để đo MAPE, P95, "
        "sai số cực đại và R²."
    )

    doc.h2("2.3. Tầng 2: Tập dấu vết chính thức FAST '25 và bộ mô phỏng hiệu chuẩn")
    doc.p(
        "Toàn bộ thực nghiệm Tầng 2 sử dụng trực tiếp ba tập dấu vết sản xuất công khai của USENIX "
        "FAST '25 tại kho `kvcache-ai/Mooncake` [9], bảo toàn nguyên vẹn phân bố đến theo thời gian "
        "và cấu trúc chia sẻ tiền tố thực tế. Mỗi bản ghi JSONL gồm `timestamp` (mili-giây), "
        "`input_length`, `output_length` và danh sách mã băm khối tiền tố `hash_ids` kích thước cố "
        "định B_{blk} = 512 token. Thống kê đã xác thực mã băm SHA-256 của cả ba tập dấu vết được "
        "trình bày tại Bảng 2."
    )

    doc.table(
        caption="Thống kê xác thực của ba tập dấu vết công khai USENIX FAST '25 (B_{blk} = 512 token) [9]",
        headers=["Tập dấu vết", "Số yêu cầu", "RPS TB", "Đầu vào TB / P95 / Max", "Đầu ra TB", "Hit ∞-cache"],
        rows=[
            [
                "conversation_trace",
                fi(tr_conv.get("n_requests", 12031)),
                ff(tr_conv.get("avg_rps", 3.40), 2),
                f"{fi(dig(tr_conv,'input_length','mean',default=12035))} / {fi(dig(tr_conv,'input_length','p95',default=39550))} / {fi(dig(tr_conv,'input_length','max',default=126195))}",
                ff(dig(tr_conv, "output_length", "mean", default=342.6), 1),
                fpct(dig(tr_conv, "blocks", "infinite_cache_prefix_hit_rate", default=0.3664), 2),
            ],
            [
                "toolagent_trace",
                fi(tr_tool.get("n_requests", 23608)),
                ff(tr_tool.get("avg_rps", 6.67), 2),
                f"{fi(dig(tr_tool,'input_length','mean',default=8596))} / {fi(dig(tr_tool,'input_length','p95',default=26110))} / {fi(dig(tr_tool,'input_length','max',default=126195))}",
                ff(dig(tr_tool, "output_length", "mean", default=182.1), 1),
                fpct(dig(tr_tool, "blocks", "infinite_cache_prefix_hit_rate", default=0.5525), 2),
            ],
            [
                "synthetic_trace",
                fi(tr_synth.get("n_requests", 3993)),
                ff(tr_synth.get("avg_rps", 3.91), 2),
                f"{fi(dig(tr_synth,'input_length','mean',default=15325))} / {fi(dig(tr_synth,'input_length','p95',default=48904))} / {fi(dig(tr_synth,'input_length','max',default=191378))}",
                ff(dig(tr_synth, "output_length", "mean", default=149.1), 1),
                fpct(dig(tr_synth, "blocks", "infinite_cache_prefix_hit_rate", default=0.6396), 2),
            ],
        ],
        widths_cm=[3.2, 1.9, 1.5, 4.8, 1.9, 2.2],
        font_size=9.2,
        col_alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
        ],
        pad_tb=34,
        keep_together_rows=True,
    )

    doc.h2("2.4. Mô hình toán học cốt lõi")
    doc.p(
        "Hệ thống phương trình dưới đây chuẩn hóa bộ ký hiệu rời nhau để mô hình hóa dung lượng lưu "
        "trữ, chi phí tính toán, truyền tải đường ống, lập lịch phân tách và kiểm soát quá tải "
        "(các dẫn xuất mở rộng và giả mã đầy đủ được đặt tại Phụ lục A)."
    )
    doc.p(
        "Xét mô hình Transformer gồm L_{layer} lớp, chiều ẩn d, tỷ số nhóm truy vấn GQA g_{qa} = "
        "H_{q}/H_{kv}, kích thước kiểu số s byte mỗi tham số (s = 2 cho BF16/FP16, s = 4 cho FP32) "
        "và kích thước khối B_{blk} token. Dung lượng KVCache của một token S_{tok}, của một khối "
        "S_{blk} và của tiền tố p token S_{KV}(p) = p · S_{tok} được xác định theo Công thức (1):",
        keep_with_next=True,
    )
    doc.equation(*OM.eq1_kvcache_footprint())
    doc.p(
        "Số phép tính dấu phẩy động pha prefill F(n) cho chuỗi dài n gồm thành phần chú ý bậc hai "
        "(hệ số c_{1} = 4) và phép chiếu tuyến tính bậc một (hệ số c_{2} = 22 theo hiệu chuẩn FAST '25 "
        "cho LLaMA3-70B [6], hoặc c_{2} = 4 + 4/g_{qa} + 6 d_{ff}/d cho kiến trúc SwiGLU chính xác). "
        "Độ trễ prefill thực nghiệm T_{prefill}(n, p) khi tái sử dụng tiền tố dài p (p ≤ n) với bộ "
        "tham số hồi quy (α, β, γ) đo từ Tầng 1 được cho bởi Công thức (2):",
        keep_with_next=True,
    )
    doc.equation(*OM.eq2_prefill_compute_and_latency())
    doc.p(
        "Truyền KVCache tiền tố dài p qua liên kết băng thông B_{link} nhanh hơn tính toán lại trên "
        "GPU năng lực G khi S_{KV}(p)/B_{link} < F(p)/G. Rút gọn hai vế cho điều kiện tỷ số băng "
        "thông trên tính toán tại Công thức (3) (với nhân tử g_{qa} tác động chung lên cả hai hạng "
        "tử trong mẫu số; khi áp dụng năng lực đỉnh Peak 100% ở p = 8.192, c_{1} = 4, c_{2} = 22, "
        "Công thức (3) tái hiện chính xác ngưỡng 5,86 GB/s trên 8×A800 và 18,57 GB/s trên 8×H800 "
        "của FAST '25 [6]):",
        keep_with_next=True,
    )
    doc.equation(*OM.eq3_bandwidth_compute_condition())
    doc.p(
        "Kỹ thuật chồng lấp truyền KVCache theo lớp (Layer-wise Transfer Overlap) tách pha sao chép "
        "tổng thời lượng T_{xfer} chạy bất đồng bộ song song với tính toán T_{prefill}. Theo định "
        "luật Amdahl, lượt truyền của lớp cuối cùng T_{xfer}/L_{layer} không thể chồng lấp với lớp "
        "kế tiếp, tạo ra chặn dưới vật lý cùng phụ phí điều phối đường ống ε_{pipe} tại Công thức (4):",
        keep_with_next=True,
    )
    doc.equation(*OM.eq4_layerwise_overlap())
    doc.p(
        "Bộ điều phối Conductor chọn nút prefill i nhằm cực tiểu hóa ước lượng TTFT, gồm thời gian "
        "chờ hàng đợi T_{queue}(i), thời gian truyền di chuyển KVCache T_{xfer}(i) khi hàm chỉ thị "
        "𝕀_{mig} kích hoạt, và thời gian tính phần hậu tố với tiền tố hiệu dụng p_{eff} (bằng p_{max} "
        "nếu di chuyển, ngược lại bằng tiền tố cục bộ p_{i}). Mẫu số max(p_{i}, 1) bảo vệ phép chia "
        "khi nút i chưa có tiền tố trùng (Công thức 5, với ngưỡng di chuyển θ):",
        keep_with_next=True,
    )
    doc.equation(*OM.eq5_kvcache_centric_ttft_migration())
    doc.p(
        "Tại mỗi nút thuộc cụm Decode, tập yêu cầu đang sinh chuỗi A_{d} có kích thước lô b = |A_{d}| "
        "và độ dài ngữ cảnh trung bình l̄_{ctx}. Độ trễ mỗi token TBT tuyến tính theo b và tích "
        "b·l̄_{ctx} (hệ số hồi quy d_{0}, d_{b}, d_{bl}), đồng thời tổng dung lượng KVCache của tập "
        "A_{d} không được vượt ngân sách VRAM M_{VRAM} (Công thức 6):",
        keep_with_next=True,
    )
    doc.equation(*OM.eq6_decode_tbt_vram())
    doc.p(
        "Dưới trạng thái quá tải, cơ chế Từ chối sớm dự đoán (Prediction-based Early Rejection) ước "
        "lượng kích thước lô decode N̂_{d} tại mốc hoàn tất prefill t + T_{p} (với T_{p} là thời gian "
        "prefill ước tính của yêu cầu mới, t_{r} là mốc bắt đầu decode của yêu cầu r ∈ A_{d}, và "
        "t_{d} là thời lượng decode trung bình đồng nhất). Nếu độ trễ dự báo T̂_{TBT}(N̂_{d}) vượt "
        "ngưỡng l_{tbt}, yêu cầu bị trả mã từ chối ngay trước pha prefill theo Công thức (7):",
        keep_with_next=True,
    )
    doc.equation(*OM.eq7_predictive_early_rejection())
    doc.p(
        "Hiệu năng tổng thể được lượng hóa bằng năng lực phục vụ đạt chuẩn nghiêm ngặt (Strict "
        "Goodput — số yêu cầu trong tập hoàn tất R_{done} thỏa đồng thời ngưỡng l_{ttft} và l_{tbt} "
        "trên cửa sổ quan sát T_{win}) cùng tỷ lệ trúng tiền tố H(C) tại dung lượng hồ cache C "
        "(tỷ số tổng độ dài tiền tố trúng p_{r}(C) trên tổng độ dài đầu vào n_{r}, Công thức 8):",
        keep_with_next=True,
    )
    doc.equation(*OM.eq8_goodput_and_hit_ratio())

    doc.h2("2.5. Hệ đối chứng, thực nghiệm cắt bỏ và giao thức thống kê")
    doc.p(
        "Bảy nhóm thí nghiệm (E1–E3b trên GPU thực; E4–E7 và khảo sát cắt bỏ trên bộ mô phỏng "
        "hiệu chuẩn) đối chứng năm hệ thống: `vLLM-Coupled` [2], `vLLM-ChunkedPrefill` (chia đoạn "
        "512 token theo Sarathi-Serve [5]), `Disagg-LB` (phân tách cân bằng tải không nhận biết "
        "cache), `Mooncake-NoReject` (phân tách KVCache-centric không từ chối sớm) và `Mooncake-Full` "
        "(đầy đủ phân tách, lập lịch KVCache-centric và Từ chối sớm dự đoán) [1, 6]. Tại E5, nhóm "
        "bổ sung biến thể `KVCache-Adaptive` (Công thức A.2) điều chỉnh ngưỡng di chuyển theo độ "
        "nghẽn mạng và khảo sát độ nhạy tham số θ."
    )
    doc.p(
        "Để bảo đảm lực kiểm định thống kê hợp lệ (vì kiểm định Wilcoxon hai phía trên n = 5 hạt "
        "giống có mức ý nghĩa cực tiểu 2/2^{5} = 0,0625 > 0,05), giao thức thống kê tách riêng hai "
        "nhóm dữ liệu: (i) các tải Poisson tổng hợp (E6a, E6b) chạy lặp "
        f"n = {n_seeds_synth} hạt giống độc lập (p_{{min}} = 2/2^{{{n_seeds_synth}}} < 0,05); "
        "và (ii) các dấu vết có dấu thời gian cố định (E5, E6c, E7) áp dụng kiểm định Wilcoxon ghép "
        "cặp trực tiếp theo mã yêu cầu `req_id` (N = 12.000–23.608), tính khoảng tin cậy 95% bằng "
        "*block-bootstrap* trên cửa sổ liên tục 60 giây nhằm bảo toàn tự tương quan phiên hội thoại, "
        "và dùng kiểm định McNemar / hai tỷ lệ z cho tỷ lệ đạt SLO và tỷ lệ từ chối (ngưỡng α = 0,05)."
    )

    # -----------------------------------------------------------------
    # 3. KẾT QUẢ THỰC NGHIỆM (Results — STRICTLY OBJECTIVE)
    # -----------------------------------------------------------------
    doc.h1("3. KẾT QUẢ THỰC NGHIỆM")
    doc.p(
        "Mục này trình bày khách quan các số liệu đo đạc từ Tầng 1 (GPU thực) và Tầng 2 (mô phỏng "
        "hiệu chuẩn trên ba tập dấu vết FAST '25), kèm bảng đối chiếu định lượng với công bố gốc [1, 6]."
    )

    doc.h2("3.1. Vi chuẩn trên GPU thực và độ chính xác hiệu chuẩn (E1–E3b)")
    pin_ratio = (
        dig(gpu, "e2_transfer", "summary", "pinned_vs_pageable_h2d_speedup")
        or (
            float(h2d_pin) / max(0.05, float(h2d_pag))
            if (h2d_pin is not None and h2d_pag is not None)
            else None
        )
    )
    e3b_extra = ""
    if cal_p95 is not None and cal_max is not None:
        e3b_extra = f" (sai số phân vị P95 = {ff(cal_p95, 2)}%, cực đại = {ff(cal_max, 2)}%)"
    e3b_deep = dig(e3_cal, "cold_vs_warm_breakdown", "deep_hit_ge25_mean_real_ttft_ms")
    e3b_cold = dig(e3_cal, "cold_vs_warm_breakdown", "cold_mean_real_ttft_ms")
    e3b_deep_cnt = dig(e3_cal, "cold_vs_warm_breakdown", "deep_hit_ge25_count")
    e3b_deep_clause = ""
    if e3b_deep and e3b_cold and float(e3b_deep) < float(e3b_cold) * 0.6:
        spd_deep = float(e3b_cold) / max(0.01, float(e3b_deep))
        e3b_deep_clause = (
            f"; riêng nhóm yêu cầu trúng tiền tố sâu ≥ 25% (n = {fi(e3b_deep_cnt)}) ghi nhận TTFT "
            f"thực đo trung bình {ff(e3b_deep, 1)} ms so với {ff(e3b_cold, 1)} ms khi trượt hoàn toàn "
            f"(nhanh hơn {ff(spd_deep, 1)}×)"
        )
    lw_recs = [r for r in dig(gpu, "e2_layerwise", "records", default=[]) if isinstance(r, dict) and not r.get("oom")]
    # Distinguish noisy low-SNR GPU (prefill std comparable to D2H) vs high-SNR full overlap (std << D2H, e.g. A100 BF16)
    e2_low_snr = bool(lw_recs) and all(
        float(r.get("layerwise_overhead_raw_ms", 1.0)) <= 0.0
        and float(r.get("prefill_only_std_ms", 0.0)) >= 0.4 * max(0.1, float(r.get("serialized_overhead_ms", 0.0)))
        for r in lw_recs
    )
    e2_high_snr_full = bool(lw_recs) and (not e2_low_snr) and all(
        float(r.get("layerwise_overhead_raw_ms", 1.0)) <= 0.0 for r in lw_recs
    )
    lw_ref_list = [r for r in (abl.get("layerwise_vs_serialized") or []) if r.get("profile") == "fast25_reference"]
    lw_ref_128k = max((float(r.get("overhead_reduction_x", 0.0)) for r in lw_ref_list), default=None)
    if e2_low_snr:
        pf_stds = [float(r.get("prefill_only_std_ms", 0.0)) for r in lw_recs if r.get("prefill_only_std_ms") is not None]
        fl_ms = [float(r.get("single_layer_floor_ms", 0.0)) for r in lw_recs if r.get("single_layer_floor_ms") is not None]
        lw_ref_part = f", bổ sung bởi mô hình giải tích 8×A800 ở 128k đạt {ff(lw_ref_128k, 2)}× ≤ 80 lớp" if lw_ref_128k else ""
        lw_snr_clause = (
            f" (do thời gian prefill {dtype_short} lớn hơn nhiều so với truyền D2H nên chênh lệch thô ở "
            f"cả {len(lw_recs)} mốc ngữ cảnh nằm trong nhiễu < 1σ prefill {ff(min(pf_stds), 1)}–{ff(max(pf_stds), 1)} ms "
            f"và được chặn bởi cận dưới xả lớp cuối T_{{xfer}}/{n_layers} = {ff(min(fl_ms), 2)}–{ff(max(fl_ms), 2)} ms{lw_ref_part})"
        )
    elif e2_high_snr_full:
        pf_stds = [float(r.get("prefill_only_std_ms", 0.0)) for r in lw_recs if r.get("prefill_only_std_ms") is not None]
        ser_ovs = [float(r.get("serialized_overhead_ms", 0.0)) for r in lw_recs if r.get("serialized_overhead_ms") is not None]
        fl_ms = [float(r.get("single_layer_floor_ms", 0.0)) for r in lw_recs if r.get("single_layer_floor_ms") is not None]
        ratios_lw = [float(r.get("overhead_reduction_ratio", 0.0)) for r in lw_recs if r.get("overhead_reduction_ratio") is not None]
        lw_snr_clause = (
            f" (đạt {ff(min(ratios_lw), 2)}×–{ff(max(ratios_lw), 2)}× với tín hiệu SNR cao: độ lệch chuẩn prefill "
            f"chỉ {ff(min(pf_stds), 2)}–{ff(max(pf_stds), 2)} ms so với phụ phí tuần tự {ff(min(ser_ovs), 1)}–{ff(max(ser_ovs), 1)} ms, "
            f"chặn bởi lượt xả lớp cuối {ff(min(fl_ms), 2)}–{ff(max(fl_ms), 2)} ms)"
        )
    else:
        lw_snr_clause = ""

    dec_mape = fp.get("decode_mape_pct")
    dec_b1 = fp.get("decode_b1_ms")
    dec_bmax_bs = fp.get("decode_bmax_bs")
    dec_bmax_ms = fp.get("decode_bmax_ms")
    dec_bmax_tps = fp.get("decode_bmax_tok_s")
    if dec_mape is not None and dec_b1 is not None and dec_bmax_ms is not None and dec_bmax_bs:
        dec_fit_clause = (
            f"MAPE = {ff(dec_mape, 2)}% (R² = {ff(fp.get('decode_r2'), 4)}, vì độ trễ decode giới hạn "
            f"băng thông bộ nhớ gần như phẳng từ {ff(dec_b1, 2)} ms ở B = 1 tới {ff(dec_bmax_ms, 2)} ms / "
            f"{fi(dec_bmax_tps)} tok/s ở B = {int(dec_bmax_bs)}, đúng hiện tượng Hình 2 [1])"
        )
    else:
        dec_fit_clause = f"R² = {ff(fp.get('decode_r2'), 4)}"

    chunked_tbt = fp.get("chunked_tbt_p99_ms")
    e3_chunk_note = (
        f" (chế độ chia đoạn 512 token đạt {ff(chunked_tbt, 1)} ms, giảm tải đáng kể so với ghép chung nhưng vẫn gấp {ff(float(chunked_tbt)/max(0.1, float(disagg_tbt)), 2)}× phân tách)"
        if (chunked_tbt and disagg_tbt)
        else ""
    )
    doc.p(
        f"Bảng 3 tổng hợp bộ tham số đo thực tế trên {gpu_name} đối với `{primary_model}` "
        f"({dtype_short}). Hồi quy bậc hai cho pha prefill (Công thức 2) đạt R² = "
        f"{ff(fp.get('prefill_r2'), 4)}; hồi quy tuyến tính cho pha decode (Công thức 6) đạt "
        f"{dec_fit_clause}. Băng thông sao chép KVCache qua bộ nhớ ghim đạt {ff(h2d_pin, 2)} GB/s "
        f"(H2D) và {ff(d2h_pin, 2)} GB/s (D2H), cao hơn {ff(pin_ratio, 2)}× so với bộ nhớ phân trang "
        f"({ff(h2d_pag, 2)} GB/s H2D). Cơ chế chồng lấp theo lớp trên luồng CUDA riêng ghi nhận tỷ lệ "
        f"giảm phụ phí cực đại {ff(lw_ratio, 2)}× (tuân thủ chặn Amdahl L_{{layer}} = {n_layers}×)"
        f"{lw_snr_clause}. Tại thí nghiệm nhiễu TBT (E3), độ trễ phân vị P99 "
        f"{fmt_transition_vi(disagg_tbt, coupled_tbt, unit='ms', dec=1)} khi chuyển từ chế độ phân tách "
        f"sang chế độ ghép chung{e3_chunk_note}. Trên tập phát lại tuần tự 100 yêu cầu thực từ "
        f"`conversation_trace.jsonl` (E3b), bộ mô phỏng hiệu chuẩn đạt MAPE = "
        f"{ff(cal_mape, 2)}% và R² = {ff(cal_r2, 4)}{e3b_extra}{e3b_deep_clause} (Hình 1)."
    )

    dec_t3_unit = (
        f"ms/tok · MAPE = {ff(dec_mape, 2)}%, R² = {ff(fp.get('decode_r2'), 4)} ({cache_type})"
        if dec_mape is not None
        else f"ms/tok · R² = {ff(fp.get('decode_r2'), 4)} ({cache_type})"
    )
    doc.table(
        caption=f"Tham số vi chuẩn thực đo trên {gpu_name} và kết quả hiệu chuẩn Tầng 1 ({primary_short}, {dtype_short})",
        headers=["Chỉ tiêu vi chuẩn (E1–E3b)", "Giá trị thực đo", "Đơn vị / Điều kiện đo"],
        rows=[
            [
                "Hệ số hồi quy Prefill (α / β / γ)",
                f"{fsci_vi(fp.get('prefill_alpha'), 2)} / {ff(fp.get('prefill_beta'), 4)} / {ff(fp.get('prefill_gamma'), 2)}",
                f"ms · R² = {ff(fp.get('prefill_r2'), 4)}, MAPE = {ff(fp.get('prefill_mape_pct'), 2)}%",
            ],
            [
                "Hệ số hồi quy Decode (d_{0} / d_{b} / d_{bl})",
                f"{ff(fp.get('decode_d0_ms'), 2)} / {ff(fp.get('decode_db_ms'), 3)} / {fsci_vi(fp.get('decode_dbl_ms'), 2)}",
                dec_t3_unit,
            ],
            [
                "Băng thông KV ghim (Pinned H2D / D2H)",
                f"{ff(h2d_pin, 2)} / {ff(d2h_pin, 2)}",
                f"GB/s (phân trang: {ff(h2d_pag, 2)} / {ff(d2h_pag, 2)} GB/s; {ff(pin_ratio, 2)}×)",
            ],
            [
                "Giảm phụ phí chồng lấp theo lớp (E2)",
                f"{ff(lw_ratio, 2)}×",
                f"ε_{{pipe}} = {ff(fp.get('layer_overlap_overhead_ms'), 2)} ms (chặn L_{{layer}} = {n_layers}×)",
            ],
            [
                "Tỷ số TTFT ở mức trúng tiền tố 90%",
                f"{ff(fp.get('prefix_hit_90_ttft_speedup'), 2)}×",
                f"Tái sử dụng {cache_type} trực tiếp trên VRAM",
            ],
            [
                "Phân vị TBT P99: Ghép chung vs Phân tách (E3)",
                f"{ff(coupled_tbt, 1)} ms vs {ff(disagg_tbt, 1)} ms",
                f"Chunked-512: {ff(chunked_tbt, 1)} ms" if chunked_tbt else "Lô decode có/không chèn pha prefill trên cùng GPU",
            ],
            [
                "Hiệu chuẩn phát lại dấu vết thực (E3b)",
                f"MAPE = {ff(cal_mape, 2)}% · R² = {ff(cal_r2, 4)}",
                f"100 yêu cầu tuần tự; P95 = {ff(cal_p95, 2)}%, Max = {ff(cal_max, 2)}%",
            ],
        ],
        widths_cm=[6.1, 4.4, 5.0],
        font_size=9.2,
        col_alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
        pad_tb=34,
        keep_together_rows=True,
    )

    doc.figure(
        fig_dir / "fig1_gpu_profiling.png",
        f"Kết quả vi chuẩn GPU thực trên {gpu_name} ({primary_short}, {dtype_short}, E1–E3): "
        "bất đối xứng prefill–decode, băng thông KVCache ghim/chồng lấp theo lớp và phân vị TBT P99.",
        width_cm=15.3,
        max_height_cm=8.8,
    )

    doc.h2("3.2. Kết quả trên dấu vết thực FAST '25: Cache, Lập lịch và Đầu–cuối (E4–E6)")
    lru_inf = dig(e4_tool, "LRU", "inf")
    lru_30k = dig(e4_tool, "LRU", "30000")
    lru_10k = dig(e4_tool, "LRU", "10000")
    lru_5859 = dig(e4_tool, "LRU", "5859")
    lru_1k = dig(e4_tool, "LRU", "1000")
    lfu_30k = dig(e4_tool, "LFU", "30000")
    la_30k = dig(e4_tool, "LengthAware", "30000")
    cap_3m_blk = e4_conv.get("cap_3m_blocks") or e4_tool.get("cap_3m_blocks")
    cap_3m_label = "5.859 khối (3,00 triệu token)" if cap_3m_blk == 5859 else "10.000 khối (5,12 triệu token)"

    # Sign-aware E4 comparison
    if lru_30k is not None and lfu_30k is not None:
        diff_30k_pp = (float(lru_30k) - float(lfu_30k)) * 100.0
        if abs(diff_30k_pp) < 0.05:
            lru_vs_lfu_str = f"tương đương LFU ({fpct(lfu_30k, 1)})"
        elif diff_30k_pp > 0:
            lru_vs_lfu_str = f"cao hơn LFU {ff(diff_30k_pp, 1)} điểm phần trăm ({fpct(lfu_30k, 1)})"
        else:
            lru_vs_lfu_str = f"thấp hơn LFU {ff(abs(diff_30k_pp), 1)} điểm phần trăm ({fpct(lfu_30k, 1)})"
    else:
        lru_vs_lfu_str = f"so với LFU ({fpct(lfu_30k, 1)})"

    e4_5859_part = f", {fpct(lru_5859, 1)} (5.859 khối)" if lru_5859 is not None else ""
    doc.p(
        f"**Thí nghiệm E4 (Chính sách đẩy khối KVCache — đối chiếu Bảng 1 [1]):** Hình 2 trình bày "
        f"tỷ lệ trúng tiền tố theo dung lượng hồ cache trên hai dấu vết thực. Trên `toolagent_trace`, "
        f"LRU ghi nhận {fpct(lru_inf, 1)} (vô hạn), {fpct(lru_30k, 1)} (30k khối), {fpct(lru_10k, 1)} "
        f"(10k khối){e4_5859_part} và {fpct(lru_1k, 1)} (1k khối); tại mốc 30k khối, LRU đạt mức "
        f"{lru_vs_lfu_str} và LengthAwareCache đạt {fpct(la_30k, 1)}. Sai số tuyệt đối trung bình "
        f"(MAE) so với Bảng 1 gốc đạt {ff(lru_mae_pp, 2)} đ% (LRU), {ff(lfu_mae_pp, 2)} đ% (LFU) và "
        f"{ff(la_mae_pp, 2)} đ% (LengthAwareCache). Tại mốc dung lượng {cap_3m_label} trên "
        f"`conversation_trace`, tỷ lệ trúng tiền tố {fmt_transition_vi(float(e4_conv.get('local_3m') or 0)*100, float(e4_conv.get('global_3m') or 0)*100, unit='%', dec=1)} "
        f"khi chuyển từ hồ cục bộ sang hồ toàn cục."
    )
    doc.figure(
        fig_dir / "fig2_cache_eviction_table1.png",
        "Tỷ lệ trúng tiền tố KVCache theo dung lượng giữa LRU, LFU và LengthAwareCache trên hai dấu "
        "vết thực FAST '25, đối chiếu các điểm mốc Bảng 1 của bài báo gốc [1].",
        width_cm=15.3,
        max_height_cm=8.2,
    )

    # Sign-aware E5 prose (report ALL 3 panels: fast25_ref, gpu_calibrated, congested_pcie!)
    e5_cong = e5.get("congested_pcie", {})
    cong_bw = e5_cong.get("transfer_bw_gbps", 5.0)
    cong_kvc = dig(e5_cong, "kvcache_centric", "mean_ttft_s")
    cong_adp = dig(e5_cong, "kvcache_adaptive", "mean_ttft_s")
    cong_p = dig(e5_cong, "kvcache_adaptive", "wilcoxon_p")
    gpu_adp_p = dig(e5_gpu, "kvcache_adaptive", "wilcoxon_p")
    gpu_adp_delta = (
        (float(adp_ttft_gpu) - float(kvc_ttft_gpu)) / max(1e-6, float(kvc_ttft_gpu)) * 100.0
        if (kvc_ttft_gpu is not None and adp_ttft_gpu is not None)
        else None
    )
    cong_adp_delta = (
        (float(cong_adp) - float(cong_kvc)) / max(1e-6, float(cong_kvc)) * 100.0
        if (cong_kvc is not None and cong_adp is not None)
        else None
    )
    adp_e5_clause = (
        f"Biến thể `KVCache-Adaptive` (Công thức A.2) ghi nhận TTFT trung bình {ff(adp_ttft_ref, 2)} s "
        f"({sign_phrase(adp_delta_ref_pct, dec=2)} so với `KVCache-centric`, {fmt_p_vi(adp_p_ref)})."
    )
    e5_gpu_conv = e5.get("gpu_calibrated_conv", {})
    gconv_kvc = dig(e5_gpu_conv, "kvcache_centric", "mean_ttft_s")
    gconv_adp = dig(e5_gpu_conv, "kvcache_adaptive", "mean_ttft_s")
    gconv_p = dig(e5_gpu_conv, "kvcache_adaptive", "wilcoxon_p")
    gconv_delta = (
        (float(gconv_adp) - float(gconv_kvc)) / max(1e-6, float(gconv_kvc)) * 100.0
        if (gconv_kvc is not None and gconv_adp is not None)
        else None
    )
    gconv_e5_clause = (
        f" Riêng trên `conversation_trace` (hồ sơ GPU), `KVCache-Adaptive` "
        f"{fmt_transition_vi(gconv_kvc, gconv_adp, unit='s', dec=2)} ({fdelta(gconv_delta, 2)}, {fmt_p_vi(gconv_p)})."
        if (gconv_kvc is not None and gconv_adp is not None and gconv_delta is not None and gconv_delta <= -0.5)
        else ""
    )
    cong_e5_clause = (
        f" Ở kịch bản liên kết tắc nghẽn PCIe ({ff(cong_bw, 0)} GB/s), `KVCache-Adaptive` "
        f"{fmt_transition_vi(cong_kvc, cong_adp, unit='s', dec=3)} so với `KVCache-centric` "
        f"({fdelta(cong_adp_delta, 2)}, {fmt_p_vi(cong_p)})."
        if (cong_kvc is not None and cong_adp is not None)
        else ""
    )
    doc.p(
        f"**Thí nghiệm E5 (Lập lịch Prefill — đối chiếu Hình 8 [1]):** Hình 3 thể hiện phân bố TTFT "
        f"của năm chiến lược lập lịch trên cụm 8P+8D (`toolagent_trace`). Với hồ sơ tham chiếu "
        f"FAST '25 (SLO = {ff(slo_ref_s, 0)} s), TTFT trung bình lần lượt đạt "
        f"{ff(dig(e5_ref,'random','mean_ttft_s'), 2)} s (Ngẫu nhiên), "
        f"{ff(dig(e5_ref,'load_balancing','mean_ttft_s'), 2)} s (Cân bằng tải), "
        f"{ff(dig(e5_ref,'cache_aware','mean_ttft_s'), 2)} s (Cache-aware) và "
        f"{ff(kvc_ttft_ref, 2)} s (KVCache-centric, tỷ lệ đạt SLO "
        f"{ff(dig(e5_ref,'kvcache_centric','slo_pct'), 1)}%). {adp_e5_clause} Trên hồ sơ hiệu chuẩn "
        f"GPU (SLO = {ff(slo_gpu_s, 0)} s), thứ tự phân hạng giữ nguyên từ "
        f"{ff(dig(e5_gpu,'random','mean_ttft_s'), 2)} s xuống {ff(kvc_ttft_gpu, 2)} s "
        f"(`KVCache-centric`) và {ff(adp_ttft_gpu, 2)} s (`KVCache-Adaptive`)."
        f"{gconv_e5_clause}{cong_e5_clause}"
    )
    doc.figure(
        fig_dir / "fig3_scheduling_fig8.png",
        "Phân bố TTFT của năm chiến lược lập lịch prefill trên cụm 8P+8D (toolagent_trace) ở ba "
        "kịch bản (tham chiếu FAST '25, hiệu chuẩn GPU và liên kết nghẽn PCIe), đối chiếu mốc Hình 8 [1].",
        width_cm=15.3,
        max_height_cm=8.2,
    )

    # Objective E6 prose (fix "cả hai hệ" -> exact values for all 3 systems!)
    vc_ttft = dig(e6c, "vllm_coupled", "ttft_slo_pct")
    vch_ttft = dig(e6c, "vllm_chunked", "ttft_slo_pct")
    mc_ttft = dig(e6c, "mooncake_disagg", "ttft_slo_pct")
    vc_tbt = dig(e6c, "vllm_coupled", "tbt_slo_pct")
    vch_tbt = dig(e6c, "vllm_chunked", "tbt_slo_pct")
    mc_tbt = dig(e6c, "mooncake_disagg", "tbt_slo_pct")
    e6c_gpu = e6.get("e6c_gpu_calibrated", {})
    e6c_gpu_clause = ""
    if e6c_gpu and e6c_gpu.get("goodput_gain_vs_vllm_pct") is not None:
        e6c_gpu_clause = (
            f" Trên hồ sơ hiệu chuẩn GPU, thứ tự bảo toàn chặt với TBT SLO đạt "
            f"{ff(dig(e6c_gpu,'vllm_coupled','tbt_slo_pct'), 1)}% < "
            f"{ff(dig(e6c_gpu,'vllm_chunked','tbt_slo_pct'), 1)}% < "
            f"{ff(dig(e6c_gpu,'mooncake_disagg','tbt_slo_pct'), 1)}% và Goodput tăng "
            f"{fdelta(e6c_gpu.get('goodput_gain_vs_vllm_pct'), 1)} so với `vLLM-Coupled` "
            f"({fdelta(e6c_gpu.get('goodput_gain_vs_chunked_pct'), 1)} so với `vLLM-Chunked`, p < 0,001)."
        )
    doc.p(
        f"**Thí nghiệm E6 (Đánh giá đầu–cuối E2E — đối chiếu Hình 11–13 [1]):** Hình 4 tổng hợp ba "
        f"kịch bản đầu–cuối. Trên cụm 4 nút (E6a, {n_seeds_synth} hạt giống Poisson), cấu hình 3P+1D "
        f"thay đổi thông lượng đạt chuẩn ở mức {fdelta(e6.get('e6a_arxiv_gain_pct'), 1)} trên ArXiv "
        f"và {fdelta(e6.get('e6a_leval_gain_pct'), 1)} trên L-Eval so với vLLM ghép chung. Trên dải "
        f"ngữ cảnh dài 16k–128k (E6b), mức chênh lệch thông lượng đạt chuẩn của Mooncake trải từ "
        f"{fdelta(e6.get('e6b_long_ctx_min_gain_pct'), 0)} đến "
        f"{fdelta(e6.get('e6b_long_ctx_max_gain_pct'), 0)}. Trên dấu vết thực 20 nút (E6c, 10P+10D "
        f"so với vLLM-20M), tỷ lệ đạt TTFT SLO lần lượt là {ff(vc_ttft, 1)}% (`vLLM-Coupled`), "
        f"{ff(vch_ttft, 1)}% (`vLLM-Chunked`) và {ff(mc_ttft, 1)}% (`Mooncake-Full`), trong khi tỷ "
        f"lệ đạt TBT SLO tương ứng là {ff(vc_tbt, 1)}%, {ff(vch_tbt, 1)}% và {ff(mc_tbt, 1)}%. "
        f"Năng lực phục vụ đạt chuẩn của `Mooncake-Full` chênh lệch {fdelta(gain_real, 1)} so với "
        f"`vLLM-Coupled` và {fdelta(gain_chunked, 1)} so với `vLLM-Chunked`.{e6c_gpu_clause}"
    )
    doc.figure(
        fig_dir / "fig4_e2e_goodput_figs11_13.png",
        "Đánh giá đầu–cuối E6: thông lượng ArXiv/L-Eval (4 nút), độ lợi ngữ cảnh dài 16k–128k, và "
        "CDF của TTFT/TBT trên dấu vết thực 20 nút (10P+10D vs vLLM-20M).",
        width_cm=15.3,
        max_height_cm=8.8,
    )

    doc.h2("3.3. Kiểm soát quá tải (E7) và khảo sát cắt bỏ (Ablation)")
    e7_gpu = e7.get("gpu_calibrated_2x", {})
    e7_15 = e7.get("overload_15x", {})
    e7_pred_rej_clause = fmt_transition_vi(r_none, r_pred, unit="yêu cầu", is_int=True)
    e7_waste_clause = fmt_transition_vi(w_none, w_pred, unit="GPU-giây", dec=1)
    e7_osc_clause = fmt_transition_vi(osc_naive, osc_pred, unit="", dec=4)
    e7_gpu_clause = ""
    if e7_gpu and dig(e7_gpu, "none", "rejected") is not None:
        g_np = e7_gpu.get("n_prefill")
        g_nd = e7_gpu.get("n_decode")
        g_cfg = f"{g_np}P+{g_nd}D" if (g_np and g_nd) else "hiệu chuẩn GPU"
        g_rn = dig(e7_gpu, "none", "rejected")
        g_rna = dig(e7_gpu, "naive_er", "rejected")
        g_rp = dig(e7_gpu, "predictive_er", "rejected")
        g_red = e7_gpu.get("rej_reduction_vs_none_pct")
        g_sav = e7_gpu.get("wasted_prefill_saved_pct")
        g_gp = dig(e7_gpu, "predictive_er", "goodput_rps")
        g_osc_na = dig(e7_gpu, "naive_er", "oscillation_std")
        g_osc_pr = dig(e7_gpu, "predictive_er", "oscillation_std")
        e7_gpu_clause = (
            f" Trên hồ sơ hiệu chuẩn GPU ({g_cfg}, quá tải 2×), số từ chối biến thiên từ {fi(g_rn)} "
            f"(cơ sở) sang {fi(g_rna)} (`Naive-ER`) và {fi(g_rp)} (`Predictive-ER`, {fdelta(g_red, 2)}), "
            f"tiết kiệm {ff(g_sav, 2)}% công prefill lãng phí với Goodput đạt {ff(g_gp, 2)} req/s "
            f"và σ(D) {fmt_transition_vi(g_osc_na, g_osc_pr, unit='', dec=4)}."
        )
    doc.p(
        f"**Thí nghiệm E7 (Từ chối sớm dự đoán — đối chiếu Bảng 3 và Hình 9 [1]):** Dưới lưu lượng "
        f"quá tải 2× trên cụm 8P+8D (`toolagent_trace`, cửa sổ quan sát {ff(e7_win_min, 0)} phút, "
        f"Hình 5), hệ cơ sở không từ chối sớm loại bỏ {fi(r_none)} yêu cầu với công prefill lãng phí "
        f"{ff(w_none, 1)} GPU-giây và năng lực đạt chuẩn {ff(dig(e7_ov,'none','goodput_rps'), 2)} "
        f"req/s. Chính sách `Naive-ER` ghi nhận {fi(r_naive)} yêu cầu bị từ chối, công lãng phí "
        f"{ff(w_naive, 1)} GPU-giây và độ lệch chuẩn tải cụm Decode σ(D) bằng {ff(osc_naive, 4)}. "
        f"Chính sách `Predictive-ER` (Công thức 7) làm số yêu cầu bị từ chối {e7_pred_rej_clause} "
        f"({fdelta(er_red, 2)} so với cơ sở; {fdelta(er_red_naive, 2)} so với `Naive-ER`), công "
        f"prefill lãng phí {e7_waste_clause}, độ lệch chuẩn tải Decode σ(D) {e7_osc_clause} và "
        f"năng lực phục vụ đạt {ff(dig(e7_ov,'predictive_er','goodput_rps'), 2)} req/s.{e7_gpu_clause}"
    )
    doc.figure(
        fig_dir / "fig5_early_rejection_fig9.png",
        f"Kết quả Từ chối sớm dự đoán dưới quá tải 2× (E7): số yêu cầu bị từ chối, công GPU prefill "
        f"lãng phí và diễn biến tải cụm Prefill/Decode trong cửa sổ {ff(e7_win_min, 0)} phút.",
        width_cm=15.3,
        max_height_cm=8.8,
    )

    # Dynamic ablation summary (best P:D config & honest full bandwidth trajectory)
    pd_list = abl.get("pd_ratio", [])
    best_pd = max(pd_list, key=lambda r: float(r.get("goodput_rps", 0.0)), default={})
    bw_list = abl.get("bandwidth_gbps", [])
    bw_min_pt = bw_list[0] if bw_list else {}
    bw_max_pt = bw_list[-1] if bw_list else {}
    bw_mid_pt = next((r for r in bw_list if abs(float(r.get("bw_gbps", 0)) - 12.5) < 0.2), None)
    bw_knee_pt = next((r for r in bw_list if abs(float(r.get("bw_gbps", 0)) - 25.0) < 0.2), None)
    bw_mid_str = ""
    if bw_mid_pt and bw_knee_pt:
        bw_mid_str = (
            f" (rơi mạnh qua mốc ngưỡng 5,86 GB/s xuống {ff(bw_mid_pt.get('ttft_mean_s'), 2)} s ở 12,5 GB/s "
            f"và {ff(bw_knee_pt.get('ttft_mean_s'), 2)} s ở 25 GB/s)"
        )
    doc.p(
        f"**Khảo sát cắt bỏ (Ablation):** Hình 6 trình bày ảnh hưởng của tỷ lệ nút P:D trên 8 nút "
        f"(1P+7D tới 7P+1D), băng thông liên kết ({ff(bw_min_pt.get('bw_gbps', 1.0), 1)} tới "
        f"{ff(bw_max_pt.get('bw_gbps', 190.0), 0)} GB/s) và đồ thị hiệu chuẩn TTFT (E3b). Cấu hình "
        f"đạt năng lực phục vụ cực đại trên dấu vết `toolagent` là **{best_pd.get('config', '4P+4D')}** "
        f"({ff(best_pd.get('goodput_rps'), 2)} req/s), trong khi 1P+7D bị giới hạn ở pha prefill và "
        f"7P+1D bị giới hạn ở pha decode. Khi băng thông liên kết tăng từ "
        f"{ff(bw_min_pt.get('bw_gbps', 1.0), 1)} GB/s lên {ff(bw_max_pt.get('bw_gbps', 190.0), 0)} "
        f"GB/s, TTFT trung bình {fmt_transition_vi(bw_min_pt.get('ttft_mean_s'), bw_max_pt.get('ttft_mean_s'), unit='s', dec=2)}"
        f"{bw_mid_str}, còn năng lực phục vụ {fmt_transition_vi(bw_min_pt.get('goodput_rps'), bw_max_pt.get('goodput_rps'), unit='req/s', dec=2)}, "
        f"tiến tới vùng bão hòa từ mốc 25–50 GB/s (số liệu chi tiết tại Bảng B.3 và Bảng B.4)."
    )
    doc.figure(
        fig_dir / "fig6_ablations_sensitivity.png",
        "Khảo sát cắt bỏ: độ nhạy tỷ lệ P:D, đường cong băng thông liên kết qua điểm ngưỡng Công "
        "thức (3) và tương quan hiệu chuẩn TTFT giữa mô phỏng với đo đạc GPU thực (E3b).",
        width_cm=15.3,
        max_height_cm=7.8,
    )

    doc.h2("3.4. Đối chiếu trực tiếp kết quả tái lập với bài báo gốc Mooncake")
    doc.p(
        "Bảng 4 tổng hợp định lượng toàn bộ bảy thực nghiệm (E1–E7) giữa công bố gốc [1, 6] và kết "
        "quả tái lập của Nhóm 09 kèm chênh lệch số học làm cơ sở cho phân tích nguyên nhân ở Mục 4."
    )

    table4_rows = [
        [
            r.get("exp", ""),
            r.get("paper_ref", ""),
            r.get("paper_val", ""),
            r.get("repro_val", ""),
            r.get("delta", ""),
        ]
        for r in comp_rows
    ]
    doc.table(
        caption="Đối chiếu định lượng giữa kết quả công bố của Mooncake [1, 6] và kết quả tái lập của Nhóm 09",
        headers=["Thực nghiệm", "Nguồn gốc", "Bài báo gốc [1, 6]", "Tái lập (Nhóm 09)", "Sai khác (Δ)"],
        rows=table4_rows,
        widths_cm=[2.6, 2.2, 3.6, 4.3, 2.8],
        font_size=8.7,
        col_alignments=[WD_ALIGN_PARAGRAPH.LEFT] * 5,
        pad_tb=22,
    )

    # -----------------------------------------------------------------
    # 4. THẢO LUẬN VÀ KẾT LUẬN (Discussion & Conclusion)
    # -----------------------------------------------------------------
    doc.h1("4. THẢO LUẬN VÀ KẾT LUẬN")

    doc.h2("4.1. Lý giải định lượng nguyên nhân tương đồng và sai khác so với bài báo gốc")
    # Dynamic summary of actual gaps (NEVER hardcoded "< 0.5 pp" or "< 3.5%"!)
    e5_gap_str = (
        f"{fdelta((float(kvc_ttft_ref) - 6.26) / 6.26 * 100.0, 1)}"
        if kvc_ttft_ref is not None
        else "—"
    )
    e6_gap_str = (
        f"{fdelta(float(gain_real) - 75.0, 1, ' đ%')}"
        if gain_real is not None
        else "—"
    )
    e7_gap_str = (
        f"{fdelta(float(er_red) - (-14.20), 2, ' đ%')}"
        if er_red is not None
        else "—"
    )
    kv_scale_ratio = 320.0 / max(1.0, kv_kib)

    # Conditional E2 bullet so prose NEVER contradicts measured lw_ratio vs 8.6x (and discloses S2-C5 low-SNR cleanly)
    if lw_ratio is not None and float(lw_ratio) < 8.6:
        e2_reason = (
            f"Ở E2, bài báo gốc giảm phụ phí tới 8,60× tại 128k trên mạng RDMA tốc độ cao, trong "
            f"khi đo đạc trên {gpu_name} đạt {ff(lw_ratio, 2)}×. Theo Công thức (4), khi băng thông "
            f"PCIe ({ff(h2d_pin, 1)}/{ff(d2h_pin, 1)} GB/s) thấp hơn RDMA 4–8 lần và độ dài ngữ cảnh "
            f"bị giới hạn bởi VRAM GPU đơn, thành phần T_{{xfer}} cùng lượt xả lớp cuối "
            f"T_{{xfer}}/L_{{layer}} chiếm tỷ trọng lớn hơn, đặt trần cho hệ số giảm phụ phí."
        )
    else:
        snr_disc = (
            " Trên phần cứng đo thực tế, do thời gian prefill vượt trội so với truyền D2H nên độ chênh "
            "thô chồng lấp nằm trong vùng nhiễu nền < 1σ và được xác thực chéo bằng đường cong giải tích "
            f"8×A800 ở 128k ({ff(lw_ref_128k, 2)}× ≤ 80 lớp)."
            if (e2_low_snr and lw_ref_128k)
            else ""
        )
        e2_reason = (
            f"Ở E2, bài báo gốc đạt 8,60× tại 128k trên cụm 8×A800/RDMA (L_{{layer}} = 80), trong "
            f"khi đo đạc trên {gpu_name} ({primary_short}, L_{{layer}} = {n_layers}) ghi nhận "
            f"{ff(lw_ratio, 2)}× (với tỷ lệ tăng tốc bộ nhớ ghim {ff(pin_ratio, 2)}×). Theo Công thức (4), "
            f"hệ số giảm phụ phí luôn bị chặn chặt bởi định luật Amdahl ở mức không vượt quá L_{{layer}} = {n_layers}×.{snr_disc} "
            "Trong khảo sát băng thông (Bảng B.4), TTFT giảm đột ngột ngay khi băng thông vượt ngưỡng "
            "Công thức (3) (5,86 GB/s trên 8×A800; 1,10 GB/s trên A100-40GB) rồi bão hòa khi nút cổ chai "
            "chuyển sang năng lực tính toán và nhịp xả của cụm Decode."
        )

    doc.p(
        f"Bảng 4 cho thấy các xu hướng kiến trúc chủ đạo của Mooncake được tái hiện nhất quán, với "
        f"sai số thực nghiệm tại Bảng 1 (E4) ở mức MAE = {ff(lru_mae_pp, 2)} đ% (LRU), và độ lệch so "
        f"với mốc `2407.00079v5` lần lượt là {e5_gap_str} (E5 TTFT KVCache-centric), {e6_gap_str} "
        f"(E6c năng lực phục vụ) và {e7_gap_str} (E7 tỷ lệ thay đổi từ chối). Các sai khác định lượng "
        f"giữa hệ thống tái lập và cụm sản xuất Kimi bắt nguồn từ năm nguyên nhân có thể định lượng:"
    )
    doc.bullet(
        f"**(1) Quy mô mô hình và hệ số SwiGLU ({primary_short} so với 70B):** Chiều ẩn d = "
        f"{fi(hidden_d)} nhỏ hơn 8.192 làm dung lượng KVCache mỗi token chỉ bằng {ff(kv_kib, 1)} KiB "
        f"so với 320 KB của LLaMA3-70B (nhỏ hơn {ff(kv_scale_ratio, 1)}×), kéo giảm mạnh thời gian "
        f"prefill tuyệt đối ở Tầng 1. Đồng thời, kiến trúc SwiGLU của `{primary_short}` có hệ số "
        f"FLOP tuyến tính thực c_{{2}} = {ff(flops_b, 2)} (thay vì xấp xỉ c_{{2}} = 22 trong [6]). "
        f"Bảng A.1 kiểm chứng bằng Công thức (3) rằng ngay cả ở năng lực tính toán đỉnh, ngưỡng "
        f"B_{{min}} vẫn thấp hơn rõ rệt so với băng thông PCIe ghim đo được ({ff(h2d_pin, 1)} GB/s), "
        f"lý giải vì sao tải lại KVCache từ CPU-DRAM vẫn lợi hơn tính toán lại."
    )
    doc.bullet(f"**(2) Băng thông liên kết (PCIe ghim so với RDMA 87–190 GB/s):** {e2_reason}")
    e3b_sdpa_note = ""
    if cal_mape is not None and float(cal_mape) > 12.0 and e3b_deep and e3b_cold:
        e3b_sdpa_note = (
            f" Ngoài ra, trên tập phát lại tuần tự E3b (MAPE = {ff(cal_mape, 2)}%), nhóm trúng sâu "
            f"(≥ 25%) giảm TTFT thực đo từ {ff(e3b_cold, 1)} ms xuống {ff(e3b_deep, 1)} ms, trong khi "
            "các yêu cầu chỉ trúng một khối nông (512 token) chịu phụ phí nhánh fallback mặt nạ 4D "
            "của HuggingFace SDPA khiến sai số đơn lẻ tập trung ở vùng trúng nông."
        )
    doc.bullet(
        "**(3) Hạt nhân chú ý và bộ nhớ đệm (`PyTorch SDPA` so với vLLM 2024):** PyTorch hiện đại "
        "tích hợp FlashAttention-2 [10] tối ưu hóa truy cập SRAM ở chuỗi dài, khiến độ dốc tăng bậc "
        "hai của prefill tại E1 nhẹ hơn so với kết quả LLaMA2-70B năm 2024 trong [1]. Ngược lại, "
        f"ở pha decode Tầng 1, `{cache_type}` sao chép nối tensor mỗi bước thay vì cấp phát theo "
        f"trang O(1) như PagedAttention [2], làm hệ số d_{{bl}} phản ánh cận trên bảo thủ hơn.{e3b_sdpa_note}"
    )
    e7_ref_sav = e7_ov.get("wasted_prefill_saved_pct")
    e7_gpu_sav = e7_gpu.get("wasted_prefill_saved_pct") if e7_gpu else None
    e7_gpu_cfg = (
        f"{e7_gpu.get('n_prefill')}P+{e7_gpu.get('n_decode')}D"
        if (e7_gpu and e7_gpu.get("n_prefill") and e7_gpu.get("n_decode"))
        else "hiệu chuẩn GPU"
    )
    e7_disc_detail = (
        f"quá tải 2× trên cả `8P+8D` (giảm {ff(e7_ref_sav, 1)}% lãng phí) và hồ sơ hiệu chuẩn GPU `{e7_gpu_cfg}` "
        f"(dự phóng đồng thời ngưỡng VRAM Công thức 6 giúp giảm {ff(e7_gpu_sav, 1)}% lãng phí và đạt số từ chối thấp nhất, "
        f"vượt `Naive-ER` bị quá tải VRAM cục bộ)"
        if (e7_ref_sav is not None and e7_gpu_sav is not None)
        else "quá tải 2× trên cụm 8P+8D"
    )
    doc.bullet(
        "**(4) Mô phỏng sự kiện rời rạc hiệu chuẩn so với cụm vật lý 16–20×8 GPU:** Bộ mô phỏng "
        f"tái hiện nhất quán hành vi hàng đợi, va chạm cache và dao động tải cụm Decode σ(D) (MAPE = "
        f"{ff(cal_mape, 2)}%, R² = {ff(cal_r2, 4)}), song không chứa nhiễu tầng hệ điều hành hay "
        "tranh chấp chuyển mạch RDMA nên đuôi P99 trong E5/E6c gọn hơn cụm vật lý [1]. Ở E6a/E6b, "
        "độ lợi Goodput so với `vLLM-Coupled` lớn hơn mốc tiền in do ràng buộc TBT SLO nghiêm ngặt "
        "làm hệ ghép chung suy giảm mạnh khi ngữ cảnh dài, trong khi `vLLM-Chunked` đạt mức trung "
        "gian nhờ chia nhỏ prefill nhưng vẫn chịu giới hạn ghép chung khi ngữ cảnh kéo dài. Ở E7, "
        f"`Predictive-ER` phát huy rõ khi cụm Decode bão hòa nặng ({e7_disc_detail}); chỉ ở quá tải "
        "nhẹ (1,5×) độ bảo thủ của dự phóng tải tương lai mới làm tăng nhẹ tỷ lệ từ chối sớm so với "
        "`Naive-ER` trong khi vẫn giảm mạnh công lãng phí."
    )
    doc.bullet(
        "**(5) Sai khác phiên bản bài báo gốc (2407.00079v5 so với FAST '25):** Ba dấu vết công khai "
        "[9] cố định kích thước khối B_{blk} = 512 token theo bản tiền in [1] (tạo tỷ lệ trúng vô "
        "hạn 55,25% trên `toolagent_trace`, khớp sát mốc 55% của Bảng 1 [1]), trong khi bản hội "
        "nghị FAST '25 [6] chuyển sang B_{blk} = 256 token giúp giảm phân mảnh khối đuôi và nâng tỷ "
        "lệ trúng lên gần 59%."
    )

    doc.h2("4.2. Đánh đổi hệ thống và hàm ý triển khai thực tiễn")
    # Honest, conditional evaluation of KVCache-Adaptive (include BOTH gpu_calibrated PCIe & congested_pcie!)
    e5_cong = e5.get("congested_pcie", {})
    cong_kvc = dig(e5_cong, "kvcache_centric", "mean_ttft_s")
    cong_adp = dig(e5_cong, "kvcache_adaptive", "mean_ttft_s")
    cong_p = dig(e5_cong, "kvcache_adaptive", "wilcoxon_p")
    gpu_adp_p = dig(e5_gpu, "kvcache_adaptive", "wilcoxon_p")
    if cong_kvc is not None and cong_adp is not None and float(cong_adp) < float(cong_kvc):
        gpu_win_txt = ""
        if kvc_ttft_gpu and adp_ttft_gpu:
            gpu_drop = (float(adp_ttft_gpu) - float(kvc_ttft_gpu)) / float(kvc_ttft_gpu) * 100.0
            if gpu_drop <= -0.1:
                gpu_win_txt = (
                    f" và trên hồ sơ hiệu chuẩn GPU ({ff(kvc_ttft_gpu, 2)} s xuống {ff(adp_ttft_gpu, 2)} s, "
                    f"{fdelta(gpu_drop, 1)}, {fmt_p_vi(gpu_adp_p)})"
                )
        if not gpu_win_txt and gconv_kvc and gconv_adp and gconv_delta is not None and gconv_delta <= -0.5:
            gpu_win_txt = (
                f" và trên `conversation_trace` hồ sơ GPU ({ff(gconv_kvc, 2)} s xuống {ff(gconv_adp, 2)} s, "
                f"{fdelta(gconv_delta, 2)}, {fmt_p_vi(gconv_p)})"
            )
        cong_clause = (
            f"trên chế độ liên kết tắc nghẽn PCIe {ff(cong_bw, 0)} GB/s ({ff(cong_kvc, 3)} s xuống "
            f"{ff(cong_adp, 3)} s, {fdelta(cong_adp_delta, 2)}, {fmt_p_vi(cong_p)} theo kiểm định "
            f"Wilcoxon ghép cặp){gpu_win_txt}, trong khi giữ tương đương ngưỡng cố định trên mạng "
            f"RDMA 87 GB/s ít nghẽn ({sign_phrase(adp_delta_ref_pct, dec=2)}, {fmt_p_vi(adp_p_ref)})."
        )
        adp_disc = f"Thứ hai, đối chiếu thực nghiệm biến thể `KVCache-Adaptive` (Công thức A.2) phân định rõ miền hiệu quả: quy tắc thích nghi giảm TTFT có ý nghĩa thống kê {cong_clause}"
    elif adp_delta_ref_pct is not None and adp_delta_ref_pct < -0.5 and (adp_p_ref is None or float(adp_p_ref) < 0.05):
        adp_disc = (
            f"Thứ hai, việc thay ngưỡng di chuyển cố định θ (chú thích 1 [1]) bằng quy tắc thích "
            f"nghi `KVCache-Adaptive` giúp {sign_phrase(adp_delta_ref_pct, dec=2)} TTFT trung bình "
            f"({fmt_p_vi(adp_p_ref)}) nhờ tự động nới ngưỡng di chuyển khi hàng đợi mạng phát tăng cao."
        )
    else:
        adp_disc = (
            "Thứ hai, đối chiếu thực nghiệm biến thể `KVCache-Adaptive` (Công thức A.2) cho thấy một "
            "phát hiện kỹ thuật đáng lưu ý: trên mạng RDMA 87–190 GB/s ít tắc nghẽn, thời gian truyền "
            "tiền tố nhỏ hơn nhiều khoảng cách giữa hai yêu cầu nên quy tắc thích nghi đạt kết quả "
            f"tương đương ngưỡng cố định ({sign_phrase(adp_delta_ref_pct, dec=2)}, {fmt_p_vi(adp_p_ref)}); "
            "lợi thế chống nghẽn của quy tắc thích nghi chỉ phát huy rõ khi liên kết rơi vào chế độ "
            "băng thông thấp (PCIe 10–25 GB/s) hoặc bùng phát điểm nóng chia sẻ tiền tố."
        )
    pin_speed_clause = (
        f"(nhanh hơn bộ nhớ phân trang {ff(pin_ratio, 2)}× trên bus đo thực tế)"
        if pin_ratio is not None
        else "(nhanh hơn bộ nhớ phân trang)"
    )
    doc.p(
        "Kết quả thực nghiệm rút ra hai hàm ý thiết kế trực tiếp cho hạ tầng phục vụ LLM quy mô vừa "
        "và nhỏ. Thứ nhất, với tải có mức chia sẻ tiền tố cao (tác nhân công cụ, RAG), **phân tách "
        "Prefill–Decode kết hợp hồ KVCache ghim trên CPU-DRAM vẫn khả thi ngay cả khi không có "
        "RDMA**, miễn là băng thông PCIe vượt ngưỡng B_{min} của Công thức (3) và bắt buộc sử dụng "
        f"bộ nhớ ghim bất đồng bộ {pin_speed_clause}. " + adp_disc
    )

    doc.h2("4.3. Hạn chế và các mối đe dọa tính hợp lệ")
    doc.p(
        "Nghiên cứu ghi nhận rõ ba giới hạn chính: "
        "(1) **Tính hợp lệ ngoại suy phần cứng (External validity)**: Tầng 1 đo trên một GPU đơn "
        f"({gpu_name}) kết nối CPU-DRAM qua PCIe chứ không chạy cụm RDMA đa máy chủ; mọi kết quả "
        f"cụm 4–20 nút ở Tầng 2 phụ thuộc bộ mô phỏng hiệu chuẩn (MAPE = {ff(cal_mape, 2)}%, P95 = "
        f"{ff(cal_p95, 2)}%); "
        f"(2) **Tính hợp lệ quy mô mô hình**: đo đạc thực tế dừng ở `{primary_short}` (TP = 1) nên "
        "chưa phản ánh phụ phí đồng bộ AllReduce của song song hóa tensor (TP = 8) hoặc đường ống "
        "(CPP) ở mô hình 70B [1, 6]; và "
        "(3) **Giới hạn dấu vết đầu vào**: ba tập dấu vết FAST '25 [9] kéo dài 1 giờ với mã băm "
        "khối cố định B_{blk} = 512 token (không kèm văn bản gốc do quyền riêng tư), nên phân tích "
        "kích thước khối tối ưu B_{blk}^{*} (Công thức A.3) mang tính mô hình giải tích."
    )

    doc.h2("4.4. Kết luận và hướng phát triển")
    doc.p(
        "Nghiên cứu đã thực hiện tái lập độc lập, hiệu chuẩn trực tiếp trên GPU CUDA thực và đối "
        "chiếu định lượng bảy nhóm thí nghiệm của kiến trúc Mooncake [1, 6] theo chuẩn IMRaD. Kết "
        "quả củng cố nguyên lý *đổi thêm lưu trữ lấy ít tính toán*: phân tách Prefill–Decode cô lập "
        "đuôi TBT trên cả đo đạc GPU thực và mô phỏng 20 nút, hồ KVCache toàn cục kết hợp lập lịch "
        "KVCache-centric cắt giảm mạnh TTFT, và Từ chối sớm dự đoán bảo vệ năng lực phục vụ đồng "
        "thời giảm công prefill lãng phí dưới quá tải 2×. Hướng mở rộng tiếp theo gồm triển khai "
        "thử nghiệm phân tách đa máy chủ thực với NCCL/RDMA, kết hợp lượng tử hóa KVCache độ rộng "
        "bit thấp (như lượng tử hóa bất đối xứng 2-bit KIVI [11]) nhằm hạ thêm ngưỡng băng thông "
        "Công thức (3), và tích hợp kiểm soát tắc nghẽn di chuyển trực tuyến."
    )

    # -----------------------------------------------------------------
    # TÀI LIỆU THAM KHẢO (11 Verified Citations, Split [7] Llama3 / [8] Qwen2.5)
    # -----------------------------------------------------------------
    refs = [
        "[1] R. Qin, Z. Li, W. He, M. Zhang, Y. Wu, W. Zheng, and X. Xu, \"Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving,\" arXiv:2407.00079v5, 2024.",
        "[2] W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica, \"Efficient Memory Management for Large Language Model Serving with PagedAttention,\" in Proc. 29th ACM Symp. Oper. Syst. Principles (SOSP '23), 2023, pp. 611–626, doi: 10.1145/3600006.3613165.",
        "[3] Y. Zhong, S. Liu, J. Chen, J. Hu, Y. Zhu, X. Liu, X. Jin, and H. Zhang, \"DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving,\" in Proc. 18th USENIX Symp. Oper. Syst. Des. Implement. (OSDI '24), 2024, pp. 193–210.",
        "[4] P. Patel, E. Choukse, C. Zhang, A. Shah, I. Goiri, S. Maleki, and R. Bianchini, \"Splitwise: Efficient Generative LLM Inference Using Phase Splitting,\" in Proc. 51st ACM/IEEE Int. Symp. Comput. Archit. (ISCA '24), 2024, pp. 118–132.",
        "[5] A. Agrawal, N. Kedia, A. Panwar, J. Mohan, N. Kwatra, B. S. Gulavani, A. Tumanov, and R. Ramjee, \"Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve,\" in Proc. 18th USENIX Symp. Oper. Syst. Des. Implement. (OSDI '24), 2024, pp. 117–134.",
        "[6] R. Qin, Z. Li, W. He, J. Cui, F. Ren, M. Zhang, Y. Wu, W. Zheng, and X. Xu, \"Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot,\" in Proc. 23rd USENIX Conf. File Storage Technol. (FAST '25), 2025, pp. 155–170 (Best Paper); ACM Trans. Storage, doi: 10.1145/3773772.",
        "[7] A. Grattafiori et al., \"The Llama 3 Herd of Models,\" arXiv:2407.21783, 2024.",
        "[8] Qwen Team, \"Qwen2.5 Technical Report,\" arXiv:2412.15115, 2024.",
        "[9] Moonshot AI (kvcache-ai), \"Mooncake Official Open-Source Repository & FAST '25 Public Traces,\" GitHub, 2025. [Online]. Available: https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release/traces",
        "[10] T. Dao, \"FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning,\" in Int. Conf. Learn. Represent. (ICLR '24), 2024.",
        "[11] Z. Liu, J. Yuan, H. Jin, S. Zhong, Z. Xu, V. Braverman, B. Chen, and X. Hu, \"KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache,\" in Proc. 41st Int. Conf. Mach. Learn. (ICML '24), 2024.",
    ]
    doc.add_references(refs)

    # =================================================================
    # APPENDIX (SINGLE CLEAN PAGE BREAK AT APPENDIX A; FLOWS COMPACTLY <= 20 PAGES)
    # =================================================================
    doc.h1("PHỤ LỤC A. DẪN XUẤT TOÁN HỌC MỞ RỘNG VÀ GIẢ MÃ THUẬT TOÁN", page_break_before=True)
    doc.p(
        "Phụ lục này bổ sung dẫn xuất đại số Công thức (3), bảng kiểm chứng số học ngưỡng băng thông "
        "tối thiểu (phân biệt rõ năng lực đỉnh Peak 100% và MFU 45%), ba công thức phụ trợ và giả mã "
        "đầy đủ của hai thuật toán cốt lõi."
    )
    doc.h2("A.1. Chứng minh điều kiện tái sử dụng B_{link}/G và kiểm chứng số học")
    doc.p(
        "Điều kiện truyền KVCache tiền tố dài p nhanh hơn tính toán lại tương đương bất đẳng thức "
        "tại Công thức (A.1), trong đó thừa số L_{layer}·d·p triệt tiêu đồng thời ở hai vế và nhân "
        "tử g_{qa} tác động chung lên toàn bộ biểu thức (c_{1}p + c_{2}d):",
        keep_with_next=True,
    )
    doc.equation(*OM.eq_app1_bg_derivation(), appendix=True)

    # Dynamic Table A.1 driven 100% from reuse_bw_thresholds (ZERO wrong manual math!)
    reuse_map = abl.get("reuse_bw_thresholds") or _compute_reuse_thresholds_fallback(gpu)
    preferred_keys = [
        "llama3_70b_8xA800_peak",
        "llama3_70b_8xH800_peak",
        "qwen25_7b_1xH100_peak",
        "qwen25_7b_1xA100_peak",
        "qwen25_3b_1xA100_peak",
        "qwen25_3b_1xL4_peak",
        "live_measured_gpu",
    ]
    a1_rows = []
    seen_labels: set[str] = set()
    for rk in preferred_keys:
        row = reuse_map.get(rk)
        if not isinstance(row, dict):
            continue
        hw_l = str(row.get("hardware", rk))
        mod_l = _short_model_name(str(row.get("model", "")))
        tag = f"{hw_l} · {mod_l}" if rk != "live_measured_gpu" else f"Thực đo: {gpu_name} · {primary_short}"
        if tag in seen_labels:
            continue
        seen_labels.add(tag)
        b_peak = row.get("b_min_peak_gbps", row.get("min_bw_gbps"))
        b_mfu = row.get("b_min_mfu45_gbps", (float(b_peak) * 0.45) if b_peak is not None else None)
        avail = row.get("available_link_gbps")
        g_pk = row.get("peak_tflops", row.get("compute_tflops"))
        g_pk_str = ff(g_pk, 2) if (g_pk is not None and float(g_pk) < 100.0) else fi(g_pk)
        a1_rows.append([
            tag,
            f"{ff(row.get('gqa_ratio'), 0)} / {ff(row.get('flops_b', 22.0), 1)}",
            g_pk_str,
            ff(b_peak, 2),
            ff(b_mfu, 2),
            f"{ff(avail, 1)} GB/s",
        ])

    doc.table(
        caption="Kiểm chứng số học ngưỡng B_{min} theo Công thức (3) tại tiền tố p = 8.192 token (s = 2 byte cho BF16/FP16, s = 4 byte nếu thực đo FP32; c_{1} = 4; đối chiếu Peak 100% và MFU 45%)",
        headers=[
            "Phần cứng & Mô hình",
            "g_{qa} / c_{2}",
            "G_{peak} (TFLOPS)",
            "B_{min} Peak (GB/s)",
            "B_{min} MFU 45% (GB/s)",
            "Liên kết sẵn có",
        ],
        rows=a1_rows,
        widths_cm=[4.9, 1.8, 2.2, 2.2, 2.3, 2.1],
        font_size=8.6,
        col_alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
        ],
        pad_tb=30,
        appendix_prefix="A.",
        keep_together_rows=True,
    )

    doc.h2("A.2. Ngưỡng di chuyển thích nghi, kích thước khối tối ưu và chỉ số hiệu chuẩn")
    doc.p(
        "Công thức (A.2) định nghĩa ngưỡng di chuyển thích nghi θ_{adapt}(t) từ ngưỡng gốc θ_{0}, "
        "hệ số khuếch đại λ, hàng đợi truyền mạng Q_{net}(t), băng thông hiệu dụng B_{eff} và thời "
        "gian prefill trung bình T_{prefill}; Công thức (A.3) xác định kích thước khối tối ưu lý "
        "thuyết B_{blk}^{*} từ độ dài trung bình yêu cầu n_{req}, phụ phí thông điệp cố định t_{msg} "
        "và hệ số chi phí phân mảnh khối đuôi τ:",
        keep_with_next=True,
    )
    doc.equation(*OM.eq_app2_adaptive_threshold(), appendix=True)
    doc.equation(*OM.eq_app3_optimal_block_size(), appendix=True)
    doc.p(
        "Độ chính xác hiệu chuẩn giữa thời gian dự báo ŷ_{i} và giá trị thực đo y_{i} trên N yêu "
        "cầu (với trung bình mẫu ȳ) được đánh giá bằng MAPE và hệ số xác định R² tại Công thức (A.4):",
        keep_with_next=True,
    )
    doc.equation(*OM.eq_app4_calibration_metrics(), appendix=True)

    doc.h2("A.3. Giả mã Thuật toán lập lịch KVCache-centric và Từ chối sớm dự đoán")
    doc.code_block(
        """Algorithm 1: KVCache-Centric Prefill Routing with Congestion-Aware Threshold
Input: Request r (len n, hashes H_r), Prefill nodes P, index M_kv, net queue Q_net
1: For each node i in P:
2:   p_i <- longest_contiguous_prefix(H_r, local_cache[i]); T_q[i] <- queue_wait(i)
3: p_max <- max_{j in P} p_j;  theta_eff <- theta_0 * (1 + lambda * Q_net / (B_eff * T_pre))
4: Choose i* = argmin_{i in P} {
       T_q[i] + I[mig(p_max, p_i, theta_eff)] * T_xfer(p_max - p_i) + T_prefill(n, p_eff) }
5: If mig(p_max, p_{i*}, theta_eff): schedule async KV delta transfer (p_max - p_{i*})
6: Return selected prefill node i*

Algorithm 2: Prediction-Based Early Rejection under Overload (Section 7.4)
Input: Request r arriving at t, active decode set A_d(t), mean decode duration t_d
1: t_end <- t + T_TTFT_est(r)
2: N_hat_d <- sum_{u in A_d(t)} I[t_start(u) + t_d > t_end] + inflight_finishing_before(t_end)
3: TBT_hat <- d_0 + d_b * (N_hat_d / |D|) + d_bl * (N_hat_d / |D|) * l_bar_ctx
4: If TBT_hat > l_tbt or T_TTFT_est(r) > l_ttft: return HTTP_429_REJECT_EARLY
5: Else: admit r to Algorithm 1""",
        font_size=8.4,
    )

    # -----------------------------------------------------------------
    # PHỤ LỤC B: BẢNG SỐ LIỆU THỰC NGHIỆM CHI TIẾT (Flows smoothly, NO blank page!)
    # -----------------------------------------------------------------
    doc.h1("PHỤ LỤC B. BẢNG SỐ LIỆU THỰC NGHIỆM CHI TIẾT")
    doc.p(
        "Phụ lục này cung cấp số liệu đầy đủ cho các biểu đồ E4, E5 và khảo sát cắt bỏ tỷ lệ "
        "P:D / băng thông liên kết."
    )

    # Table B.1: Full E4 Cache Eviction matrix (include 5,859 when available)
    has_5859 = "5859" in (e4_tool.get("LRU") or {})
    if has_5859:
        caps_keys = ["inf", "100000", "50000", "30000", "10000", "5859", "1000"]
        cap_labels = ["∞", "100k", "50k", "30k", "10k", "5.859", "1k"]
        paper_t1 = {
            "LRU": [0.55, 0.55, 0.55, 0.54, 0.46, None, 0.34],
            "LFU": [0.55, 0.55, 0.55, 0.50, 0.40, None, 0.34],
            "LengthAware": [0.55, 0.54, 0.53, 0.50, 0.40, None, 0.34],
        }
        b1_widths = [4.5] + [1.57] * 7
    else:
        caps_keys = ["inf", "100000", "50000", "30000", "10000", "1000"]
        cap_labels = ["∞", "100k", "50k", "30k", "10k", "1k"]
        paper_t1 = {
            "LRU": [0.55, 0.55, 0.55, 0.54, 0.46, 0.34],
            "LFU": [0.55, 0.55, 0.55, 0.50, 0.40, 0.34],
            "LengthAware": [0.55, 0.54, 0.53, 0.50, 0.40, 0.34],
        }
        b1_widths = [4.9] + [1.76] * 6

    e4_rows = []
    for pol in ("LRU", "LFU", "LengthAware"):
        e4_rows.append(
            [f"Bài báo gốc [1] · {pol}"] + [fpct(v, 1) if v is not None else "—" for v in paper_t1[pol]]
        )
        e4_rows.append(
            [f"Tái lập toolagent · {pol}"] + [fpct(dig(e4_tool, pol, ck), 2) for ck in caps_keys]
        )
        e4_rows.append(
            [f"Tái lập conversation · {pol}"] + [fpct(dig(e4_conv, pol, ck), 2) for ck in caps_keys]
        )

    doc.table(
        caption="Chi tiết tỷ lệ trúng tiền tố KVCache (E4) theo dung lượng khối (mốc 5.859 khối = 3,00 triệu token tại B_{blk} = 512)",
        headers=["Nguồn / Chính sách"] + cap_labels,
        rows=e4_rows,
        widths_cm=b1_widths,
        font_size=8.6,
        col_alignments=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.RIGHT] * len(cap_labels),
        pad_tb=28,
        appendix_prefix="B.",
    )

    # Table B.2: Full E5 Scheduling metrics with BOTH Ref & GPU SLO explicitly stated!
    e5_rows = []
    pol_names = [
        ("random", "Ngẫu nhiên (Random)"),
        ("load_balancing", "Cân bằng tải (Load-Balancing)"),
        ("cache_aware", "Nhận biết cache (Cache-Aware)"),
        ("kvcache_centric", "KVCache-centric (Mooncake)"),
        ("kvcache_adaptive", "KVCache-Adaptive (Mở rộng)"),
    ]
    for pkey, plabel in pol_names:
        r_ref = e5_ref.get(pkey, {})
        r_gpu = e5_gpu.get(pkey, {})
        e5_rows.append([
            plabel,
            ff(r_ref.get("mean_ttft_s"), 2),
            ff(r_ref.get("p90_ttft_s"), 1),
            ff(r_ref.get("p99_ttft_s"), 1),
            fpct(r_ref.get("slo_pct"), 1, already_pct=True),
            ff(r_gpu.get("mean_ttft_s"), 2),
            fpct(r_gpu.get("slo_pct"), 1, already_pct=True),
        ])
    doc.table(
        caption=(
            f"Thống kê chi tiết TTFT và tỷ lệ đạt SLO của năm chiến lược lập lịch Prefill trên 8P+8D "
            f"(E5; ngưỡng SLO: {ff(slo_ref_s, 0)} s cho hồ sơ Ref và {ff(slo_gpu_s, 0)} s cho hồ sơ hiệu chuẩn GPU)"
        ),
        headers=[
            "Chiến lược",
            "Mean Ref (s)",
            "P90 Ref (s)",
            "P99 Ref (s)",
            f"SLO {ff(slo_ref_s, 0)} s",
            "Mean GPU (s)",
            f"SLO {ff(slo_gpu_s, 0)} s",
        ],
        rows=e5_rows,
        widths_cm=[4.5, 1.8, 1.8, 1.8, 1.8, 2.0, 1.8],
        font_size=8.8,
        col_alignments=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.RIGHT] * 6,
        pad_tb=30,
        appendix_prefix="B.",
        keep_together_rows=True,
    )

    # Table B.3: Ablation P:D ratio
    pd_rows = [
        [
            r.get("config", ""),
            ff(r.get("goodput_rps"), 2),
            ff(r.get("ttft_p90_s"), 1),
            ff(r.get("tbt_p90_ms"), 1),
            r.get("bottleneck", ""),
        ]
        for r in pd_list
    ]
    if pd_rows:
        doc.table(
            caption="Khảo sát cắt bỏ tỷ lệ phân bổ nút Prefill : Decode trên cụm 8 nút (toolagent_trace)",
            headers=["Cấu hình cụm", "Goodput (req/s)", "TTFT P90 (s)", "TBT P90 (ms)", "Nút cổ chai"],
            rows=pd_rows,
            widths_cm=[2.8, 3.2, 3.0, 3.0, 3.5],
            font_size=9.0,
            col_alignments=[
                WD_ALIGN_PARAGRAPH.CENTER,
                WD_ALIGN_PARAGRAPH.RIGHT,
                WD_ALIGN_PARAGRAPH.RIGHT,
                WD_ALIGN_PARAGRAPH.RIGHT,
                WD_ALIGN_PARAGRAPH.CENTER,
            ],
            pad_tb=30,
            appendix_prefix="B.",
            keep_together_rows=True,
        )

    # Table B.4: Bandwidth sweep
    bw_rows = [
        [
            ff(r.get("bw_gbps"), 1),
            r.get("label", ""),
            ff(r.get("ttft_mean_s"), 2),
            ff(r.get("goodput_rps"), 2),
        ]
        for r in bw_list
    ]
    if bw_rows:
        doc.table(
            caption="Khảo sát độ nhạy băng thông liên kết qua ngưỡng Công thức (3) từ 1 GB/s tới 190 GB/s",
            headers=["Băng thông (GB/s)", "Hạ tầng tương ứng", "TTFT trung bình (s)", "Goodput (req/s)"],
            rows=bw_rows,
            widths_cm=[3.0, 5.5, 3.5, 3.5],
            font_size=9.0,
            col_alignments=[
                WD_ALIGN_PARAGRAPH.RIGHT,
                WD_ALIGN_PARAGRAPH.LEFT,
                WD_ALIGN_PARAGRAPH.RIGHT,
                WD_ALIGN_PARAGRAPH.RIGHT,
            ],
            pad_tb=28,
            appendix_prefix="B.",
            keep_together_rows=True,
        )

    # -----------------------------------------------------------------
    # PHỤ LỤC C: HƯỚNG DẪN TÁI LẬP & KHO MÃ NGUỒN GITHUB
    # -----------------------------------------------------------------
    doc.h1("PHỤ LỤC C. HƯỚNG DẪN TÁI LẬP VÀ CẤU TRÚC KHO MÃ NGUỒN")
    doc.p(
        "Toàn bộ mã nguồn, ba tập dấu vết công khai FAST '25 (xác thực SHA-256), notebook Colab, "
        "bộ kiểm thử `pytest`, trình sinh báo cáo/slide và bản trình diễn HTML ngoại tuyến được "
        f"công khai và chia sẻ quyền cộng tác với giảng viên hướng dẫn (`ninhkhanhduy@gmail.com`) "
        f"tại: `{meta.repo_url}`."
    )
    doc.code_block(
        """# 1. Sao chép kho mã nguồn và cài đặt phụ thuộc
git clone https://github.com/BenWork17/mooncake-fast25-repro-nhom09.git
cd mooncake-fast25-repro-nhom09
pip install -r requirements.txt

# 2. Tầng 1: Đo vi chuẩn GPU thực (H100 / A100 / L4 / T4 tự động theo VRAM)
python -m src.mooncake_repro.gpu_profiler --out results/gpu_profile.json --models auto

# 3. Tầng 2: Chạy đủ thực nghiệm E4-E7 + Ablations trên 3 dấu vết FAST '25
python -m src.mooncake_repro.experiments --gpu-profile results/gpu_profile.json --out-dir results

# 4. Sinh 6 hình báo cáo + 3 hình slide (300 DPI) và chạy kiểm thử tự động
python -m src.mooncake_repro.plot_figures --results-dir results --fig-dir figures
pytest tests/ -v

# 5. Biên dịch báo cáo IMRaD, slide thuyết trình và demo HTML (chế độ --strict)
python report/build_imrad_report.py --results-dir results --fig-dir figures --strict
python slides/build_imrad_slides.py --results-dir results --fig-dir figures --strict
python demo/build_demo.py --results-dir results --strict""",
        font_size=8.4,
    )

    # -----------------------------------------------------------------
    # PHỤ LỤC D: PHÂN CÔNG NHIỆM VỤ & ĐÓNG GÓP THÀNH VIÊN (NHÓM 09)
    # -----------------------------------------------------------------
    doc.h1("PHỤ LỤC D. PHÂN CÔNG NHIỆM VỤ VÀ ĐÓNG GÓP THÀNH VIÊN NHÓM 09")
    doc.p(
        "Bảng D.1 tổng hợp phân công phụ trách kỹ thuật, soạn thảo báo cáo và trình bày bảo vệ giữa "
        "hai thành viên Nhóm 09 (tỷ lệ đóng góp cân bằng 50% / 50%)."
    )
    doc.table(
        caption="Phân công nhiệm vụ và đóng góp của các thành viên Nhóm 09",
        headers=["Thành viên (MSSV)", "Hạng mục mã nguồn & thực nghiệm", "Hạng mục báo cáo & bảo vệ", "Tỷ lệ"],
        rows=[
            [
                "Phan Gia Bảo\n(102220265)",
                "Khởi tạo kho GitHub & dấu vết FAST '25; lập trình Tầng 1 `gpu_profiler.py` (E1–E3b trên GPU CUDA) và notebook Colab (`01_mooncake_colab`); xây dựng trình sinh báo cáo IMRaD OMML.",
                "Soạn Mục 1 (Giới thiệu), Mục 2 (Phương pháp & 8 công thức OMML), Mục 3.1 và Phụ lục C; thuyết trình S01–S05 (~4:40) & demo mã nguồn/Colab (1:00).",
                "50%",
            ],
            [
                "Đoàn Công Tuấn Vũ\n(102220304)",
                "Lập trình Tầng 2 (`paper_benchmarks.py`, `trace_loader.py`, `simulator.py`, `experiments.py` cho E4–E7 & Ablations); phát triển `plot_figures.py`, bộ kiểm thử `pytest` và Web Demo HTML ngoại tuyến.",
                "Soạn Mục 3.2–3.4 (Kết quả E4–E7 & Bảng đối chiếu), Mục 4 (Thảo luận & lý giải sai khác), Phụ lục A–B; thuyết trình S06–S11 (~4:45) & demo trực quan HTML (1:30).",
                "50%",
            ],
        ],
        widths_cm=[3.1, 5.7, 5.3, 1.4],
        font_size=9.1,
        col_alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        pad_tb=34,
        appendix_prefix="D.",
        keep_together_rows=True,
    )

    # Verify zero raw markdown/underscore/dry-run leaks
    leaks = doc.verify_clean_text(allow_smoke=is_smoke)
    if leaks:
        raise AssertionError(f"Detected text/formatting leaks in document: {leaks[:5]}")

    # Verify core equation count strictly within professor's [5, 10] rule
    if not (5 <= doc.eq_main_count <= 10):
        raise AssertionError(
            f"Main Methods equation count {doc.eq_main_count} outside required [5, 10] range!"
        )

    doc.save(out_docx)
    return doc


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Group 09 Mooncake IMRaD DOCX/PDF report.")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--fig-dir", type=Path, default=REPO_ROOT / "figures")
    parser.add_argument(
        "--out",
        type=Path,
        default=REPORT_DIR / "BaoCao_IMRaD_Mooncake_Nhom09.docx",
    )
    parser.add_argument("--pdf", type=Path, default=None)
    parser.add_argument("--body-pt", type=float, default=DEFAULT_BODY_PT)
    parser.add_argument("--line-spacing", type=float, default=DEFAULT_LINE_SPACING)
    parser.add_argument("--smoke-test", action="store_true", help="Run isolated smoke test in _tmp/")
    parser.add_argument("--strict", action="store_true", help="Fail on missing JSON, dry_run, fast_mode, or <5 seeds")
    parser.add_argument("--no-word-com", action="store_true", help="Skip Word COM PDF export & page audit")
    args = parser.parse_args()

    if args.smoke_test:
        smoke_dir = REPO_ROOT / "_tmp" / "report_smoke"
        smoke_dir.mkdir(parents=True, exist_ok=True)
        data, fig_dir = make_smoke_fixtures(smoke_dir)
        out_docx = smoke_dir / "Smoke_IMRaD_Mooncake_Nhom09.docx"
        out_pdf = smoke_dir / "Smoke_IMRaD_Mooncake_Nhom09.pdf"
    else:
        data = load_real_results(args.results_dir, strict=args.strict)
        fig_dir = args.fig_dir
        out_docx = args.out
        out_pdf = args.pdf or out_docx.with_suffix(".pdf")

    doc = build_report(
        data=data,
        fig_dir=fig_dir,
        out_docx=out_docx,
        body_pt=args.body_pt,
        line_spacing=args.line_spacing,
    )

    print(
        f"[BUILD OK] {out_docx} ({out_docx.stat().st_size:,} B) | "
        f"MainEq={doc.eq_main_count} (cap 5-10) | AppEq={doc.eq_app_count} | "
        f"NativeOMML={doc.omml_count}/{doc.eq_main_count + doc.eq_app_count} | "
        f"Figs={doc.fig_count} | Tables={doc.tab_count} | "
        f"Cited={sorted(doc.inline_citations)}"
    )

    if not args.no_word_com:
        stats = export_pdf_and_measure_pages(out_docx, out_pdf)
        print("[WORD COM PAGE AUDIT]", json.dumps(stats, ensure_ascii=False, indent=2))
        if not stats["main_in_range_12_15"]:
            print(
                f"[WARN] Main IMRaD pages = {stats['main_paper_pages']} "
                "(target: 12-15 pages). Tune body_pt/line_spacing/figure heights!"
            )
        if not stats["appendix_le_20"]:
            print(
                f"[WARN] Appendix pages = {stats['appendix_pages']} (target: <= 20 pages)!"
            )


if __name__ == "__main__":
    main()
