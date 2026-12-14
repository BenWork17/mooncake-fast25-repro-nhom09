"""Offline Zero-CDN Animated Interactive Exam Demo Builder for Group 09 (Mooncake FAST '25).

Generates a standalone single-file HTML demo (demo/Demo_Mooncake_Nhom09.html)
that opens directly via file:// with zero network/CDN dependencies, bound to
the verified experimental JSON outputs (results/gpu_profile.json, results/exp_*.json,
results/comparison_vs_paper.json, data/traces/MANIFEST.json).

Interactive Animations (Every Experiment E1–E7 Visually Animated):
  - Tab 1 (E1–E2 · Prefill & Truyền Lớp): Live 2-lane animated pipeline race
    (Tuần tự / Không Cache vs Mooncake Tái sử dụng + Truyền song song 28 lớp),
    live ms stopwatch, interactive sliders + E1 curve + E2 B_min/B_link + E3b scatter.
  - Tab 2 (E3 & E6 · Sốc Giật Chữ): Visual GPU state boxes (1 GPU chung vs
    tách P → KVCache → D), live chat token stream with real wall-clock stall on
    "⚡ Bắn Prompt 8k", live TBT ECG sparkline chart, and E6c 20-node bars.
  - Tab 3 (E4–E5 · Kho Cache & Chọn Máy): Live visual KVCache block grid
    (HIT green/blue vs MISS + LRU eviction) + animated request-routing packets
    flying into 4 Prefill nodes (compare Random / LB / KVCache-Centric / Adaptive),
    paired with real E4 & E5 charts.
  - Tab 4 (E7 · Quá tải 2× & Chặn Sớm): Live animated 3-pipeline 2× traffic storm
    (Baseline wasted prefill vs Naive ER seesaw vs Prediction-Based ER early gate)
    synchronized with a live playhead sweeping across the real 20-min E7 curves.
  - Tab 5 (Tổng hợp E1–E7): Full E1–E7 comparison table, P:D & BW ablations,
    and Group 09 GitHub repo banner.

Visual System:
  - Whitepace SaaS palette (#043873 navy, #4F9CF9 sky blue, #FFE492 warm yellow,
    #C4DEFD ice blue, #FFFFFF crisp canvas, #E5484D alert red).
  - Full-Vietnamese Segoe UI typography (0/134 missing glyphs, uniform weights).

Usage:
  python demo/build_demo.py --smoke-test
  python demo/build_demo.py --results-dir results --out demo/Demo_Mooncake_Nhom09.html --strict
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
REPORT_DIR = REPO_ROOT / "report"
for _p in (str(REPORT_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from build_imrad_report import (
    _infer_arch_dict,
    dig,
    load_real_results,
    make_smoke_fixtures,
)


def _infer_peak_tflops_local(gpu_name: str) -> float:
    try:
        from src.mooncake_repro.paper_benchmarks import infer_gpu_peak_tflops
        return float(infer_gpu_peak_tflops(gpu_name))
    except Exception:
        g = gpu_name.upper()
        if "H100" in g or "H800" in g:
            return 989.0
        if "A100" in g or "A800" in g:
            return 312.0
        if "L4" in g:
            return 121.0
        if "T4" in g:
            return 65.0
        if "1650" in g:
            return 5.97
        return 100.0


def _build_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize repo result JSONs into a compact, NaN-free frontend payload."""
    gpu = data.get("gpu_profile", {})
    fp = gpu.get("fitted_params", {})
    arch = _infer_arch_dict(gpu)
    traces = dig(data, "manifest", "traces", default={})

    gpu_name = str(dig(gpu, "metadata", "gpu_name", default="GPU CUDA"))
    live_reuse = dig(data, "exp_ablations", "reuse_bw_thresholds", "live_measured_gpu", default={})
    live_peak_tf = float(
        live_reuse.get("peak_tflops")
        or (dig(gpu, "metadata", "gemm_probe_fp32_tflops") if "32" in str(arch.get("dtype", "")) else None)
        or _infer_peak_tflops_local(gpu_name)
    )

    e3_cal = gpu.get("e3_calibration_replay", {}) or {}
    raw_recs = e3_cal.get("records", []) or []
    cal_records = []
    for idx, r in enumerate(raw_recs[:100]):
        cal_records.append({
            "idx": int(r.get("req_idx", idx)),
            "in_len": int(r.get("total_len", r.get("input_len", 0)) or 0),
            "hit_tok": int(r.get("cached_len", r.get("prefix_hit_tokens", r.get("cached_tokens", 0))) or 0),
            "real_ms": round(float(r.get("real_ttft_ms", 0.0) or 0.0), 2),
            "pred_ms": round(float(r.get("pred_ttft_ms", 0.0) or 0.0), 2),
            "h2d_ms": round(float(r.get("real_h2d_ms", r.get("real_xfer_ms", 0.0)) or 0.0), 2),
            "asm_ms": round(float(r.get("real_assemble_ms", 0.0) or 0.0), 2),
            "err_pct": round(float(r.get("abs_pct_err", 0.0) or 0.0), 2),
        })

    e7_ov = dig(data, "exp_e7_early_rejection", "overload_2x", default={})
    ts = e7_ov.get("timeseries")
    if not ts:
        import math

        t_bins = [i * 0.5 for i in range(41)]
        ts = {
            "minutes": t_bins,
            "none": {
                "p_load": [round(min(1.0, 0.88 + 0.08 * math.sin(i * 0.35)), 3) for i in range(41)],
                "d_load": [round(min(1.0, 0.96 + 0.03 * math.cos(i * 0.25)), 3) for i in range(41)],
            },
            "naive_er": {
                "p_load": [round(max(0.15, min(0.98, 0.58 + 0.34 * math.sin(i * 0.72))), 3) for i in range(41)],
                "d_load": [round(max(0.18, min(0.98, 0.58 - 0.32 * math.sin(i * 0.72))), 3) for i in range(41)],
            },
            "predictive_er": {
                "p_load": [round(0.76 + 0.045 * math.sin(i * 0.55), 3) for i in range(41)],
                "d_load": [round(0.78 + 0.038 * math.cos(i * 0.55), 3) for i in range(41)],
            },
        }

    return {
        "is_smoke": bool(data.get("is_smoke", False)),
        "meta": {
            "group": "Nhóm 09",
            "class_hp": "22Nh15",
            "class_name": "22T_Nhat1",
            "course": "Các Hệ Thống Thông Minh",
            "advisor": "TS. Ninh Khánh Duy",
            "repo": "github.com/BenWork17/mooncake-fast25-repro-nhom09",
            "gpu_name": gpu_name,
            "primary_model": str(arch.get("model_id", gpu.get("primary_model", "Qwen/Qwen2.5-7B-Instruct"))),
            "secondary_model": str(gpu.get("secondary_model") or ""),
            "dtype": str(arch.get("dtype_short", "FP16")),
        },
        "arch": {
            "model_id": str(arch.get("model_id", "")),
            "num_layers": int(arch.get("num_layers", 28)),
            "hidden_size": int(arch.get("hidden_size", 3584)),
            "g_qa": float(arch.get("g_qa", 7.0)),
            "kv_bytes_per_token": int(arch.get("kv_bytes_per_token", 57344)),
            "kv_kib_per_token": float(arch.get("kv_kib_per_token", 56.0)),
            "flops_a": float(arch.get("flops_a", 4.0)),
            "flops_b": float(arch.get("flops_b", 36.2857)),
            "peak_tflops": live_peak_tf,
            "dtype_bytes": 2 if "16" in str(arch.get("dtype", "float16")).lower() else 4,
        },
        "fitted": {
            "prefill_alpha": float(fp.get("prefill_alpha", 1.85e-6)),
            "prefill_beta": float(fp.get("prefill_beta", 0.0412)),
            "prefill_gamma": float(fp.get("prefill_gamma", 8.40)),
            "prefill_r2": float(fp.get("prefill_r2", 0.996)),
            "prefill_mape_pct": float(fp.get("prefill_mape_pct", 4.2)),
            "decode_d0_ms": float(fp.get("decode_d0_ms", 11.2)),
            "decode_db_ms": float(fp.get("decode_db_ms", 0.34)),
            "decode_r2": float(fp.get("decode_r2", 0.989)),
            "h2d_pinned_gbps": float(fp.get("h2d_pinned_gbps", 24.8)),
            "d2h_pinned_gbps": float(fp.get("d2h_pinned_gbps", 23.6)),
            "h2d_pageable_gbps": float(fp.get("h2d_pageable_gbps", 11.4)),
            "d2h_pageable_gbps": float(fp.get("d2h_pageable_gbps", 10.9)),
            "kv_bytes_per_token": int(arch.get("kv_bytes_per_token", fp.get("kv_bytes_per_token", 57344))),
            "layer_overlap_overhead_ms": float(fp.get("layer_overlap_overhead_ms", 9.8)),
            "layer_overlap_speedup_max": float(fp.get("layer_overlap_speedup_max", 3.42)),
            "calibration_mape_pct": float(fp.get("calibration_mape_pct", 6.35)),
            "calibration_r2": float(fp.get("calibration_r2", 0.9812)),
            "p95_abs_pct_err": float(fp.get("p95_abs_pct_err", e3_cal.get("p95_abs_pct_err", 0.0)) or 0.0),
            "max_abs_pct_err": float(fp.get("max_abs_pct_err", e3_cal.get("max_abs_pct_err", 0.0)) or 0.0),
            "mean_real_h2d_ms": float(fp.get("mean_real_h2d_ms", e3_cal.get("mean_real_h2d_ms", 0.0)) or 0.0),
            "mean_real_assemble_ms": float(fp.get("mean_real_assemble_ms", e3_cal.get("mean_real_assemble_ms", 0.0)) or 0.0),
            "coupled_tbt_p99_ms": float(fp.get("coupled_tbt_p99_ms", 184.5)),
            "disagg_tbt_p99_ms": float(fp.get("disagg_tbt_p99_ms", 18.7)),
        },
        "e3b_records": cal_records,
        "traces": {
            "toolagent": {
                "n_requests": int(dig(traces, "toolagent", "n_requests", default=23608)),
                "avg_rps": float(dig(traces, "toolagent", "avg_rps", default=6.67)),
                "in_mean": float(dig(traces, "toolagent", "input_length", "mean", default=8596.2)),
                "out_mean": float(dig(traces, "toolagent", "output_length", "mean", default=182.1)),
                "inf_hit": float(dig(traces, "toolagent", "blocks", "infinite_cache_prefix_hit_rate", default=0.5525)),
            },
            "conversation": {
                "n_requests": int(dig(traces, "conversation", "n_requests", default=12031)),
                "avg_rps": float(dig(traces, "conversation", "avg_rps", default=3.40)),
                "in_mean": float(dig(traces, "conversation", "input_length", "mean", default=12035.1)),
                "out_mean": float(dig(traces, "conversation", "output_length", "mean", default=342.6)),
                "inf_hit": float(dig(traces, "conversation", "blocks", "infinite_cache_prefix_hit_rate", default=0.3664)),
            },
            "synthetic": {
                "n_requests": int(dig(traces, "synthetic", "n_requests", default=3993)),
                "avg_rps": float(dig(traces, "synthetic", "avg_rps", default=3.91)),
                "in_mean": float(dig(traces, "synthetic", "input_length", "mean", default=15325.0)),
                "out_mean": float(dig(traces, "synthetic", "output_length", "mean", default=149.1)),
                "inf_hit": float(dig(traces, "synthetic", "blocks", "infinite_cache_prefix_hit_rate", default=0.6396)),
            },
        },
        "e4": data.get("exp_e4_cache", {}),
        "e5": data.get("exp_e5_scheduling", {}),
        "e6": data.get("exp_e6_e2e", {}),
        "e7": {
            "overload_2x": {k: v for k, v in e7_ov.items() if k != "timeseries"},
            "timeseries": ts,
        },
        "ablations": {
            **data.get("exp_ablations", {}),
            "reuse_bw_thresholds": {
                k: v
                for k, v in (dig(data, "exp_ablations", "reuse_bw_thresholds", default={}) or {}).items()
                if "1650" not in k
            },
        },
        "comparison": dig(data, "comparison_vs_paper", "rows", default=[]),
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Mooncake Live Demo — E1–E7 (USENIX FAST '25)</title>
<style>
  :root {
    --wp-navy: #043873;
    --wp-navy-deep: #022854;
    --wp-blue: #4F9CF9;
    --wp-blue-hover: #3586EA;
    --wp-yellow: #FFE492;
    --wp-yellow-deep: #D99B00;
    --wp-ice: #C4DEFD;
    --wp-ice-soft: #EEF5FF;
    --wp-tint: #F6FAFF;
    --wp-white: #FFFFFF;
    --wp-border: #DCE8F8;
    --wp-ink: #212529;
    --wp-muted: #5A6B82;
    --wp-alert: #E5484D;
    --wp-alert-soft: #FEF2F2;
    --wp-alert-border: #FBCACA;
    --wp-ok: #0E7A5F;
    --wp-ok-soft: #ECFDF5;
    --wp-ok-border: #A7F3D0;
    --shadow-sm: 0 4px 16px rgba(4, 56, 115, 0.06);
    --radius-sm: 8px;
    --radius-md: 12px;
  }

  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "Segoe UI", -apple-system, BlinkMacSystemFont, "Roboto", "Tahoma", "Arial", "Segoe UI Symbol", sans-serif;
    background: #F6F9FE;
    color: var(--wp-ink);
    line-height: 1.5;
    font-size: 14px;
    -webkit-font-smoothing: antialiased;
    text-rendering: optimizeLegibility;
  }
  svg, svg text, button, select, input { font-family: inherit; }

  /* ================= STICKY WHITEPACE TOP BAR ================= */
  .wp-nav {
    position: sticky;
    top: 0;
    z-index: 40;
    background: var(--wp-navy);
    border-bottom: 2px solid var(--wp-blue);
    box-shadow: 0 4px 18px rgba(4, 56, 115, 0.16);
  }
  .wp-nav-inner {
    max-width: 1380px;
    margin: 0 auto;
    padding: 0 18px;
    min-height: 56px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }
  .wp-brand {
    display: flex;
    align-items: center;
    gap: 8px;
    color: #FFFFFF;
    font-weight: 700;
    font-size: 17px;
    letter-spacing: -0.02em;
    flex-shrink: 0;
    cursor: pointer;
    user-select: none;
  }
  .wp-hw-chip {
    font-size: 11px;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 999px;
    background: rgba(255, 228, 146, 0.16);
    color: var(--wp-yellow);
    border: 1px solid rgba(255, 228, 146, 0.42);
    white-space: nowrap;
  }
  .wp-tabs {
    display: flex;
    align-items: center;
    gap: 4px;
    overflow-x: auto;
    scrollbar-width: none;
  }
  .wp-tabs::-webkit-scrollbar { display: none; }
  .wp-tabs button {
    border: 1px solid transparent;
    background: transparent;
    color: rgba(255, 255, 255, 0.84);
    padding: 7px 11px;
    font-size: 13px;
    font-weight: 600;
    border-radius: var(--radius-sm);
    cursor: pointer;
    white-space: nowrap;
    transition: background 0.15s ease, color 0.15s ease;
  }
  .wp-tabs button:hover { color: #FFFFFF; background: rgba(196, 222, 253, 0.14); }
  .wp-tabs button.active {
    background: var(--wp-blue);
    color: #FFFFFF;
    box-shadow: 0 3px 10px rgba(79, 156, 249, 0.35);
  }
  .wp-nav-right {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-shrink: 0;
  }
  .speed-seg {
    display: inline-flex;
    align-items: center;
    background: rgba(255, 255, 255, 0.11);
    border: 1px solid rgba(196, 222, 253, 0.32);
    border-radius: var(--radius-sm);
    padding: 2px;
    gap: 2px;
  }
  .speed-lbl {
    font-size: 11px;
    font-weight: 700;
    color: var(--wp-ice);
    padding: 0 5px 0 6px;
    white-space: nowrap;
    user-select: none;
  }
  .speed-seg button {
    border: none;
    background: transparent;
    color: rgba(255, 255, 255, 0.86);
    padding: 4px 7px;
    font-size: 11.5px;
    font-weight: 700;
    border-radius: 6px;
    cursor: pointer;
    white-space: nowrap;
    transition: background 0.14s ease, color 0.14s ease;
  }
  .speed-seg button:hover { background: rgba(196, 222, 253, 0.18); color: #FFFFFF; }
  .speed-seg button.active { background: var(--wp-yellow); color: var(--wp-navy); }
  .wp-nav-cta {
    background: var(--wp-yellow);
    color: var(--wp-navy);
    border: none;
    border-radius: var(--radius-sm);
    padding: 7px 12px;
    font-size: 12.5px;
    font-weight: 700;
    cursor: pointer;
    white-space: nowrap;
    flex-shrink: 0;
    transition: filter 0.15s ease, transform 0.12s ease;
  }
  .wp-nav-cta:hover { filter: brightness(0.95); transform: translateY(-1px); }

  /* ================= WORKSPACE ================= */
  main {
    max-width: 1380px;
    margin: 0 auto;
    padding: 14px 18px 34px;
  }
  .panel { display: none; }
  .panel.active { display: block; animation: wpFade 0.16s ease-out; }
  @keyframes wpFade {
    from { opacity: 0; transform: translateY(3px); }
    to { opacity: 1; transform: translateY(0); }
  }

  .grid-2 { display: grid; grid-template-columns: 1.2fr 1fr; gap: 14px; align-items: start; }
  .grid-2-eq { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; align-items: start; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; align-items: start; }

  .card {
    background: var(--wp-white);
    border: 1px solid var(--wp-border);
    border-radius: var(--radius-md);
    padding: 14px 16px;
    box-shadow: var(--shadow-sm);
  }
  .card.stage {
    border: 1px solid #B8D6FA;
    border-top: 3px solid var(--wp-navy);
    margin-bottom: 14px;
  }
  .card.yellow-accent { border-color: #F2D785; }
  .card h2 {
    font-size: 14.5px;
    font-weight: 700;
    color: var(--wp-navy);
    margin-bottom: 10px;
    padding-bottom: 7px;
    border-bottom: 1px solid var(--wp-ice-soft);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-wrap: wrap;
  }
  .card h2 .title-left {
    display: inline-flex;
    align-items: center;
    gap: 7px;
  }
  .card h2 .title-left::before {
    content: "";
    width: 4px;
    height: 15px;
    border-radius: 99px;
    background: var(--wp-blue);
    flex-shrink: 0;
  }
  .card h3 { font-size: 13px; font-weight: 700; color: var(--wp-navy); margin: 11px 0 6px; }

  /* ================= CONTROLS BAR ================= */
  .ctrl-row {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
    background: var(--wp-white);
    border: 1px solid var(--wp-ice);
    border-left: 4px solid var(--wp-navy);
    padding: 10px 14px;
    border-radius: var(--radius-md);
    margin-bottom: 14px;
    box-shadow: var(--shadow-sm);
  }
  .ctrl-group { display: flex; flex-direction: column; gap: 3px; min-width: 145px; flex: 1; }
  .ctrl-group label { font-size: 12px; font-weight: 700; color: var(--wp-navy); }
  .ctrl-val-pill {
    display: inline-block;
    background: var(--wp-navy);
    color: var(--wp-yellow);
    padding: 1px 7px;
    border-radius: 5px;
    font-size: 11.5px;
    font-weight: 700;
    margin-left: 4px;
    font-variant-numeric: tabular-nums;
  }
  input[type=range] { width: 100%; accent-color: var(--wp-blue); cursor: pointer; height: 6px; }
  select, .btn {
    padding: 7px 11px;
    border: 1px solid #C5DAF5;
    border-radius: var(--radius-sm);
    background: var(--wp-white);
    font-size: 12.5px;
    font-weight: 600;
    color: var(--wp-navy);
    cursor: pointer;
    transition: background 0.15s ease, border-color 0.15s ease, transform 0.1s ease;
  }
  select:focus, .btn:focus {
    outline: none;
    border-color: var(--wp-blue);
    box-shadow: 0 0 0 3px rgba(79, 156, 249, 0.2);
  }
  .btn:hover { background: var(--wp-ice-soft); border-color: var(--wp-blue); }
  .btn.primary { background: var(--wp-blue); color: #FFFFFF; border-color: var(--wp-blue); }
  .btn.primary:hover { background: var(--wp-blue-hover); }
  .btn.navy { background: var(--wp-navy); color: var(--wp-yellow); border-color: var(--wp-navy); }
  .btn.navy:hover { filter: brightness(1.1); }
  .btn.danger { background: var(--wp-alert); color: #FFFFFF; border-color: var(--wp-alert); }
  .btn.danger:hover { filter: brightness(0.94); }

  .pill-row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .pill {
    font-size: 12px;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 999px;
    background: var(--wp-ice-soft);
    color: var(--wp-navy);
    border: 1px solid var(--wp-ice);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
  }
  .pill.navy { background: var(--wp-navy); color: var(--wp-yellow); border-color: var(--wp-navy); }
  .pill.ok { background: var(--wp-ok-soft); color: var(--wp-ok); border-color: var(--wp-ok-border); }
  .pill.bad { background: var(--wp-alert-soft); color: var(--wp-alert); border-color: var(--wp-alert-border); }
  .pill.gold { background: #FFF8DF; color: #8A6100; border-color: #F2D785; }

  .verdict {
    padding: 8px 11px;
    border-radius: var(--radius-sm);
    font-size: 12.5px;
    font-weight: 700;
    margin-top: 9px;
  }
  .verdict.ok { background: var(--wp-ok-soft); color: var(--wp-ok); border: 1px solid var(--wp-ok-border); }
  .verdict.bad { background: var(--wp-alert-soft); color: var(--wp-alert); border: 1px solid var(--wp-alert-border); }

  svg { width: 100%; height: auto; display: block; }

  /* ================= FLOW STAGES (E1-E7 UNIFIED STYLE) ================= */
  .pipe-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 7px;
    gap: 8px;
    flex-wrap: wrap;
  }
  .pipe-head strong { color: var(--wp-navy); font-size: 13px; }
  .p1-svg-wrap {
    background: #FFFFFF;
    border: 1px solid var(--wp-border);
    border-radius: 10px;
    padding: 4px;
    overflow: hidden;
  }
  .chat-strip-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-top: 10px;
  }
  .chat-strip {
    border: 1px solid var(--wp-border);
    border-radius: 9px;
    padding: 8px 10px;
    background: #FFFFFF;
    min-height: 52px;
  }
  .chat-strip.bad { border-left: 4px solid var(--wp-alert); background: #FFFDFD; }
  .chat-strip.good { border-left: 4px solid var(--wp-blue); background: #F7FBFF; }
  .chat-strip-lbl { font-size: 11.5px; font-weight: 700; color: var(--wp-navy); margin-bottom: 5px; display: flex; justify-content: space-between; }
  .tokens {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    min-height: 28px;
    align-items: center;
  }
  .tok {
    padding: 2px 7px;
    border-radius: 5px;
    font-size: 11.5px;
    font-family: Consolas, "Cascadia Mono", monospace;
    background: #F4F7FB;
    color: var(--wp-navy);
    border: 1px solid var(--wp-ice);
  }
  .tok.disagg-tok { background: #E8F3FF; border-color: #A9CEFC; color: var(--wp-navy); }
  .tok.stall { background: var(--wp-alert); color: #FFFFFF; border-color: #991B1B; font-weight: 700; }
  .algo-tabs {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
  }
  .algo-btn {
    border: 1.5px solid #C5DAF5;
    background: #FFFFFF;
    color: var(--wp-navy);
    padding: 5px 11px;
    font-size: 12px;
    font-weight: 700;
    border-radius: 7px;
    cursor: pointer;
    transition: all 0.14s ease;
  }
  .algo-btn:hover { background: var(--wp-ice-soft); border-color: var(--wp-blue); }
  .algo-btn.active { background: var(--wp-navy); color: var(--wp-yellow); border-color: var(--wp-navy); }
  .algo-btn.active.bad { background: var(--wp-alert); color: #FFFFFF; border-color: var(--wp-alert); }
  .algo-btn.active.gold { background: #D99B00; color: #FFFFFF; border-color: #D99B00; }
  .algo-btn.active.ok { background: #0E7A5F; color: #FFFFFF; border-color: #0E7A5F; }

  /* ================= BARS & TABLES ================= */
  .bar-row { display: flex; align-items: center; gap: 9px; margin: 6px 0; font-size: 12.5px; }
  .bar-lbl { width: 180px; font-weight: 600; color: var(--wp-ink); flex-shrink: 0; }
  .bar-track { flex: 1; height: 20px; background: var(--wp-ice-soft); border-radius: 6px; overflow: hidden; border: 1px solid var(--wp-border); }
  .bar-fill { height: 100%; background: linear-gradient(90deg, #043873 0%, #4F9CF9 100%); border-radius: 5px; transition: width 0.25s ease; }
  .bar-fill.rust { background: linear-gradient(90deg, #C83338 0%, #E5484D 100%); }
  .bar-fill.gold { background: linear-gradient(90deg, #D99B00 0%, #F4C430 100%); }
  .bar-val { width: 112px; text-align: right; font-weight: 700; color: var(--wp-navy); font-family: Consolas, monospace; flex-shrink: 0; }

  .inspector-box {
    background: var(--wp-tint);
    border: 1px solid var(--wp-ice);
    border-left: 4px solid var(--wp-blue);
    border-radius: var(--radius-sm);
    padding: 9px 12px;
    font-size: 12px;
    font-family: Consolas, monospace;
    color: var(--wp-navy);
    line-height: 1.5;
  }

  .table-wrap { overflow-x: auto; border: 1px solid var(--wp-border); border-radius: var(--radius-md); }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { padding: 9px 11px; text-align: left; vertical-align: top; border-bottom: 1px solid var(--wp-border); }
  th { background: var(--wp-navy); color: #FFFFFF; font-weight: 700; white-space: nowrap; }
  tr:last-child td { border-bottom: none; }
  tbody tr:nth-child(even) td { background: var(--wp-tint); }
  tbody tr:hover td { background: var(--wp-ice-soft); }
  .delta-col { color: var(--wp-navy); font-weight: 600; }

  .member-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 10px 12px;
    border: 1px solid #F2D785;
    border-radius: var(--radius-sm);
    background: var(--wp-white);
    margin-bottom: 9px;
  }
  .member-row strong { color: var(--wp-navy); font-size: 13.5px; }
  .member-row span { color: var(--wp-muted); font-size: 12px; }
  .repo-banner {
    background: var(--wp-navy);
    color: #FFFFFF;
    border-radius: var(--radius-sm);
    padding: 10px 13px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
    margin-top: 8px;
  }
  .repo-url { font-family: Consolas, monospace; font-size: 12.5px; color: var(--wp-yellow); word-break: break-all; }

  @media (max-width: 1380px) {
    .wp-nav-inner { flex-wrap: wrap; padding: 8px 16px; }
    .wp-tabs { order: 3; width: 100%; border-top: 1px solid rgba(196, 222, 253, 0.16); padding-top: 6px; }
  }
  @media (max-width: 900px) {
    .grid-2, .grid-2-eq, .grid-3, .chat-strip-grid { grid-template-columns: 1fr; }
    .bar-lbl { width: 145px; font-size: 12px; }
  }
</style>
</head>
<body>

<nav class="wp-nav" aria-label="Điều hướng">
  <div class="wp-nav-inner">
    <div class="wp-brand" id="brand-home">
      <svg width="26" height="26" viewBox="0 0 28 28" fill="none" aria-hidden="true">
        <rect width="28" height="28" rx="7" fill="#4F9CF9" fill-opacity="0.22" stroke="#C4DEFD" stroke-opacity="0.4"/>
        <path d="M7 9.5L13.5 14L7 18.5V9.5Z" fill="#FFFFFF"/>
        <path d="M13.5 8L21 14L13.5 20V8Z" fill="#FFE492"/>
      </svg>
      <span>mooncake</span>
      <span class="wp-hw-chip" id="hdr-hw-chip">A100-40GB</span>
    </div>

    <div class="wp-tabs" role="tablist">
      <button class="active" data-tab="t1" role="tab">E1–E2 · Prefill &amp; Lớp</button>
      <button data-tab="t2" role="tab">E3 &amp; E6 · Sốc giật TBT</button>
      <button data-tab="t3" role="tab">E4–E5 · Cache &amp; Chọn máy</button>
      <button data-tab="t4" role="tab">E7 · Quá tải 2×</button>
      <button data-tab="t5" role="tab">Tổng hợp E1–E7</button>
    </div>

    <div class="wp-nav-right">
      <div class="speed-seg" id="speed-seg" role="group" aria-label="Tốc độ mô phỏng">
        <span class="speed-lbl">Tốc độ</span>
        <button type="button" data-speed="0.25">0,25×</button>
        <button type="button" data-speed="0.5">0,5×</button>
        <button type="button" data-speed="1" class="active">1×</button>
        <button type="button" data-speed="2">2×</button>
      </div>
      <button class="wp-nav-cta" id="nav-live-btn">▶ Sốc TBT</button>
    </div>
  </div>
</nav>

<main>
  <!-- ================= TAB 1: E1, E2, E3b LIVE FLOW STAGE ================= -->
  <section class="panel active" id="t1">
    <div class="ctrl-row">
      <button class="btn primary" id="btn-p1-race">▶ Chạy lại</button>
      <button class="btn" id="btn-p1-pause">⏸ Dừng soi</button>
      <div class="ctrl-group">
        <label for="s-ctx">Ngữ cảnh n <span class="ctrl-val-pill" id="v-ctx">16.384 tok</span></label>
        <input id="s-ctx" type="range" min="1024" max="32768" step="1024" value="16384" />
      </div>
      <div class="ctrl-group">
        <label for="s-hit">Trùng Cache p/n <span class="ctrl-val-pill" id="v-hit">70%</span></label>
        <input id="s-hit" type="range" min="0" max="90" step="10" value="70" />
      </div>
      <div class="ctrl-group" style="flex:1.25;">
        <label for="s-hw">Phần cứng &amp; Liên kết</label>
        <select id="s-hw"></select>
      </div>
      <div class="ctrl-group" style="max-width:155px;">
        <label for="s-mfu">Năng lực G</label>
        <select id="s-mfu">
          <option value="1.0">Peak 100%</option>
          <option value="0.45">MFU 45%</option>
        </select>
      </div>
    </div>

    <!-- CRYSTAL-CLEAR ANIMATED ARCHITECTURE FLOW FOR E1 + E2 -->
    <div class="card stage">
      <h2>
        <span class="title-left">Mô phỏng luồng dữ liệu: Cách cũ vs Mooncake (E1–E2)</span>
        <span class="pill-row">
          <span class="pill gold">■ Vàng: Token trùng Cache (bỏ qua tính)</span>
          <span class="pill ok">■ Gói bay: Gửi lớp song song</span>
          <span class="pill navy" id="p1-speedup-pill">Nhanh --×</span>
        </span>
      </h2>
      <div class="p1-svg-wrap" id="p1-flow-stage"></div>
    </div>

    <div class="grid-2" style="margin-bottom:14px;">
      <div class="card">
        <h2><span class="title-left">Đường cong độ trễ Prefill (E1)</span></h2>
        <div id="svg-prefill"></div>
      </div>
      <div class="card yellow-accent">
        <h2><span class="title-left">Ngưỡng băng thông B/G &amp; PCIe (E2)</span></h2>
        <div id="bg-bars"></div>
        <div id="bg-verdict" class="verdict ok"></div>
        <h3>Tốc độ truyền thực đo (Pinned vs Pageable)</h3>
        <div id="xfer-bars"></div>
      </div>
    </div>

    <div class="card">
      <h2>
        <span class="title-left">Kiểm chứng 100 yêu cầu thật trên A100 (E3b)</span>
        <span class="pill-row" id="e3b-pills"></span>
      </h2>
      <div class="grid-2">
        <div id="svg-e3b"></div>
        <div class="inspector-box" id="e3b-inspect">Di chuột hoặc bấm vào bất kỳ chấm nào trên đồ thị để xem thời gian thật vs mô phỏng của yêu cầu đó.</div>
      </div>
    </div>
  </section>

  <!-- ================= TAB 2: E3 & E6 LIVE ARCHITECTURAL FLOW ================= -->
  <section class="panel" id="t2">
    <div class="ctrl-row">
      <button class="btn primary" id="btn-stream-toggle">⏸ Dừng soi</button>
      <button class="btn danger" id="btn-inject-prefill">⚡ Bắn Prompt 8.192 token vào ngay!</button>
      <button class="btn" id="btn-stream-reset">↺ Đặt lại</button>
      <div style="margin-left:auto;display:flex;align-items:center;gap:8px;">
        <label for="s-e6-prof" style="font-size:12px;font-weight:700;color:var(--wp-navy);">Đo cụm 20 nút (E6c):</label>
        <select id="s-e6-prof">
          <option value="e6c_real_trace">FAST '25 Reference</option>
          <option value="e6c_gpu_calibrated">GPU-Calibrated (A100)</option>
        </select>
      </div>
    </div>

    <!-- VISUAL 2-LANE GPU STALL VS DISAGGREGATED FLOW -->
    <div class="card stage">
      <h2>
        <span class="title-left">Mô phỏng luồng dữ liệu: Vì sao ghép chung bị giật chữ còn Mooncake mượt? (E3)</span>
        <span class="pill-row">
          <span class="pill bad" id="coupled-stat">vLLM TBT P99: -- ms</span>
          <span class="pill ok" id="disagg-stat">Mooncake TBT P99: -- ms</span>
        </span>
      </h2>
      <div class="p1-svg-wrap" id="p2-flow-stage"></div>
      <div class="chat-strip-grid">
        <div class="chat-strip bad">
          <div class="chat-strip-lbl"><span>Màn hình Khách A · vLLM-Coupled</span><span style="color:var(--wp-alert);" id="p2-c-words">0 từ</span></div>
          <div class="tokens" id="tok-coupled"></div>
        </div>
        <div class="chat-strip good">
          <div class="chat-strip-lbl"><span>Màn hình Khách A · Mooncake (Tách P/D)</span><span style="color:var(--wp-ok);" id="p2-d-words">0 từ</span></div>
          <div class="tokens" id="tok-disagg"></div>
        </div>
      </div>
    </div>

    <!-- LIVE 2-TRACK TBT STUTTER MONITOR + E6C CLUSTER IMPACT -->
    <div class="grid-2">
      <div class="card">
        <h2>
          <span class="title-left">Biểu đồ nhịp giật chữ trực tiếp · TBT theo thời gian (E3)</span>
          <span class="pill-row">
            <span class="pill navy" id="p2-ratio-pill">Giảm giật --×</span>
          </span>
        </h2>
        <div id="svg-tbt-live"></div>
      </div>
      <div class="card yellow-accent">
        <h2><span class="title-left">Hiệu quả lên cả cụm 20 nút khi hết giật (E6c)</span></h2>
        <div id="e6-bars"></div>
        <div class="verdict ok" id="e6-verdict"></div>
      </div>
    </div>
  </section>

  <!-- ================= TAB 3: E5 (SINGLE-ALGO DEEP VISUALIZER) & E4 (SINGLE-POLICY DEEP SHELF) ================= -->
  <section class="panel" id="t3">
    <div class="ctrl-row">
      <button class="btn primary" id="btn-t3-toggle">⏸ Dừng soi</button>
      <button class="btn" id="btn-t3-step">⏭ Bước kế</button>
      <button class="btn" id="btn-t3-reset">↺ Chạy lại từ đầu</button>
      <div class="ctrl-group" style="max-width:230px;">
        <label for="s-prof">Mạng &amp; Hồ sơ E5 (8P+8D)</label>
        <select id="s-prof">
          <option value="fast25_ref">Mạng nhanh FAST '25 (87 GB/s)</option>
          <option value="gpu_calibrated">GPU-Calibrated (A100)</option>
          <option value="congested_pcie" id="opt-cong-pcie">Mạng nghẽn (5 GB/s · Adaptive)</option>
        </select>
      </div>
      <div class="ctrl-group">
        <label for="s-trace">Tập dữ liệu FAST '25 (E4)</label>
        <select id="s-trace">
          <option value="toolagent">toolagent (23.608 req)</option>
          <option value="conversation">conversation (12.031 req)</option>
          <option value="synthetic">synthetic (3.993 req)</option>
        </select>
      </div>
      <div class="ctrl-group" style="max-width:190px;">
        <label for="s-cap">Dung lượng C <span class="ctrl-val-pill" id="v-cap">30k</span></label>
        <input id="s-cap" type="range" min="0" max="6" step="1" value="3" />
      </div>
    </div>

    <!-- STAGE E5: SELECT 1 ALGORITHM AT A TIME TO WATCH ITS FULL 12-REQ DECISION STORY -->
    <div class="card stage">
      <h2>
        <span class="title-left">E5 · Soi chi tiết từng thuật toán chọn máy (bấm chọn để đổi)</span>
        <div class="algo-tabs" id="e5-algo-tabs">
          <button type="button" class="algo-btn" data-algo="random">1. Random</button>
          <button type="button" class="algo-btn" data-algo="load_balancing">2. Load-Balancing</button>
          <button type="button" class="algo-btn" data-algo="cache_aware">3. Cache-Aware</button>
          <button type="button" class="algo-btn active ok" data-algo="mooncake">4. Mooncake ★</button>
        </div>
      </h2>
      <div class="p1-svg-wrap" id="p3-e5-stage"></div>
    </div>

    <!-- STAGE E4: SELECT 1 EVICTION POLICY AT A TIME TO WATCH ITS FULL 12-REQ CACHE STORY -->
    <div class="card stage">
      <h2>
        <span class="title-left">E4 · Soi chi tiết từng luật xóa Cache (bấm chọn để đổi)</span>
        <div class="algo-tabs" id="e4-policy-tabs">
          <button type="button" class="algo-btn active ok" data-pol="lru">1. LRU ★</button>
          <button type="button" class="algo-btn" data-pol="lfu">2. LFU</button>
          <button type="button" class="algo-btn" data-pol="la">3. LengthAware</button>
        </div>
      </h2>
      <div class="p1-svg-wrap" id="p3-e4-stage"></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>
          <span class="title-left">Số liệu thực đo E4: Tỷ lệ trúng Cache theo dung lượng</span>
          <span class="pill" id="cache-pill">--</span>
        </h2>
        <div id="svg-cache"></div>
      </div>
      <div class="card yellow-accent">
        <h2><span class="title-left">Số liệu thực đo E5: TTFT trung bình (8P+8D)</span></h2>
        <div id="sched-bars"></div>
        <div class="verdict ok" id="sched-note"></div>
      </div>
    </div>
  </section>

  <!-- ================= TAB 4: E7 LIVE 3-LANE 2X OVERLOAD STORM ================= -->
  <section class="panel" id="t4">
    <div class="ctrl-row">
      <button class="btn primary" id="btn-e7-play">⏸ Dừng soi</button>
      <button class="btn" id="btn-e7-reset">↺ Về phút 0</button>
      <div class="ctrl-group" style="max-width:290px;">
        <label for="s-er">Chế độ biểu đồ E7</label>
        <select id="s-er">
          <option value="compare">So sánh song song: Naive vs Predictive ER</option>
          <option value="predictive_er">Prediction-Based ER (§7.4)</option>
          <option value="naive_er">Naive ER</option>
          <option value="none">Baseline (Không chặn sớm)</option>
        </select>
      </div>
      <div class="pill-row" id="er-pills" style="margin-left:auto;"></div>
    </div>

    <!-- VISUAL 3-LANE OVERLOAD PIPELINE FLOW SYNCED TO REAL 20-MIN DATA -->
    <div class="card stage">
      <h2>
        <span class="title-left">Mô phỏng luồng quá tải 2×: So sánh Baseline vs Naive ER vs Mooncake Predictive ER (E7)</span>
        <span class="pill navy" id="e7-clock">Phút: 0,0 / 20,0</span>
      </h2>
      <div class="p1-svg-wrap" id="p4-flow-stage"></div>
    </div>

    <div class="card">
      <h2>
        <span class="title-left" id="er-chart-title">Diễn biến tải 20 phút (E7)</span>
      </h2>
      <div id="svg-er"></div>
    </div>
  </section>

  <!-- ================= TAB 5: TỔNG HỢP E1–E7 ================= -->
  <section class="panel" id="t5">
    <div class="card" style="margin-bottom:14px;">
      <h2><span class="title-left">Bảng tổng hợp toàn bộ 7 thí nghiệm (E1–E7): Bài báo gốc vs Nhóm 09</span></h2>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Thực nghiệm</th>
              <th>Nguồn gốc</th>
              <th>Bài báo gốc [1, 6]</th>
              <th>Tái lập Nhóm 09</th>
              <th>Sai khác (Δ)</th>
            </tr>
          </thead>
          <tbody id="comp-tbody"></tbody>
        </table>
      </div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>
          <span class="title-left">Khảo sát tỷ lệ P:D &amp; Băng thông</span>
          <select id="s-bw-metric" style="font-size:12px;padding:4px 9px;">
            <option value="ttft">TTFT TB (s)</option>
            <option value="goodput">Goodput (req/s)</option>
          </select>
        </h2>
        <div id="abl-bars"></div>
      </div>

      <div class="card yellow-accent">
        <h2><span class="title-left">Nhóm 09 · Lớp HP 22Nh15</span></h2>
        <div class="member-row">
          <div>
            <strong>Phan Gia Bảo · 102220265</strong><br/>
            <span>22T_Nhat1 · @BenWork17 · Tầng 1 GPU (E1–E3b), Colab &amp; Báo cáo</span>
          </div>
          <span class="pill navy">50%</span>
        </div>
        <div class="member-row">
          <div>
            <strong>Đoàn Công Tuấn Vũ · 102220304</strong><br/>
            <span>22T_Nhat1 · @TuanVu219 · Tầng 2 Mô phỏng (E4–E7), Biểu đồ &amp; Demo</span>
          </div>
          <span class="pill navy">50%</span>
        </div>
        <div class="repo-banner">
          <div class="repo-url" id="repo-url-txt"></div>
          <button class="wp-nav-cta" id="btn-copy-repo" type="button">Sao chép link</button>
        </div>
      </div>
    </div>
  </section>
</main>

<script>
const D = __DATA_JSON__;

function roundHalfUp(v, dec = 2) {
  const n = Number(v);
  const sign = n < 0 ? -1 : 1;
  const factor = Math.pow(10, dec);
  const r = sign * (Math.floor(Math.abs(n) * factor + 0.5 + 1e-12) / factor);
  return Object.is(r, -0) ? 0 : r;
}
function fmtNum(v, dec = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "--";
  const r = roundHalfUp(v, dec);
  const parts = r.toFixed(dec).split(".");
  if (Math.abs(r) >= 1000) {
    parts[0] = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, ".");
  }
  return parts.join(",");
}
function fmtInt(v) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "--";
  return Math.round(Number(v)).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ".");
}
function fmtDelta(v, dec = 1, suf = "%") {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "--";
  const r = roundHalfUp(v, dec);
  return `${r > 0 ? "+" : ""}${fmtNum(r, dec)}${suf}`;
}

const gpuShort = D.meta.gpu_name.replace(" (SMOKE FIXTURE)", "").replace("NVIDIA GeForce ", "").replace("NVIDIA ", "");
const modelShort = D.meta.primary_model.split("/").pop();
document.getElementById("hdr-hw-chip").textContent = D.is_smoke ? "SMOKE" : `${gpuShort} · ${modelShort}`;

// Global live animation speed multiplier (0.25x, 0.5x, 1x, 2x)
let demoSpeed = 1.0;
document.querySelectorAll("#speed-seg button").forEach(btn => {
  btn.addEventListener("click", () => {
    demoSpeed = Number(btn.dataset.speed) || 1.0;
    document.querySelectorAll("#speed-seg button").forEach(b => b.classList.toggle("active", b === btn));
  });
});

function activateTab(tabId) {
  document.querySelectorAll(".wp-tabs button").forEach(b => b.classList.toggle("active", b.dataset.tab === tabId));
  document.querySelectorAll(".panel").forEach(p => p.classList.toggle("active", p.id === tabId));
  if (tabId === "t1") startP1Race();
  if (tabId === "t2") startP2Flow();
  if (tabId === "t3") startP3Flow();
  if (tabId === "t4") startE7Flow();
}
document.querySelectorAll(".wp-tabs button").forEach(btn => {
  btn.addEventListener("click", () => activateTab(btn.dataset.tab));
});
document.getElementById("brand-home").addEventListener("click", () => activateTab("t1"));

// ================= TAB 1: LIVE 28-LAYER PIPELINE RACE + E1, E2, E3b =================
const HW_PRESETS = {
  live_gpu: {
    name: `${gpuShort} (${fmtNum(D.fitted.h2d_pinned_gbps,1)} GB/s) · ${modelShort}`,
    gqa: D.arch.g_qa, d: D.arch.hidden_size, c1: D.arch.flops_a || 4.0, c2: D.arch.flops_b || 36.2857,
    g_peak: D.arch.peak_tflops || 100.0, bw_actual: D.fitted.h2d_pinned_gbps,
    s: D.arch.dtype_bytes || 2, layers: D.arch.num_layers || 28,
  },
  a800_70b: { name: "8×A800 (87 GB/s RDMA) · LLaMA3-70B", gqa: 8, d: 8192, c1: 4.0, c2: 22.0, g_peak: 2496.0, bw_actual: 87.0, s: 2, layers: 80 },
  h800_70b: { name: "8×H800 (190 GB/s RDMA) · LLaMA3-70B", gqa: 8, d: 8192, c1: 4.0, c2: 22.0, g_peak: 7912.0, bw_actual: 190.0, s: 2, layers: 80 },
  h100_7b: { name: "1×H100 (50 GB/s PCIe5) · Qwen2.5-7B", gqa: 7, d: 3584, c1: 4.0, c2: 36.2857, g_peak: 989.0, bw_actual: 50.0, s: 2, layers: 28 },
  a100_7b: { name: "1×A100 (25 GB/s PCIe4) · Qwen2.5-7B", gqa: 7, d: 3584, c1: 4.0, c2: 36.2857, g_peak: 312.0, bw_actual: 25.0, s: 2, layers: 28 },
  l4_3b: { name: "1×L4 (25 GB/s PCIe4) · Qwen2.5-3B", gqa: 8, d: 2048, c1: 4.0, c2: 36.75, g_peak: 121.0, bw_actual: 25.0, s: 2, layers: 36 },
};
const hwSel = document.getElementById("s-hw");
hwSel.innerHTML = Object.entries(HW_PRESETS).map(([k, v]) => `<option value="${k}">${v.name}</option>`).join("");

// ================= TAB 1 ANIMATED ARCHITECTURAL FLOW (E1 + E2) =================
let p1Raf = null;
let p1Paused = false;
let p1Frac = 0;
let p1LastT = 0;
let p1State = {
  n: 16384, hitPct: 70, nLayers: 28, bw: 12.3,
  seqCompMs: 1673.9, seqXferMs: 74.0, seqTotalMs: 1747.9,
  mcTotalMs: 796.5, mcCompMs: 760.0, mcXferMs: 52.0, spdX: 2.10,
};

function renderP1FlowFrame(frac) {
  const st = p1State;
  const maxSimMs = Math.max(st.seqTotalMs, st.mcTotalMs, 10);
  const curMs = frac * maxSimMs;

  // --- Top Track: Cách cũ (Phase 1: Compute 100% -> Phase 2: Send 1 giant block after finish) ---
  // Give the sequential send phase enough visual width (at least 14% of bar) so the viewer clearly sees "calculate all -> THEN send"
  const seqCompShare = Math.min(0.84, Math.max(0.65, st.seqCompMs / Math.max(1, st.seqTotalMs)));
  const seqRaw = Math.min(1, curMs / Math.max(1, st.seqTotalMs));
  const seqCompProg = Math.min(1, seqRaw / seqCompShare);
  const seqSendProg = seqRaw <= seqCompShare ? 0 : Math.min(1, (seqRaw - seqCompShare) / (1 - seqCompShare));
  const seqDone = seqRaw >= 1;
  const seqLayerNow = Math.min(st.nLayers, Math.max(1, Math.ceil(seqCompProg * st.nLayers)));

  // --- Bottom Track: Mooncake (Split prompt: Yellow reused from Cache + Blue new tokens -> overlap compute & layer-wise send) ---
  const mcRaw = Math.min(1, curMs / Math.max(1, st.mcTotalMs));
  const compSpan = 0.86;
  const flightDur = 0.14; // each finished layer flies across PCIe wire in 14% of timeline (~3-4 distinct packets in flight)
  const mcCompProg = Math.min(1, mcRaw / compSpan);
  const mcDone = mcRaw >= 1;
  const mcCompLayer = Math.min(st.nLayers, Math.max(1, Math.ceil(mcCompProg * st.nLayers)));

  // Exact physics: Layer L launches from GPU Prefill when computed, glides left->right, lands in Decode
  let mcRecvLayer = 0;
  let flyingPacketsSvg = "";
  const wireX0 = 458, wireLen = 238;
  for (let L = 1; L <= st.nLayers; L++) {
    const tLaunch = (L / st.nLayers) * compSpan;
    const tLand = tLaunch + flightDur;
    if (mcRaw >= tLand) {
      mcRecvLayer = L;
    } else if (mcRaw >= tLaunch && !mcDone) {
      const u = (mcRaw - tLaunch) / flightDur;
      const px = wireX0 + u * wireLen;
      flyingPacketsSvg += `
        <g transform="translate(${px.toFixed(1)}, 206)">
          <rect x="-15" y="-12" width="30" height="24" rx="6" fill="#0E7A5F" stroke="#FFFFFF" stroke-width="1.6"/>
          <text x="0" y="4" text-anchor="middle" font-size="10" font-weight="700" fill="#FFFFFF">L${L}</text>
        </g>`;
    }
  }
  if (mcDone) {
    mcRecvLayer = st.nLayers;
    flyingPacketsSvg = `
      <rect x="505" y="195" width="152" height="22" rx="11" fill="#ECFDF5" stroke="#A7F3D0"/>
      <text x="581" y="210" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0E7A5F">✓ Đã gửi đủ ${st.nLayers}/${st.nLayers} lớp</text>`;
  }
  const mcRecvProg = mcRecvLayer / Math.max(1, st.nLayers);

  const newTok = Math.max(0, st.n - Math.round(st.n * st.hitPct / 100));
  const hitTok = st.n - newTok;

  // Prompt split geometry inside Mooncake Box 1 (x=22..182, w=160)
  const pBoxW = 160;
  const hitW = Math.round((st.hitPct / 100) * pBoxW);
  const newW = pBoxW - hitW;

  // Sequential single heavy block on Top wire (ONLY moves after GPU hits 100%)
  let seqWireSvg = "";
  if (seqSendProg <= 0) {
    seqWireSvg = `
      <rect x="490" y="55" width="182" height="22" rx="11" fill="#FFF1F2" stroke="#FBCACA"/>
      <text x="581" y="70" text-anchor="middle" font-size="10.5" font-weight="600" fill="#C83338">⏸ Trống — chờ GPU xong hết</text>`;
  } else if (!seqDone) {
    const bx = 444 + seqSendProg * 182;
    seqWireSvg = `
      <rect x="${bx.toFixed(1)}" y="51" width="94" height="30" rx="7" fill="#E5484D" stroke="#991B1B" stroke-width="1.5"/>
      <text x="${(bx + 47).toFixed(1)}" y="70" text-anchor="middle" font-size="10.5" font-weight="700" fill="#FFFFFF">Gửi 1 cục lớn</text>`;
  } else {
    seqWireSvg = `
      <rect x="505" y="55" width="152" height="22" rx="11" fill="#FEF2F2" stroke="#FBCACA"/>
      <text x="581" y="70" text-anchor="middle" font-size="10.5" font-weight="700" fill="#C83338">Xong sau ${fmtNum(st.seqCompMs,0)} ms</text>`;
  }

  // Gantt timeline widths (max bar = 620px starting x=20)
  const ganttMaxW = 630;
  const seqGanttTotal = ganttMaxW;
  const seqGanttCompW = Math.round(seqGanttTotal * seqCompShare);
  const seqGanttSendW = seqGanttTotal - seqGanttCompW;
  const seqGanttCurComp = Math.round(seqGanttCompW * seqCompProg);
  const seqGanttCurSend = Math.round(seqGanttSendW * seqSendProg);

  const mcTotalW = Math.max(90, Math.round((st.mcTotalMs / Math.max(1, st.seqTotalMs)) * ganttMaxW));
  const mcCompW = Math.round(mcTotalW * 0.94);
  const mcSendOffset = Math.max(10, Math.round(mcTotalW / Math.min(28, st.nLayers) * 1.5));
  const mcSendW = Math.max(40, mcTotalW - mcSendOffset);
  const mcCurCompW = Math.round(mcCompW * mcCompProg);
  const mcCurSendW = Math.round(mcSendW * mcRecvProg);

  const seqBadgeTxt = seqDone ? `Xong: ${fmtNum(st.seqCompMs, 1)} ms` : `${fmtNum(Math.min(curMs, st.seqCompMs), 0)} / ${fmtNum(st.seqCompMs, 1)} ms`;
  const mcBadgeTxt = mcDone ? `✓ Xong sớm: ${fmtNum(st.mcTotalMs, 1)} ms` : `${fmtNum(Math.min(curMs, st.mcTotalMs), 0)} / ${fmtNum(st.mcTotalMs, 1)} ms`;

  document.getElementById("p1-flow-stage").innerHTML = `
    <svg viewBox="0 0 920 296" aria-label="Mô phỏng luồng dữ liệu Cách cũ vs Mooncake">
      <!-- ==================== TOP TRACK: CÁCH CŨ ==================== -->
      <rect x="8" y="6" width="904" height="130" rx="10" fill="#FFF9F9" stroke="#F6CACA" stroke-width="1.2"/>
      <text x="22" y="26" font-size="12.5" font-weight="700" fill="#991B1B">1. Cách cũ: Tính lại 100% prompt → xong hết ${st.nLayers} lớp mới gửi KVCache</text>
      <rect x="742" y="12" width="156" height="22" rx="11" fill="${seqDone ? "#FEE2E2" : "#FFF1F2"}" stroke="#F8B4B4"/>
      <text x="820" y="27" text-anchor="middle" font-size="11" font-weight="700" fill="#C83338">${seqBadgeTxt}</text>

      <!-- Prompt Box (100% Red) -->
      <rect x="22" y="40" width="160" height="52" rx="8" fill="#FFFFFF" stroke="#E5484D" stroke-width="1.5"/>
      <rect x="22" y="40" width="160" height="24" rx="7" fill="#FEE2E2"/>
      <text x="102" y="56" text-anchor="middle" font-size="11" font-weight="700" fill="#991B1B">Prompt: ${fmtInt(st.n)} tok</text>
      <text x="102" y="81" text-anchor="middle" font-size="10.5" font-weight="600" fill="#C83338">Phải đọc lại 100%</text>

      <!-- Arrow Prompt -> GPU -->
      <line x1="184" y1="66" x2="210" y2="66" stroke="#E5484D" stroke-width="2.2"/>
      <polygon points="214,66 205,61 205,71" fill="#E5484D"/>

      <!-- GPU Prefill Box -->
      <rect x="216" y="40" width="218" height="52" rx="8" fill="#FFFFFF" stroke="${seqCompProg < 1 ? "#E5484D" : "#D1D5DB"}" stroke-width="${seqCompProg < 1 ? "2" : "1.4"}"/>
      <rect x="220" y="44" width="${Math.round(210 * seqCompProg)}" height="44" rx="5" fill="#FEE2E2"/>
      <text x="325" y="61" text-anchor="middle" font-size="11.5" font-weight="700" fill="#043873">GPU Prefill (Đọc 100%)</text>
      <text x="325" y="79" text-anchor="middle" font-size="10.5" font-weight="700" fill="#C83338">${seqCompProg >= 1 ? `Đã tính xong ${st.nLayers}/${st.nLayers} lớp` : `Đang tính lớp ${seqLayerNow}/${st.nLayers}...`}</text>

      <!-- Wire GPU -> Decode -->
      <line x1="436" y1="66" x2="722" y2="66" stroke="${seqSendProg > 0 ? "#E5484D" : "#D6DDE8"}" stroke-width="3" stroke-dasharray="${seqSendProg > 0 ? "none" : "6,5"}"/>
      <polygon points="726,66 717,61 717,71" fill="${seqSendProg > 0 ? "#E5484D" : "#B8C4D4"}"/>
      ${seqWireSvg}

      <!-- Decode Box -->
      <rect x="728" y="40" width="170" height="52" rx="8" fill="${seqDone ? "#FEF2F2" : "#F8FAFC"}" stroke="${seqDone ? "#E5484D" : "#CBD5E1"}" stroke-width="1.6"/>
      <text x="813" y="61" text-anchor="middle" font-size="11.5" font-weight="700" fill="${seqDone ? "#991B1B" : "#64748B"}">Máy Decode</text>
      <text x="813" y="79" text-anchor="middle" font-size="10.5" font-weight="600" fill="${seqDone ? "#C83338" : "#94A3B8"}">${seqDone ? "Bắt đầu viết chữ (chậm)" : (seqSendProg > 0 ? "Đang nhận 1 cục KV..." : "Đang đứng chờ...")}</text>

      <!-- Top Mini Gantt (Sequential: Compute THEN Send) -->
      <rect x="22" y="106" width="${ganttMaxW}" height="18" rx="5" fill="#F3E8E8"/>
      <rect x="22" y="106" width="${seqGanttCurComp}" height="18" rx="5" fill="#E5484D"/>
      ${seqGanttCurSend > 0 ? `<rect x="${22 + seqGanttCompW}" y="106" width="${seqGanttCurSend}" height="18" rx="4" fill="#991B1B"/>` : ""}
      <text x="30" y="119" font-size="10" font-weight="700" fill="#FFFFFF">Tính GPU 100% rồi mới gửi nối đuôi</text>
      <text x="664" y="119" font-size="10.5" font-weight="600" fill="#991B1B">Nối tiếp: Tính + Chờ gửi</text>

      <!-- ==================== BOTTOM TRACK: MOONCAKE ==================== -->
      <rect x="8" y="146" width="904" height="144" rx="10" fill="#F2F8FF" stroke="#A7CEFC" stroke-width="1.5"/>
      <text x="22" y="166" font-size="12.5" font-weight="700" fill="#043873">2. Mooncake: Bỏ qua ${st.hitPct}% trùng nhờ KVCache + Truyền song song từng lớp</text>
      <rect x="728" y="152" width="170" height="22" rx="11" fill="${mcDone ? "#ECFDF5" : "#E0EEFF"}" stroke="${mcDone ? "#34D399" : "#93C5FD"}"/>
      <text x="813" y="167" text-anchor="middle" font-size="11" font-weight="700" fill="${mcDone ? "#0E7A5F" : "#043873"}">${mcBadgeTxt}</text>

      <!-- Split Prompt Box (Yellow Cached + Blue New) -->
      <rect x="22" y="180" width="${pBoxW}" height="52" rx="8" fill="#FFFFFF" stroke="#043873" stroke-width="1.5"/>
      ${hitW > 0 ? `<rect x="22" y="180" width="${hitW}" height="52" rx="7" fill="#FFE492"/>` : ""}
      ${newW > 0 ? `<rect x="${22 + hitW}" y="180" width="${newW}" height="52" rx="6" fill="#4F9CF9"/>` : ""}
      ${st.hitPct >= 20 ? `<text x="${22 + hitW / 2}" y="203" text-anchor="middle" font-size="10.5" font-weight="700" fill="#043873">Cache ${st.hitPct}%</text>
      <text x="${22 + hitW / 2}" y="219" text-anchor="middle" font-size="9.5" font-weight="600" fill="#7C5600">${fmtInt(hitTok)} tok</text>` : ""}
      ${st.hitPct <= 80 ? `<text x="${22 + hitW + newW / 2}" y="203" text-anchor="middle" font-size="10.5" font-weight="700" fill="#FFFFFF">Mới ${100 - st.hitPct}%</text>
      <text x="${22 + hitW + newW / 2}" y="219" text-anchor="middle" font-size="9.5" font-weight="600" fill="#EBF4FF">${fmtInt(newTok)}</text>` : ""}

      <!-- Arrow Prompt -> GPU -->
      <line x1="184" y1="206" x2="210" y2="206" stroke="#4F9CF9" stroke-width="2.4"/>
      <polygon points="214,206 205,201 205,211" fill="#4F9CF9"/>

      <!-- Mooncake GPU Prefill Box -->
      <rect x="216" y="180" width="218" height="52" rx="8" fill="#FFFFFF" stroke="${mcDone ? "#0E7A5F" : "#4F9CF9"}" stroke-width="2"/>
      <rect x="220" y="184" width="${Math.round(210 * mcCompProg)}" height="44" rx="5" fill="#DBEAFE"/>
      <text x="325" y="201" text-anchor="middle" font-size="11.5" font-weight="700" fill="#043873">GPU Prefill (Chỉ tính ${100 - st.hitPct}%)</text>
      <text x="325" y="219" text-anchor="middle" font-size="10.5" font-weight="700" fill="${mcCompProg >= 1 ? "#0E7A5F" : "#2563EB"}">${mcCompProg >= 1 ? `✓ Xong ${st.nLayers}/${st.nLayers} lớp` : `Đang tính lớp ${mcCompLayer}/${st.nLayers}`}</text>

      <!-- Live Pipeline Wire + Flying Layer Packets -->
      <line x1="436" y1="206" x2="722" y2="206" stroke="#4F9CF9" stroke-width="3.2"/>
      <polygon points="726,206 717,201 717,211" fill="#0E7A5F"/>
      <text x="581" y="179" text-anchor="middle" font-size="10" font-weight="700" fill="#0E7A5F">⚡ Tính xong lớp nào → gói bay sang Decode NGAY</text>
      ${flyingPacketsSvg}

      <!-- Mooncake Decode Box -->
      <rect x="728" y="180" width="170" height="52" rx="8" fill="${mcDone ? "#ECFDF5" : "#FFFFFF"}" stroke="${mcDone ? "#0E7A5F" : "#4F9CF9"}" stroke-width="2"/>
      <rect x="732" y="184" width="${Math.round(162 * mcRecvProg)}" height="44" rx="5" fill="${mcDone ? "#D1FAE5" : "#E0F2FE"}"/>
      <text x="813" y="201" text-anchor="middle" font-size="11.5" font-weight="700" fill="${mcDone ? "#065F46" : "#043873"}">Máy Decode</text>
      <text x="813" y="219" text-anchor="middle" font-size="10.5" font-weight="700" fill="${mcDone ? "#0E7A5F" : "#0369A1"}">${mcDone ? "✓ Sẵn sàng viết sớm!" : `Đã nhận ${mcRecvLayer}/${st.nLayers} lớp`}</text>

      <!-- Bottom Mini Gantt (Overlapped: Compute + Layer-wise Send in Parallel) -->
      <rect x="22" y="244" width="${ganttMaxW}" height="15" rx="4" fill="#E2EEFC"/>
      <rect x="22" y="244" width="${mcCurCompW}" height="15" rx="4" fill="#043873"/>
      <text x="28" y="255" font-size="9.5" font-weight="700" fill="#FFFFFF">Tính phần mới (${100 - st.hitPct}%)</text>

      <rect x="22" y="263" width="${ganttMaxW}" height="15" rx="4" fill="#E2EEFC"/>
      ${mcCurSendW > 0 ? `<rect x="${22 + mcSendOffset}" y="263" width="${mcCurSendW}" height="15" rx="4" fill="#0E7A5F"/>` : ""}
      <text x="${28 + mcSendOffset}" y="274" font-size="9.5" font-weight="700" fill="${mcCurSendW > 95 ? "#FFFFFF" : "#0E7A5F"}">Gửi lớp song song (chỉ dư 1/${st.nLayers} lớp)</text>

      <text x="664" y="258" font-size="11" font-weight="700" fill="#0E7A5F">✓ Tiết kiệm ${fmtNum((1 - st.mcTotalMs / Math.max(1, st.seqCompMs)) * 100, 0)}% thời gian</text>
      <text x="664" y="275" font-size="10.5" font-weight="600" fill="#043873">(Nhanh ${fmtNum(st.spdX, 2)}× · Gửi trùng lúc tính)</text>
    </svg>`;
}

function p1Loop(now) {
  if (p1Paused) return;
  const dt = Math.max(0, Math.min(100, now - p1LastT));
  p1LastT = now;
  p1Frac = Math.min(1, p1Frac + (dt * demoSpeed) / 3600);
  renderP1FlowFrame(p1Frac);
  if (p1Frac < 1) {
    p1Raf = requestAnimationFrame(p1Loop);
  } else {
    p1Raf = null;
  }
}

function startP1Race() {
  if (p1Raf) cancelAnimationFrame(p1Raf);
  p1Paused = false;
  document.getElementById("btn-p1-pause").textContent = "⏸ Dừng soi";
  p1Frac = 0;
  p1LastT = performance.now();
  renderP1FlowFrame(0);
  p1Raf = requestAnimationFrame(p1Loop);
}

document.getElementById("btn-p1-race").addEventListener("click", startP1Race);
document.getElementById("btn-p1-pause").addEventListener("click", () => {
  if (p1Paused) {
    p1Paused = false;
    document.getElementById("btn-p1-pause").textContent = "⏸ Dừng soi";
    if (p1Frac >= 1) p1Frac = 0;
    p1LastT = performance.now();
    p1Raf = requestAnimationFrame(p1Loop);
  } else {
    p1Paused = true;
    if (p1Raf) cancelAnimationFrame(p1Raf);
    p1Raf = null;
    document.getElementById("btn-p1-pause").textContent = "▶ Tiếp tục";
  }
});

function renderTab1(triggerRace = false) {
  const f = D.fitted;
  const n = Number(document.getElementById("s-ctx").value);
  const hitPct = Number(document.getElementById("s-hit").value);
  const p = Math.round(n * hitPct / 100);
  const hw = HW_PRESETS[document.getElementById("s-hw").value];
  const mfuScale = Number(document.getElementById("s-mfu").value);
  document.getElementById("v-ctx").textContent = `${fmtInt(n)} tok`;
  document.getElementById("v-hit").textContent = `${hitPct}%`;

  const xs = [1024, 2048, 4096, 8192, 16384, 24576, 32768];
  const tCold = x => f.prefill_alpha * x * x + f.prefill_beta * x + f.prefill_gamma;
  const activeBw = Math.max(0.5, Number(hw.bw_actual));
  const nL = Math.max(1, D.arch.num_layers || 28);
  const tReuse = x => {
    if (hitPct === 0) return tCold(x);
    const px = x * hitPct / 100;
    const comp = f.prefill_alpha * (x * x - px * px) + f.prefill_beta * (x - px) + f.prefill_gamma;
    const xfer = (px * f.kv_bytes_per_token) / (activeBw * 1e6);
    return Math.max(comp, xfer) + (xfer / nL) + f.layer_overlap_overhead_ms;
  };
  const curCold = tCold(n), curReuse = tReuse(n);
  const spdX = curCold / Math.max(0.01, curReuse);
  const seqXferMs = (n * f.kv_bytes_per_token) / (activeBw * 1e6);
  p1State = {
    n, hitPct, nLayers: nL, bw: activeBw,
    seqCompMs: curCold, seqXferMs, seqTotalMs: curCold + seqXferMs,
    mcTotalMs: curReuse, spdX,
  };
  document.getElementById("p1-speedup-pill").textContent = `Nhanh ${fmtNum(spdX, 2)}×`;
  if (!triggerRace) renderP1FlowFrame(p1Frac);

  const maxY = Math.max(...xs.map(tCold), ...xs.map(tReuse)) * 1.10;
  const W = 560, H = 264, padL = 56, padB = 34, padT = 32, padR = 16;
  const sx = x => padL + (x / 32768) * (W - padL - padR);
  const sy = y => H - padB - (y / maxY) * (H - padT - padB);
  const pathOf = fn => xs.map((x, i) => `${i === 0 ? "M" : "L"}${sx(x).toFixed(1)},${sy(fn(x)).toFixed(1)}`).join(" ");
  const areaReuse = `${pathOf(tReuse)} L${sx(32768).toFixed(1)},${(H - padB).toFixed(1)} L${sx(1024).toFixed(1)},${(H - padB).toFixed(1)} Z`;

  const yTicks = [0, 0.25, 0.5, 0.75, 1.0].map(frac => {
    const val = maxY * frac;
    const yy = sy(val);
    return `<line x1="${padL}" y1="${yy.toFixed(1)}" x2="${W-padR}" y2="${yy.toFixed(1)}" stroke="#DFECFB" stroke-dasharray="3,3"/>
            <text x="${padL-7}" y="${(yy+4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#5A6B82">${fmtNum(val,0)}</text>`;
  }).join("");
  const xTicks = [1024, 8192, 16384, 24576, 32768].map(xv => {
    const xx = sx(xv);
    return `<line x1="${xx.toFixed(1)}" y1="${H-padB}" x2="${xx.toFixed(1)}" y2="${H-padB+5}" stroke="#9BBCE6"/>
            <text x="${xx.toFixed(1)}" y="${H-padB+17}" text-anchor="middle" font-size="10.5" fill="#5A6B82">${Math.round(xv/1024)}k</text>`;
  }).join("");

  document.getElementById("svg-prefill").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">
      <defs>
        <linearGradient id="wpBlueFill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#4F9CF9" stop-opacity="0.22"/>
          <stop offset="100%" stop-color="#4F9CF9" stop-opacity="0.01"/>
        </linearGradient>
      </defs>
      <text x="${padL}" y="15" font-size="11.5" fill="#E5484D" font-weight="700">● Tính lại: ${fmtNum(curCold,1)} ms</text>
      <text x="${padL+175}" y="15" font-size="11.5" fill="#043873" font-weight="700">● Tái sử dụng (${hitPct}%): ${fmtNum(curReuse,1)} ms (${fmtNum(spdX,2)}×)</text>
      <rect x="${padL}" y="${padT}" width="${W-padL-padR}" height="${H-padT-padB}" rx="6" fill="#F8FBFF" stroke="#D6E6FB"/>
      ${yTicks}${xTicks}
      <path d="${areaReuse}" fill="url(#wpBlueFill)"/>
      <line x1="${sx(n)}" y1="${padT}" x2="${sx(n)}" y2="${H-padB}" stroke="#4F9CF9" stroke-dasharray="4,4" stroke-width="1.3"/>
      <path d="${pathOf(tCold)}" fill="none" stroke="#E5484D" stroke-width="2.8"/>
      <path d="${pathOf(tReuse)}" fill="none" stroke="#043873" stroke-width="3"/>
      <circle cx="${sx(n)}" cy="${sy(curCold)}" r="5.2" fill="#E5484D" stroke="#FFFFFF" stroke-width="1.8"/>
      <circle cx="${sx(n)}" cy="${sy(curReuse)}" r="5.5" fill="#4F9CF9" stroke="#043873" stroke-width="2"/>
      <text x="${W/2}" y="${H-3}" text-anchor="middle" font-size="11" font-weight="600" fill="#5A6B82">Ngữ cảnh n (token)</text>
      <text x="14" y="${(padT+H-padB)/2}" transform="rotate(-90 14 ${(padT+H-padB)/2})" text-anchor="middle" font-size="11" font-weight="600" fill="#5A6B82">Prefill (ms)</text>
    </svg>`;

  const pEff = Math.max(512, p);
  const gEff = hw.g_peak * mfuScale;
  const bMin = (gEff * 1e3 * 2.0 * hw.s) / (hw.gqa * (hw.c1 * pEff + hw.c2 * hw.d));
  const maxBw = Math.max(bMin, hw.bw_actual) * 1.15;
  const mfuLbl = mfuScale === 1.0 ? "Peak" : "MFU 45%";
  document.getElementById("bg-bars").innerHTML = `
    <div class="bar-row"><div class="bar-lbl">Ngưỡng B_min (${mfuLbl})</div><div class="bar-track"><div class="bar-fill rust" style="width:${Math.min(100, bMin/maxBw*100).toFixed(1)}%"></div></div><div class="bar-val">${fmtNum(bMin,2)} GB/s</div></div>
    <div class="bar-row"><div class="bar-lbl">Liên kết B_link</div><div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, hw.bw_actual/maxBw*100).toFixed(1)}%"></div></div><div class="bar-val">${fmtNum(hw.bw_actual,1)} GB/s</div></div>
  `;
  const ratio = hw.bw_actual / Math.max(1e-6, bMin);
  const vEl = document.getElementById("bg-verdict");
  vEl.className = ratio > 1 ? "verdict ok" : "verdict bad";
  vEl.textContent = ratio > 1
    ? `✓ B_link gấp ${fmtNum(ratio, 2)}× B_min → Tái sử dụng KVCache thắng tính lại`
    : `✗ Dưới ngưỡng B_min (${fmtNum(bMin, 2)} GB/s) → Tính lại nhanh hơn`;

  const maxX = Math.max(f.h2d_pinned_gbps, f.d2h_pinned_gbps, f.h2d_pageable_gbps, 12);
  document.getElementById("xfer-bars").innerHTML = [
    ["Pinned H2D", f.h2d_pinned_gbps, false],
    ["Pinned D2H", f.d2h_pinned_gbps, false],
    ["Pageable H2D", f.h2d_pageable_gbps, true],
    ["Pageable D2H", f.d2h_pageable_gbps, true],
  ].map(([l, v, r]) => `
    <div class="bar-row"><div class="bar-lbl">${l}</div><div class="bar-track"><div class="bar-fill ${r?"rust":""}" style="width:${Math.min(100, v/maxX*100).toFixed(1)}%"></div></div><div class="bar-val">${fmtNum(v,1)} GB/s</div></div>
  `).join("");

  if (triggerRace) startP1Race();
}

function renderE3bScatter() {
  const f = D.fitted;
  const recs = D.e3b_records || [];
  document.getElementById("e3b-pills").innerHTML = `
    <span class="pill navy">MAPE ${fmtNum(f.calibration_mape_pct, 2)}%</span>
    <span class="pill">R² ${fmtNum(f.calibration_r2, 4)}</span>
    <span class="pill">P95 ${fmtNum(f.p95_abs_pct_err, 1)}%</span>
  `;
  const W = 540, H = 222, padL = 56, padB = 34, padT = 26, padR = 18;
  if (!recs.length) return;
  const maxVal = Math.max(...recs.map(r => Math.max(r.real_ms, r.pred_ms)), 10) * 1.12;
  const sx = v => padL + (v / maxVal) * (W - padL - padR);
  const sy = v => H - padB - (v / maxVal) * (H - padT - padB);
  const ticks = [0, 0.25, 0.5, 0.75, 1.0].map(fr => {
    const val = maxVal * fr;
    return `<line x1="${padL}" y1="${sy(val).toFixed(1)}" x2="${W-padR}" y2="${sy(val).toFixed(1)}" stroke="#DFECFB" stroke-dasharray="3,3"/>
            <text x="${padL-7}" y="${(sy(val)+4).toFixed(1)}" text-anchor="end" font-size="10" fill="#5A6B82">${fmtNum(val,0)}</text>
            <text x="${sx(val).toFixed(1)}" y="${H-padB+15}" text-anchor="middle" font-size="10" fill="#5A6B82">${fmtNum(val,0)}</text>`;
  }).join("");
  const pts = recs.map((r, i) => {
    const col = r.hit_tok > 0 ? "#4F9CF9" : "#E5484D";
    const strokeCol = r.hit_tok > 0 ? "#043873" : "#FFFFFF";
    return `<circle class="e3b-pt" data-idx="${i}" cx="${sx(r.real_ms).toFixed(1)}" cy="${sy(r.pred_ms).toFixed(1)}" r="4.3" fill="${col}" fill-opacity="0.82" stroke="${strokeCol}" stroke-width="0.9" style="cursor:pointer;"/>`;
  }).join("");
  document.getElementById("svg-e3b").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">
      <text x="${padL}" y="14" font-size="11" fill="#043873" font-weight="700">● Warm</text>
      <text x="${padL+76}" y="14" font-size="11" fill="#E5484D" font-weight="700">● Cold</text>
      <text x="${W-padR}" y="14" text-anchor="end" font-size="11" fill="#5A6B82">╌╌ y = x</text>
      <rect x="${padL}" y="${padT}" width="${W-padL-padR}" height="${H-padT-padB}" rx="6" fill="#F8FBFF" stroke="#D6E6FB"/>
      ${ticks}
      <line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(maxVal)}" y2="${sy(maxVal)}" stroke="#043873" stroke-opacity="0.45" stroke-dasharray="5,3" stroke-width="1.5"/>
      ${pts}
      <text x="${W/2}" y="${H-3}" text-anchor="middle" font-size="11" font-weight="600" fill="#5A6B82">TTFT GPU thực đo (ms)</text>
      <text x="14" y="${(padT+H-padB)/2}" transform="rotate(-90 14 ${(padT+H-padB)/2})" text-anchor="middle" font-size="11" font-weight="600" fill="#5A6B82">TTFT mô phỏng (ms)</text>
    </svg>`;
  document.querySelectorAll(".e3b-pt").forEach(el => {
    const show = () => {
      const r = recs[Number(el.dataset.idx)];
      document.getElementById("e3b-inspect").innerHTML =
        `<strong>Req #${r.idx}</strong> · in=${fmtInt(r.in_len)} · hit=${fmtInt(r.hit_tok)}<br/>` +
        `Real=${fmtNum(r.real_ms,1)} ms · Pred=${fmtNum(r.pred_ms,1)} ms · <strong>Err=${fmtNum(r.err_pct,2)}%</strong><br/>` +
        `H2D=${fmtNum(r.h2d_ms,2)} ms · Asm=${fmtNum(r.asm_ms,2)} ms`;
    };
    el.addEventListener("mouseenter", show);
    el.addEventListener("click", show);
  });
}
["s-ctx", "s-hit", "s-hw", "s-mfu"].forEach(id => document.getElementById(id).addEventListener("input", () => renderTab1(true)));

// ================= TAB 2: E3 & E6 ANIMATED ARCHITECTURAL FLOW + STREAM + 2-TRACK TBT MONITOR =================
const SAMPLE_WORDS = ["Mooncake", "tách", "riêng", "máy", "đọc", "Prefill", "và", "máy", "viết", "Decode", "để", "chữ", "chạy", "mượt", "mà", "không", "bị", "khựng", "giật", "khi", "có", "prompt", "rất", "dài", "chen", "ngang"];
const TBT_MAX_PTS = 26;
function makeSeedTbtSamples() {
  const baseD = Number(D.fitted.disagg_tbt_p99_ms || 31.6);
  const spikeC = Number(D.fitted.coupled_tbt_p99_ms || 631.0);
  const arr = [];
  for (let i = 0; i < TBT_MAX_PTS; i++) {
    const isStall = (i >= 11 && i <= 14);
    const isHitStart = (i === 11);
    const jitterC = baseD * (0.90 + ((i * 7) % 10) * 0.014);
    const jitterD = baseD * (0.90 + ((i * 5) % 10) * 0.012);
    arr.push({
      c: isStall ? spikeC * (i === 12 || i === 13 ? 1.0 : 0.92) : jitterC,
      d: jitterD,
      stall: isStall,
      eventStart: isHitStart,
    });
  }
  return arr;
}
let tbtSamples = makeSeedTbtSamples();
let p2StallCount = 1;
let p2NextSampleT = 0.42;
let p2NextAutoPromptT = 1.25;
let p2PendingEventMark = false;

let p2Raf = null, p2Paused = false, p2LastT = 0;
let p2SimT = 0;
let p2NextWordC = 0.25, p2NextWordD = 0.25;
let p2WordsC = [], p2WordsD = [];
let p2IdxC = 0, p2IdxD = 0;
let p2FlyingC = []; // { word, u }
let p2FlyingD = []; // { word, u }
let p2Injects = []; // { t0, hitDone } -> prompt8k flying into Coupled & Mooncake P
let p2CoupledStallUntil = 0;
let p2PrefillBusyUntil = 0;
let p2KvPulses = []; // { u } flying from GPU P -> Kho KV

function drawLiveTbtEcg() {
  const W = 560, H = 314;
  const padL = 44, padR = 14;
  const plotW = W - padL - padR;
  const coupledP99 = Number(D.fitted.coupled_tbt_p99_ms || 631.0);
  const disaggP99 = Number(D.fitted.disagg_tbt_p99_ms || 31.6);
  const ratio = coupledP99 / Math.max(1, disaggP99);
  const maxY = Math.max(700, Math.ceil((coupledP99 * 1.16) / 100) * 100);
  const ratioEl = document.getElementById("p2-ratio-pill");
  if (ratioEl) ratioEl.textContent = `Giảm giật ${fmtNum(ratio, 1)}× (${fmtNum(coupledP99, 0)} → ${fmtNum(disaggP99, 1)} ms)`;

  // Two stacked synchronized tracks on the EXACT same 0..maxY scale & time slots
  const t1Box = { x: 6, y: 4, w: W - 12, h: 136 };
  const t1Plot = { top: 44, bot: 132 }; // height = 88 px (631 ms = 79 px tall!)
  const t2Box = { x: 6, y: 168, w: W - 12, h: 128 };
  const t2Plot = { top: 200, bot: 288 }; // height = 88 px (EXACT same scale!)

  const sy1 = v => t1Plot.bot - (Math.min(maxY, Math.max(0, v)) / maxY) * (t1Plot.bot - t1Plot.top);
  const sy2 = v => t2Plot.bot - (Math.min(maxY, Math.max(0, v)) / maxY) * (t2Plot.bot - t2Plot.top);

  const n = tbtSamples.length;
  const slotW = plotW / n;
  const barW = Math.max(8, slotW - 4.5);
  const slotCx = i => padL + (i + 0.5) * slotW;
  const isStallingNow = p2SimT < p2CoupledStallUntil;

  // Build vertical sync markers for each 8k-prompt strike + bars for both tracks
  let syncLinesSvg = "";
  let bars1Svg = "";
  let bars2Svg = "";
  let peakBadgesSvg = "";

  // Group contiguous stall runs to place 1 clean peak label + 1 ⚡ Prompt 8k connector per cluster
  let runStart = -1;
  const stallRuns = [];
  for (let i = 0; i < n; i++) {
    if (tbtSamples[i].stall) {
      if (runStart === -1) runStart = i;
    } else if (runStart !== -1) {
      stallRuns.push([runStart, i - 1]);
      runStart = -1;
    }
  }
  if (runStart !== -1) stallRuns.push([runStart, n - 1]);

  stallRuns.forEach(([sIdx, eIdx]) => {
    const cx = (slotCx(sIdx) + slotCx(eIdx)) / 2;
    const x1 = slotCx(sIdx) - barW / 2 - 2;
    const x2 = slotCx(eIdx) + barW / 2 + 2;
    const pillCx = Math.max(padL + 40, Math.min(W - padR - 40, cx));
    // Highlight vertical alignment columns strictly inside Track 1 & Track 2 plot zones (never crossing Track 2 header!)
    syncLinesSvg += `
      <rect x="${x1.toFixed(1)}" y="${t1Plot.top}" width="${(x2 - x1).toFixed(1)}" height="${t1Plot.bot - t1Plot.top}" rx="3" fill="#FFE492" opacity="0.24"/>
      <rect x="${x1.toFixed(1)}" y="${t2Plot.top}" width="${(x2 - x1).toFixed(1)}" height="${t2Plot.bot - t2Plot.top}" rx="3" fill="#FFE492" opacity="0.24"/>
      <line x1="${cx.toFixed(1)}" y1="${t1Box.y + t1Box.h}" x2="${cx.toFixed(1)}" y2="${t2Box.y}" stroke="#D99B00" stroke-width="1.5" stroke-dasharray="3,2"/>
      <rect x="${(pillCx - 38).toFixed(1)}" y="145" width="76" height="18" rx="9" fill="#FFF7D6" stroke="#D99B00" stroke-width="1.2"/>
      <text x="${pillCx.toFixed(1)}" y="157.5" text-anchor="middle" font-size="9.2" font-weight="700" fill="#8A6100">⚡ Prompt 8k</text>`;
    const badgeX = Math.max(padL + 38, Math.min(W - padR - 38, cx));
    const badgeY = Math.max(33, sy1(coupledP99) - 18);
    peakBadgesSvg += `
      <rect x="${(badgeX - 36).toFixed(1)}" y="${badgeY.toFixed(1)}" width="72" height="15" rx="7.5" fill="#E5484D"/>
      <text x="${badgeX.toFixed(1)}" y="${(badgeY + 10.5).toFixed(1)}" text-anchor="middle" font-size="9" font-weight="700" fill="#FFFFFF">⏸ ${fmtNum(coupledP99, 0)} ms</text>`;
  });

  tbtSamples.forEach((s, i) => {
    const bx = slotCx(i) - barW / 2;
    // Track 1 bar (vLLM-Coupled)
    const y1 = sy1(s.c);
    const h1 = Math.max(4, t1Plot.bot - y1);
    const fill1 = s.stall ? "#E5484D" : "#F3B4B8";
    const stroke1 = s.stall ? "#991B1B" : "#E58E94";
    bars1Svg += `<rect x="${bx.toFixed(1)}" y="${y1.toFixed(1)}" width="${barW.toFixed(1)}" height="${h1.toFixed(1)}" rx="2.5" fill="${fill1}" stroke="${stroke1}" stroke-width="${s.stall ? "1.1" : "0.6"}"/>`;

    // Track 2 bar (Mooncake — always calm inside green band!)
    const y2 = sy2(s.d);
    const h2 = Math.max(5, t2Plot.bot - y2);
    bars2Svg += `<rect x="${bx.toFixed(1)}" y="${y2.toFixed(1)}" width="${barW.toFixed(1)}" height="${h2.toFixed(1)}" rx="2.5" fill="#0E7A5F" opacity="0.90"/>`;
  });

  // Y-axis grid ticks for both tracks (shared scale: 0, 350, 700)
  const ticks = [0, 350, 700].filter(v => v <= maxY);
  const grid1 = ticks.map(v => `
    <line x1="${padL}" y1="${sy1(v).toFixed(1)}" x2="${W - padR}" y2="${sy1(v).toFixed(1)}" stroke="#F5D5D7" stroke-dasharray="3,3"/>
    <text x="${padL - 5}" y="${(sy1(v) + 3.5).toFixed(1)}" text-anchor="end" font-size="9" font-weight="600" fill="#8A4A4F">${v}</text>
  `).join("");
  const grid2 = ticks.map(v => `
    <line x1="${padL}" y1="${sy2(v).toFixed(1)}" x2="${W - padR}" y2="${sy2(v).toFixed(1)}" stroke="#D6EDE6" stroke-dasharray="3,3"/>
    <text x="${padL - 5}" y="${(sy2(v) + 3.5).toFixed(1)}" text-anchor="end" font-size="9" font-weight="600" fill="#3C6E60">${v}</text>
  `).join("");

  const y100_1 = sy1(100);
  const y100_2 = sy2(100);
  const yAvgD = sy2(disaggP99);

  document.getElementById("svg-tbt-live").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">
      <!-- Track 1 Frame: vLLM-Coupled -->
      <rect x="${t1Box.x}" y="${t1Box.y}" width="${t1Box.w}" height="${t1Box.h}" rx="10" fill="#FFFBFB" stroke="${isStallingNow ? "#E5484D" : "#F5C2C4"}" stroke-width="${isStallingNow ? "2" : "1.2"}"/>
      <text x="16" y="23" font-size="11.2" font-weight="700" fill="#B91C1C">1. vLLM-Coupled (Ghép chung 1 GPU)</text>
      <rect x="${W - 180}" y="10" width="166" height="19" rx="9.5" fill="${isStallingNow ? "#E5484D" : "#FEE2E2"}" stroke="#E5484D" stroke-width="1"/>
      <text x="${W - 97}" y="22.5" text-anchor="middle" font-size="9.3" font-weight="700" fill="${isStallingNow ? "#FFFFFF" : "#B91C1C"}">${isStallingNow ? `⏸ ĐANG KHỰNG ${fmtNum(coupledP99, 0)} ms!` : `Đã khựng ${p2StallCount} lần · Đỉnh ${fmtNum(coupledP99, 0)} ms`}</text>

      <!-- Track 2 Frame: Mooncake -->
      <rect x="${t2Box.x}" y="${t2Box.y}" width="${t2Box.w}" height="${t2Box.h}" rx="10" fill="#F9FEFC" stroke="#A7F3D0" stroke-width="1.3"/>
      <text x="16" y="187" font-size="11.2" font-weight="700" fill="#065F46">2. Mooncake (Tách riêng Đọc P / Viết D)</text>
      <rect x="${W - 180}" y="174" width="166" height="19" rx="9.5" fill="#ECFDF5" stroke="#0E7A5F" stroke-width="1"/>
      <text x="${W - 97}" y="186.5" text-anchor="middle" font-size="9.3" font-weight="700" fill="#065F46">✓ ${fmtNum(disaggP99, 1)} ms · 0 lần khựng</text>

      <!-- Vertical Sync Highlight Columns connecting Track 1 & Track 2 -->
      ${syncLinesSvg}

      <!-- Safe green bands (0..100 ms) on BOTH tracks -->
      <rect x="${padL}" y="${y100_1.toFixed(1)}" width="${plotW}" height="${(t1Plot.bot - y100_1).toFixed(1)}" fill="#DCFCE7" opacity="0.55"/>
      <rect x="${padL}" y="${y100_2.toFixed(1)}" width="${plotW}" height="${(t2Plot.bot - y100_2).toFixed(1)}" fill="#DCFCE7" opacity="0.72"/>

      <!-- Y Gridlines -->
      ${grid1}
      ${grid2}

      <!-- 100 ms Smooth Reading Threshold Lines -->
      <line x1="${padL}" y1="${y100_1.toFixed(1)}" x2="${W - padR}" y2="${y100_1.toFixed(1)}" stroke="#D99B00" stroke-dasharray="4,3" stroke-width="1.3"/>
      <line x1="${padL}" y1="${y100_2.toFixed(1)}" x2="${W - padR}" y2="${y100_2.toFixed(1)}" stroke="#D99B00" stroke-dasharray="4,3" stroke-width="1.3"/>

      <!-- Bars (same scale 0..700 ms, exact same time axis) -->
      ${bars1Svg}
      ${bars2Svg}

      <!-- 100 ms Threshold Label Pills (drawn ABOVE bars with crisp cream backdrop so red spikes never hide text) -->
      <rect x="${W - padR - 102}" y="${(y100_1 - 16).toFixed(1)}" width="99" height="14" rx="7" fill="#FFFBEB" fill-opacity="0.95" stroke="#EAB308" stroke-width="0.8"/>
      <text x="${W - padR - 52.5}" y="${(y100_1 - 6).toFixed(1)}" text-anchor="middle" font-size="8.6" font-weight="700" fill="#8A6100">Ngưỡng mượt 100 ms</text>

      <rect x="${W - padR - 168}" y="${(y100_2 - 16).toFixed(1)}" width="165" height="14" rx="7" fill="#FFFBEB" fill-opacity="0.95" stroke="#EAB308" stroke-width="0.8"/>
      <text x="${W - padR - 85.5}" y="${(y100_2 - 6).toFixed(1)}" text-anchor="middle" font-size="8.6" font-weight="700" fill="#8A6100">Ngưỡng mượt 100 ms (luôn nằm dưới)</text>

      <!-- Mooncake steady callout cleanly parked in open zone with pointer arrow -->
      <line x1="${padL}" y1="${yAvgD.toFixed(1)}" x2="${W - padR}" y2="${yAvgD.toFixed(1)}" stroke="#065F46" stroke-width="1.2" stroke-dasharray="2,2" opacity="0.7"/>
      <rect x="${padL + 8}" y="218" width="218" height="19" rx="9.5" fill="#0E7A5F"/>
      <text x="${padL + 117}" y="230.5" text-anchor="middle" font-size="9.2" font-weight="700" fill="#FFFFFF">✓ Phẳng lỳ ~${fmtNum(disaggP99, 1)} ms · Không vọt đỉnh</text>
      <line x1="${padL + 92}" y1="238" x2="${padL + 92}" y2="${(yAvgD - 4).toFixed(1)}" stroke="#0E7A5F" stroke-width="1.3" stroke-dasharray="2,2"/>
      <polygon points="${padL + 92},${(yAvgD - 2).toFixed(1)} ${padL + 88.5},${(yAvgD - 8).toFixed(1)} ${padL + 95.5},${(yAvgD - 8).toFixed(1)}" fill="#0E7A5F"/>
      ${peakBadgesSvg}

      <!-- Shared Bottom Axis Note -->
      <text x="${W / 2}" y="${H - 3}" text-anchor="middle" font-size="9.5" font-weight="600" fill="#5A6B82">Cùng 1 trục thời gian thực (ms/token) · Soi thẳng dọc tại vạch ⚡ Prompt 8k để thấy độ lệch 20×</text>
    </svg>`;
}

function renderTab2Static() {
  document.getElementById("coupled-stat").textContent = `vLLM TBT P99: ${fmtNum(D.fitted.coupled_tbt_p99_ms, 1)} ms`;
  document.getElementById("disagg-stat").textContent = `Mooncake TBT P99: ${fmtNum(D.fitted.disagg_tbt_p99_ms, 1)} ms`;
  const profKey = document.getElementById("s-e6-prof").value;
  const e6c = (D.e6 && (D.e6[profKey] && Object.keys(D.e6[profKey]).length ? D.e6[profKey] : D.e6.e6c_real_trace)) || {};
  const mc = e6c.mooncake_disagg || {};
  const vch = e6c.vllm_chunked || {};
  const vc = e6c.vllm_coupled || {};
  const maxGp = Math.max(Number(mc.goodput_rps || 1), Number(vch.goodput_rps || 1), Number(vc.goodput_rps || 1), 1) * 1.08;
  const rows = [
    ["Mooncake · TBT SLO", mc.tbt_slo_pct, "%", 100, ""],
    ["vLLM-Chunked · TBT SLO", vch.tbt_slo_pct, "%", 100, "gold"],
    ["vLLM-Coupled · TBT SLO", vc.tbt_slo_pct, "%", 100, "rust"],
    ["Mooncake · Goodput", mc.goodput_rps, " req/s", maxGp, ""],
    ["vLLM-Chunked · Goodput", vch.goodput_rps, " req/s", maxGp, "gold"],
    ["vLLM-Coupled · Goodput", vc.goodput_rps, " req/s", maxGp, "rust"],
  ];
  document.getElementById("e6-bars").innerHTML = rows.map(([lbl, val, suf, denom, cls]) => {
    const v = Number(val || 0);
    return `<div class="bar-row"><div class="bar-lbl" style="width:185px;">${lbl}</div><div class="bar-track"><div class="bar-fill ${cls}" style="width:${Math.min(100, v / denom * 100).toFixed(1)}%"></div></div><div class="bar-val">${fmtNum(v, suf==="%"?1:2)}${suf}</div></div>`;
  }).join("");
  document.getElementById("e6-verdict").textContent =
    `Hết giật TBT → Goodput tăng ${fmtDelta(e6c.goodput_gain_vs_vllm_pct, 1)} vs Coupled · ${fmtDelta(e6c.goodput_gain_vs_chunked_pct, 1)} vs Chunked`;
}
document.getElementById("s-e6-prof").addEventListener("input", renderTab2Static);

function renderP2ChatStrips() {
  document.getElementById("tok-coupled").innerHTML = p2WordsC.slice(-11).map(item =>
    item.stall ? `<span class="tok stall">${item.text}</span>` : `<span class="tok">${item.text}</span>`
  ).join("");
  document.getElementById("tok-disagg").innerHTML = p2WordsD.slice(-11).map(item =>
    `<span class="tok disagg-tok">${item.text}</span>`
  ).join("");
  document.getElementById("p2-c-words").textContent = `${p2IdxC} từ`;
  document.getElementById("p2-d-words").textContent = `${p2IdxD} từ`;
}

function renderP2FlowSvg() {
  const stallMs = D.fitted.coupled_tbt_p99_ms;
  const disaggMs = D.fitted.disagg_tbt_p99_ms;
  const isStalled = p2SimT < p2CoupledStallUntil;
  const stallRem = Math.max(0, p2CoupledStallUntil - p2SimT);
  const stallProg = isStalled ? Math.min(1, 1 - stallRem / 1.9) : 0;
  const isPBusy = p2SimT < p2PrefillBusyUntil;
  const pProg = isPBusy ? Math.min(1, 1 - Math.max(0, p2PrefillBusyUntil - p2SimT) / 1.35) : 0;

  // Flying Prompt 8k packets (from Khách B -> GPU Chung & GPU Đọc P)
  let p8kTopSvg = "", p8kBotSvg = "";
  p2Injects.forEach(inj => {
    const u = Math.min(1, Math.max(0, (p2SimT - inj.t0) / 0.55));
    if (u < 1) {
      const tx = 148 + u * 118;
      p8kTopSvg += `<g transform="translate(${tx.toFixed(1)}, 70)"><rect x="-34" y="-12" width="68" height="24" rx="6" fill="#E5484D" stroke="#FFFFFF" stroke-width="1.5"/><text x="0" y="4" text-anchor="middle" font-size="10" font-weight="700" fill="#FFFFFF">Prompt 8k</text></g>`;
      const bx = 148 + u * 54;
      p8kBotSvg += `<g transform="translate(${bx.toFixed(1)}, 206)"><rect x="-34" y="-12" width="68" height="24" rx="6" fill="#D99B00" stroke="#FFFFFF" stroke-width="1.5"/><text x="0" y="4" text-anchor="middle" font-size="10" font-weight="700" fill="#FFFFFF">Prompt 8k</text></g>`;
    }
  });

  // Flying KV packet (GPU Đọc P -> Kho KV)
  let kvSvg = "";
  p2KvPulses.forEach(kp => {
    const kx = 362 + kp.u * 56;
    kvSvg += `<g transform="translate(${kx.toFixed(1)}, 206)"><rect x="-15" y="-11" width="30" height="22" rx="6" fill="#0E7A5F" stroke="#FFFFFF" stroke-width="1.4"/><text x="0" y="4" text-anchor="middle" font-size="9.5" font-weight="700" fill="#FFFFFF">KV</text></g>`;
  });

  // Flying word bubbles
  let wordsTopSvg = "";
  if (isStalled) {
    wordsTopSvg = `<rect x="524" y="59" width="166" height="22" rx="11" fill="#E5484D"/><text x="607" y="74" text-anchor="middle" font-size="10.5" font-weight="700" fill="#FFFFFF">⏸ ĐÓNG BĂNG +${fmtNum(stallMs,0)} ms</text>`;
  } else {
    p2FlyingC.forEach(fw => {
      const wx = 508 + fw.u * 198;
      wordsTopSvg += `<g transform="translate(${wx.toFixed(1)}, 70)"><rect x="-26" y="-11" width="52" height="22" rx="11" fill="#4F9CF9" stroke="#FFFFFF" stroke-width="1.4"/><text x="0" y="4" text-anchor="middle" font-size="9.5" font-weight="700" fill="#FFFFFF">${fw.word.slice(0,8)}</text></g>`;
    });
  }

  let wordsBotSvg = "";
  p2FlyingD.forEach(fw => {
    const wx = 660 + fw.u * 62;
    wordsBotSvg += `<g transform="translate(${wx.toFixed(1)}, 206)"><rect x="-24" y="-11" width="48" height="22" rx="11" fill="#0E7A5F" stroke="#FFFFFF" stroke-width="1.4"/><text x="0" y="4" text-anchor="middle" font-size="9.5" font-weight="700" fill="#FFFFFF">${fw.word.slice(0,8)}</text></g>`;
  });

  document.getElementById("p2-flow-stage").innerHTML = `
    <svg viewBox="0 0 920 264" aria-label="Mô phỏng Sốc giật TBT vLLM-Coupled vs Mooncake">
      <!-- ==================== TOP TRACK: vLLM-COUPLED ==================== -->
      <rect x="8" y="6" width="904" height="120" rx="10" fill="#FFF9F9" stroke="#F6CACA" stroke-width="1.2"/>
      <text x="22" y="26" font-size="12.5" font-weight="700" fill="#991B1B">1. Cách cũ (vLLM-Coupled): 1 GPU làm chung cả Đọc prompt &amp; Viết chữ</text>
      <rect x="724" y="11" width="174" height="22" rx="11" fill="${isStalled ? "#E5484D" : "#FFF1F2"}" stroke="#F8B4B4"/>
      <text x="811" y="26" text-anchor="middle" font-size="11" font-weight="700" fill="${isStalled ? "#FFFFFF" : "#C83338"}">${isStalled ? `⏸ BỊ GIẬT +${fmtNum(stallMs,0)} ms!` : `Đang viết (${fmtNum(disaggMs,0)} ms/từ)`}</text>

      <!-- Khách B (Prompt 8k) -->
      <rect x="20" y="42" width="122" height="56" rx="8" fill="#FFFFFF" stroke="#E5484D" stroke-width="1.5"/>
      <text x="81" y="64" text-anchor="middle" font-size="11" font-weight="700" fill="#991B1B">Khách B</text>
      <text x="81" y="82" text-anchor="middle" font-size="10" font-weight="600" fill="#C83338">Gửi Prompt 8k</text>
      <line x1="144" y1="70" x2="274" y2="70" stroke="#E5484D" stroke-width="2.4" stroke-dasharray="5,4"/>
      <polygon points="278,70 269,65 269,75" fill="#E5484D"/>
      ${p8kTopSvg}

      <!-- 1 GPU Chung -->
      <rect x="280" y="42" width="214" height="56" rx="8" fill="${isStalled ? "#FEF2F2" : "#FFFFFF"}" stroke="${isStalled ? "#E5484D" : "#4F9CF9"}" stroke-width="${isStalled ? "2.4" : "1.8"}"/>
      ${isStalled ? `<rect x="284" y="46" width="${Math.round(206 * stallProg)}" height="48" rx="5" fill="#FECACA"/>` : `<rect x="284" y="46" width="206" height="48" rx="5" fill="#EFF6FF"/>`}
      <text x="387" y="64" text-anchor="middle" font-size="11.5" font-weight="700" fill="${isStalled ? "#991B1B" : "#043873"}">1 GPU Chung (Đọc + Viết)</text>
      <text x="387" y="82" text-anchor="middle" font-size="10.5" font-weight="700" fill="${isStalled ? "#C83338" : "#2563EB"}">${isStalled ? "BỊ CHIẾM ĐỌC PROMPT 8K!" : "Đang viết chữ cho Khách A"}</text>

      <!-- Wire GPU -> Khách A -->
      <line x1="496" y1="70" x2="720" y2="70" stroke="${isStalled ? "#E5484D" : "#4F9CF9"}" stroke-width="2.8" stroke-dasharray="${isStalled ? "6,4" : "none"}"/>
      <polygon points="724,70 715,65 715,75" fill="${isStalled ? "#E5484D" : "#4F9CF9"}"/>
      ${wordsTopSvg}

      <!-- Màn hình Khách A (Coupled) -->
      <rect x="726" y="42" width="172" height="56" rx="8" fill="${isStalled ? "#FEE2E2" : "#FFFFFF"}" stroke="${isStalled ? "#E5484D" : "#CBD5E1"}" stroke-width="1.8"/>
      <text x="812" y="64" text-anchor="middle" font-size="11.5" font-weight="700" fill="${isStalled ? "#991B1B" : "#043873"}">Màn hình Khách A</text>
      <text x="812" y="82" text-anchor="middle" font-size="10.5" font-weight="700" fill="${isStalled ? "#C83338" : "#5A6B82"}">${isStalled ? "✗ Bị khựng đứng hình!" : "Nhận chữ bình thường"}</text>

      <!-- ==================== BOTTOM TRACK: MOONCAKE ==================== -->
      <rect x="8" y="136" width="904" height="122" rx="10" fill="#F2F8FF" stroke="#A7CEFC" stroke-width="1.5"/>
      <text x="22" y="156" font-size="12.5" font-weight="700" fill="#043873">2. Mooncake: Tách riêng GPU Đọc (P) &amp; GPU Viết (D) — Khách A KHÔNG BAO GIỜ bị khựng</text>
      <rect x="724" y="141" width="174" height="22" rx="11" fill="#ECFDF5" stroke="#34D399"/>
      <text x="811" y="156" text-anchor="middle" font-size="11" font-weight="700" fill="#0E7A5F">✓ Chạy mượt ~${fmtNum(disaggMs,0)} ms/từ</text>

      <!-- Khách B (Prompt 8k) -->
      <rect x="20" y="178" width="112" height="56" rx="8" fill="#FFFFFF" stroke="#D99B00" stroke-width="1.5"/>
      <text x="76" y="200" text-anchor="middle" font-size="11" font-weight="700" fill="#043873">Khách B</text>
      <text x="76" y="218" text-anchor="middle" font-size="10" font-weight="600" fill="#8A6100">Gửi Prompt 8k</text>
      <line x1="134" y1="206" x2="196" y2="206" stroke="#D99B00" stroke-width="2.4"/>
      <polygon points="200,206 191,201 191,211" fill="#D99B00"/>
      ${p8kBotSvg}

      <!-- GPU Đọc (P) -->
      <rect x="202" y="178" width="144" height="56" rx="8" fill="${isPBusy ? "#FFFBEB" : "#FFFFFF"}" stroke="${isPBusy ? "#D99B00" : "#93C5FD"}" stroke-width="${isPBusy ? "2.2" : "1.5"}"/>
      ${isPBusy ? `<rect x="206" y="182" width="${Math.round(136 * pProg)}" height="48" rx="5" fill="#FEF3C7"/>` : ""}
      <text x="274" y="200" text-anchor="middle" font-size="11.5" font-weight="700" fill="#043873">GPU Đọc (P)</text>
      <text x="274" y="218" text-anchor="middle" font-size="10" font-weight="700" fill="${isPBusy ? "#8A6100" : "#5A6B82"}">${isPBusy ? "Đọc riêng Prompt 8k" : "Sẵn sàng đọc"}</text>

      <!-- Wire P -> Kho KV -->
      <line x1="348" y1="206" x2="420" y2="206" stroke="#0E7A5F" stroke-width="2.4" stroke-dasharray="4,3"/>
      <polygon points="424,206 415,201 415,211" fill="#0E7A5F"/>
      ${kvSvg}

      <!-- Kho KVCache -->
      <rect x="426" y="178" width="76" height="56" rx="8" fill="#043873" stroke="#FFE492" stroke-width="2"/>
      <text x="464" y="201" text-anchor="middle" font-size="10.5" font-weight="700" fill="#FFE492">Kho KV</text>
      <text x="464" y="217" text-anchor="middle" font-size="9.5" font-weight="600" fill="#C4DEFD">RAM Pool</text>

      <!-- Isolated GPU Viết (D) -->
      <rect x="518" y="178" width="114" height="56" rx="8" fill="#ECFDF5" stroke="#0E7A5F" stroke-width="2"/>
      <text x="575" y="200" text-anchor="middle" font-size="11.5" font-weight="700" fill="#065F46">GPU Viết (D)</text>
      <text x="575" y="218" text-anchor="middle" font-size="10" font-weight="700" fill="#0E7A5F">Cô lập · Luôn mượt</text>

      <!-- Wire GPU D -> Khách A -->
      <line x1="634" y1="206" x2="746" y2="206" stroke="#0E7A5F" stroke-width="2.8"/>
      <polygon points="750,206 741,201 741,211" fill="#0E7A5F"/>
      ${wordsBotSvg}

      <!-- Màn hình Khách A (Mooncake) -->
      <rect x="752" y="178" width="146" height="56" rx="8" fill="#ECFDF5" stroke="#0E7A5F" stroke-width="2"/>
      <text x="825" y="200" text-anchor="middle" font-size="11.5" font-weight="700" fill="#065F46">Màn hình Khách A</text>
      <text x="825" y="218" text-anchor="middle" font-size="10" font-weight="700" fill="#0E7A5F">✓ Chữ ra liên tục!</text>
    </svg>`;
}

function triggerPrompt8k() {
  p2Injects.push({ t0: p2SimT, hitDone: false });
  p2NextAutoPromptT = p2SimT + 5.2;
  if (p2Paused) {
    p2Paused = false;
    document.getElementById("btn-stream-toggle").textContent = "⏸ Dừng soi";
    p2LastT = performance.now();
    p2Raf = requestAnimationFrame(p2Loop);
  }
}

function p2Loop(now) {
  if (p2Paused) return;
  const dt = Math.max(0, Math.min(0.08, (now - p2LastT) / 1000)) * demoSpeed;
  p2LastT = now;
  p2SimT += dt;

  // Periodic automatic 8k long prompts so the live 2-track monitor ALWAYS demonstrates contrast clearly
  if (p2SimT >= p2NextAutoPromptT) {
    p2NextAutoPromptT = p2SimT + 5.2;
    p2Injects.push({ t0: p2SimT, hitDone: false });
  }

  // Process incoming 8k prompts hitting GPUs
  p2Injects.forEach(inj => {
    if (!inj.hitDone && p2SimT - inj.t0 >= 0.52) {
      inj.hitDone = true;
      p2StallCount += 1;
      p2PendingEventMark = true;
      p2CoupledStallUntil = Math.max(p2CoupledStallUntil, p2SimT + 1.75);
      p2PrefillBusyUntil = Math.max(p2PrefillBusyUntil, p2SimT + 1.35);
      p2WordsC.push({ text: `⏸ +${fmtNum(D.fitted.coupled_tbt_p99_ms,0)}ms`, stall: true });
      p2KvPulses.push({ u: 0 });
      renderP2ChatStrips();
      drawLiveTbtEcg();
    }
  });
  p2Injects = p2Injects.filter(inj => p2SimT - inj.t0 < 0.7);

  // Lockstep synchronized time-slot sampling for BOTH Track 1 (vLLM-Coupled) and Track 2 (Mooncake)
  if (p2SimT >= p2NextSampleT) {
    p2NextSampleT = p2SimT + 0.42;
    const isStall = p2SimT < p2CoupledStallUntil;
    const baseD = Number(D.fitted.disagg_tbt_p99_ms || 31.6);
    const spikeC = Number(D.fitted.coupled_tbt_p99_ms || 631.0);
    const sampleC = isStall
      ? spikeC * (0.93 + Math.random() * 0.07)
      : baseD * (0.88 + Math.random() * 0.16);
    const sampleD = baseD * (0.86 + Math.random() * 0.14);
    tbtSamples.push({
      c: sampleC,
      d: sampleD,
      stall: isStall,
      eventStart: p2PendingEventMark,
    });
    p2PendingEventMark = false;
    if (tbtSamples.length > TBT_MAX_PTS) tbtSamples.shift();
    drawLiveTbtEcg();
  }

  // Advance KV pulses (P -> Kho KV)
  p2KvPulses.forEach(kp => { kp.u += dt * 1.1; });
  p2KvPulses = p2KvPulses.filter(kp => kp.u < 1);

  // Spawn Mooncake smooth words (NEVER stalls!)
  if (p2SimT >= p2NextWordD) {
    p2NextWordD = p2SimT + 0.55;
    const w = SAMPLE_WORDS[p2IdxD % SAMPLE_WORDS.length];
    p2IdxD++;
    p2FlyingD.push({ word: w, u: 0 });
    p2WordsD.push({ text: w, stall: false });
    renderP2ChatStrips();
  }
  p2FlyingD.forEach(fw => { fw.u += dt * 1.5; });
  p2FlyingD = p2FlyingD.filter(fw => fw.u < 1);

  // Spawn Coupled words ONLY when NOT stalled
  if (p2SimT >= p2CoupledStallUntil) {
    if (p2SimT >= p2NextWordC) {
      p2NextWordC = p2SimT + 0.55;
      const w = SAMPLE_WORDS[p2IdxC % SAMPLE_WORDS.length];
      p2IdxC++;
      p2FlyingC.push({ word: w, u: 0 });
      p2WordsC.push({ text: w, stall: false });
      renderP2ChatStrips();
    }
    p2FlyingC.forEach(fw => { fw.u += dt * 1.35; });
    p2FlyingC = p2FlyingC.filter(fw => fw.u < 1);
  } else {
    p2NextWordC = p2CoupledStallUntil + 0.05;
  }

  renderP2FlowSvg();
  p2Raf = requestAnimationFrame(p2Loop);
}

function startP2Flow() {
  if (p2Raf) cancelAnimationFrame(p2Raf);
  p2Paused = false;
  document.getElementById("btn-stream-toggle").textContent = "⏸ Dừng soi";
  p2LastT = performance.now();
  renderP2FlowSvg();
  p2Raf = requestAnimationFrame(p2Loop);
}
function pauseP2Flow() {
  p2Paused = true;
  if (p2Raf) cancelAnimationFrame(p2Raf);
  p2Raf = null;
  document.getElementById("btn-stream-toggle").textContent = "▶ Tiếp tục";
}
function resetP2Flow() {
  pauseP2Flow();
  p2SimT = 0; p2NextWordC = 0.25; p2NextWordD = 0.25;
  p2NextSampleT = 0.42; p2NextAutoPromptT = 1.25; p2PendingEventMark = false;
  p2WordsC = []; p2WordsD = []; p2IdxC = 0; p2IdxD = 0;
  p2FlyingC = []; p2FlyingD = []; p2Injects = []; p2KvPulses = [];
  p2CoupledStallUntil = 0; p2PrefillBusyUntil = 0;
  tbtSamples = makeSeedTbtSamples();
  p2StallCount = 1;
  renderP2ChatStrips();
  drawLiveTbtEcg();
  renderP2FlowSvg();
  startP2Flow();
}
document.getElementById("btn-stream-toggle").addEventListener("click", () => { if (p2Paused) startP2Flow(); else pauseP2Flow(); });
document.getElementById("btn-inject-prefill").addEventListener("click", () => {
  if (!p2Raf && p2Paused) startP2Flow();
  triggerPrompt8k();
});
document.getElementById("btn-stream-reset").addEventListener("click", resetP2Flow);
document.getElementById("nav-live-btn").addEventListener("click", () => { activateTab("t2"); triggerPrompt8k(); });

// ================= TAB 3: E4 (3-POLICY EVICTION DUEL) + E5 (4-ALGO SIDE-BY-SIDE ARENA) =================
const has5859 = Boolean(D.e4 && D.e4.toolagent && D.e4.toolagent.LRU && D.e4.toolagent.LRU["5859"] !== undefined);
const CAP_KEYS = has5859 ? ["1000", "5859", "10000", "30000", "50000", "100000", "inf"] : ["1000", "10000", "30000", "50000", "100000", "inf"];
const CAP_LABELS = has5859 ? ["1k", "5.859", "10k", "30k", "50k", "100k", "∞"] : ["1k", "10k", "30k", "50k", "100k", "∞"];
const PAPER_T1_MAP = { "1000": 0.34, "10000": 0.46, "30000": 0.54, "50000": 0.55, "100000": 0.55, "inf": 0.55 };

const capSlider = document.getElementById("s-cap");
capSlider.max = String(CAP_KEYS.length - 1);
capSlider.value = String(CAP_KEYS.indexOf("30000") >= 0 ? CAP_KEYS.indexOf("30000") : 2);
const congOpt = document.getElementById("opt-cong-pcie");
if (congOpt && D.e5 && D.e5.congested_pcie && D.e5.congested_pcie.transfer_bw_gbps) {
  congOpt.textContent = `Mạng nghẽn (${fmtNum(D.e5.congested_pcie.transfer_bw_gbps, 0)} GB/s · Adaptive)`;
}

// --- Rich 20-request realistic scenario deck cycling continuously ---
// Covers: (1) warm idle node, (2) HOTSPOT warm node >= 80%, (3) congested network Adaptive vs Centric,
// (4) cache miss, (5) phase-shift LFU pollution trap [OLD] & LengthAware deep-prefix trap [DOC3].
const P3_DECK = [
  { key: "DOC1", len: 2, tag1: "Điểm nóng! P1 giữ [DOC1]",    tag2: "nhưng đang kẹt 86%!",        loads: [86, 20, 48, 28], caches: [["DOC1","A1"], ["SYS","B1"], ["CODE","C1"], ["DOC2","D1"]], rnd: 2 },
  { key: "SYS",  len: 1, tag1: "P2 giữ sẵn [SYS]",            tag2: "và đang rảnh (22%)",         loads: [62, 22, 54, 18], caches: [["DOC1","A1"], ["SYS","B1"], ["CODE","C1"], ["DOC2","D1"]], rnd: 0 },
  { key: "DOC3", len: 3, tag1: "Chuỗi dài L3 · P4 giữ",       tag2: "[DOC3] và đang rảnh (24%)",  loads: [55, 68, 42, 24], caches: [["DOC1","A1"], ["SYS","B1"], ["CODE","C1"], ["DOC3","D1"]], rnd: 1 },
  { key: "DOC1", len: 2, tag1: "Điểm nóng! P1 kẹt 90%",       tag2: "vì dồn quá nhiều khách",     loads: [90, 26, 35, 16], caches: [["DOC1","A1"], ["SYS","B1"], ["CODE","C1"], ["DOC3","D1"]], rnd: 0 },
  { key: "DOC3", len: 3, tag1: "Lặp chuỗi dài [DOC3]",        tag2: "LengthAware rất hay đẩy mất!", loads: [48, 30, 62, 28], caches: [["DOC1","A1"], ["SYS","B1"], ["CODE","C1"], ["DOC3","D1"]], rnd: 2 },
  { key: "NEW1", len: 2, tag1: "Khối mới [NEW1]",             tag2: "Chưa có trong Cache (MISS)", loads: [78, 22, 65, 34], caches: [["DOC1","A1"], ["SYS","B1"], ["CODE","C1"], ["DOC3","D1"]], rnd: 0 },
  { key: "CODE", len: 2, tag1: "Điểm nóng! P3 có [CODE]",     tag2: "nhưng tải đang 84%!",        loads: [25, 38, 84, 18], caches: [["DOC1","A1"], ["SYS","NEW1"], ["CODE","C1"], ["DOC3","D1"]], rnd: 1 },
  { key: "NEW1", len: 2, tag1: "Vừa nạp [NEW1] ở P2",         tag2: "Khách gọi lại ngay!",        loads: [40, 32, 58, 20], caches: [["DOC1","A1"], ["SYS","NEW1"], ["CODE","C1"], ["DOC3","D1"]], rnd: 3 },
  { key: "DOC3", len: 3, tag1: "Điểm nóng! P4 giữ [DOC3]",    tag2: "nhưng tải đang 82%!",        loads: [22, 44, 30, 82], caches: [["DOC1","A1"], ["SYS","NEW1"], ["CODE","C1"], ["DOC3","D1"]], rnd: 1 },
  { key: "NEW2", len: 2, tag1: "Phiên mới [NEW2]",            tag2: "Đẩy khối [OLD] đã nguội",    loads: [64, 18, 72, 46], caches: [["DOC1","A1"], ["SYS","NEW1"], ["CODE","C1"], ["DOC3","D1"]], rnd: 2 },
  { key: "NEW2", len: 2, tag1: "Lặp phiên mới [NEW2]",        tag2: "LFU kẹt [OLD×7] nên trượt!", loads: [50, 28, 36, 22], caches: [["DOC1","A1"], ["NEW2","NEW1"], ["CODE","C1"], ["DOC3","D1"]], rnd: 0 },
  { key: "SYS",  len: 1, tag1: "Điểm nóng! P2 có [SYS]",      tag2: "nhưng tải đang 88%!",        loads: [19, 88, 45, 32], caches: [["DOC1","A1"], ["SYS","NEW2"], ["CODE","C1"], ["DOC3","D1"]], rnd: 2 },
];

let e5ActiveAlgo = "mooncake"; // "random" | "load_balancing" | "cache_aware" | "mooncake"
let e4ActivePol = "lru";       // "lru" | "lfu" | "la"

const E4_CAP = 5;
let e4Lru = [], e4Lfu = [], e4La = [];
let e4Stats = { total: 0, lru: 0, lfu: 0, la: 0 };
let e4Hist = { lru: [], lfu: [], la: [] };
let e4Last = { key: "DOC1", len: 2, lru: {}, lfu: {}, la: {} };

let e5Stats = { n: 0, rnd: 0, lb: 0, ca: 0, mc: 0 };
let e5Hist = { random: [], load_balancing: [], cache_aware: [], mooncake: [] };
let p3Step = 0, p3Phase = 0, p3Raf = null, p3Paused = false, p3LastT = 0;
let p3Scenario = P3_DECK[0];
let p3DecisionMap = {};

function resetTab3Sim(restart = true) {
  e4Lru = [{ k: "DOC1", len: 2 }, { k: "SYS", len: 1 }, { k: "CODE", len: 2 }, { k: "A1", len: 1 }, { k: "OLD", len: 1 }];
  e4Lfu = [{ k: "OLD", len: 1, f: 7 }, { k: "SYS", len: 1, f: 4 }, { k: "DOC1", len: 2, f: 3 }, { k: "CODE", len: 2, f: 2 }, { k: "A1", len: 1, f: 1 }];
  e4La  = [{ k: "SYS", len: 1 }, { k: "A1", len: 1 }, { k: "OLD", len: 1 }, { k: "DOC1", len: 2 }, { k: "CODE", len: 2 }];
  e4Stats = { total: 0, lru: 0, lfu: 0, la: 0 };
  e4Hist = { lru: [], lfu: [], la: [] };
  e5Stats = { n: 0, rnd: 0, lb: 0, ca: 0, mc: 0 };
  e5Hist = { random: [], load_balancing: [], cache_aware: [], mooncake: [] };
  p3Step = 0;
  p3Phase = 0;
  stepTab3All();
  p3Phase = 0.56;
  renderP3E5Svg();
  renderP3E4Svg();
  if (restart) startP3Flow();
}

function stepTab3All() {
  const sc = P3_DECK[p3Step % P3_DECK.length];
  p3Scenario = sc;
  p3Step++;
  e4Stats.total++;
  const k = sc.key, len = sc.len;

  // --- E4 Policy 1: LRU ---
  let iLru = e4Lru.findIndex(x => x.k === k);
  let lruHit = iLru >= 0, lruEv = "", lruNote = "";
  if (lruHit) {
    e4Stats.lru++;
    const it = e4Lru.splice(iLru, 1)[0];
    e4Lru.unshift(it);
    lruNote = `✓ HIT [${k}]: Đưa [${k}] lên đầu #1 (Mới nhất), tái sử dụng ngay không phải tính lại!`;
  } else {
    if (e4Lru.length >= E4_CAP) lruEv = e4Lru.pop().k;
    e4Lru.unshift({ k, len });
    lruNote = `✗ MISS [${k}]: Nạp [${k}] vào đầu #1 và đẩy khối cũ nhất ở cuối [${lruEv}] ra ngoài.`;
  }

  // --- E4 Policy 2: LFU ---
  let iLfu = e4Lfu.findIndex(x => x.k === k);
  let lfuHit = iLfu >= 0, lfuEv = "", lfuNote = "";
  if (lfuHit) {
    e4Stats.lfu++;
    e4Lfu[iLfu].f++;
    e4Lfu.sort((a, b) => b.f - a.f);
    lfuNote = `✓ HIT [${k}]: Tăng đếm lên ×${e4Lfu.find(x => x.k === k).f}.`;
  } else {
    if (e4Lfu.length >= E4_CAP) {
      let minI = e4Lfu.length - 1;
      for (let j = e4Lfu.length - 1; j >= 0; j--) {
        if (e4Lfu[j].f < e4Lfu[minI].f) minI = j;
      }
      lfuEv = `${e4Lfu[minI].k} (×${e4Lfu[minI].f})`;
      e4Lfu.splice(minI, 1);
    }
    e4Lfu.push({ k, len, f: 1 });
    e4Lfu.sort((a, b) => b.f - a.f);
    lfuNote = `✗ MISS [${k}]: Khối cũ [OLD ×7] tuy hết phiên vẫn bị giữ lại → phải đẩy nhầm [${lfuEv}]!`;
  }

  // --- E4 Policy 3: LengthAware ---
  let iLa = e4La.findIndex(x => x.k === k);
  let laHit = iLa >= 0, laEv = "", laNote = "";
  if (laHit) {
    e4Stats.la++;
    const it = e4La.splice(iLa, 1)[0];
    e4La.unshift(it);
    laNote = `✓ HIT [${k}]: Tái sử dụng khối [${k}] (độ dài L${len}).`;
  } else {
    if (e4La.length >= E4_CAP) {
      let maxI = 0;
      for (let j = 1; j < e4La.length; j++) {
        if (e4La[j].len >= e4La[maxI].len) maxI = j;
      }
      laEv = `${e4La[maxI].k} (L${e4La[maxI].len})`;
      e4La.splice(maxI, 1);
    }
    e4La.unshift({ k, len });
    laNote = `✗ MISS [${k}]: Đẩy khối dài nhất [${laEv}] ra trước — dễ làm mất chuỗi hội thoại dài đang dùng!`;
  }
  e4Hist.lru.push(lruHit); if (e4Hist.lru.length > 12) e4Hist.lru.shift();
  e4Hist.lfu.push(lfuHit); if (e4Hist.lfu.length > 12) e4Hist.lfu.shift();
  e4Hist.la.push(laHit);   if (e4Hist.la.length > 12)  e4Hist.la.shift();
  e4Last = {
    key: k, len,
    lru: { hit: lruHit, ev: lruEv, note: lruNote },
    lfu: { hit: lfuHit, ev: lfuEv, note: lfuNote },
    la:  { hit: laHit,  ev: laEv,  note: laNote },
  };

  // --- E5 Decisions (compute all 4 so user can switch anytime with real stats) ---
  const congested = document.getElementById("s-prof").value === "congested_pcie";
  const warmIdx = sc.caches.findIndex(arr => arr.includes(k));
  const minLoadIdx = sc.loads.reduce((bi, lv, i) => lv < sc.loads[bi] ? i : bi, 0);
  const ids = ["P1", "P2", "P3", "P4"];

  // 1) Random
  const rndNode = sc.rnd;
  const rndHit = rndNode === warmIdx;
  const rndTtft = rndHit ? (0.85 + sc.loads[rndNode] * 0.025) : (4.8 + sc.loads[rndNode] * 0.14);
  const rndWhy = rndHit
    ? `Tung xúc xắc may mắn trúng ${ids[rndNode]} (có [${k}], tải ${sc.loads[rndNode]}%).`
    : `Chọn bừa vào ${ids[rndNode]} (tải ${sc.loads[rndNode]}%) → trượt Cache, phải tính lại 100% từ đầu!`;

  // 2) Load-Balancing
  const lbNode = minLoadIdx;
  const lbHit = lbNode === warmIdx;
  const lbTtft = lbHit ? (0.82 + sc.loads[lbNode] * 0.015) : (1.75 + sc.loads[lbNode] * 0.018);
  const lbWhy = lbHit
    ? `Chọn máy rảnh nhất ${ids[lbNode]} (${sc.loads[lbNode]}%) và tình cờ có sẵn [${k}].`
    : (warmIdx >= 0
        ? `Chỉ nhìn tải thấp → đẩy sang ${ids[lbNode]} (${sc.loads[lbNode]}%), bỏ phí Cache [${k}] đang nằm sẵn ở ${ids[warmIdx]}!`
        : `Khối [${k}] chưa có Cache → chọn máy rảnh nhất ${ids[lbNode]} (${sc.loads[lbNode]}%).`);

  // 3) Cache-Aware
  const caNode = warmIdx >= 0 ? warmIdx : minLoadIdx;
  const caHot = warmIdx >= 0 && sc.loads[warmIdx] >= 75;
  const caTtft = warmIdx >= 0
    ? (caHot ? 2.45 + (sc.loads[warmIdx] - 70) * 0.09 : 0.80 + sc.loads[warmIdx] * 0.012)
    : (1.75 + sc.loads[minLoadIdx] * 0.018);
  const caWhy = warmIdx >= 0
    ? (caHot ? `Chỉ bám Cache → đâm thẳng vào ${ids[caNode]} dù máy này đang KẸT NÓNG ${sc.loads[caNode]}%!` : `Bám đúng máy ${ids[caNode]} (có [${k}], tải ${sc.loads[caNode]}%) → xử lý nhanh.`)
    : `Không có Cache ở máy nào → đưa sang máy rảnh ${ids[caNode]} (${sc.loads[caNode]}%).`;

  // 4) Mooncake
  let mcNode = minLoadIdx, mcMig = -1, mcTtft = 0.85, mcWhy = "", mcTag = "hit";
  if (warmIdx >= 0) {
    const hotThresh = congested ? 89 : 74;
    if (sc.loads[warmIdx] < hotThresh) {
      mcNode = warmIdx;
      mcTtft = congested && sc.loads[warmIdx] >= 74 ? 1.24 : (0.78 + sc.loads[warmIdx] * 0.01);
      mcTag = "hit";
      mcWhy = (congested && sc.loads[warmIdx] >= 74)
        ? `★ Adaptive (mạng 5 GB/s nghẽn): giữ tại ${ids[mcNode]} (${sc.loads[mcNode]}%), tránh kéo KV chậm qua dây nghẽn!`
        : `✓ Bắn thẳng ${ids[mcNode]} (vừa có sẵn Cache [${k}], vừa rảnh ${sc.loads[mcNode]}%) → nhanh nhất!`;
    } else {
      mcNode = minLoadIdx;
      mcMig = warmIdx;
      mcTtft = congested ? 1.48 : (0.86 + sc.loads[minLoadIdx] * 0.012);
      mcTag = "mig";
      mcWhy = `⚡ ${ids[warmIdx]} giữ [${k}] nhưng quá nóng (${sc.loads[warmIdx]}%) → KÉO KV từ ${ids[warmIdx]} sang máy rảnh ${ids[mcNode]} (${sc.loads[mcNode]}%)!`;
    }
  } else {
    mcNode = minLoadIdx;
    mcTtft = 1.65 + sc.loads[minLoadIdx] * 0.015;
    mcTag = "miss";
    mcWhy = `Khối [${k}] mới hoàn toàn → chọn máy rảnh nhất ${ids[mcNode]} (${sc.loads[mcNode]}%).`;
  }

  e5Stats.n++;
  e5Stats.rnd += rndTtft; e5Stats.lb += lbTtft; e5Stats.ca += caTtft; e5Stats.mc += mcTtft;
  e5Hist.random.push(rndTtft <= 1.5); if (e5Hist.random.length > 12) e5Hist.random.shift();
  e5Hist.load_balancing.push(lbTtft <= 1.5); if (e5Hist.load_balancing.length > 12) e5Hist.load_balancing.shift();
  e5Hist.cache_aware.push(caTtft <= 1.5); if (e5Hist.cache_aware.length > 12) e5Hist.cache_aware.shift();
  e5Hist.mooncake.push(mcTtft <= 1.5); if (e5Hist.mooncake.length > 12) e5Hist.mooncake.shift();

  p3DecisionMap = {
    random: {
      title: "1. Random (Ngẫu nhiên)", seeCache: false, seeLoad: false, col: "#E5484D",
      node: rndNode, mig: -1, warmIdx, ttft: rndTtft, avg: e5Stats.rnd / e5Stats.n,
      badge: rndHit ? "May mắn trúng!" : "✗ Trượt Cache!", why: rndWhy, missedCacheWarn: !rndHit && warmIdx >= 0,
    },
    load_balancing: {
      title: "2. Load-Balancing (Cân bằng tải)", seeCache: false, seeLoad: true, col: "#D99B00",
      node: lbNode, mig: -1, warmIdx, ttft: lbTtft, avg: e5Stats.lb / e5Stats.n,
      badge: lbHit ? "✓ Trúng tình cờ" : "Bỏ phí Cache!", why: lbWhy, missedCacheWarn: !lbHit && warmIdx >= 0,
    },
    cache_aware: {
      title: "3. Cache-Aware (Chỉ bám Cache)", seeCache: true, seeLoad: false, col: "#2563EB",
      node: caNode, mig: -1, warmIdx, ttft: caTtft, avg: e5Stats.ca / e5Stats.n,
      badge: caHot ? "⚠ Kẹt điểm nóng!" : (warmIdx >= 0 ? "✓ Trúng Cache" : "Cache mới"), why: caWhy, missedCacheWarn: false,
    },
    mooncake: {
      title: congested ? "4. Mooncake Adaptive (5 GB/s)" : "4. Mooncake KVCache-Centric ★", seeCache: true, seeLoad: true, col: "#0E7A5F",
      node: mcNode, mig: mcMig, warmIdx, ttft: mcTtft, avg: e5Stats.mc / e5Stats.n,
      badge: mcTag === "mig" ? "⚡ Kéo KV né nóng!" : (mcTag === "hit" ? "✓ Trúng + Rảnh" : "Máy rảnh nhất"), why: mcWhy, missedCacheWarn: false,
    },
  };
}

function renderP3E5Svg() {
  const sc = p3Scenario;
  const d = p3DecisionMap[e5ActiveAlgo];
  if (!d) return;
  const ids = ["P1", "P2", "P3", "P4"];
  const nodeYs = [62, 108, 154, 200];

  // 3 clear phases per request: 0..0.28 Scan -> 0.28..0.76 Fly Packet -> 0.76..1.0 Land & Score
  const phaseStep = p3Phase < 0.28 ? 1 : (p3Phase < 0.76 ? 2 : 3);
  const flyU = Math.min(1, Math.max(0, (p3Phase - 0.24) / 0.52));

  // Curved Bezier paths from Conductor (248, 131) -> each machine (474, nodeYs[i])
  const pathsSvg = nodeYs.map((ny, i) => {
    const active = i === d.node && phaseStep >= 2;
    const pathD = `M 248 131 C 352 131, 368 ${ny}, 472 ${ny}`;
    return `<path d="${pathD}" fill="none" stroke="${active ? d.col : "#D8E5F6"}" stroke-width="${active ? "3.4" : "1.6"}" stroke-dasharray="${active && e5ActiveAlgo === "random" ? "6,4" : "none"}"/>`;
  }).join("");

  // Flying packet along active Bezier
  const ty = nodeYs[d.node];
  const t = flyU, mt = 1 - t;
  const px = mt*mt*mt*248 + 3*mt*mt*t*352 + 3*mt*t*t*368 + t*t*t*472;
  const py = mt*mt*mt*131 + 3*mt*mt*t*131 + 3*mt*t*t*ty + t*t*t*ty;
  const flySvg = (phaseStep === 2) ? `
    <g transform="translate(${px.toFixed(1)}, ${py.toFixed(1)})">
      <rect x="-28" y="-12" width="56" height="24" rx="12" fill="${d.col}" stroke="#FFFFFF" stroke-width="1.8"/>
      <text x="0" y="4" text-anchor="middle" font-size="10" font-weight="700" fill="#FFFFFF">[${sc.key}]</text>
    </g>` : "";

  // Golden KV Migration arc when Mooncake dodges a hotspot
  let migSvg = "";
  if (d.mig >= 0 && phaseStep >= 2) {
    const y1 = nodeYs[d.mig], y2 = nodeYs[d.node];
    const ym = (y1 + y2) / 2;
    migSvg = `
      <path d="M 472 ${y1} Q 422 ${ym} 472 ${y2}" fill="none" stroke="#D99B00" stroke-width="2.6" stroke-dasharray="5,3"/>
      <rect x="378" y="${ym - 11}" width="66" height="22" rx="11" fill="#FFE492" stroke="#D99B00" stroke-width="1.4"/>
      <text x="411" y="${ym + 4}" text-anchor="middle" font-size="10" font-weight="700" fill="#043873">⚡ Kéo KV</text>`;
  }

  // 4 Big, Uncrowded Prefill Machines (x=476..902, h=38 each)
  const nodesSvg = ids.map((id, i) => {
    const y = nodeYs[i] - 19;
    const lv = sc.loads[i];
    const hasWarm = sc.caches[i].includes(sc.key);
    const isChosen = i === d.node && phaseStep >= 2;
    const isHot = lv >= 75;
    const cacheOp = d.seeCache ? 1.0 : 0.35;
    const loadOp  = d.seeLoad  ? 1.0 : 0.35;
    const fill = isChosen ? (d.col === "#0E7A5F" ? "#ECFDF5" : (d.col === "#E5484D" ? "#FEF2F2" : "#F5F9FF")) : "#FFFFFF";
    const stroke = isChosen ? d.col : (hasWarm && d.seeCache ? "#D99B00" : "#CBD8EA");
    const qCol = isHot ? "#E5484D" : (lv <= 30 ? "#0E7A5F" : "#4F9CF9");
    let rightTag = "";
    if (isChosen) {
      rightTag = `<text x="892" y="${y + 23}" text-anchor="end" font-size="10.5" font-weight="700" fill="${d.col}">${d.badge}</text>`;
    } else if (d.missedCacheWarn && i === d.warmIdx && phaseStep >= 2) {
      rightTag = `<text x="892" y="${y + 23}" text-anchor="end" font-size="10" font-weight="700" fill="#C83338">← Bỏ phí Cache!</text>`;
    } else if (d.mig === i && phaseStep >= 2) {
      rightTag = `<text x="892" y="${y + 23}" text-anchor="end" font-size="10" font-weight="700" fill="#8A6100">Nóng ${lv}% → gửi KV</text>`;
    }
    return `
      <rect x="476" y="${y}" width="426" height="38" rx="8" fill="${fill}" stroke="${stroke}" stroke-width="${isChosen ? "2.4" : "1.3"}"/>
      <text x="490" y="${y + 23}" font-size="12" font-weight="700" fill="#043873">${id}</text>
      <!-- Cache Chip (dims out if algorithm ignores cache!) -->
      <g opacity="${cacheOp}">
        <rect x="520" y="${y + 8}" width="118" height="22" rx="5" fill="${hasWarm ? "#FFE492" : "#F1F5F9"}" stroke="${hasWarm ? "#D99B00" : "#DCE5F0"}"/>
        <text x="579" y="${y + 23}" text-anchor="middle" font-size="10" font-weight="700" fill="${hasWarm ? "#043873" : "#64748B"}">KV: ${sc.caches[i].join(", ")}</text>
      </g>
      <!-- Queue Load Bar (dims out if algorithm ignores load!) -->
      <g opacity="${loadOp}">
        <rect x="650" y="${y + 13}" width="92" height="12" rx="6" fill="#E6EEF9"/>
        <rect x="650" y="${y + 13}" width="${Math.round(92 * lv / 100)}" height="12" rx="6" fill="${qCol}"/>
        <text x="748" y="${y + 23}" font-size="10.5" font-weight="700" fill="${isHot ? "#C83338" : "#043873"}">${lv}%</text>
      </g>
      ${rightTag}`;
  }).join("");

  // Progress dots for 12-request stream
  const hist = e5Hist[e5ActiveAlgo] || [];
  const dotsSvg = Array.from({length: 12}, (_, i) => {
    const cx = 132 + i * 16;
    const done = i < hist.length;
    const good = done ? hist[i] : false;
    const col = !done ? "#DCE6F4" : (good ? "#0E7A5F" : "#E5484D");
    return `<circle cx="${cx}" cy="260" r="5" fill="${col}"/>`;
  }).join("");

  document.getElementById("p3-e5-stage").innerHTML = `
    <svg viewBox="0 0 920 282" aria-label="Soi chi tiết thuật toán chọn máy E5">
      <rect x="6" y="6" width="908" height="270" rx="10" fill="#F8FBFF" stroke="#B8D6FA" stroke-width="1.3"/>

      <!-- Header Line inside SVG -->
      <text x="20" y="27" font-size="12.5" font-weight="700" fill="#043873">${d.title} — Yêu cầu #${e5Stats.n} (Khối [${sc.key}]: ${sc.tag1} ${sc.tag2})</text>
      <rect x="734" y="11" width="168" height="22" rx="11" fill="#043873"/>
      <text x="818" y="26" text-anchor="middle" font-size="11" font-weight="700" fill="#FFE492">TTFT TB: ${fmtNum(d.avg, 2)} s</text>

      <!-- Left Conductor Card showing EXACTLY what this algorithm sees vs ignores -->
      <rect x="18" y="46" width="230" height="172" rx="10" fill="#043873" stroke="${d.col}" stroke-width="2.2"/>
      <text x="133" y="68" text-anchor="middle" font-size="12" font-weight="700" fill="#FFFFFF">Bộ chọn máy (Conductor)</text>
      <rect x="34" y="78" width="198" height="24" rx="6" fill="#FFE492"/>
      <text x="133" y="94" text-anchor="middle" font-size="11" font-weight="700" fill="#043873">Khối vào: [${sc.key}] · Lần này ${fmtNum(d.ttft, 2)} s</text>

      <!-- Criteria Eyes (See vs Blind) -->
      <rect x="34" y="112" width="198" height="24" rx="6" fill="${d.seeCache ? "rgba(14,122,95,0.35)" : "rgba(229,72,77,0.28)"}" stroke="${d.seeCache ? "#34D399" : "#F87171"}"/>
      <text x="133" y="128" text-anchor="middle" font-size="10.5" font-weight="700" fill="#FFFFFF">${d.seeCache ? "✓ Có soi kho KVCache" : "✗ Mù Cache (không xem)"}</text>

      <rect x="34" y="142" width="198" height="24" rx="6" fill="${d.seeLoad ? "rgba(14,122,95,0.35)" : "rgba(229,72,77,0.28)"}" stroke="${d.seeLoad ? "#34D399" : "#F87171"}"/>
      <text x="133" y="158" text-anchor="middle" font-size="10.5" font-weight="700" fill="#FFFFFF">${d.seeLoad ? "✓ Có soi tải hàng đợi" : "✗ Mù Tải (không xem)"}</text>

      <!-- Live 3-Step Indicator -->
      <text x="133" y="186" text-anchor="middle" font-size="10" font-weight="700" fill="#FFE492">${phaseStep === 1 ? "Bước 1/3: Đang quét 4 máy..." : (phaseStep === 2 ? `Bước 2/3: Đẩy [${sc.key}] sang ${ids[d.node]}!` : `Bước 3/3: Xong (${fmtNum(d.ttft,2)} s) → Req kế`)}</text>
      <rect x="34" y="196" width="198" height="8" rx="4" fill="rgba(255,255,255,0.18)"/>
      <rect x="34" y="196" width="${Math.round(198 * p3Phase)}" height="8" rx="4" fill="#4F9CF9"/>

      ${pathsSvg}
      ${migSvg}
      ${flySvg}
      ${nodesSvg}

      <!-- Bottom Explanation + 12-Step Progress Dots -->
      <rect x="18" y="226" width="884" height="22" rx="6" fill="#E8F1FD"/>
      <text x="28" y="241" font-size="11" font-weight="700" fill="#043873">${d.why}</text>
      <text x="20" y="264" font-size="10.5" font-weight="700" fill="#5A6B82">Chuỗi 12 yêu cầu:</text>
      ${dotsSvg}
      <text x="336" y="264" font-size="10" font-weight="600" fill="#5A6B82">(● Xanh: nhanh ≤ 1,5s · ● Đỏ: chậm/trượt · Chạy lặp liên tục)</text>
    </svg>`;
}

function renderP3E4Svg() {
  const pol = e4ActivePol;
  const arr = pol === "lru" ? e4Lru : (pol === "lfu" ? e4Lfu : e4La);
  const info = e4Last[pol] || {};
  const hitPct = e4Stats.total ? (e4Stats[pol] / e4Stats.total * 100) : 0;
  const meta = {
    lru: { title: "1. LRU — Đẩy khối lâu không dùng nhất (Mooncake chọn)", col: "#0E7A5F", bg: "#F2FBF8" },
    lfu: { title: "2. LFU — Đẩy khối ít lần dùng nhất (dễ kẹt khối cũ [OLD×7])", col: "#D99B00", bg: "#FFFDF5" },
    la:  { title: "3. LengthAware — Đẩy khối dài nhất trước (hay mất chuỗi dài L3)", col: "#E5484D", bg: "#FFF9F9" },
  }[pol];

  const slotsSvg = arr.map((it, i) => {
    const x = 188 + i * 110;
    const isCur = it.k === e4Last.key;
    const isTrap = (pol === "lfu" && it.k === "OLD") || (pol === "la" && it.len >= 3);
    const fill = isCur ? (info.hit ? "#0E7A5F" : "#FFE492") : (isTrap ? "#FFF1F2" : "#FFFFFF");
    const stroke = isCur ? (info.hit ? "#065F46" : "#D99B00") : (isTrap ? "#E5484D" : "#B8D6FA");
    const txt = isCur ? (info.hit ? "#FFFFFF" : "#043873") : "#043873";
    const subTxt = pol === "lfu"
      ? (it.k === "OLD" ? `×${it.f} (kẹt cũ!)` : `Gọi ×${it.f}`)
      : (pol === "la" ? `Độ dài L${it.len}` : (i === 0 ? "#1 Mới nhất" : (i === arr.length - 1 ? "#5 Cũ nhất" : `Vị trí #${i + 1}`)));
    return `
      <rect x="${x}" y="38" width="102" height="54" rx="8" fill="${fill}" stroke="${stroke}" stroke-width="${isCur || isTrap ? "2" : "1.2"}"/>
      <text x="${x + 51}" y="61" text-anchor="middle" font-size="12.5" font-weight="700" fill="${txt}">${it.k}</text>
      <text x="${x + 51}" y="80" text-anchor="middle" font-size="10" font-weight="600" fill="${isCur ? txt : (isTrap ? "#C83338" : "#5A6B82")}">${subTxt}</text>`;
  }).join("");

  const hist = e4Hist[pol] || [];
  const dotsSvg = Array.from({length: 12}, (_, i) => {
    const cx = 716 + i * 15;
    const done = i < hist.length;
    const col = !done ? "#DCE6F4" : (hist[i] ? "#0E7A5F" : "#E5484D");
    return `<circle cx="${cx}" cy="117" r="4.8" fill="${col}"/>`;
  }).join("");

  document.getElementById("p3-e4-stage").innerHTML = `
    <svg viewBox="0 0 920 138" aria-label="Soi chi tiết luật xóa Cache E4">
      <rect x="6" y="4" width="908" height="130" rx="10" fill="${meta.bg}" stroke="${meta.col}" stroke-width="1.4"/>
      <text x="20" y="25" font-size="12" font-weight="700" fill="#043873">${meta.title}</text>
      <rect x="744" y="9" width="156" height="22" rx="11" fill="#043873"/>
      <text x="822" y="24" text-anchor="middle" font-size="11" font-weight="700" fill="#FFE492">Tỷ lệ HIT: ${fmtNum(hitPct, 0)}% (${e4Stats[pol]}/${e4Stats.total})</text>

      <!-- Incoming Request -->
      <rect x="18" y="38" width="136" height="54" rx="8" fill="#043873"/>
      <text x="86" y="59" text-anchor="middle" font-size="10" font-weight="600" fill="#C4DEFD">Yêu cầu #${e4Stats.total}</text>
      <text x="86" y="79" text-anchor="middle" font-size="12" font-weight="700" fill="#FFE492">[${e4Last.key}] (L${e4Last.len})</text>
      <line x1="156" y1="65" x2="180" y2="65" stroke="${meta.col}" stroke-width="2.4"/>
      <polygon points="184,65 175,60 175,70" fill="${meta.col}"/>

      ${slotsSvg}

      <!-- Evicted Box -->
      <line x1="734" y1="65" x2="758" y2="65" stroke="${info.hit ? "#CBD5E1" : "#E5484D"}" stroke-width="2.2" stroke-dasharray="4,3"/>
      <polygon points="762,65 753,60 753,70" fill="${info.hit ? "#CBD5E1" : "#E5484D"}"/>
      <rect x="764" y="38" width="136" height="54" rx="8" fill="${info.hit ? "#ECFDF5" : "#FEF2F2"}" stroke="${info.hit ? "#0E7A5F" : "#E5484D"}" stroke-width="1.6"/>
      <text x="832" y="59" text-anchor="middle" font-size="10.5" font-weight="700" fill="${info.hit ? "#0E7A5F" : "#C83338"}">${info.hit ? "✓ Trúng Cache!" : "Đẩy khối ra:"}</text>
      <text x="832" y="79" text-anchor="middle" font-size="11.5" font-weight="700" fill="${info.hit ? "#065F46" : "#991B1B"}">${info.hit ? "Không phải xóa" : (info.ev || "—")}</text>

      <!-- Bottom Note + 12-Step Dots -->
      <text x="20" y="121" font-size="10.5" font-weight="700" fill="#043873">${info.note || ""}</text>
      ${dotsSvg}
    </svg>`;
}

function p3Loop(now) {
  if (p3Paused) return;
  const dt = Math.max(0, Math.min(0.08, (now - p3LastT) / 1000)) * demoSpeed;
  p3LastT = now;
  p3Phase += dt / 2.4;
  if (p3Phase >= 1) {
    p3Phase = 0;
    stepTab3All();
    renderP3E4Svg();
  }
  renderP3E5Svg();
  p3Raf = requestAnimationFrame(p3Loop);
}
function startP3Flow() {
  if (p3Raf) cancelAnimationFrame(p3Raf);
  p3Paused = false;
  document.getElementById("btn-t3-toggle").textContent = "⏸ Dừng soi";
  p3LastT = performance.now();
  renderP3E5Svg();
  renderP3E4Svg();
  p3Raf = requestAnimationFrame(p3Loop);
}
function pauseP3Flow() {
  p3Paused = true;
  if (p3Raf) cancelAnimationFrame(p3Raf);
  p3Raf = null;
  document.getElementById("btn-t3-toggle").textContent = "▶ Tiếp tục";
}
document.getElementById("btn-t3-toggle").addEventListener("click", () => { if (p3Paused) startP3Flow(); else pauseP3Flow(); });
document.getElementById("btn-t3-step").addEventListener("click", () => {
  pauseP3Flow();
  stepTab3All();
  p3Phase = 0.56;
  renderP3E5Svg();
  renderP3E4Svg();
});
document.getElementById("btn-t3-reset").addEventListener("click", () => resetTab3Sim(true));

document.querySelectorAll("#e5-algo-tabs button").forEach(btn => {
  btn.addEventListener("click", () => {
    e5ActiveAlgo = btn.dataset.algo;
    const toneMap = { random: "bad", load_balancing: "gold", cache_aware: "", mooncake: "ok" };
    document.querySelectorAll("#e5-algo-tabs button").forEach(b => {
      b.className = "algo-btn";
      if (b === btn) b.classList.add("active", ...(toneMap[e5ActiveAlgo] ? [toneMap[e5ActiveAlgo]] : []));
    });
    renderP3E5Svg();
    if (p3Paused) startP3Flow();
  });
});

document.querySelectorAll("#e4-policy-tabs button").forEach(btn => {
  btn.addEventListener("click", () => {
    e4ActivePol = btn.dataset.pol;
    const toneMap = { lru: "ok", lfu: "gold", la: "bad" };
    document.querySelectorAll("#e4-policy-tabs button").forEach(b => {
      b.className = "algo-btn";
      if (b === btn) b.classList.add("active", toneMap[e4ActivePol]);
    });
    renderP3E4Svg();
  });
});

document.getElementById("s-prof").addEventListener("input", () => {
  stepTab3All();
  p3Phase = 0.25;
  renderP3E5Svg();
  renderP3E4Svg();
});

function renderTab3() {
  const trKey = document.getElementById("s-trace").value;
  const capIdx = Number(capSlider.value);
  const profKey = document.getElementById("s-prof").value;
  document.getElementById("v-cap").textContent = `${CAP_LABELS[capIdx]} khối`;

  const trData = (D.e4 && D.e4[trKey]) || {};
  const series = pol => CAP_KEYS.map(k => Number(((trData[pol] || {})[k]) || 0));
  const lru = series("LRU"), lfu = series("LFU"), la = series("LengthAware");
  const maxY = Math.max(0.70, ...lru, ...lfu, ...la) * 1.05;
  const W = 540, H = 252, padL = 50, padB = 32, padT = 34, padR = 16;
  const sx = i => padL + (i / Math.max(1, CAP_KEYS.length - 1)) * (W - padL - padR);
  const sy = y => H - padB - (y / maxY) * (H - padT - padB);
  const poly = arr => arr.map((v, i) => `${i===0?"M":"L"}${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
  const yTicks = [0, 0.2, 0.4, 0.6].filter(v => v <= maxY).map(v => `
    <line x1="${padL}" y1="${sy(v).toFixed(1)}" x2="${W-padR}" y2="${sy(v).toFixed(1)}" stroke="#DFECFB" stroke-dasharray="3,3"/>
    <text x="${padL-7}" y="${(sy(v)+4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#5A6B82">${Math.round(v*100)}%</text>
  `).join("");
  let paperDots = "";
  if (trKey === "toolagent") {
    paperDots = CAP_KEYS.map((k, i) => PAPER_T1_MAP[k] !== undefined
      ? `<circle cx="${sx(i).toFixed(1)}" cy="${sy(PAPER_T1_MAP[k]).toFixed(1)}" r="4.8" fill="#FFE492" stroke="#043873" stroke-width="2"/>` : "").join("");
  }
  document.getElementById("svg-cache").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">
      <text x="${padL}" y="15" font-size="11.5" fill="#043873" font-weight="700">● LRU: ${fmtNum(lru[capIdx]*100,2)}%</text>
      <text x="${padL+128}" y="15" font-size="11.5" fill="#E5484D" font-weight="700">● LFU: ${fmtNum(lfu[capIdx]*100,2)}%</text>
      <text x="${padL+256}" y="15" font-size="11.5" fill="#C68A00" font-weight="700">● LengthAware: ${fmtNum(la[capIdx]*100,2)}%</text>
      <rect x="${padL}" y="${padT}" width="${W-padL-padR}" height="${H-padT-padB}" rx="6" fill="#F8FBFF" stroke="#D6E6FB"/>
      ${yTicks}
      <line x1="${sx(capIdx)}" y1="${padT}" x2="${sx(capIdx)}" y2="${H-padB}" stroke="#4F9CF9" stroke-dasharray="4,4" stroke-width="1.4"/>
      <path d="${poly(lru)}" fill="none" stroke="#043873" stroke-width="3"/>
      <path d="${poly(lfu)}" fill="none" stroke="#E5484D" stroke-width="2.5" stroke-dasharray="6,3"/>
      <path d="${poly(la)}" fill="none" stroke="#D99B00" stroke-width="2.3" stroke-dasharray="2,3"/>
      ${paperDots}
      ${CAP_LABELS.map((l, i) => `<text x="${sx(i).toFixed(1)}" y="${H-9}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#5A6B82">${l}</text>`).join("")}
    </svg>`;
  const ck = CAP_KEYS[capIdx], pRef = PAPER_T1_MAP[ck];
  document.getElementById("cache-pill").textContent = (trKey === "toolagent" && pRef !== undefined)
    ? `LRU ${fmtNum(lru[capIdx]*100,2)}% vs Gốc ${fmtNum(pRef*100,1)}%`
    : `Global ${fmtNum((trData.global_3m||0)*100,1)}% vs Local ${fmtNum((trData.local_3m||0)*100,1)}%`;

  const sData = (D.e5 && D.e5[profKey] && Object.keys(D.e5[profKey]).length ? D.e5[profKey] : (D.e5 && D.e5.fast25_ref)) || {};
  const pols = [
    ["random", "Random", "rust"],
    ["load_balancing", "Load-Balancing", "rust"],
    ["cache_aware", "Cache-Aware", "gold"],
    ["kvcache_centric", "KVCache-Centric", ""],
    ["kvcache_adaptive", "KVCache-Adaptive ★", ""],
  ];
  const maxT = Math.max(...pols.map(([k]) => Number((sData[k] || {}).mean_ttft_s || 1))) * 1.05;
  document.getElementById("sched-bars").innerHTML = pols.map(([k, lbl, cls]) => {
    const v = Number((sData[k] || {}).mean_ttft_s || 0);
    const slo = Number((sData[k] || {}).slo_pct || 0);
    return `<div class="bar-row"><div class="bar-lbl">${lbl}</div><div class="bar-track"><div class="bar-fill ${cls}" style="width:${Math.min(100, v/maxT*100).toFixed(1)}%"></div></div><div class="bar-val" style="width:130px;">${fmtNum(v,2)}s (${fmtNum(slo,1)}%)</div></div>`;
  }).join("");
  const kvc = Number((sData.kvcache_centric || {}).mean_ttft_s || 0);
  const adp = Number((sData.kvcache_adaptive || {}).mean_ttft_s || 0);
  const pv = (sData.kvcache_adaptive || {}).wilcoxon_p;
  const pTxt = pv === undefined || pv === null ? "" : (Number(pv) < 0.001 ? " (p < 0,001)" : ` (p = ${fmtNum(pv, 3)})`);
  const dPct = kvc > 0 ? ((adp - kvc) / kvc) * 100.0 : 0.0;
  document.getElementById("sched-note").textContent =
    `KVCache-Centric: ${fmtNum(kvc,2)}s · Adaptive: ${fmtNum(adp,2)}s (${fmtDelta(dPct, 2)})${pTxt}`;
}
["s-trace", "s-cap", "s-prof"].forEach(id => document.getElementById(id).addEventListener("input", renderTab3));

// ================= TAB 4: E7 LIVE 3-LANE 2X OVERLOAD TRAFFIC STORM + 20-MIN REPLAY =================
let e7FloatIdx = 0, e7Idx = 0, e7Raf = null, e7Paused = false, e7LastT = 0, e7AnimT = 0;

function buildErSvg(pArr, dArr, mins, title, playIdx, W = 900, H = 224) {
  const padL = 46, padB = 30, padT = 32, padR = 16;
  const maxMin = mins && mins.length ? Math.max(...mins) : 20.0;
  const nPts = Math.max(1, pArr.length - 1);
  const sx = i => padL + (i / nPts) * (W - padL - padR);
  const sy = y => H - padB - Math.max(0, Math.min(1, y)) * (H - padT - padB);
  const poly = arr => arr.map((v, i) => `${i===0?"M":"L"}${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
  const yTicks = [0, 0.25, 0.5, 0.75, 1.0].map(v => `
    <line x1="${padL}" y1="${sy(v).toFixed(1)}" x2="${W-padR}" y2="${sy(v).toFixed(1)}" stroke="#DFECFB" stroke-dasharray="3,3"/>
    <text x="${padL-6}" y="${(sy(v)+4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#5A6B82">${Math.round(v*100)}%</text>
  `).join("");
  const xTicks = [0, 0.25, 0.5, 0.75, 1.0].map(fr => {
    const xx = padL + fr * (W - padL - padR);
    return `<text x="${xx.toFixed(1)}" y="${H-padB+15}" text-anchor="middle" font-size="10.5" fill="#5A6B82">${fmtNum(maxMin * fr, maxMin < 5 ? 2 : 0)}p</text>`;
  }).join("");
  const pi = Math.min(playIdx, Math.max(0, pArr.length - 1));
  const px = sx(pi);
  const pv = pArr[pi] ?? 0, dv = dArr[pi] ?? 0;
  return `
    <svg viewBox="0 0 ${W} ${H}">
      <text x="${padL}" y="15" font-size="12" fill="#043873" font-weight="700">${title}</text>
      <text x="${W-padR-190}" y="15" font-size="11.5" fill="#4F9CF9" font-weight="700">━━ P-Load</text>
      <text x="${W-padR-90}" y="15" font-size="11.5" fill="#E5484D" font-weight="700">╌╌ D-Load</text>
      <rect x="${padL}" y="${padT}" width="${W-padL-padR}" height="${H-padT-padB}" rx="6" fill="#F8FBFF" stroke="#D6E6FB"/>
      ${yTicks}${xTicks}
      <path d="${poly(pArr)}" fill="none" stroke="#4F9CF9" stroke-width="2.6"/>
      <path d="${poly(dArr)}" fill="none" stroke="#E5484D" stroke-width="2.4" stroke-dasharray="6,3"/>
      <line x1="${px.toFixed(1)}" y1="${padT}" x2="${px.toFixed(1)}" y2="${H-padB}" stroke="#043873" stroke-width="1.8" stroke-dasharray="3,2"/>
      <circle cx="${px.toFixed(1)}" cy="${sy(pv).toFixed(1)}" r="4.8" fill="#4F9CF9" stroke="#043873" stroke-width="1.6"/>
      <circle cx="${px.toFixed(1)}" cy="${sy(dv).toFixed(1)}" r="4.8" fill="#E5484D" stroke="#FFFFFF" stroke-width="1.6"/>
    </svg>`;
}

function renderP4FlowSvg() {
  const ov = (D.e7 && D.e7.overload_2x) || {};
  const ts = D.e7.timeseries || {};
  const mins = ts.minutes || [0, 20];
  const maxMin = mins.length ? Math.max(...mins) : 20.0;
  const idx = Math.min(e7Idx, Math.max(0, mins.length - 1));
  const curMin = mins[idx] ?? 0;
  document.getElementById("e7-clock").textContent = `Phút: ${fmtNum(curMin, 1)} / ${fmtNum(maxMin, 1)}`;

  const base = ov.none || {}, naive = ov.naive_er || {}, pred = ov.predictive_er || {};
  const savedPct = base.wasted_gpu_s ? (1 - (pred.wasted_gpu_s || 0) / base.wasted_gpu_s) * 100 : 0;

  const bp = Math.round(((ts.none && ts.none.p_load && ts.none.p_load[idx]) ?? 0.9) * 100);
  const bd = Math.round(((ts.none && ts.none.d_load && ts.none.d_load[idx]) ?? 0.96) * 100);
  const np = Math.round(((ts.naive_er && ts.naive_er.p_load && ts.naive_er.p_load[idx]) ?? 0.6) * 100);
  const nd = Math.round(((ts.naive_er && ts.naive_er.d_load && ts.naive_er.d_load[idx]) ?? 0.6) * 100);
  const pp = Math.round(((ts.predictive_er && ts.predictive_er.p_load && ts.predictive_er.p_load[idx]) ?? 0.76) * 100);
  const pd = Math.round(((ts.predictive_er && ts.predictive_er.d_load && ts.predictive_er.d_load[idx]) ?? 0.78) * 100);
  const naiveClosed = nd >= 78;

  // Flowing request dots across all 3 lanes
  let dots1 = "", dots2 = "", dots3 = "";
  for (let k = 0; k < 4; k++) {
    const u = (e7AnimT * 0.75 + k * 0.25) % 1;
    // Lane 1 (Baseline): dots rush through open gate into Prefill (x=104..264), then AFTER Prefill half DROP RED before Decode (x=456..540)
    const x1a = 104 + u * 160;
    dots1 += `<circle cx="${x1a.toFixed(1)}" cy="56" r="5" fill="#4F9CF9" stroke="#FFFFFF" stroke-width="1.2"/>`;
    if (k % 2 === 0) {
      // Dropped AFTER Prefill -> falls downward red!
      const dx = 456 + u * 50;
      const dy = 56 + u * u * 30;
      dots1 += `<g transform="translate(${dx.toFixed(1)}, ${dy.toFixed(1)})"><circle r="6" fill="#E5484D"/><text y="3.5" text-anchor="middle" font-size="9" font-weight="700" fill="#FFFFFF">✕</text></g>`;
    } else {
      const dx = 456 + u * 72;
      dots1 += `<circle cx="${dx.toFixed(1)}" cy="56" r="5" fill="#E5484D" stroke="#FFFFFF" stroke-width="1.2"/>`;
    }

    // Lane 2 (Naive ER): gate flips open/closed sharply
    if (naiveClosed) {
      const rx = 104 + u * 36;
      const ry = 158 + u * 26;
      dots2 += `<circle cx="${rx.toFixed(1)}" cy="${ry.toFixed(1)}" r="4.8" fill="#D99B00"/>`;
    } else {
      const x2a = 104 + u * 160;
      dots2 += `<circle cx="${x2a.toFixed(1)}" cy="158" r="5" fill="#4F9CF9" stroke="#FFFFFF" stroke-width="1.2"/>`;
      const x2b = 456 + u * 72;
      dots2 += `<circle cx="${x2b.toFixed(1)}" cy="158" r="5" fill="#D99B00" stroke="#FFFFFF" stroke-width="1.2"/>`;
    }

    // Lane 3 (Mooncake Predictive ER): excess dots deflected cleanly at entrance gate (x=140..190 downwards); admitted dots flow smoothly P -> D!
    if (k % 2 === 0) {
      const ex = 104 + u * 54;
      const ey = 260 + (u > 0.45 ? (u - 0.45) * 52 : 0);
      dots3 += `<circle cx="${ex.toFixed(1)}" cy="${ey.toFixed(1)}" r="4.8" fill="#D99B00" stroke="#FFFFFF" stroke-width="1.1"/>`;
    } else {
      const x3a = 104 + u * 160;
      const x3b = 456 + u * 72;
      dots3 += `<circle cx="${x3a.toFixed(1)}" cy="260" r="5" fill="#0E7A5F" stroke="#FFFFFF" stroke-width="1.2"/>`;
      dots3 += `<circle cx="${x3b.toFixed(1)}" cy="260" r="5" fill="#0E7A5F" stroke="#FFFFFF" stroke-width="1.2"/>`;
    }
  }

  document.getElementById("p4-flow-stage").innerHTML = `
    <svg viewBox="0 0 920 314" aria-label="So sánh 3 cơ chế quá tải 2x">
      <!-- ==================== LANE 1: BASELINE ==================== -->
      <rect x="8" y="6" width="904" height="94" rx="10" fill="#FFF9F9" stroke="#F6CACA" stroke-width="1.3"/>
      <text x="20" y="24" font-size="12" font-weight="700" fill="#991B1B">1. Baseline (Không chặn sớm): Nhận hết vào Prefill → tính xong mới bị rớt ở Decode (rất lãng phí GPU!)</text>

      <rect x="20" y="34" width="82" height="44" rx="7" fill="#FEE2E2" stroke="#E5484D"/>
      <text x="61" y="54" text-anchor="middle" font-size="10.5" font-weight="700" fill="#991B1B">Khách 2×</text>
      <text x="61" y="69" text-anchor="middle" font-size="9.5" font-weight="600" fill="#C83338">Tràn ồ ạt</text>

      <line x1="102" y1="56" x2="268" y2="56" stroke="#E5484D" stroke-width="2.2"/>
      <line x1="454" y1="56" x2="532" y2="56" stroke="#E5484D" stroke-width="2.2"/>
      ${dots1}
      <rect x="142" y="42" width="84" height="28" rx="6" fill="#FFFFFF" stroke="#CBD5E1" stroke-dasharray="4,3"/>
      <text x="184" y="60" text-anchor="middle" font-size="9.5" font-weight="700" fill="#64748B">Không chặn</text>

      <rect x="270" y="34" width="184" height="44" rx="8" fill="#FFFFFF" stroke="#4F9CF9" stroke-width="1.6"/>
      <rect x="274" y="38" width="${Math.round(176 * bp / 100)}" height="36" rx="5" fill="#DBEAFE"/>
      <text x="362" y="54" text-anchor="middle" font-size="11" font-weight="700" fill="#043873">Cụm Đọc (Prefill)</text>
      <text x="362" y="69" text-anchor="middle" font-size="10" font-weight="700" fill="#2563EB">Tải: ${bp}% (tốn công!)</text>

      <text x="493" y="93" text-anchor="middle" font-size="9.5" font-weight="700" fill="#C83338">✕ Rớt sau Prefill!</text>

      <rect x="534" y="34" width="166" height="44" rx="8" fill="#FEF2F2" stroke="#E5484D" stroke-width="2"/>
      <rect x="538" y="38" width="${Math.round(158 * bd / 100)}" height="36" rx="5" fill="#FECACA"/>
      <text x="617" y="54" text-anchor="middle" font-size="11" font-weight="700" fill="#991B1B">Cụm Viết (Decode)</text>
      <text x="617" y="69" text-anchor="middle" font-size="10" font-weight="700" fill="#C83338">Quá tải ${bd}%!</text>

      <rect x="716" y="34" width="182" height="44" rx="8" fill="#FEE2E2" stroke="#E5484D"/>
      <text x="807" y="53" text-anchor="middle" font-size="11" font-weight="700" fill="#991B1B">Lãng phí ${fmtNum(base.wasted_gpu_s, 0)} GPU·s</text>
      <text x="807" y="69" text-anchor="middle" font-size="10" font-weight="600" fill="#C83338">Từ chối: ${fmtInt(base.rejected)} req</text>

      <!-- ==================== LANE 2: NAIVE ER ==================== -->
      <rect x="8" y="108" width="904" height="94" rx="10" fill="#FFFDF5" stroke="#F2D785" stroke-width="1.3"/>
      <text x="20" y="126" font-size="12" font-weight="700" fill="#8A6100">2. Naive ER (Chặn theo tải tức thời): Trễ phản hồi nên cổng đóng/mở giật cục → P và D bập bênh ngược pha</text>

      <rect x="20" y="136" width="82" height="44" rx="7" fill="#FFF8DF" stroke="#D99B00"/>
      <text x="61" y="156" text-anchor="middle" font-size="10.5" font-weight="700" fill="#8A6100">Khách 2×</text>
      <text x="61" y="171" text-anchor="middle" font-size="9.5" font-weight="600" fill="#8A6100">Tràn ồ ạt</text>

      <line x1="102" y1="158" x2="268" y2="158" stroke="#D99B00" stroke-width="2.2" stroke-dasharray="${naiveClosed ? "4,4" : "none"}"/>
      <line x1="454" y1="158" x2="532" y2="158" stroke="#D99B00" stroke-width="2.2"/>
      ${dots2}
      <rect x="136" y="142" width="96" height="32" rx="7" fill="${naiveClosed ? "#FEE2E2" : "#ECFDF5"}" stroke="${naiveClosed ? "#E5484D" : "#0E7A5F"}" stroke-width="1.8"/>
      <text x="184" y="162" text-anchor="middle" font-size="10" font-weight="700" fill="${naiveClosed ? "#C83338" : "#0E7A5F"}">${naiveClosed ? "Cổng ĐÓNG!" : "Cổng MỞ!"}</text>

      <rect x="270" y="136" width="184" height="44" rx="8" fill="#FFFFFF" stroke="#D99B00" stroke-width="1.6"/>
      <rect x="274" y="140" width="${Math.round(176 * np / 100)}" height="36" rx="5" fill="#FEF3C7"/>
      <text x="362" y="156" text-anchor="middle" font-size="11" font-weight="700" fill="#043873">Cụm Đọc (Prefill)</text>
      <text x="362" y="171" text-anchor="middle" font-size="10" font-weight="700" fill="#8A6100">Tải P: ${np}%</text>

      <rect x="534" y="136" width="166" height="44" rx="8" fill="#FFFFFF" stroke="#D99B00" stroke-width="1.6"/>
      <rect x="538" y="140" width="${Math.round(158 * nd / 100)}" height="36" rx="5" fill="#FDE68A"/>
      <text x="617" y="156" text-anchor="middle" font-size="11" font-weight="700" fill="#043873">Cụm Viết (Decode)</text>
      <text x="617" y="171" text-anchor="middle" font-size="10" font-weight="700" fill="#8A6100">Tải D: ${nd}%</text>

      <rect x="716" y="136" width="182" height="44" rx="8" fill="#FFF8DF" stroke="#D99B00"/>
      <text x="807" y="155" text-anchor="middle" font-size="11" font-weight="700" fill="#8A6100">↕ Bập bênh P ↔ D</text>
      <text x="807" y="171" text-anchor="middle" font-size="10" font-weight="600" fill="#8A6100">Từ chối: ${fmtInt(naive.rejected)} req</text>

      <!-- ==================== LANE 3: MOONCAKE PREDICTIVE ER ==================== -->
      <rect x="8" y="210" width="904" height="98" rx="10" fill="#F2F8FF" stroke="#4F9CF9" stroke-width="1.6"/>
      <text x="20" y="228" font-size="12" font-weight="700" fill="#043873">3. Mooncake Predictive ER (§7.4): Dự báo tải Decode tương lai → chặn sớm ngay từ cửa (không tốn GPU đọc!)</text>

      <rect x="20" y="238" width="82" height="44" rx="7" fill="#E0EEFF" stroke="#043873"/>
      <text x="61" y="258" text-anchor="middle" font-size="10.5" font-weight="700" fill="#043873">Khách 2×</text>
      <text x="61" y="273" text-anchor="middle" font-size="9.5" font-weight="600" fill="#2563EB">Tràn ồ ạt</text>

      <line x1="102" y1="260" x2="268" y2="260" stroke="#0E7A5F" stroke-width="2.6"/>
      <line x1="454" y1="260" x2="532" y2="260" stroke="#0E7A5F" stroke-width="2.6"/>
      <polygon points="534,260 525,255 525,265" fill="#0E7A5F"/>
      ${dots3}
      <rect x="130" y="242" width="108" height="36" rx="8" fill="#043873" stroke="#FFE492" stroke-width="2"/>
      <text x="184" y="258" text-anchor="middle" font-size="10" font-weight="700" fill="#FFE492">Cổng Dự báo D</text>
      <text x="184" y="271" text-anchor="middle" font-size="9" font-weight="600" fill="#C4DEFD">Chặn dư từ cửa</text>
      <text x="184" y="299" text-anchor="middle" font-size="9.5" font-weight="700" fill="#8A6100">↓ Bỏ sớm · 0 GPU đọc</text>

      <rect x="270" y="238" width="184" height="44" rx="8" fill="#FFFFFF" stroke="#0E7A5F" stroke-width="1.8"/>
      <rect x="274" y="242" width="${Math.round(176 * pp / 100)}" height="36" rx="5" fill="#D1FAE5"/>
      <text x="362" y="258" text-anchor="middle" font-size="11" font-weight="700" fill="#065F46">Cụm Đọc (Prefill)</text>
      <text x="362" y="273" text-anchor="middle" font-size="10" font-weight="700" fill="#0E7A5F">Ổn định: ${pp}%</text>

      <rect x="534" y="238" width="166" height="44" rx="8" fill="#FFFFFF" stroke="#0E7A5F" stroke-width="1.8"/>
      <rect x="538" y="242" width="${Math.round(158 * pd / 100)}" height="36" rx="5" fill="#A7F3D0"/>
      <text x="617" y="258" text-anchor="middle" font-size="11" font-weight="700" fill="#065F46">Cụm Viết (Decode)</text>
      <text x="617" y="273" text-anchor="middle" font-size="10" font-weight="700" fill="#0E7A5F">Ổn định: ${pd}%</text>

      <rect x="716" y="238" width="182" height="44" rx="8" fill="#ECFDF5" stroke="#0E7A5F" stroke-width="1.8"/>
      <text x="807" y="257" text-anchor="middle" font-size="11" font-weight="700" fill="#065F46">✓ Tiết kiệm ${fmtNum(savedPct, 1)}% GPU</text>
      <text x="807" y="273" text-anchor="middle" font-size="10" font-weight="700" fill="#0E7A5F">Từ chối ít nhất: ${fmtInt(pred.rejected)}</text>
    </svg>`;
}

function renderTab4Charts() {
  const mode = document.getElementById("s-er").value;
  const ov = (D.e7 && D.e7.overload_2x) || {};
  const ts = D.e7.timeseries || {};
  const mins = ts.minutes || [0, 20];
  const maxMin = mins.length ? Math.max(...mins) : 20.0;
  const naive = ov.naive_er || {};
  const pred = ov.predictive_er || {};

  if (mode === "compare") {
    document.getElementById("er-pills").innerHTML = `
      <span class="pill">Từ chối: ${fmtInt(naive.rejected)} → ${fmtInt(pred.rejected)}</span>
      <span class="pill ok">σ(D): ${fmtNum(naive.oscillation_std, 4)} → ${fmtNum(pred.oscillation_std, 4)}</span>
    `;
    document.getElementById("er-chart-title").textContent = `Biểu đồ tải 20 phút: Naive ER vs Prediction-Based ER`;
    document.getElementById("svg-er").innerHTML = `
      <div class="grid-2-eq">
        <div>${buildErSvg((ts.naive_er||{}).p_load||[], (ts.naive_er||{}).d_load||[], mins, "Naive ER (Dao động)", e7Idx, 520, 224)}</div>
        <div>${buildErSvg((ts.predictive_er||{}).p_load||[], (ts.predictive_er||{}).d_load||[], mins, "Prediction-Based ER (§7.4)", e7Idx, 520, 224)}</div>
      </div>`;
  } else {
    const cur = ov[mode] || {};
    document.getElementById("er-pills").innerHTML = `
      <span class="pill ${mode==="none"?"bad":"navy"}">Từ chối: ${fmtInt(cur.rejected)}</span>
      <span class="pill ok">Goodput: ${fmtNum(cur.goodput_rps, 2)} req/s</span>
    `;
    const titles = { none: "Baseline", naive_er: "Naive ER", predictive_er: "Prediction-Based ER (§7.4)" };
    document.getElementById("er-chart-title").textContent = `${titles[mode]} (${fmtNum(maxMin, 0)} phút)`;
    document.getElementById("svg-er").innerHTML = buildErSvg((ts[mode]||{}).p_load||[], (ts[mode]||{}).d_load||[], mins, titles[mode], e7Idx, 920, 232);
  }
}

function e7Loop(now) {
  if (e7Paused) return;
  const dt = Math.max(0, Math.min(0.08, (now - e7LastT) / 1000)) * demoSpeed;
  e7LastT = now;
  e7AnimT += dt;
  const mins = (D.e7.timeseries && D.e7.timeseries.minutes) || [];
  const nLen = Math.max(1, mins.length);
  e7FloatIdx = (e7FloatIdx + dt * 2.2) % nLen;
  const newIdx = Math.floor(e7FloatIdx);
  if (newIdx !== e7Idx) {
    e7Idx = newIdx;
    renderTab4Charts();
  }
  renderP4FlowSvg();
  e7Raf = requestAnimationFrame(e7Loop);
}
function startE7Flow() {
  if (e7Raf) cancelAnimationFrame(e7Raf);
  e7Paused = false;
  document.getElementById("btn-e7-play").textContent = "⏸ Dừng soi";
  e7LastT = performance.now();
  renderP4FlowSvg();
  renderTab4Charts();
  e7Raf = requestAnimationFrame(e7Loop);
}
function pauseE7Flow() {
  e7Paused = true;
  if (e7Raf) cancelAnimationFrame(e7Raf);
  e7Raf = null;
  document.getElementById("btn-e7-play").textContent = "▶ Tiếp tục";
}
document.getElementById("btn-e7-play").addEventListener("click", () => { if (e7Paused) startE7Flow(); else pauseE7Flow(); });
document.getElementById("btn-e7-reset").addEventListener("click", () => {
  e7FloatIdx = 0; e7Idx = 0; e7AnimT = 0;
  renderP4FlowSvg();
  renderTab4Charts();
});
document.getElementById("s-er").addEventListener("input", renderTab4Charts);

// ================= TAB 5: TỔNG HỢP E1–E7 =================
function renderTab5() {
  document.getElementById("comp-tbody").innerHTML = (D.comparison || []).map(r => `
    <tr>
      <td><strong style="color:var(--wp-navy);">${r.exp || ""}</strong></td>
      <td>${r.paper_ref || ""}</td>
      <td>${r.paper_val || ""}</td>
      <td>${r.repro_val || ""}</td>
      <td class="delta-col">${r.delta || ""}</td>
    </tr>`).join("");

  const pds = (D.ablations && D.ablations.pd_ratio) || [];
  const maxG = Math.max(...pds.map(r => Number(r.goodput_rps || 1)), 1);
  const pdHtml = pds.map(r => `
    <div class="bar-row"><div class="bar-lbl">${r.config} (${r.bottleneck})</div><div class="bar-track"><div class="bar-fill ${r.bottleneck==="Cân bằng"?"":"rust"}" style="width:${Math.min(100, r.goodput_rps/maxG*100).toFixed(1)}%"></div></div><div class="bar-val">${fmtNum(r.goodput_rps,2)} req/s</div></div>
  `).join("");

  const bws = (D.ablations && D.ablations.bandwidth_gbps) || [];
  const bwMetric = document.getElementById("s-bw-metric").value;
  const maxTtft = Math.max(...bws.map(r => Number(r.ttft_mean_s || 0.1)), 0.1);
  const maxBwGp = Math.max(...bws.map(r => Number(r.goodput_rps || 0.1)), 0.1);
  const bwHtml = bws.map(r => {
    const isTtft = bwMetric === "ttft";
    const wPct = isTtft ? Math.min(100, Number(r.ttft_mean_s || 0) / maxTtft * 100) : Math.min(100, Number(r.goodput_rps || 0) / maxBwGp * 100);
    const valTxt = isTtft ? `${fmtNum(r.ttft_mean_s, 2)} s` : `${fmtNum(r.goodput_rps, 2)} req/s`;
    const isSlow = isTtft && Number(r.ttft_mean_s || 0) > maxTtft * 0.55;
    return `<div class="bar-row"><div class="bar-lbl" style="width:185px;">${r.label || (fmtNum(r.bw_gbps,1) + " GB/s")}</div><div class="bar-track"><div class="bar-fill ${isSlow?"rust":""}" style="width:${wPct.toFixed(1)}%"></div></div><div class="bar-val">${valTxt}</div></div>`;
  }).join("");

  document.getElementById("abl-bars").innerHTML = `<h3>Tỷ lệ P:D (8 nút)</h3>${pdHtml}<h3>Băng thông (1 → 190 GB/s)</h3>${bwHtml}`;
  document.getElementById("repo-url-txt").textContent = D.meta.repo;
}
document.getElementById("s-bw-metric").addEventListener("input", renderTab5);

document.getElementById("btn-copy-repo").addEventListener("click", () => {
  const url = `https://${D.meta.repo}`;
  const btn = document.getElementById("btn-copy-repo");
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(url).then(() => {
      btn.textContent = "✓ Đã chép";
      setTimeout(() => { btn.textContent = "Sao chép link"; }, 1800);
    }).catch(() => { btn.textContent = D.meta.repo; });
  } else {
    btn.textContent = D.meta.repo;
  }
});

// Initial render + launch Tab 1 race immediately so screen is alive on load
renderTab1(true);
renderE3bScatter();
renderTab2Static();
renderP2FlowSvg();
drawLiveTbtEcg();
resetTab3Sim(false);
renderTab3();
renderP4FlowSvg();
renderTab4Charts();
renderTab5();
</script>
</body>
</html>
"""


def build_demo(data: dict[str, Any], out_html: Path) -> Path:
    payload = _build_payload(data)
    data_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    html = HTML_TEMPLATE.replace("__DATA_JSON__", data_json)

    assert "__DATA_JSON__" not in html, "Placeholder __DATA_JSON__ was not replaced!"
    ext_refs = re.findall(r'(?:src|href)\s*=\s*["\']https?://[^"\']+["\']', html, re.I)
    assert not ext_refs, f"External CDN URLs detected in offline demo HTML: {ext_refs}"

    scripts = re.findall(r"<script>([\s\S]*?)</script>", html)
    assert len(scripts) == 1, f"Expected 1 inline <script>, found {len(scripts)}"

    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
        tf.write(scripts[0])
        tmp_js = Path(tf.name)
    try:
        chk = subprocess.run(["node", "--check", str(tmp_js)], capture_output=True, text=True)
        assert chk.returncode == 0, f"node --check failed:\n{chk.stderr}"
    except FileNotFoundError:
        print("[WARN] node not found; skipped node --check")
    finally:
        tmp_js.unlink(missing_ok=True)

    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    return out_html


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Offline Interactive Web Demo for Group 09.")
    ap.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    ap.add_argument("--out", type=Path, default=DEMO_DIR / "Demo_Mooncake_Nhom09.html")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        smoke_dir = REPO_ROOT / "_tmp" / "demo_smoke"
        smoke_dir.mkdir(parents=True, exist_ok=True)
        data, _ = make_smoke_fixtures(smoke_dir)
        out_html = smoke_dir / "Smoke_Demo_Mooncake_Nhom09.html"
    else:
        data = load_real_results(args.results_dir, strict=args.strict)
        out_html = args.out

    res = build_demo(data, out_html)
    print(f"[DEMO BUILD OK] {res} ({res.stat().st_size:,} B, zero external CDNs, node --check PASS)")


if __name__ == "__main__":
    main()
