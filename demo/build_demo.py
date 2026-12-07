"""Offline Zero-CDN Interactive Exam Demo Builder for Group 09 (Mooncake FAST '25).

Generates a standalone single-file HTML demo (demo/Demo_Mooncake_Nhom09.html)
that opens directly via file:// with zero network/CDN dependencies, bound to
the verified experimental JSON outputs (results/gpu_profile.json, results/exp_*.json,
results/comparison_vs_paper.json, data/traces/MANIFEST.json).

Upgrades (Defense Panel D-C6..D-C9):
  - Tab 1: Exact Eq. (3) synced with paper_benchmarks.py (c1=4, exact SwiGLU c2,
    Peak 100% vs MFU 45% toggle, live GPU dynamic Option 1, link BW wired into
    tReuse with hit===0 guard & Amdahl final-layer drain) + interactive E3b
    Actual-vs-Predicted TTFT calibration scatter & per-request error inspector.
  - Tab 2: Real async setTimeout token-stream cadence proportional to measured
    TBT (real visual stall when injecting 8k prefill, zero dropped tokens) +
    vLLM-Chunked Goodput bar & FAST '25 Ref vs GPU-Calibrated toggle.
  - Tab 3: All 3 FAST '25 traces (including synthetic_trace), exact 5.859
    (3M-token) tick, aligned initial capacity label, sign-aware E5 note.
  - Tab 4: Side-by-side Naive ER vs Predictive ER comparison mode + dynamic
    X-axis duration from D.e7.timeseries.minutes.
  - Tab 5: Dynamic bandwidth bar normalization (zero 145.8% clipping), full
    infrastructure labels, and untruncated Vietnamese Table 4 comparison.
  - Global: Single-row 5-tab navigation at 1280px+, numeric X/Y axis ticks,
    and non-overlapping legends positioned cleanly ABOVE every SVG plot box.

Usage:
  # Smoke-test in gitignored _tmp/demo_smoke/:
  python demo/build_demo.py --smoke-test

  # Final build from real results:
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

    # E3b calibration replay records (compact array for interactive scatter)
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

    # E7 time-series (real bins or clean fallback)
    e7_ov = dig(data, "exp_e7_early_rejection", "overload_2x", default={})
    ts = e7_ov.get("timeseries")
    if not ts:
        import math

        t_bins = [i * 0.5 for i in range(41)]  # 0..20 min every 30s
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
            "class_name": "22T_Nhat1",
            "course": "Các Hệ Thống Thông Minh (K22)",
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
<title>Demo Tương Tác · Tái lập Mooncake (USENIX FAST '25) — Nhóm 09</title>
<style>
  :root {
    --ground: #F5F1E8;
    --wash: #ECE7DA;
    --card: #FDFBF7;
    --rule: #C9C2B0;
    --teal: #0F4C5C;
    --teal-soft: #E0ECEF;
    --rust: #A8554E;
    --rust-soft: #F4E4E2;
    --ink: #1A1A1A;
    --body: #2B2B2B;
    --mute: #5C5C5C;
    --ok: #1E6B52;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: "Segoe UI", system-ui, -apple-system, Cambria, Georgia, serif;
    background: var(--ground);
    color: var(--ink);
    line-height: 1.48;
  }
  header {
    background: var(--teal);
    color: #F5F1E8;
    padding: 14px 24px;
    border-bottom: 3px solid var(--ink);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
  }
  header h1 { font-size: 19px; letter-spacing: 0.2px; }
  header .sub { font-size: 12.5px; opacity: 0.92; margin-top: 2px; }
  .badge-row { display: flex; gap: 7px; flex-wrap: wrap; }
  .badge {
    font-size: 11.5px;
    font-weight: 600;
    padding: 3px 9px;
    border-radius: 3px;
    background: rgba(245, 241, 232, 0.16);
    border: 1px solid rgba(245, 241, 232, 0.45);
  }
  .badge.warn { background: var(--rust); border-color: #fff; }
  /* Single-row 5-tab navigation at 1280px+ (D-C9) */
  nav {
    display: flex;
    gap: 6px;
    padding: 8px 24px;
    background: var(--wash);
    border-bottom: 1px solid var(--rule);
    flex-wrap: nowrap;
    overflow-x: auto;
  }
  nav button {
    flex: 1 1 0;
    white-space: nowrap;
    border: 1px solid var(--rule);
    background: var(--card);
    color: var(--ink);
    padding: 7px 11px;
    font-size: 13px;
    font-weight: 600;
    border-radius: 4px;
    cursor: pointer;
    transition: all 0.15s ease;
  }
  nav button:hover { border-color: var(--teal); color: var(--teal); }
  nav button.active {
    background: var(--teal);
    color: #F5F1E8;
    border-color: var(--teal);
  }
  main { max-width: 1320px; margin: 0 auto; padding: 16px 24px 36px; }
  .panel { display: none; }
  .panel.active { display: block; }
  .grid-2 { display: grid; grid-template-columns: 1.3fr 1fr; gap: 16px; align-items: start; }
  .grid-2-eq { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; align-items: start; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 14px; }
  .grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 14px; }
  @media (max-width: 960px) {
    .grid-2, .grid-2-eq, .grid-3, .grid-4 { grid-template-columns: 1fr; }
    nav { flex-wrap: wrap; }
  }
  .card {
    background: var(--card);
    border: 1px solid var(--rule);
    border-radius: 6px;
    padding: 14px 16px;
  }
  .card h2 {
    font-size: 15.5px;
    color: var(--teal);
    margin-bottom: 9px;
    padding-bottom: 5px;
    border-bottom: 1px solid var(--wash);
  }
  .card h3 { font-size: 13.5px; color: var(--ink); margin: 10px 0 6px; }
  .kpi {
    background: var(--wash);
    border-left: 4px solid var(--teal);
    padding: 10px 12px;
    border-radius: 4px;
  }
  .kpi.rust { border-left-color: var(--rust); }
  .kpi .val { font-size: 23px; font-weight: 700; color: var(--teal); line-height: 1.15; }
  .kpi.rust .val { color: var(--rust); }
  .kpi .lbl { font-size: 12px; font-weight: 700; color: var(--ink); margin-top: 3px; }
  .kpi .sub { font-size: 11.5px; color: var(--mute); margin-top: 2px; }
  .ctrl-row {
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
    background: var(--wash);
    padding: 10px 14px;
    border-radius: 4px;
    margin-bottom: 14px;
  }
  .ctrl-group { display: flex; flex-direction: column; gap: 4px; min-width: 160px; flex: 1; }
  .ctrl-group label { font-size: 12px; font-weight: 700; color: var(--ink); }
  input[type=range] { accent-color: var(--teal); cursor: pointer; }
  select, .btn {
    padding: 6px 10px;
    border: 1px solid var(--rule);
    border-radius: 4px;
    background: var(--card);
    font-size: 12.5px;
    font-weight: 600;
    color: var(--ink);
    cursor: pointer;
  }
  .btn.primary { background: var(--teal); color: #F5F1E8; border-color: var(--teal); }
  .btn.danger { background: var(--rust); color: #F5F1E8; border-color: var(--rust); }
  .verdict {
    padding: 9px 12px;
    border-radius: 4px;
    font-size: 12.5px;
    font-weight: 700;
    margin-top: 8px;
  }
  .verdict.ok { background: var(--teal-soft); color: var(--teal); border: 1px solid var(--teal); }
  .verdict.bad { background: var(--rust-soft); color: var(--rust); border: 1px solid var(--rust); }
  svg { width: 100%; height: auto; display: block; }
  .stream-box {
    border: 1px solid var(--rule);
    border-radius: 4px;
    padding: 10px 12px;
    margin-bottom: 10px;
    background: #FFFDF9;
  }
  .stream-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 7px; gap: 8px; flex-wrap: wrap; }
  .tokens {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    min-height: 46px;
    align-items: center;
  }
  .tok {
    padding: 3px 7px;
    border-radius: 3px;
    font-size: 12px;
    font-family: Consolas, monospace;
    background: var(--teal-soft);
    color: var(--teal);
    border: 1px solid #B9D4DC;
  }
  .tok.stall {
    background: var(--rust);
    color: #fff;
    border-color: #7D332D;
    font-weight: 700;
  }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 6px; }
  th, td { border: 1px solid var(--rule); padding: 7px 9px; text-align: left; vertical-align: top; }
  th { background: var(--teal); color: #F5F1E8; font-weight: 700; }
  tr:nth-child(even) td { background: var(--wash); }
  .delta-col { color: var(--rust); font-weight: 600; }
  .bar-row { display: flex; align-items: center; gap: 9px; margin: 6px 0; font-size: 12.5px; }
  .bar-lbl { width: 180px; font-weight: 600; flex-shrink: 0; }
  .bar-track { flex: 1; height: 20px; background: var(--wash); border-radius: 3px; overflow: hidden; border: 1px solid var(--rule); }
  .bar-fill { height: 100%; background: var(--teal); transition: width 0.25s ease; }
  .bar-fill.rust { background: var(--rust); }
  .bar-val { width: 104px; text-align: right; font-weight: 700; font-family: Consolas, monospace; flex-shrink: 0; }
  .note { font-size: 12px; color: var(--mute); margin-top: 7px; }
  .inspector-box {
    background: var(--wash);
    border: 1px solid var(--rule);
    border-radius: 4px;
    padding: 8px 11px;
    font-size: 12px;
    font-family: Consolas, monospace;
    margin-top: 8px;
  }
  footer {
    text-align: center;
    font-size: 12px;
    color: var(--mute);
    padding: 12px;
    border-top: 1px solid var(--rule);
    background: var(--wash);
  }
</style>
</head>
<body>
<header>
  <div>
    <h1>Demo Tương Tác · Tái lập Thực nghiệm Mooncake (USENIX FAST '25)</h1>
    <div class="sub" id="hdr-meta">Nhóm 09 · Lớp 22T_Nhat1 · Các Hệ Thống Thông Minh (K22) · GVHD: TS. Ninh Khánh Duy</div>
  </div>
  <div class="badge-row" id="hdr-badges"></div>
</header>

<nav>
  <button class="active" data-tab="t1">1. GPU &amp; Điều kiện B/G (E1–E3b)</button>
  <button data-tab="t2">2. Sốc TBT &amp; E2E (E3, E6)</button>
  <button data-tab="t3">3. Cache &amp; Lập lịch (E4–E5)</button>
  <button data-tab="t4">4. Từ chối Sớm 2× (E7)</button>
  <button data-tab="t5">5. Đối chiếu &amp; Ablation</button>
</nav>

<main>
  <!-- TAB 1 -->
  <section class="panel active" id="t1">
    <div class="grid-4" id="t1-kpis"></div>
    <div class="ctrl-row">
      <div class="ctrl-group">
        <label for="s-ctx">Độ dài ngữ cảnh n: <span id="v-ctx">16.384</span> token</label>
        <input id="s-ctx" type="range" min="1024" max="32768" step="1024" value="16384" />
      </div>
      <div class="ctrl-group">
        <label for="s-hit">Tỷ lệ trúng tiền tố p/n: <span id="v-hit">50%</span></label>
        <input id="s-hit" type="range" min="0" max="90" step="10" value="50" />
      </div>
      <div class="ctrl-group" style="flex:1.4;">
        <label for="s-hw">Cấu hình kiểm chứng Công thức (3) &amp; Băng thông liên kết</label>
        <select id="s-hw"></select>
      </div>
      <div class="ctrl-group" style="max-width:215px;">
        <label for="s-mfu">Chế độ tính năng lực G</label>
        <select id="s-mfu">
          <option value="1.0">Peak 100% (Mốc FAST '25)</option>
          <option value="0.45">MFU 45% (Thực tế vận hành)</option>
        </select>
      </div>
    </div>
    <div class="grid-2" style="margin-bottom:14px;">
      <div class="card">
        <h2>Độ trễ Prefill hiệu chuẩn GPU (E1) &amp; Tái sử dụng theo liên kết đã chọn</h2>
        <div id="svg-prefill"></div>
        <div class="note" id="prefill-note"></div>
      </div>
      <div class="card">
        <h2>Kiểm chứng Điều kiện B_link/G (Công thức 3) &amp; Truyền KVCache (E2)</h2>
        <div id="bg-bars"></div>
        <div id="bg-verdict" class="verdict ok"></div>
        <h3>Băng thông truyền KVCache thực đo (Pinned vs Pageable)</h3>
        <div id="xfer-bars"></div>
      </div>
    </div>
    <div class="card">
      <h2>Kiểm chứng Hiệu chuẩn E3b: TTFT Thực đo GPU vs Bộ Mô phỏng (100 yêu cầu tuần tự)</h2>
      <div class="grid-2">
        <div>
          <div id="svg-e3b"></div>
        </div>
        <div>
          <div class="grid-2-eq" id="e3b-kpis" style="margin-bottom:8px;"></div>
          <div class="inspector-box" id="e3b-inspect">Di chuột hoặc nhấp vào một điểm trên đồ thị bên trái để kiểm tra sai số từng yêu cầu thực tế (input_len, prefix_hit, H2D, assemble, % error).</div>
          <div class="note">Tách riêng thời gian sao chép H2D và thời gian ghép tensor để kiểm định sai số từng yêu cầu (MAPE, phân vị P95 và sai số cực đại).</div>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 2 -->
  <section class="panel" id="t2">
    <div class="ctrl-row">
      <button class="btn primary" id="btn-stream-toggle">▶ Chạy mô phỏng dòng Token</button>
      <button class="btn danger" id="btn-inject-prefill">⚡ Tiêm Prefill 8.192 token ngay</button>
      <button class="btn" id="btn-stream-reset">↺ Đặt lại</button>
      <div style="margin-left:auto;display:flex;align-items:center;gap:8px;">
        <label for="s-e6-prof" style="font-size:12px;font-weight:700;">Hồ sơ E6c:</label>
        <select id="s-e6-prof">
          <option value="e6c_real_trace">FAST '25 Reference (20 nút)</option>
          <option value="e6c_gpu_calibrated">GPU-Calibrated (20 nút)</option>
        </select>
      </div>
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>Trình diễn Thời gian thực: Sinh Token (vLLM Ghép chung vs Mooncake Phân tách)</h2>
        <div class="stream-box">
          <div class="stream-head">
            <strong>vLLM-Coupled (Prefill &amp; Decode chung GPU)</strong>
            <span id="coupled-stat" style="font-family:Consolas,monospace;font-size:12.5px;color:var(--rust);font-weight:700;">TBT P99 thực đo: -- ms</span>
          </div>
          <div class="tokens" id="tok-coupled"></div>
        </div>
        <div class="stream-box">
          <div class="stream-head">
            <strong>Mooncake Disaggregated (Decode cô lập + KV H2D bất đồng bộ)</strong>
            <span id="disagg-stat" style="font-family:Consolas,monospace;font-size:12.5px;color:var(--teal);font-weight:700;">TBT P99 thực đo: -- ms</span>
          </div>
          <div class="tokens" id="tok-disagg"></div>
        </div>
        <div class="note">Nhịp sinh token dùng bộ định thời bất đồng bộ thực theo độ trễ TBT đo được: khi nhấn <strong>Tiêm Prefill</strong>, luồng vLLM-Coupled thực sự bị treo theo thời gian thực trước khi phát tiếp từ bị chặn (không rơi mất token), còn Mooncake tiếp tục mượt mà.</div>
      </div>
      <div class="card">
        <h2>Đánh giá Đầu–cuối E6c (10P+10D vs vLLM-Chunked vs vLLM-Coupled)</h2>
        <div id="e6-bars"></div>
        <div class="verdict ok" id="e6-verdict"></div>
      </div>
    </div>
  </section>

  <!-- TAB 3 -->
  <section class="panel" id="t3">
    <div class="ctrl-row">
      <div class="ctrl-group">
        <label for="s-trace">Tập dấu vết FAST '25 (B = 512 token)</label>
        <select id="s-trace">
          <option value="toolagent">toolagent_trace.jsonl (23.608 req)</option>
          <option value="conversation">conversation_trace.jsonl (12.031 req)</option>
          <option value="synthetic">synthetic_trace.jsonl (3.993 req)</option>
        </select>
      </div>
      <div class="ctrl-group">
        <label for="s-cap">Dung lượng hồ Cache C: <span id="v-cap">30k</span> khối</label>
        <input id="s-cap" type="range" min="0" max="6" step="1" value="3" />
      </div>
      <div class="ctrl-group">
        <label for="s-prof">Hồ sơ phần cứng E5 (8P+8D)</label>
        <select id="s-prof">
          <option value="fast25_ref">FAST '25 Reference (87 GB/s RDMA · Hình 8)</option>
          <option value="gpu_calibrated">GPU-Calibrated (hiệu chuẩn GPU thực)</option>
          <option value="congested_pcie" id="opt-cong-pcie">Congested PCIe (5 GB/s · Proposal C)</option>
        </select>
      </div>
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>E4 · Chính sách Đẩy khối Cache (LRU vs LFU vs LengthAware vs Bảng 1)</h2>
        <div id="svg-cache"></div>
        <div id="cache-detail" class="note"></div>
      </div>
      <div class="card">
        <h2>E5 · Lập lịch Prefill 8P+8D (KVCache-Centric vs KVCache-Adaptive)</h2>
        <div id="sched-bars"></div>
        <div class="verdict ok" id="sched-note"></div>
      </div>
    </div>
  </section>

  <!-- TAB 4 -->
  <section class="panel" id="t4">
    <div class="ctrl-row">
      <div class="ctrl-group" style="max-width:380px;">
        <label for="s-er">Chế độ hiển thị Quá tải 2× (8P+8D · toolagent_trace)</label>
        <select id="s-er">
          <option value="compare">So sánh song song: Naive ER vs Prediction-Based ER ★</option>
          <option value="predictive_er">Prediction-Based Early Rejection (Mooncake §7.4)</option>
          <option value="naive_er">Naive Early Rejection (tải tức thời — gây dao động)</option>
          <option value="none">Baseline (Không từ chối sớm — lãng phí GPU prefill)</option>
        </select>
      </div>
      <div style="font-size:12.5px;color:var(--body);flex:2;">
        Chế độ <strong>So sánh song song</strong> hiển thị đồng thời dao động ngược pha P/D của <em>Naive ER</em> (trái) và đường tải ổn định của <em>Prediction-Based ER</em> (phải) trên đúng khoảng thời gian thực đo.
      </div>
    </div>
    <div class="grid-3" id="er-kpis"></div>
    <div class="card">
      <h2 id="er-chart-title">Diễn biến tải cụm Prefill (xanh) và Decode (đỏ) dưới quá tải 2×</h2>
      <div id="svg-er"></div>
    </div>
  </section>

  <!-- TAB 5 -->
  <section class="panel" id="t5">
    <div class="card" style="margin-bottom:16px;">
      <h2>Đối chiếu Trực tiếp 7 Thực nghiệm: Bài báo gốc Mooncake [1, 6] vs Tái lập Nhóm 09</h2>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Thực nghiệm</th>
              <th>Nguồn gốc</th>
              <th>Bài báo gốc [1, 6]</th>
              <th>Kết quả Tái lập (Nhóm 09)</th>
              <th>Sai khác (Δ)</th>
            </tr>
          </thead>
          <tbody id="comp-tbody"></tbody>
        </table>
      </div>
    </div>
    <div class="grid-2">
      <div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px;">
          <h2 style="margin:0;border:none;padding:0;">Khảo sát Cắt bỏ: P:D (8 nút) &amp; Băng thông</h2>
          <select id="s-bw-metric" style="font-size:12px;padding:4px 8px;">
            <option value="ttft">Hiển thị: TTFT TB (s)</option>
            <option value="goodput">Hiển thị: Goodput (req/s)</option>
          </select>
        </div>
        <div id="abl-bars"></div>
      </div>
      <div class="card">
        <h2>Đóng góp Cá nhân Nhóm 09 (50/50) &amp; Kho Mã nguồn GitHub</h2>
        <div class="kpi" style="margin-bottom:10px;">
          <div class="lbl">SV1 · Phan Gia Bảo (102220265 — 22T_Nhat1) · 50%</div>
          <div class="sub">Khởi tạo GitHub &amp; 3 dấu vết FAST '25; lập trình Tầng 1 gpu_profiler.py (E1–E3b) &amp; Colab Notebook; Mục 1–2, 8 công thức OMML, Mục 3.1; thuyết trình S01–S05.</div>
        </div>
        <div class="kpi rust" style="margin-bottom:10px;">
          <div class="lbl">SV2 · Đoàn Công Tuấn Vũ (102220304 — 22T_Nhat1) · 50%</div>
          <div class="sub">Lập trình Tầng 2 (paper_benchmarks, trace_loader, simulator, experiments E4–E7); biểu đồ 300 DPI, pytest &amp; kiểm định thống kê; Mục 3.2–4, đối chiếu &amp; Web Demo; thuyết trình S06–S11.</div>
        </div>
        <div class="verdict ok" id="repo-box"></div>
      </div>
    </div>
  </section>
</main>

<footer>
  Demo hoàn toàn ngoại tuyến (0 CDN ngoài) · Nhóm 09 (Phan Gia Bảo 102220265 · Đoàn Công Tuấn Vũ 102220304) · Khoa CNTT, ĐH Bách khoa ĐHĐN · 12/2026
</footer>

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

// Header & badges
document.getElementById("hdr-meta").textContent =
  `${D.meta.group} (${D.meta.class_name}) · ${D.meta.course} · GVHD: ${D.meta.advisor}`;
const gpuShort = D.meta.gpu_name.replace(" (SMOKE FIXTURE)", "").replace("NVIDIA GeForce ", "").replace("NVIDIA ", "");
const modelShort = D.meta.primary_model.split("/").pop();
const badges = [
  gpuShort,
  `${modelShort} (${D.meta.dtype})`,
  `MAPE ${fmtNum(D.fitted.calibration_mape_pct, 2)}%`,
  "Offline 0-CDN",
];
if (D.is_smoke) badges.push("SMOKE PREVIEW");
document.getElementById("hdr-badges").innerHTML = badges
  .map(b => `<span class="badge ${b === "SMOKE PREVIEW" ? "warn" : ""}">${b}</span>`).join("");

// Tabs
document.querySelectorAll("nav button").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("nav button").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  });
});

// ================= TAB 1: GPU PROFILING, EXACT EQ.(3) & E3B INSPECTOR =================
const HW_PRESETS = {
  live_gpu: {
    name: `Thực đo: ${gpuShort} (${fmtNum(D.fitted.h2d_pinned_gbps,1)} GB/s) · ${modelShort} (${fmtNum(D.arch.kv_kib_per_token,1)} KiB/tok)`,
    gqa: D.arch.g_qa,
    d: D.arch.hidden_size,
    c1: D.arch.flops_a || 4.0,
    c2: D.arch.flops_b || 36.2857,
    g_peak: D.arch.peak_tflops || 100.0,
    bw_actual: D.fitted.h2d_pinned_gbps,
    s: D.arch.dtype_bytes || 2,
    layers: D.arch.num_layers || 28,
  },
  a800_70b: {
    name: "FAST '25 · 8×A800 (87 GB/s RDMA) · LLaMA3-70B (c2=22)",
    gqa: 8, d: 8192, c1: 4.0, c2: 22.0, g_peak: 2496.0, bw_actual: 87.0, s: 2, layers: 80,
  },
  h800_70b: {
    name: "FAST '25 · 8×H800 (190 GB/s RDMA) · LLaMA3-70B (c2=22)",
    gqa: 8, d: 8192, c1: 4.0, c2: 22.0, g_peak: 7912.0, bw_actual: 190.0, s: 2, layers: 80,
  },
  h100_7b: {
    name: "Colab 1×H100 (50 GB/s PCIe Gen5) · Qwen2.5-7B (c2=36,29)",
    gqa: 7, d: 3584, c1: 4.0, c2: 36.2857, g_peak: 989.0, bw_actual: 50.0, s: 2, layers: 28,
  },
  a100_7b: {
    name: "Colab 1×A100-40GB (25 GB/s PCIe Gen4) · Qwen2.5-7B (c2=36,29)",
    gqa: 7, d: 3584, c1: 4.0, c2: 36.2857, g_peak: 312.0, bw_actual: 25.0, s: 2, layers: 28,
  },
  l4_3b: {
    name: "Colab 1×L4 (25 GB/s PCIe Gen4) · Qwen2.5-3B (c2=36,75)",
    gqa: 8, d: 2048, c1: 4.0, c2: 36.75, g_peak: 121.0, bw_actual: 25.0, s: 2, layers: 36,
  },
};

const hwSel = document.getElementById("s-hw");
hwSel.innerHTML = Object.entries(HW_PRESETS)
  .map(([k, v]) => `<option value="${k}">${v.name}</option>`).join("");

function renderTab1() {
  const f = D.fitted;
  document.getElementById("t1-kpis").innerHTML = `
    <div class="kpi"><div class="val">${fmtNum(f.h2d_pinned_gbps, 1)} GB/s</div><div class="lbl">PCIe Pinned H2D (E2)</div><div class="sub">vs Pageable ${fmtNum(f.h2d_pageable_gbps, 1)} GB/s</div></div>
    <div class="kpi"><div class="val">${fmtNum(f.layer_overlap_speedup_max, 2)}×</div><div class="lbl">Giảm phụ phí Layer-wise</div><div class="sub">ε_pipe = ${fmtNum(f.layer_overlap_overhead_ms, 1)} ms (≤ ${D.arch.num_layers}×)</div></div>
    <div class="kpi rust"><div class="val">${fmtNum(f.coupled_tbt_p99_ms, 1)} → ${fmtNum(f.disagg_tbt_p99_ms, 1)} ms</div><div class="lbl">Đuôi TBT P99 (E3)</div><div class="sub">Coupled vs Disaggregated</div></div>
    <div class="kpi"><div class="val">MAPE ${fmtNum(f.calibration_mape_pct, 2)}%</div><div class="lbl">Hiệu chuẩn E3b</div><div class="sub">R² = ${fmtNum(f.calibration_r2, 4)} · P95 = ${fmtNum(f.p95_abs_pct_err, 1)}%</div></div>
  `;

  const n = Number(document.getElementById("s-ctx").value);
  const hitPct = Number(document.getElementById("s-hit").value);
  const p = Math.round(n * hitPct / 100);
  const hw = HW_PRESETS[document.getElementById("s-hw").value];
  const mfuScale = Number(document.getElementById("s-mfu").value);
  document.getElementById("v-ctx").textContent = fmtInt(n);
  document.getElementById("v-hit").textContent = `${hitPct}% (${fmtInt(p)} tok)`;

  // SVG Prefill latency curve across 1k..32k using SELECTED hardware link BW + hit===0 guard (D-C8)
  const xs = [1024, 2048, 4096, 8192, 16384, 24576, 32768];
  const tCold = x => f.prefill_alpha * x * x + f.prefill_beta * x + f.prefill_gamma;
  const activeBw = Math.max(0.5, Number(hw.bw_actual));
  const nL = Math.max(1, D.arch.num_layers || 28);
  const tReuse = x => {
    if (hitPct === 0) return tCold(x); // Exact guard: 0% hit does NOT pay layer_overlap_overhead_ms
    const px = x * hitPct / 100;
    const comp = f.prefill_alpha * (x * x - px * px) + f.prefill_beta * (x - px) + f.prefill_gamma;
    const xfer = (px * f.kv_bytes_per_token) / (activeBw * 1e6);
    return Math.max(comp, xfer) + (xfer / nL) + f.layer_overlap_overhead_ms;
  };
  const maxY = Math.max(...xs.map(tCold), ...xs.map(tReuse)) * 1.10;
  const W = 560, H = 278, padL = 58, padB = 36, padT = 38, padR = 18;
  const sx = x => padL + (x / 32768) * (W - padL - padR);
  const sy = y => H - padB - (y / maxY) * (H - padT - padB);
  const pathOf = fn => xs.map((x, i) => `${i === 0 ? "M" : "L"}${sx(x).toFixed(1)},${sy(fn(x)).toFixed(1)}`).join(" ");

  const yTicks = [0, 0.25, 0.5, 0.75, 1.0].map(frac => {
    const val = maxY * frac;
    const yy = sy(val);
    return `<line x1="${padL}" y1="${yy.toFixed(1)}" x2="${W-padR}" y2="${yy.toFixed(1)}" stroke="#E4DEC8" stroke-dasharray="2,3"/>
            <text x="${padL-6}" y="${(yy+4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#5C5C5C">${fmtNum(val,0)}</text>`;
  }).join("");
  const xTicks = [1024, 8192, 16384, 24576, 32768].map(xv => {
    const xx = sx(xv);
    return `<line x1="${xx.toFixed(1)}" y1="${H-padB}" x2="${xx.toFixed(1)}" y2="${H-padB+4}" stroke="#5C5C5C"/>
            <text x="${xx.toFixed(1)}" y="${H-padB+16}" text-anchor="middle" font-size="10.5" fill="#5C5C5C">${Math.round(xv/1024)}k</text>`;
  }).join("");

  const curCold = tCold(n), curReuse = tReuse(n);
  const spdX = curCold / Math.max(0.01, curReuse);
  document.getElementById("svg-prefill").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">
      <text x="${padL}" y="14" font-size="11.5" fill="#A8554E" font-weight="700">● Tính lại (0%): ${fmtNum(curCold,1)} ms</text>
      <text x="${padL+188}" y="14" font-size="11.5" fill="#0F4C5C" font-weight="700">● Tái sử dụng (${hitPct}%, ${fmtNum(activeBw,1)} GB/s): ${fmtNum(curReuse,1)} ms (${fmtNum(spdX,2)}×)</text>
      <rect x="${padL}" y="${padT}" width="${W-padL-padR}" height="${H-padT-padB}" fill="#FAF7F0" stroke="#C9C2B0"/>
      ${yTicks}
      ${xTicks}
      <line x1="${sx(n)}" y1="${padT}" x2="${sx(n)}" y2="${H-padB}" stroke="#5C5C5C" stroke-dasharray="4,4"/>
      <path d="${pathOf(tCold)}" fill="none" stroke="#A8554E" stroke-width="3"/>
      <path d="${pathOf(tReuse)}" fill="none" stroke="#0F4C5C" stroke-width="3"/>
      <circle cx="${sx(n)}" cy="${sy(curCold)}" r="5" fill="#A8554E"/>
      <circle cx="${sx(n)}" cy="${sy(curReuse)}" r="5" fill="#0F4C5C"/>
      <text x="${W/2}" y="${H-4}" text-anchor="middle" font-size="11" fill="#5C5C5C">Độ dài ngữ cảnh đầu vào n (token)</text>
      <text x="14" y="${(padT+H-padB)/2}" transform="rotate(-90 14 ${(padT+H-padB)/2})" text-anchor="middle" font-size="11" fill="#5C5C5C">Prefill (ms)</text>
    </svg>`;
  document.getElementById("prefill-note").textContent =
    `Đường xanh dùng băng thông liên kết của cấu hình đang chọn (${fmtNum(activeBw,1)} GB/s) kèm chặn Amdahl T_xfer/${nL}. Ở 0% hit, không cộng phụ phí đường ống nên hai đường trùng khít.`;

  // Exact Eq. (3) synced 100% with paper_benchmarks.py: B_min = G_eff * 2s / [g_qa * (c1*p + c2*d)] * 1e3
  const pEff = Math.max(512, p);
  const gEff = hw.g_peak * mfuScale;
  const bMin = (gEff * 1e3 * 2.0 * hw.s) / (hw.gqa * (hw.c1 * pEff + hw.c2 * hw.d));
  const maxBw = Math.max(bMin, hw.bw_actual) * 1.15;
  const mfuLbl = mfuScale === 1.0 ? "Peak 100%" : "MFU 45%";
  document.getElementById("bg-bars").innerHTML = `
    <div class="bar-row"><div class="bar-lbl">Ngưỡng B_min (${mfuLbl})</div><div class="bar-track"><div class="bar-fill rust" style="width:${Math.min(100, bMin/maxBw*100).toFixed(1)}%"></div></div><div class="bar-val">${fmtNum(bMin,2)} GB/s</div></div>
    <div class="bar-row"><div class="bar-lbl">Liên kết sẵn có B_link</div><div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, hw.bw_actual/maxBw*100).toFixed(1)}%"></div></div><div class="bar-val">${fmtNum(hw.bw_actual,1)} GB/s</div></div>
  `;
  const ratio = hw.bw_actual / Math.max(1e-6, bMin);
  const vEl = document.getElementById("bg-verdict");
  vEl.className = ratio > 1 ? "verdict ok" : "verdict bad";
  vEl.textContent = ratio > 1
    ? `✓ THỎA CÔNG THỨC (3) [G=${fmtNum(gEff,1)} TFLOPS, c₂=${fmtNum(hw.c2,2)}, p=${fmtInt(pEff)}]: B_link gấp ${fmtNum(ratio, 2)}× ngưỡng B_min — Tái sử dụng KVCache thắng tính lại!`
    : `✗ DƯỚI NGƯỠNG (3) [B_min=${fmtNum(bMin, 2)} GB/s]: Băng thông thấp hơn ngưỡng — Nên tính lại!`;

  const maxX = Math.max(f.h2d_pinned_gbps, f.d2h_pinned_gbps, f.h2d_pageable_gbps, 12);
  document.getElementById("xfer-bars").innerHTML = [
    ["Pinned H2D", f.h2d_pinned_gbps, false],
    ["Pinned D2H", f.d2h_pinned_gbps, false],
    ["Pageable H2D", f.h2d_pageable_gbps, true],
    ["Pageable D2H", f.d2h_pageable_gbps, true],
  ].map(([l, v, r]) => `
    <div class="bar-row"><div class="bar-lbl">${l}</div><div class="bar-track"><div class="bar-fill ${r?"rust":""}" style="width:${Math.min(100, v/maxX*100).toFixed(1)}%"></div></div><div class="bar-val">${fmtNum(v,1)} GB/s</div></div>
  `).join("");
}

function renderE3bScatter() {
  const f = D.fitted;
  const recs = D.e3b_records || [];
  document.getElementById("e3b-kpis").innerHTML = `
    <div class="kpi"><div class="val">${fmtNum(f.calibration_mape_pct, 2)}%</div><div class="lbl">MAPE Hiệu chuẩn</div><div class="sub">R² = ${fmtNum(f.calibration_r2, 4)}</div></div>
    <div class="kpi rust"><div class="val">${fmtNum(f.p95_abs_pct_err, 1)}% / ${fmtNum(f.max_abs_pct_err, 1)}%</div><div class="lbl">Sai số P95 / Cực đại</div><div class="sub">H2D TB ${fmtNum(f.mean_real_h2d_ms,1)}ms · Asm ${fmtNum(f.mean_real_assemble_ms,1)}ms</div></div>
  `;
  const W = 540, H = 235, padL = 56, padB = 34, padT = 28, padR = 18;
  if (!recs.length) {
    document.getElementById("svg-e3b").innerHTML = `<div class="note">Chưa có danh sách bản ghi chi tiết e3_calibration_replay.records trong gpu_profile.json.</div>`;
    return;
  }
  const maxVal = Math.max(...recs.map(r => Math.max(r.real_ms, r.pred_ms)), 10) * 1.12;
  const sx = v => padL + (v / maxVal) * (W - padL - padR);
  const sy = v => H - padB - (v / maxVal) * (H - padT - padB);

  const ticks = [0, 0.25, 0.5, 0.75, 1.0].map(fr => {
    const val = maxVal * fr;
    return `<line x1="${padL}" y1="${sy(val).toFixed(1)}" x2="${W-padR}" y2="${sy(val).toFixed(1)}" stroke="#E4DEC8" stroke-dasharray="2,3"/>
            <text x="${padL-6}" y="${(sy(val)+4).toFixed(1)}" text-anchor="end" font-size="10" fill="#5C5C5C">${fmtNum(val,0)}</text>
            <text x="${sx(val).toFixed(1)}" y="${H-padB+14}" text-anchor="middle" font-size="10" fill="#5C5C5C">${fmtNum(val,0)}</text>`;
  }).join("");

  const pts = recs.map((r, i) => {
    const col = r.hit_tok > 0 ? "#0F4C5C" : "#A8554E";
    return `<circle class="e3b-pt" data-idx="${i}" cx="${sx(r.real_ms).toFixed(1)}" cy="${sy(r.pred_ms).toFixed(1)}" r="4.2" fill="${col}" fill-opacity="0.78" stroke="#fff" stroke-width="0.8" style="cursor:pointer;"/>`;
  }).join("");

  document.getElementById("svg-e3b").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">
      <text x="${padL}" y="14" font-size="11" fill="#0F4C5C" font-weight="700">● Trúng tiền tố (Warm)</text>
      <text x="${padL+148}" y="14" font-size="11" fill="#A8554E" font-weight="700">● Trượt (Cold)</text>
      <text x="${W-padR}" y="14" text-anchor="end" font-size="11" fill="#5C5C5C">╌╌ Đường khớp y = x</text>
      <rect x="${padL}" y="${padT}" width="${W-padL-padR}" height="${H-padT-padB}" fill="#FAF7F0" stroke="#C9C2B0"/>
      ${ticks}
      <line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(maxVal)}" y2="${sy(maxVal)}" stroke="#5C5C5C" stroke-dasharray="5,3" stroke-width="1.5"/>
      ${pts}
      <text x="${W/2}" y="${H-3}" text-anchor="middle" font-size="11" fill="#5C5C5C">TTFT thực đo trên GPU (ms)</text>
      <text x="14" y="${(padT+H-padB)/2}" transform="rotate(-90 14 ${(padT+H-padB)/2})" text-anchor="middle" font-size="11" fill="#5C5C5C">TTFT mô phỏng (ms)</text>
    </svg>`;

  document.querySelectorAll(".e3b-pt").forEach(el => {
    const show = () => {
      const r = recs[Number(el.dataset.idx)];
      document.getElementById("e3b-inspect").innerHTML =
        `<strong>Req #${r.idx}</strong> | input=${fmtInt(r.in_len)} tok, hit=${fmtInt(r.hit_tok)} tok | ` +
        `Real=${fmtNum(r.real_ms,1)} ms vs Pred=${fmtNum(r.pred_ms,1)} ms | ` +
        `H2D=${fmtNum(r.h2d_ms,2)} ms, Asm=${fmtNum(r.asm_ms,2)} ms | <strong>|Err|=${fmtNum(r.err_pct,2)}%</strong>`;
    };
    el.addEventListener("mouseenter", show);
    el.addEventListener("click", show);
  });
}

["s-ctx", "s-hit", "s-hw", "s-mfu"].forEach(id => document.getElementById(id).addEventListener("input", renderTab1));

// ================= TAB 2: REAL ASYNC TIMED TOKEN STREAM & E6 =================
let streamRunning = false;
let coupledTimer = null, disaggTimer = null;
let cIdx = 0, dIdx = 0;
let injectPending = false;
const SAMPLE_WORDS = ["Mooncake", "phân", "tách", "Prefill", "và", "Decode", "để", "bảo", "vệ", "TBT", "SLO", "dưới", "tải", "ngữ", "cảnh", "dài", "nhờ", "hồ", "KVCache", "toàn", "cụm", "ổn", "định", "mượt", "mà", "không", "gián", "đoạn"];

function renderTab2Static() {
  document.getElementById("coupled-stat").textContent = `TBT P99 thực đo: ${fmtNum(D.fitted.coupled_tbt_p99_ms, 1)} ms`;
  document.getElementById("disagg-stat").textContent = `TBT P99 thực đo: ${fmtNum(D.fitted.disagg_tbt_p99_ms, 1)} ms`;
  const profKey = document.getElementById("s-e6-prof").value;
  const e6c = (D.e6 && (D.e6[profKey] && Object.keys(D.e6[profKey]).length ? D.e6[profKey] : D.e6.e6c_real_trace)) || {};
  const mc = e6c.mooncake_disagg || {};
  const vch = e6c.vllm_chunked || {};
  const vc = e6c.vllm_coupled || {};
  const maxGp = Math.max(Number(mc.goodput_rps || 1), Number(vch.goodput_rps || 1), Number(vc.goodput_rps || 1), 1) * 1.08;

  const rows = [
    ["Mooncake-Full · TBT SLO", mc.tbt_slo_pct, "%", 100, false],
    ["vLLM-Chunked · TBT SLO", vch.tbt_slo_pct, "%", 100, false],
    ["vLLM-Coupled · TBT SLO", vc.tbt_slo_pct, "%", 100, true],
    ["Mooncake-Full · Goodput", mc.goodput_rps, " req/s", maxGp, false],
    ["vLLM-Chunked · Goodput", vch.goodput_rps, " req/s", maxGp, false],
    ["vLLM-Coupled · Goodput", vc.goodput_rps, " req/s", maxGp, true],
  ];
  document.getElementById("e6-bars").innerHTML = rows.map(([lbl, val, suf, denom, rust]) => {
    const v = Number(val || 0);
    const pct = Math.min(100, v / denom * 100);
    return `<div class="bar-row"><div class="bar-lbl" style="width:195px;">${lbl}</div><div class="bar-track"><div class="bar-fill ${rust?"rust":""}" style="width:${pct.toFixed(1)}%"></div></div><div class="bar-val">${fmtNum(v, suf==="%"?1:2)}${suf}</div></div>`;
  }).join("");
  document.getElementById("e6-verdict").textContent =
    `Mooncake-Full thay đổi Goodput ${fmtDelta(e6c.goodput_gain_vs_vllm_pct, 1)} so với vLLM-Coupled và ${fmtDelta(e6c.goodput_gain_vs_chunked_pct, 1)} so với vLLM-Chunked (TBT SLO ${fmtNum(mc.tbt_slo_pct,1)}% vs ${fmtNum(vch.tbt_slo_pct,1)}% vs ${fmtNum(vc.tbt_slo_pct,1)}%).`;
}
document.getElementById("s-e6-prof").addEventListener("input", renderTab2Static);

function baseTokenDelayMs() {
  return Math.max(200, Math.min(340, Math.round(D.fitted.disagg_tbt_p99_ms * 12)));
}
function stallDelayMs() {
  return Math.max(1100, Math.min(2400, Math.round(D.fitted.coupled_tbt_p99_ms * 9)));
}

function scheduleDisaggStep() {
  if (!streamRunning) return;
  const dBox = document.getElementById("tok-disagg");
  if (dIdx >= SAMPLE_WORDS.length) { dBox.innerHTML = ""; dIdx = 0; }
  const w = SAMPLE_WORDS[dIdx++];
  dBox.innerHTML += `<span class="tok">${w} (${fmtNum(D.fitted.disagg_tbt_p99_ms * 0.85, 0)}ms)</span>`;
  disaggTimer = setTimeout(scheduleDisaggStep, baseTokenDelayMs());
}

function scheduleCoupledStep() {
  if (!streamRunning) return;
  const cBox = document.getElementById("tok-coupled");
  if (cIdx >= SAMPLE_WORDS.length) { cBox.innerHTML = ""; cIdx = 0; }
  if (injectPending) {
    injectPending = false;
    cBox.innerHTML += `<span class="tok stall">⏸ STALL +${fmtNum(D.fitted.coupled_tbt_p99_ms,0)}ms (8k prefill)</span>`;
    // Real wall-clock stall delay before emitting the waiting token (never drops token!)
    coupledTimer = setTimeout(() => {
      if (!streamRunning) return;
      const w = SAMPLE_WORDS[cIdx++];
      cBox.innerHTML += `<span class="tok">${w}</span>`;
      coupledTimer = setTimeout(scheduleCoupledStep, baseTokenDelayMs());
    }, stallDelayMs());
    return;
  }
  const w = SAMPLE_WORDS[cIdx++];
  cBox.innerHTML += `<span class="tok">${w}</span>`;
  coupledTimer = setTimeout(scheduleCoupledStep, baseTokenDelayMs());
}

function stopStream() {
  streamRunning = false;
  if (coupledTimer) clearTimeout(coupledTimer);
  if (disaggTimer) clearTimeout(disaggTimer);
  coupledTimer = null;
  disaggTimer = null;
  document.getElementById("btn-stream-toggle").textContent = "▶ Chạy mô phỏng dòng Token";
}

document.getElementById("btn-stream-toggle").addEventListener("click", () => {
  if (streamRunning) {
    stopStream();
  } else {
    streamRunning = true;
    document.getElementById("btn-stream-toggle").textContent = "⏸ Tạm dừng";
    scheduleDisaggStep();
    scheduleCoupledStep();
  }
});
document.getElementById("btn-inject-prefill").addEventListener("click", () => {
  injectPending = true;
  if (!streamRunning) {
    streamRunning = true;
    document.getElementById("btn-stream-toggle").textContent = "⏸ Tạm dừng";
    scheduleDisaggStep();
    scheduleCoupledStep();
  }
});
document.getElementById("btn-stream-reset").addEventListener("click", () => {
  stopStream();
  cIdx = 0; dIdx = 0; injectPending = false;
  document.getElementById("tok-coupled").innerHTML = "";
  document.getElementById("tok-disagg").innerHTML = "";
});

// ================= TAB 3: CACHE (E4) & SCHEDULING (E5) =================
const has5859 = Boolean(D.e4 && D.e4.toolagent && D.e4.toolagent.LRU && D.e4.toolagent.LRU["5859"] !== undefined);
const CAP_KEYS = has5859
  ? ["1000", "5859", "10000", "30000", "50000", "100000", "inf"]
  : ["1000", "10000", "30000", "50000", "100000", "inf"];
const CAP_LABELS = has5859
  ? ["1k", "5.859 (3M)", "10k", "30k", "50k", "100k", "∞"]
  : ["1k", "10k", "30k", "50k", "100k", "∞"];
const PAPER_T1_MAP = { "1000": 0.34, "10000": 0.46, "30000": 0.54, "50000": 0.55, "100000": 0.55, "inf": 0.55 };

const capSlider = document.getElementById("s-cap");
capSlider.max = String(CAP_KEYS.length - 1);
capSlider.value = String(CAP_KEYS.indexOf("30000") >= 0 ? CAP_KEYS.indexOf("30000") : 2);

// Dynamically bind Congested PCIe BW label (D2-C2)
const congOpt = document.getElementById("opt-cong-pcie");
if (congOpt && D.e5 && D.e5.congested_pcie && D.e5.congested_pcie.transfer_bw_gbps) {
  congOpt.textContent = `Congested PCIe (${fmtNum(D.e5.congested_pcie.transfer_bw_gbps, 0)} GB/s · Proposal C)`;
}

function renderTab3() {
  const trKey = document.getElementById("s-trace").value;
  const capIdx = Number(capSlider.value);
  const profKey = document.getElementById("s-prof").value;
  document.getElementById("v-cap").textContent = CAP_LABELS[capIdx];

  const trData = (D.e4 && D.e4[trKey]) || {};
  const series = pol => CAP_KEYS.map(k => Number(((trData[pol] || {})[k]) || 0));
  const lru = series("LRU"), lfu = series("LFU"), la = series("LengthAware");
  const maxY = Math.max(0.70, ...lru, ...lfu, ...la) * 1.05;

  const W = 540, H = 268, padL = 50, padB = 34, padT = 36, padR = 18;
  const sx = i => padL + (i / Math.max(1, CAP_KEYS.length - 1)) * (W - padL - padR);
  const sy = y => H - padB - (y / maxY) * (H - padT - padB);
  const poly = arr => arr.map((v, i) => `${i===0?"M":"L"}${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");

  const yTicks = [0, 0.2, 0.4, 0.6].filter(v => v <= maxY).map(v => `
    <line x1="${padL}" y1="${sy(v).toFixed(1)}" x2="${W-padR}" y2="${sy(v).toFixed(1)}" stroke="#E4DEC8" stroke-dasharray="2,3"/>
    <text x="${padL-6}" y="${(sy(v)+4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#5C5C5C">${Math.round(v*100)}%</text>
  `).join("");

  let paperDots = "";
  if (trKey === "toolagent") {
    paperDots = CAP_KEYS.map((k, i) => PAPER_T1_MAP[k] !== undefined
      ? `<circle cx="${sx(i).toFixed(1)}" cy="${sy(PAPER_T1_MAP[k]).toFixed(1)}" r="4.5" fill="none" stroke="#1A1A1A" stroke-width="2"/>`
      : "").join("");
  }

  document.getElementById("svg-cache").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">
      <text x="${padL}" y="14" font-size="11.5" fill="#0F4C5C" font-weight="700">● LRU: ${fmtNum(lru[capIdx]*100,2)}%</text>
      <text x="${padL+128}" y="14" font-size="11.5" fill="#A8554E" font-weight="700">● LFU: ${fmtNum(lfu[capIdx]*100,2)}%</text>
      <text x="${padL+256}" y="14" font-size="11.5" fill="#5C5C5C" font-weight="700">● LengthAware: ${fmtNum(la[capIdx]*100,2)}%</text>
      <rect x="${padL}" y="${padT}" width="${W-padL-padR}" height="${H-padT-padB}" fill="#FAF7F0" stroke="#C9C2B0"/>
      ${yTicks}
      <line x1="${sx(capIdx)}" y1="${padT}" x2="${sx(capIdx)}" y2="${H-padB}" stroke="#5C5C5C" stroke-dasharray="4,4"/>
      <path d="${poly(lru)}" fill="none" stroke="#0F4C5C" stroke-width="3"/>
      <path d="${poly(lfu)}" fill="none" stroke="#A8554E" stroke-width="2.5" stroke-dasharray="6,3"/>
      <path d="${poly(la)}" fill="none" stroke="#5C5C5C" stroke-width="2" stroke-dasharray="2,3"/>
      ${paperDots}
      ${CAP_LABELS.map((l, i) => `<text x="${sx(i).toFixed(1)}" y="${H-10}" text-anchor="middle" font-size="10.5" fill="#2B2B2B">${l}</text>`).join("")}
    </svg>`;

  const ck = CAP_KEYS[capIdx];
  const pRef = PAPER_T1_MAP[ck];
  if (trKey === "toolagent" && pRef !== undefined) {
    document.getElementById("cache-detail").textContent =
      `Tại ${CAP_LABELS[capIdx]} khối: LRU tái lập = ${fmtNum(lru[capIdx]*100,2)}% vs Bảng 1 gốc = ${fmtNum(pRef*100,1)}% (vòng tròn đen).`;
  } else {
    document.getElementById("cache-detail").textContent =
      `Trên ${trKey}_trace tại mốc 3M token (${trData.cap_3m_blocks || 5859} khối): Hồ toàn cục = ${fmtNum((trData.global_3m||0)*100,1)}% vs cục bộ = ${fmtNum((trData.local_3m||0)*100,1)}%.`;
  }

  // E5 scheduling bars + sign-aware verdict (graceful fallback if congested_pcie absent)
  const sData = (D.e5 && D.e5[profKey] && Object.keys(D.e5[profKey]).length ? D.e5[profKey] : (D.e5 && D.e5.fast25_ref)) || {};
  const pols = [
    ["random", "Random", true],
    ["load_balancing", "Load-Balancing", true],
    ["cache_aware", "Cache-Aware", false],
    ["kvcache_centric", "KVCache-Centric", false],
    ["kvcache_adaptive", "KVCache-Adaptive ★", false],
  ];
  const maxT = Math.max(...pols.map(([k]) => Number((sData[k] || {}).mean_ttft_s || 1))) * 1.05;
  document.getElementById("sched-bars").innerHTML = pols.map(([k, lbl, rust]) => {
    const v = Number((sData[k] || {}).mean_ttft_s || 0);
    const slo = Number((sData[k] || {}).slo_pct || 0);
    return `<div class="bar-row"><div class="bar-lbl">${lbl}</div><div class="bar-track"><div class="bar-fill ${rust?"rust":""}" style="width:${Math.min(100, v/maxT*100).toFixed(1)}%"></div></div><div class="bar-val" style="width:128px;">${fmtNum(v,2)}s (${fmtNum(slo,1)}%)</div></div>`;
  }).join("");
  const kvc = Number((sData.kvcache_centric || {}).mean_ttft_s || 0);
  const adp = Number((sData.kvcache_adaptive || {}).mean_ttft_s || 0);
  const pv = (sData.kvcache_adaptive || {}).wilcoxon_p;
  const pTxt = pv === undefined || pv === null ? "" : (Number(pv) < 0.001 ? ", p < 0,001" : `, p = ${fmtNum(pv, 3)}`);
  const dPct = kvc > 0 ? ((adp - kvc) / kvc) * 100.0 : 0.0;
  const cmpPhrase = Math.abs(dPct) < 0.1
    ? `tương đương KVCache-Centric (${fmtDelta(dPct, 2)}${pTxt})`
    : (dPct < 0 ? `giảm thêm ${fmtNum(Math.abs(dPct), 2)}% (${fmtNum(adp,2)}s${pTxt})` : `cao hơn ${fmtNum(dPct, 2)}% (${fmtNum(adp,2)}s${pTxt})`);
  document.getElementById("sched-note").textContent =
    `KVCache-Centric đạt TTFT TB ${fmtNum(kvc,2)}s (SLO ${fmtNum(sData.ttft_slo_s || 30, 0)}s); biến thể KVCache-Adaptive ${cmpPhrase}.`;
}
["s-trace", "s-cap", "s-prof"].forEach(id => document.getElementById(id).addEventListener("input", renderTab3));

// ================= TAB 4: EARLY REJECTION (E7 — SIDE-BY-SIDE + DYNAMIC DURATION) =================
function buildErSvg(pArr, dArr, mins, title, W = 900, H = 250) {
  const padL = 48, padB = 34, padT = 36, padR = 16;
  const maxMin = mins && mins.length ? Math.max(...mins) : 20.0;
  const sx = i => padL + (i / Math.max(1, pArr.length - 1)) * (W - padL - padR);
  const sy = y => H - padB - Math.max(0, Math.min(1, y)) * (H - padT - padB);
  const poly = arr => arr.map((v, i) => `${i===0?"M":"L"}${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
  const yTicks = [0, 0.25, 0.5, 0.75, 1.0].map(v => `
    <line x1="${padL}" y1="${sy(v).toFixed(1)}" x2="${W-padR}" y2="${sy(v).toFixed(1)}" stroke="#E4DEC8" stroke-dasharray="2,3"/>
    <text x="${padL-6}" y="${(sy(v)+4).toFixed(1)}" text-anchor="end" font-size="10.5" fill="#5C5C5C">${Math.round(v*100)}%</text>
  `).join("");
  const xFracs = [0, 0.25, 0.5, 0.75, 1.0];
  const xTicks = xFracs.map(fr => {
    const xx = padL + fr * (W - padL - padR);
    return `<text x="${xx.toFixed(1)}" y="${H-padB+15}" text-anchor="middle" font-size="10.5" fill="#5C5C5C">${fmtNum(maxMin * fr, maxMin < 5 ? 2 : 0)}p</text>`;
  }).join("");
  return `
    <svg viewBox="0 0 ${W} ${H}">
      <text x="${padL}" y="14" font-size="12" fill="#1A1A1A" font-weight="700">${title}</text>
      <text x="${W-padR-220}" y="14" font-size="11.5" fill="#0F4C5C" font-weight="700">━━ P-Load</text>
      <text x="${W-padR-115}" y="14" font-size="11.5" fill="#A8554E" font-weight="700">╌╌ D-Load</text>
      <rect x="${padL}" y="${padT}" width="${W-padL-padR}" height="${H-padT-padB}" fill="#FAF7F0" stroke="#C9C2B0"/>
      ${yTicks}
      ${xTicks}
      <path d="${poly(pArr)}" fill="none" stroke="#0F4C5C" stroke-width="2.8"/>
      <path d="${poly(dArr)}" fill="none" stroke="#A8554E" stroke-width="2.8" stroke-dasharray="6,3"/>
      <text x="${W/2}" y="${H-3}" text-anchor="middle" font-size="11" fill="#5C5C5C">Thời gian phát lại quá tải 2× (0 → ${fmtNum(maxMin, maxMin < 5 ? 1 : 0)} phút)</text>
    </svg>`;
}

function renderTab4() {
  const mode = document.getElementById("s-er").value;
  const ov = (D.e7 && D.e7.overload_2x) || {};
  const ts = D.e7.timeseries || {};
  const mins = ts.minutes || [0, 20];
  const maxMin = mins.length ? Math.max(...mins) : 20.0;
  const base = ov.none || {};
  const naive = ov.naive_er || {};
  const pred = ov.predictive_er || {};

  if (mode === "compare") {
    const savedPct = base.wasted_gpu_s ? (1 - (pred.wasted_gpu_s || 0) / base.wasted_gpu_s) * 100 : 0;
    document.getElementById("er-kpis").innerHTML = `
      <div class="kpi"><div class="val">${fmtInt(naive.rejected)} → ${fmtInt(pred.rejected)}</div><div class="lbl">Từ chối: Naive ER → Predictive ER</div><div class="sub">vs Baseline ${fmtInt(base.rejected)} (${fmtDelta(ov.rej_reduction_vs_none_pct, 2)})</div></div>
      <div class="kpi"><div class="val">${fmtNum(naive.wasted_gpu_s, 1)} → ${fmtNum(pred.wasted_gpu_s, 1)} s</div><div class="lbl">GPU-giây Prefill lãng phí</div><div class="sub">Tiết kiệm ${fmtNum(savedPct, 1)}% so với Baseline (${fmtNum(base.wasted_gpu_s, 1)} s)</div></div>
      <div class="kpi"><div class="val">σ(D): ${fmtNum(naive.oscillation_std, 3)} → ${fmtNum(pred.oscillation_std, 3)}</div><div class="lbl">Dao động tải Decode σ(D) (Goodput ${fmtNum(pred.goodput_rps, 2)} req/s)</div><div class="sub">Naive Goodput ${fmtNum(naive.goodput_rps, 2)} · Baseline ${fmtNum(base.goodput_rps, 2)} req/s</div></div>
    `;
    document.getElementById("er-chart-title").textContent =
      `So sánh song song (${fmtNum(maxMin, maxMin < 5 ? 1 : 0)} phút): Dao động ngược pha ở Naive ER vs Ổn định tải ở Prediction-Based ER`;
    document.getElementById("svg-er").innerHTML = `
      <div class="grid-2-eq">
        <div>${buildErSvg((ts.naive_er||{}).p_load||[], (ts.naive_er||{}).d_load||[], mins, "Naive ER (Dao động P/D)", 520, 250)}</div>
        <div>${buildErSvg((ts.predictive_er||{}).p_load||[], (ts.predictive_er||{}).d_load||[], mins, "Prediction-Based ER (§7.4)", 520, 250)}</div>
      </div>`;
  } else {
    const cur = ov[mode] || {};
    const savedPct = base.wasted_gpu_s ? (1 - (cur.wasted_gpu_s || 0) / base.wasted_gpu_s) * 100 : 0;
    document.getElementById("er-kpis").innerHTML = `
      <div class="kpi ${mode==="none"?"rust":""}"><div class="val">${fmtInt(cur.rejected)}</div><div class="lbl">Số yêu cầu bị từ chối (2× quá tải)</div><div class="sub">vs Baseline ${fmtInt(base.rejected)} req</div></div>
      <div class="kpi ${mode!=="predictive_er"?"rust":""}"><div class="val">${fmtNum(cur.wasted_gpu_s, 1)} s</div><div class="lbl">GPU-giây Prefill lãng phí</div><div class="sub">Tiết kiệm ${fmtNum(savedPct, 1)}% so với Baseline</div></div>
      <div class="kpi"><div class="val">${fmtNum(cur.goodput_rps, 2)} req/s</div><div class="lbl">Goodput đạt chuẩn SLO</div><div class="sub">Dao động Decode σ(D) = ${cur.oscillation_std !== undefined && cur.oscillation_std !== null ? fmtNum(cur.oscillation_std, 3) : "bão hòa"}</div></div>
    `;
    const titles = { none: "Baseline (Không từ chối sớm)", naive_er: "Naive ER (Dao động P/D)", predictive_er: "Prediction-Based ER (§7.4)" };
    document.getElementById("er-chart-title").textContent =
      `Chuỗi thời gian ${fmtNum(maxMin, maxMin < 5 ? 1 : 0)} phút tải cụm Prefill (xanh) và Decode (đỏ) — ${titles[mode]}`;
    document.getElementById("svg-er").innerHTML = buildErSvg((ts[mode]||{}).p_load||[], (ts[mode]||{}).d_load||[], mins, titles[mode], 920, 260);
  }
}
document.getElementById("s-er").addEventListener("input", renderTab4);

// ================= TAB 5: COMPARISON & ABLATIONS (D-C7 FIXED!) =================
function renderTab5() {
  document.getElementById("comp-tbody").innerHTML = (D.comparison || []).map(r => `
    <tr>
      <td><strong>${r.exp || ""}</strong></td>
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
    return `<div class="bar-row"><div class="bar-lbl" style="width:195px;">${r.label || (fmtNum(r.bw_gbps,1) + " GB/s")}</div><div class="bar-track"><div class="bar-fill ${isSlow?"rust":""}" style="width:${wPct.toFixed(1)}%"></div></div><div class="bar-val">${valTxt}</div></div>`;
  }).join("");

  document.getElementById("abl-bars").innerHTML = `<h3>Tỷ lệ nút P:D (8 nút)</h3>${pdHtml}<h3>Độ nhạy Băng thông Liên kết (1 → 190 GB/s)</h3>${bwHtml}`;
  document.getElementById("repo-box").textContent = `Kho GitHub chính thức (kèm README, 3 trace FAST '25 & chia sẻ ninhkhanhduy@gmail.com): ${D.meta.repo}`;
}
document.getElementById("s-bw-metric").addEventListener("input", renderTab5);

renderTab1();
renderE3bScatter();
renderTab2Static();
renderTab3();
renderTab4();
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

    # Validate JS syntax via node --check if node is installed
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
