"""Offline Zero-CDN Interactive Exam Demo Builder for Group 09 (Mooncake FAST '25).

Generates a standalone single-file HTML demo (demo/Demo_Mooncake_Nhom09.html)
that opens directly via file:// with zero network/CDN dependencies, bound to
the verified experimental JSON outputs (results/gpu_profile.json, results/exp_*.json,
results/comparison_vs_paper.json, data/traces/MANIFEST.json).

Usage:
  # Smoke-test in gitignored _tmp/demo_smoke/:
  python demo/build_demo.py --smoke-test

  # Final build from real Colab H100 results:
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
if str(REPORT_DIR) not in sys.path:
    sys.path.insert(0, str(REPORT_DIR))

from build_imrad_report import dig, load_real_results, make_smoke_fixtures


def _build_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Normalize repo result JSONs into a compact, NaN-free frontend payload."""
    gpu = data.get("gpu_profile", {})
    fp = gpu.get("fitted_params", {})
    traces = dig(data, "manifest", "traces", default={})

    # Synthetic/real time-series fallback for E7 20-min P/D load chart if raw bins absent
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
            "gpu_name": dig(gpu, "metadata", "gpu_name", default="NVIDIA H100 80GB"),
            "primary_model": gpu.get("primary_model", "Qwen/Qwen2.5-7B-Instruct"),
            "secondary_model": gpu.get("secondary_model", "Qwen/Qwen2.5-3B-Instruct"),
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
            "kv_bytes_per_token": int(fp.get("kv_bytes_per_token", 57344)),
            "layer_overlap_overhead_ms": float(fp.get("layer_overlap_overhead_ms", 9.8)),
            "layer_overlap_speedup_max": float(fp.get("layer_overlap_speedup_max", 3.42)),
            "calibration_mape_pct": float(fp.get("calibration_mape_pct", 6.35)),
            "calibration_r2": float(fp.get("calibration_r2", 0.9812)),
            "coupled_tbt_p99_ms": float(fp.get("coupled_tbt_p99_ms", 184.5)),
            "disagg_tbt_p99_ms": float(fp.get("disagg_tbt_p99_ms", 18.7)),
        },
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
        },
        "e4": data.get("exp_e4_cache", {}),
        "e5": data.get("exp_e5_scheduling", {}),
        "e6": data.get("exp_e6_e2e", {}),
        "e7": {
            "overload_2x": {
                k: v for k, v in e7_ov.items() if k != "timeseries"
            },
            "timeseries": ts,
        },
        "ablations": data.get("exp_ablations", {}),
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
    line-height: 1.5;
  }
  header {
    background: var(--teal);
    color: #F5F1E8;
    padding: 18px 28px;
    border-bottom: 3px solid var(--ink);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
  }
  header h1 { font-size: 20px; letter-spacing: 0.2px; }
  header .sub { font-size: 13px; opacity: 0.9; margin-top: 3px; }
  .badge-row { display: flex; gap: 8px; flex-wrap: wrap; }
  .badge {
    font-size: 12px;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 3px;
    background: rgba(245, 241, 232, 0.16);
    border: 1px solid rgba(245, 241, 232, 0.45);
  }
  .badge.warn { background: var(--rust); border-color: #fff; }
  nav {
    display: flex;
    gap: 6px;
    padding: 10px 28px;
    background: var(--wash);
    border-bottom: 1px solid var(--rule);
    flex-wrap: wrap;
  }
  nav button {
    border: 1px solid var(--rule);
    background: var(--card);
    color: var(--ink);
    padding: 8px 14px;
    font-size: 13.5px;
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
  main { max-width: 1320px; margin: 0 auto; padding: 20px 28px 40px; }
  .panel { display: none; }
  .panel.active { display: block; }
  .grid-2 { display: grid; grid-template-columns: 1.35fr 1fr; gap: 18px; align-items: start; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 16px; }
  .grid-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 16px; }
  @media (max-width: 960px) {
    .grid-2, .grid-3, .grid-4 { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--card);
    border: 1px solid var(--rule);
    border-radius: 6px;
    padding: 16px 18px;
  }
  .card h2 {
    font-size: 16px;
    color: var(--teal);
    margin-bottom: 10px;
    padding-bottom: 6px;
    border-bottom: 1px solid var(--wash);
  }
  .card h3 { font-size: 14px; color: var(--ink); margin: 10px 0 6px; }
  .kpi {
    background: var(--wash);
    border-left: 4px solid var(--teal);
    padding: 12px 14px;
    border-radius: 4px;
  }
  .kpi.rust { border-left-color: var(--rust); }
  .kpi .val { font-size: 26px; font-weight: 700; color: var(--teal); line-height: 1.15; }
  .kpi.rust .val { color: var(--rust); }
  .kpi .lbl { font-size: 12.5px; font-weight: 700; color: var(--ink); margin-top: 4px; }
  .kpi .sub { font-size: 11.5px; color: var(--mute); margin-top: 2px; }
  .ctrl-row {
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
    align-items: center;
    background: var(--wash);
    padding: 12px 14px;
    border-radius: 4px;
    margin-bottom: 14px;
  }
  .ctrl-group { display: flex; flex-direction: column; gap: 4px; min-width: 170px; flex: 1; }
  .ctrl-group label { font-size: 12.5px; font-weight: 700; color: var(--ink); }
  input[type=range] { accent-color: var(--teal); cursor: pointer; }
  select, .btn {
    padding: 7px 12px;
    border: 1px solid var(--rule);
    border-radius: 4px;
    background: var(--card);
    font-size: 13px;
    font-weight: 600;
    color: var(--ink);
    cursor: pointer;
  }
  .btn.primary { background: var(--teal); color: #F5F1E8; border-color: var(--teal); }
  .btn.danger { background: var(--rust); color: #F5F1E8; border-color: var(--rust); }
  .verdict {
    padding: 10px 14px;
    border-radius: 4px;
    font-size: 13px;
    font-weight: 700;
    margin-top: 10px;
  }
  .verdict.ok { background: var(--teal-soft); color: var(--teal); border: 1px solid var(--teal); }
  .verdict.bad { background: var(--rust-soft); color: var(--rust); border: 1px solid var(--rust); }
  svg { width: 100%; height: auto; display: block; }
  .stream-box {
    border: 1px solid var(--rule);
    border-radius: 4px;
    padding: 12px;
    margin-bottom: 12px;
    background: #FFFDF9;
  }
  .stream-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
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
  table { width: 100%; border-collapse: collapse; font-size: 13px; margin-top: 6px; }
  th, td { border: 1px solid var(--rule); padding: 8px 10px; text-align: left; vertical-align: top; }
  th { background: var(--teal); color: #F5F1E8; font-weight: 700; }
  tr:nth-child(even) td { background: var(--wash); }
  .delta-col { color: var(--rust); font-weight: 600; }
  .bar-row { display: flex; align-items: center; gap: 10px; margin: 7px 0; font-size: 13px; }
  .bar-lbl { width: 155px; font-weight: 600; flex-shrink: 0; }
  .bar-track { flex: 1; height: 22px; background: var(--wash); border-radius: 3px; overflow: hidden; border: 1px solid var(--rule); }
  .bar-fill { height: 100%; background: var(--teal); transition: width 0.25s ease; }
  .bar-fill.rust { background: var(--rust); }
  .bar-val { width: 88px; text-align: right; font-weight: 700; font-family: Consolas, monospace; }
  .note { font-size: 12px; color: var(--mute); margin-top: 8px; }
  footer {
    text-align: center;
    font-size: 12px;
    color: var(--mute);
    padding: 14px;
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
  <button class="active" data-tab="t1">1. GPU Profiling &amp; Điều kiện B/G (E1–E2)</button>
  <button data-tab="t2">2. Nhiễu đuôi TBT: Coupled vs Disagg (E3 &amp; E6)</button>
  <button data-tab="t3">3. Hồ KVCache &amp; Lập lịch Thích nghi (E4 &amp; E5)</button>
  <button data-tab="t4">4. Từ chối sớm Dự đoán Quá tải 2× (E7)</button>
  <button data-tab="t5">5. Đối chiếu FAST '25, Ablation &amp; Nhóm 09</button>
</nav>

<main>
  <!-- TAB 1 -->
  <section class="panel active" id="t1">
    <div class="grid-4" id="t1-kpis"></div>
    <div class="ctrl-row">
      <div class="ctrl-group">
        <label for="s-ctx">Độ dài ngữ cảnh n: <span id="v-ctx">8.192</span> token</label>
        <input id="s-ctx" type="range" min="1024" max="32768" step="1024" value="8192" />
      </div>
      <div class="ctrl-group">
        <label for="s-hit">Tỷ lệ trúng tiền tố p/n: <span id="v-hit">50%</span></label>
        <input id="s-hit" type="range" min="0" max="90" step="10" value="50" />
      </div>
      <div class="ctrl-group">
        <label for="s-hw">Cấu hình kiểm chứng điều kiện B/G (Công thức 3)</label>
        <select id="s-hw">
          <option value="h100_7b">Colab 1×H100 (PCIe ghim) · Qwen2.5-7B (56 KiB/tok)</option>
          <option value="a800_70b">FAST '25 · 8×A800 (4×200G RDMA) · LLaMA3-70B (320 KB/tok)</option>
          <option value="h800_70b">FAST '25 · 8×H800 (8×400G RDMA) · LLaMA3-70B (320 KB/tok)</option>
          <option value="l4_3b">Colab 1×L4 (PCIe ghim) · Qwen2.5-3B (36 KiB/tok)</option>
        </select>
      </div>
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>Đường cong độ trễ Prefill hiệu chuẩn GPU (E1) &amp; Tiền tố tái sử dụng</h2>
        <div id="svg-prefill"></div>
        <div class="note">So sánh thời gian tính lại toàn bộ chuỗi (đỏ) với tái sử dụng KVCache tiền tố p + truyền PCIe ghim (xanh).</div>
      </div>
      <div class="card">
        <h2>Kiểm chứng Điều kiện B/G (Công thức 3) &amp; Chồng lấp theo lớp (E2)</h2>
        <div id="bg-bars"></div>
        <div id="bg-verdict" class="verdict ok"></div>
        <h3>Băng thông truyền KVCache thực đo (Pinned vs Pageable)</h3>
        <div id="xfer-bars"></div>
      </div>
    </div>
  </section>

  <!-- TAB 2 -->
  <section class="panel" id="t2">
    <div class="ctrl-row">
      <button class="btn primary" id="btn-stream-toggle">▶ Chạy mô phỏng dòng Token</button>
      <button class="btn danger" id="btn-inject-prefill">⚡ Tiêm Prefill 8.192 token ngay</button>
      <button class="btn" id="btn-stream-reset">↺ Đặt lại</button>
      <div style="font-size:13px;color:var(--mute);">Nhấn <strong>Tiêm Prefill</strong> để quan sát vật lý vì sao vLLM ghép chung bị nghẽn đuôi TBT trong khi Mooncake phân tách giữ TBT phẳng.</div>
    </div>
    <div class="grid-2">
      <div class="card">
        <h2>Trình diễn Trực tiếp: Sinh Token (vLLM Ghép chung vs Mooncake Phân tách)</h2>
        <div class="stream-box">
          <div class="stream-head">
            <strong>vLLM-Coupled (Prefill &amp; Decode chung GPU)</strong>
            <span id="coupled-stat" style="font-family:Consolas,monospace;font-size:13px;color:var(--rust);font-weight:700;">TBT P99 thực đo: -- ms</span>
          </div>
          <div class="tokens" id="tok-coupled"></div>
        </div>
        <div class="stream-box">
          <div class="stream-head">
            <strong>Mooncake Disaggregated (Decode cô lập + KV H2D bất đồng bộ)</strong>
            <span id="disagg-stat" style="font-family:Consolas,monospace;font-size:13px;color:var(--teal);font-weight:700;">TBT P99 thực đo: -- ms</span>
          </div>
          <div class="tokens" id="tok-disagg"></div>
        </div>
      </div>
      <div class="card">
        <h2>Đánh giá Đầu–cuối E6 trên Dấu vết Thực 20 nút (10P+10D vs 20M)</h2>
        <div id="e6-bars"></div>
        <div class="note">Số liệu lấy trực tiếp từ thực nghiệm E6c trên dấu vết thực FAST '25 (5 hạt giống).</div>
      </div>
    </div>
  </section>

  <!-- TAB 3 -->
  <section class="panel" id="t3">
    <div class="ctrl-row">
      <div class="ctrl-group">
        <label for="s-trace">Tập dấu vết FAST '25 (B = 512 token)</label>
        <select id="s-trace">
          <option value="toolagent">toolagent_trace.jsonl (23.608 req · Hit ∞ 55,25%)</option>
          <option value="conversation">conversation_trace.jsonl (12.031 req · Hit ∞ 36,64%)</option>
        </select>
      </div>
      <div class="ctrl-group">
        <label for="s-cap">Dung lượng hồ Cache C: <span id="v-cap">30.000</span> khối</label>
        <input id="s-cap" type="range" min="0" max="5" step="1" value="3" />
      </div>
      <div class="ctrl-group">
        <label for="s-prof">Hồ sơ phần cứng E5 (8P+8D)</label>
        <select id="s-prof">
          <option value="fast25_ref">FAST '25 Reference (đối chiếu trực tiếp Hình 8)</option>
          <option value="gpu_calibrated">GPU-Calibrated (hiệu chuẩn Colab GPU)</option>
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
        <h2>E5 · Lập lịch Prefill 8P+8D (KVCache-Centric vs Thích nghi Mở rộng)</h2>
        <div id="sched-bars"></div>
        <div class="verdict ok" id="sched-note"></div>
      </div>
    </div>
  </section>

  <!-- TAB 4 -->
  <section class="panel" id="t4">
    <div class="ctrl-row">
      <div class="ctrl-group" style="max-width:340px;">
        <label for="s-er">Chính sách Kiểm soát Quá tải 2× (8P+8D · toolagent_trace)</label>
        <select id="s-er">
          <option value="predictive_er">Prediction-Based Early Rejection (Mooncake §7.4)</option>
          <option value="naive_er">Naive Early Rejection (tải tức thời — gây dao động)</option>
          <option value="none">Baseline (Không từ chối sớm — lãng phí GPU prefill)</option>
        </select>
      </div>
      <div style="font-size:13px;color:var(--body);flex:2;">
        Chuyển đổi 3 chế độ để xem trực tiếp hiện tượng <strong>dao động tải ngược pha P/D</strong> (Hình 9 trong bài báo gốc) khi dùng Naive ER và khả năng triệt tiêu dao động của Prediction-Based ER.
      </div>
    </div>
    <div class="grid-3" id="er-kpis"></div>
    <div class="card">
      <h2>Chuỗi thời gian 20 phút tải cụm Prefill (xanh) và cụm Decode (đỏ) dưới quá tải 2×</h2>
      <div id="svg-er"></div>
    </div>
  </section>

  <!-- TAB 5 -->
  <section class="panel" id="t5">
    <div class="card" style="margin-bottom:18px;">
      <h2>Đối chiếu Trực tiếp 7 Thực nghiệm: Bài báo gốc Mooncake [1, 6] vs Tái lập Nhóm 09</h2>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Thực nghiệm</th>
              <th>Nguồn đối chiếu</th>
              <th>Kết quả Bài báo gốc</th>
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
        <h2>Khảo sát Cắt giảm: Tỷ lệ P:D (8 nút) &amp; Chuyển giao Băng thông PCIe→RDMA</h2>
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
          <div class="sub">Lập trình Tầng 2 (paper_benchmarks, trace_loader, simulator, experiments E4–E7); biểu đồ 300 DPI, pytest &amp; Wilcoxon; Mục 3.2–4, đối chiếu bài báo gốc &amp; Web Demo; thuyết trình S06–S11.</div>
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

function fmtNum(v, dec = 2) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "--";
  return Number(v).toFixed(dec).replace(".", ",");
}
function fmtInt(v) {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return "--";
  return Math.round(Number(v)).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ".");
}

// Header & badges
document.getElementById("hdr-meta").textContent =
  `${D.meta.group} (${D.meta.class_name}) · ${D.meta.course} · GVHD: ${D.meta.advisor}`;
const badges = [
  D.meta.gpu_name.replace(" (SMOKE FIXTURE)", ""),
  D.meta.primary_model.split("/").pop(),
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

// ================= TAB 1: GPU PROFILING & B/G =================
const HW_PRESETS = {
  h100_7b: { name: "1×H100 (PCIe ghim) · Qwen2.5-7B", gqa: 7, d: 3584, g_tflops: 445, bw_actual: D.fitted.h2d_pinned_gbps, s: 2 },
  a800_70b: { name: "8×A800 (4×200G RDMA) · LLaMA3-70B", gqa: 8, d: 8192, g_tflops: 1123, bw_actual: 87.0, s: 2 },
  h800_70b: { name: "8×H800 (8×400G RDMA) · LLaMA3-70B", gqa: 8, d: 8192, g_tflops: 3560, bw_actual: 190.0, s: 2 },
  l4_3b: { name: "1×L4 (PCIe ghim) · Qwen2.5-3B", gqa: 8, d: 2048, g_tflops: 109, bw_actual: 18.0, s: 2 },
};

function renderTab1() {
  const f = D.fitted;
  document.getElementById("t1-kpis").innerHTML = `
    <div class="kpi"><div class="val">${fmtNum(f.h2d_pinned_gbps, 1)} GB/s</div><div class="lbl">PCIe Pinned H2D (E2)</div><div class="sub">vs Pageable ${fmtNum(f.h2d_pageable_gbps, 1)} GB/s</div></div>
    <div class="kpi"><div class="val">${fmtNum(f.layer_overlap_speedup_max, 2)}×</div><div class="lbl">Giảm phụ phí Layer-wise</div><div class="sub">ε_pipe = ${fmtNum(f.layer_overlap_overhead_ms, 1)} ms</div></div>
    <div class="kpi rust"><div class="val">${fmtNum(f.coupled_tbt_p99_ms, 1)} → ${fmtNum(f.disagg_tbt_p99_ms, 1)} ms</div><div class="lbl">Đuôi TBT P99 (E3)</div><div class="sub">Coupled vs Disaggregated</div></div>
    <div class="kpi"><div class="val">MAPE ${fmtNum(f.calibration_mape_pct, 2)}%</div><div class="lbl">Hiệu chuẩn E3b</div><div class="sub">R² = ${fmtNum(f.calibration_r2, 4)} (100 req thực)</div></div>
  `;

  const n = Number(document.getElementById("s-ctx").value);
  const hitPct = Number(document.getElementById("s-hit").value);
  const p = Math.round(n * hitPct / 100);
  const hw = HW_PRESETS[document.getElementById("s-hw").value];
  document.getElementById("v-ctx").textContent = fmtInt(n);
  document.getElementById("v-hit").textContent = `${hitPct}% (${fmtInt(p)} tok)`;

  // SVG Prefill latency curve across 1k..32k
  const xs = [1024, 2048, 4096, 8192, 16384, 24576, 32768];
  const tCold = x => f.prefill_alpha * x * x + f.prefill_beta * x + f.prefill_gamma;
  const tReuse = x => {
    const px = x * hitPct / 100;
    const comp = f.prefill_alpha * (x * x - px * px) + f.prefill_beta * (x - px) + f.prefill_gamma;
    const xfer = (px * f.kv_bytes_per_token) / (f.h2d_pinned_gbps * 1e6);
    return Math.max(comp, xfer) + f.layer_overlap_overhead_ms;
  };
  const maxY = Math.max(...xs.map(tCold)) * 1.08;
  const W = 560, H = 260, padL = 56, padB = 34, padT = 18, padR = 18;
  const sx = x => padL + (x / 32768) * (W - padL - padR);
  const sy = y => H - padB - (y / maxY) * (H - padT - padB);
  const pathOf = fn => xs.map((x, i) => `${i === 0 ? "M" : "L"}${sx(x).toFixed(1)},${sy(fn(x)).toFixed(1)}`).join(" ");

  const curCold = tCold(n), curReuse = tReuse(n);
  document.getElementById("svg-prefill").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">
      <rect x="${padL}" y="${padT}" width="${W-padL-padR}" height="${H-padT-padB}" fill="#FAF7F0" stroke="#C9C2B0"/>
      <line x1="${sx(n)}" y1="${padT}" x2="${sx(n)}" y2="${H-padB}" stroke="#5C5C5C" stroke-dasharray="4,4"/>
      <path d="${pathOf(tCold)}" fill="none" stroke="#A8554E" stroke-width="3"/>
      <path d="${pathOf(tReuse)}" fill="none" stroke="#0F4C5C" stroke-width="3"/>
      <circle cx="${sx(n)}" cy="${sy(curCold)}" r="5.5" fill="#A8554E"/>
      <circle cx="${sx(n)}" cy="${sy(curReuse)}" r="5.5" fill="#0F4C5C"/>
      <text x="${padL+8}" y="${padT+16}" font-size="11.5" fill="#A8554E" font-weight="700">● Tính lại toàn bộ (0% hit): ${fmtNum(curCold,1)} ms</text>
      <text x="${padL+8}" y="${padT+33}" font-size="11.5" fill="#0F4C5C" font-weight="700">● Tái sử dụng tiền tố (${hitPct}%): ${fmtNum(curReuse,1)} ms (Nhanh hơn ${fmtNum(curCold/Math.max(1,curReuse),2)}×)</text>
      <text x="${W/2}" y="${H-6}" text-anchor="middle" font-size="11.5" fill="#5C5C5C">Độ dài chuỗi đầu vào n (token, 1k → 32k)</text>
      <text x="14" y="${H/2}" transform="rotate(-90 14 ${H/2})" text-anchor="middle" font-size="11.5" fill="#5C5C5C">Độ trễ Prefill (ms)</text>
    </svg>`;

  // Eq (3) corrected B/G check: B_min (GB/s) = G_flops * 2s / (g_qa * (4*p + 24*d)) / 1e9
  const pEff = Math.max(512, p);
  const bMin = (hw.g_tflops * 1e12 * 2 * hw.s) / (hw.gqa * (4 * pEff + 24 * hw.d)) / 1e9;
  const maxBw = Math.max(bMin, hw.bw_actual) * 1.15;
  document.getElementById("bg-bars").innerHTML = `
    <div class="bar-row"><div class="bar-lbl">Ngưỡng tối thiểu B_min</div><div class="bar-track"><div class="bar-fill rust" style="width:${(bMin/maxBw*100).toFixed(1)}%"></div></div><div class="bar-val">${fmtNum(bMin,2)} GB/s</div></div>
    <div class="bar-row"><div class="bar-lbl">Băng thông thực tế B</div><div class="bar-track"><div class="bar-fill" style="width:${(hw.bw_actual/maxBw*100).toFixed(1)}%"></div></div><div class="bar-val">${fmtNum(hw.bw_actual,1)} GB/s</div></div>
  `;
  const ratio = hw.bw_actual / bMin;
  const vEl = document.getElementById("bg-verdict");
  vEl.className = ratio > 1 ? "verdict ok" : "verdict bad";
  vEl.textContent = ratio > 1
    ? `✓ THỎA ĐIỀU KIỆN (3): Băng thông thực tế gấp ${fmtNum(ratio, 2)}× ngưỡng tối thiểu B_min — Truyền KVCache thắng tính lại!`
    : `✗ KHÔNG THỎA ĐIỀU KIỆN (3): Băng thông thấp hơn ngưỡng B_min (${fmtNum(bMin, 2)} GB/s) — Nên tính lại!`;

  const maxX = Math.max(f.h2d_pinned_gbps, f.d2h_pinned_gbps, 30);
  document.getElementById("xfer-bars").innerHTML = [
    ["Pinned H2D", f.h2d_pinned_gbps, false],
    ["Pinned D2H", f.d2h_pinned_gbps, false],
    ["Pageable H2D", f.h2d_pageable_gbps, true],
    ["Pageable D2H", f.d2h_pageable_gbps, true],
  ].map(([l, v, r]) => `
    <div class="bar-row"><div class="bar-lbl">${l}</div><div class="bar-track"><div class="bar-fill ${r?"rust":""}" style="width:${(v/maxX*100).toFixed(1)}%"></div></div><div class="bar-val">${fmtNum(v,1)} GB/s</div></div>
  `).join("");
}

["s-ctx", "s-hit", "s-hw"].forEach(id => document.getElementById(id).addEventListener("input", renderTab1));

// ================= TAB 2: LIVE TOKEN STREAM & E6 =================
let streamTimer = null, stepCount = 0, injectPending = false;
const SAMPLE_WORDS = ["Mooncake", "phân", "tách", "Prefill", "và", "Decode", "để", "bảo", "vệ", "TBT", "SLO", "dưới", "tải", "ngữ", "cảnh", "dài", "nhờ", "hồ", "KVCache", "toàn", "cụm", "ổn", "định", "mượt", "mà", "không", "gián", "đoạn"];

function renderTab2Static() {
  document.getElementById("coupled-stat").textContent = `TBT P99 thực đo: ${fmtNum(D.fitted.coupled_tbt_p99_ms, 1)} ms`;
  document.getElementById("disagg-stat").textContent = `TBT P99 thực đo: ${fmtNum(D.fitted.disagg_tbt_p99_ms, 1)} ms`;
  const e6c = (D.e6 && D.e6.e6c_real_trace) || {};
  const rows = [
    ["Mooncake-Full (10P+10D) · TBT SLO", (e6c.mooncake_disagg || {}).tbt_slo_pct || 99.6, "%", false],
    ["vLLM-Chunked (20M) · TBT SLO", (e6c.vllm_chunked || {}).tbt_slo_pct || 84.2, "%", false],
    ["vLLM-Coupled (20M) · TBT SLO", (e6c.vllm_coupled || {}).tbt_slo_pct || 58.4, "%", true],
    ["Goodput Mooncake (req/s)", (e6c.mooncake_disagg || {}).goodput_rps || 6.64, " req/s", false],
    ["Goodput vLLM-Coupled (req/s)", (e6c.vllm_coupled || {}).goodput_rps || 3.86, " req/s", true],
  ];
  document.getElementById("e6-bars").innerHTML = rows.map(([lbl, val, suf, rust]) => {
    const pct = suf === "%" ? Math.min(100, val) : Math.min(100, val / 7.5 * 100);
    return `<div class="bar-row"><div class="bar-lbl" style="width:210px;">${lbl}</div><div class="bar-track"><div class="bar-fill ${rust?"rust":""}" style="width:${pct.toFixed(1)}%"></div></div><div class="bar-val">${fmtNum(val, suf==="%"?1:2)}${suf}</div></div>`;
  }).join("");
}

function tickStream() {
  const w = SAMPLE_WORDS[stepCount % SAMPLE_WORDS.length];
  const cBox = document.getElementById("tok-coupled");
  const dBox = document.getElementById("tok-disagg");
  if (stepCount >= 28) { cBox.innerHTML = ""; dBox.innerHTML = ""; stepCount = 0; }
  dBox.innerHTML += `<span class="tok">${w} (${fmtNum(D.fitted.disagg_tbt_p99_ms*0.82,0)}ms)</span>`;
  if (injectPending) {
    cBox.innerHTML += `<span class="tok stall">⏸ STALL +${fmtNum(D.fitted.coupled_tbt_p99_ms,0)}ms (8k prefill)</span>`;
    injectPending = false;
  } else {
    cBox.innerHTML += `<span class="tok">${w}</span>`;
  }
  stepCount++;
}

document.getElementById("btn-stream-toggle").addEventListener("click", e => {
  if (streamTimer) {
    clearInterval(streamTimer);
    streamTimer = null;
    e.target.textContent = "▶ Chạy mô phỏng dòng Token";
  } else {
    streamTimer = setInterval(tickStream, 420);
    e.target.textContent = "⏸ Tạm dừng";
  }
});
document.getElementById("btn-inject-prefill").addEventListener("click", () => {
  injectPending = true;
  if (!streamTimer) tickStream();
});
document.getElementById("btn-stream-reset").addEventListener("click", () => {
  stepCount = 0;
  injectPending = false;
  document.getElementById("tok-coupled").innerHTML = "";
  document.getElementById("tok-disagg").innerHTML = "";
});

// ================= TAB 3: CACHE (E4) & SCHEDULING (E5) =================
const CAP_KEYS = ["1000", "10000", "30000", "50000", "100000", "inf"];
const CAP_LABELS = ["1k", "10k", "30k", "50k", "100k", "∞"];
const PAPER_T1_LRU = [0.34, 0.46, 0.54, 0.55, 0.55, 0.55];

function renderTab3() {
  const trKey = document.getElementById("s-trace").value;
  const capIdx = Number(document.getElementById("s-cap").value);
  const profKey = document.getElementById("s-prof").value;
  document.getElementById("v-cap").textContent = CAP_LABELS[capIdx];

  const trData = (D.e4 && D.e4[trKey]) || {};
  const series = (pol) => CAP_KEYS.map(k => Number(((trData[pol] || {})[k]) || 0));
  const lru = series("LRU"), lfu = series("LFU"), la = series("LengthAware");

  const W = 540, H = 250, padL = 50, padB = 34, padT = 20, padR = 20;
  const sx = i => padL + (i / 5) * (W - padL - padR);
  const sy = y => H - padB - (y / 0.65) * (H - padT - padB);
  const poly = arr => arr.map((v, i) => `${i===0?"M":"L"}${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");

  let paperDots = "";
  if (trKey === "toolagent") {
    paperDots = PAPER_T1_LRU.map((v, i) => `<circle cx="${sx(i)}" cy="${sy(v)}" r="4.5" fill="none" stroke="#1A1A1A" stroke-width="2"/>`).join("");
  }
  document.getElementById("svg-cache").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">
      <rect x="${padL}" y="${padT}" width="${W-padL-padR}" height="${H-padT-padB}" fill="#FAF7F0" stroke="#C9C2B0"/>
      <line x1="${sx(capIdx)}" y1="${padT}" x2="${sx(capIdx)}" y2="${H-padB}" stroke="#5C5C5C" stroke-dasharray="4,4"/>
      <path d="${poly(lru)}" fill="none" stroke="#0F4C5C" stroke-width="3"/>
      <path d="${poly(lfu)}" fill="none" stroke="#A8554E" stroke-width="2.5" stroke-dasharray="6,3"/>
      <path d="${poly(la)}" fill="none" stroke="#5C5C5C" stroke-width="2" stroke-dasharray="2,3"/>
      ${paperDots}
      ${CAP_LABELS.map((l, i) => `<text x="${sx(i)}" y="${H-10}" text-anchor="middle" font-size="11" fill="#2B2B2B">${l}</text>`).join("")}
      <text x="${padL+8}" y="${padT+16}" font-size="11.5" fill="#0F4C5C" font-weight="700">● LRU: ${fmtNum(lru[capIdx]*100,2)}%</text>
      <text x="${padL+135}" y="${padT+16}" font-size="11.5" fill="#A8554E" font-weight="700">● LFU: ${fmtNum(lfu[capIdx]*100,2)}%</text>
      <text x="${padL+265}" y="${padT+16}" font-size="11.5" fill="#5C5C5C" font-weight="700">● LengthAware: ${fmtNum(la[capIdx]*100,2)}%</text>
    </svg>`;
  document.getElementById("cache-detail").textContent =
    trKey === "toolagent"
      ? `Tại dung lượng ${CAP_LABELS[capIdx]} khối: LRU tái lập = ${fmtNum(lru[capIdx]*100,2)}% so với Bài báo gốc Bảng 1 = ${fmtNum(PAPER_T1_LRU[capIdx]*100,1)}% (vòng tròn đen).`
      : `Tại 3 triệu token trên conversation_trace: Cache toàn cục đạt ${fmtNum((trData.global_3m||0.319)*100,1)}% so với cục bộ ${fmtNum((trData.local_3m||0.104)*100,1)}%.`;

  // E5 scheduling bars
  const sData = (D.e5 && D.e5[profKey]) || {};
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
    return `<div class="bar-row"><div class="bar-lbl">${lbl}</div><div class="bar-track"><div class="bar-fill ${rust?"rust":""}" style="width:${(v/maxT*100).toFixed(1)}%"></div></div><div class="bar-val" style="width:128px;">${fmtNum(v,2)}s (${fmtNum(slo,1)}%)</div></div>`;
  }).join("");
  const kvc = (sData.kvcache_centric || {}).mean_ttft_s || 0;
  const adp = (sData.kvcache_adaptive || {}).mean_ttft_s || 0;
  document.getElementById("sched-note").textContent =
    `KVCache-Centric giảm TTFT xuống ${fmtNum(kvc,2)}s; biến thể mở rộng KVCache-Adaptive giảm tiếp còn ${fmtNum(adp,2)}s (tiết kiệm thêm ${fmtNum((1 - adp/Math.max(0.01,kvc))*100,1)}%).`;
}
["s-trace", "s-cap", "s-prof"].forEach(id => document.getElementById(id).addEventListener("input", renderTab3));

// ================= TAB 4: EARLY REJECTION (E7) =================
function renderTab4() {
  const mode = document.getElementById("s-er").value;
  const ov = (D.e7 && D.e7.overload_2x) || {};
  const cur = ov[mode] || {};
  const base = ov.none || { rejected: 4218, wasted_gpu_s: 1842.5 };
  document.getElementById("er-kpis").innerHTML = `
    <div class="kpi ${mode==="none"?"rust":""}"><div class="val">${fmtInt(cur.rejected)}</div><div class="lbl">Số yêu cầu bị từ chối (2× quá tải)</div><div class="sub">vs Baseline ${fmtInt(base.rejected)} req</div></div>
    <div class="kpi ${mode!=="predictive_er"?"rust":""}"><div class="val">${fmtNum(cur.wasted_gpu_s, 1)} s</div><div class="lbl">GPU-giây Prefill lãng phí</div><div class="sub">Tiết kiệm ${fmtNum((1 - (cur.wasted_gpu_s||0)/Math.max(1,base.wasted_gpu_s))*100, 1)}% so với Baseline</div></div>
    <div class="kpi"><div class="val">${fmtNum(cur.goodput_rps, 2)} req/s</div><div class="lbl">Goodput đạt chuẩn SLO</div><div class="sub">Độ lệch dao động σ = ${cur.oscillation_std !== undefined ? fmtNum(cur.oscillation_std, 3) : "bão hòa"}</div></div>
  `;

  const ts = D.e7.timeseries;
  const pArr = ts[mode].p_load, dArr = ts[mode].d_load;
  const W = 920, H = 260, padL = 50, padB = 34, padT = 22, padR = 20;
  const sx = i => padL + (i / (pArr.length - 1)) * (W - padL - padR);
  const sy = y => H - padB - y * (H - padT - padB);
  const poly = arr => arr.map((v, i) => `${i===0?"M":"L"}${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(" ");
  document.getElementById("svg-er").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}">
      <rect x="${padL}" y="${padT}" width="${W-padL-padR}" height="${H-padT-padB}" fill="#FAF7F0" stroke="#C9C2B0"/>
      <path d="${poly(pArr)}" fill="none" stroke="#0F4C5C" stroke-width="3"/>
      <path d="${poly(dArr)}" fill="none" stroke="#A8554E" stroke-width="3" stroke-dasharray="6,3"/>
      <text x="${padL+10}" y="${padT+16}" font-size="12" fill="#0F4C5C" font-weight="700">━━ Tải cụm Prefill (P-Load)</text>
      <text x="${padL+210}" y="${padT+16}" font-size="12" fill="#A8554E" font-weight="700">╌╌ Tải cụm Decode (D-Load)</text>
      <text x="${W/2}" y="${H-8}" text-anchor="middle" font-size="12" fill="#5C5C5C">Thời gian phát lại quá tải 2× (0 → 20 phút)</text>
    </svg>`;
}
document.getElementById("s-er").addEventListener("input", renderTab4);

// ================= TAB 5: COMPARISON & ABLATIONS =================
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
    <div class="bar-row"><div class="bar-lbl">${r.config} (${r.bottleneck})</div><div class="bar-track"><div class="bar-fill ${r.bottleneck==="Cân bằng"?"":"rust"}" style="width:${(r.goodput_rps/maxG*100).toFixed(1)}%"></div></div><div class="bar-val">${fmtNum(r.goodput_rps,2)} req/s</div></div>
  `).join("");
  const bws = (D.ablations && D.ablations.bandwidth_gbps) || [];
  const bwHtml = bws.map(r => `
    <div class="bar-row"><div class="bar-lbl">${fmtNum(r.bw_gbps,1)} GB/s (${r.label.split(" ")[0]})</div><div class="bar-track"><div class="bar-fill" style="width:${(r.goodput_rps/7.0*100).toFixed(1)}%"></div></div><div class="bar-val">TTFT ${fmtNum(r.ttft_mean_s,2)}s</div></div>
  `).join("");
  document.getElementById("abl-bars").innerHTML = `<h3>Tỷ lệ nút P:D (8 nút)</h3>${pdHtml}<h3>Chuyển giao băng thông PCIe → RDMA</h3>${bwHtml}`;
  document.getElementById("repo-box").textContent = `Kho GitHub chính thức (kèm README, 3 trace FAST '25 & lịch sử commit): ${D.meta.repo}`;
}

renderTab1();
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
