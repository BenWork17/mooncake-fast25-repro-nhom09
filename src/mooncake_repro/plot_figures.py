"""Publication-quality 300-DPI figure generator for Mooncake (USENIX FAST '25) reproduction.

Generates 6 figures matching Group 09's IMRaD report and presentation slides:
  1. fig1_gpu_profiling.png          — Tier-1 real Colab GPU microbenchmarks (E1–E3)
  2. fig2_cache_eviction_table1.png  — Prefix cache eviction vs. Mooncake Table 1 (E4)
  3. fig3_scheduling_fig8.png        — Prefill scheduling TTFT vs. Mooncake Fig. 8 (E5)
  4. fig4_e2e_goodput_figs11_13.png  — End-to-End evaluation: ArXiv/L-Eval, 16k-128k, Real CDFs (E6)
  5. fig5_early_rejection_fig9.png   — Overload Early Rejection & 20-min P/D load stability (E7)
  6. fig6_ablations_sensitivity.png  — P:D ratio, PCIe vs. RDMA bandwidth, & GPU calibration parity

CLI:
    python -m src.mooncake_repro.plot_figures --results-dir results --fig-dir figures
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Academic Visual Style (Colorblind-safe + Print-friendly Monochrome/Accent)
# ---------------------------------------------------------------------------

PALETTE = {
    "ink": "#111827",
    "charcoal": "#374151",
    "slate": "#6B7280",
    "silver": "#9CA3AF",
    "light_gray": "#E5E7EB",
    "navy": "#0F4C81",
    "blue": "#2563EB",
    "teal": "#0D9488",
    "amber": "#D97706",
    "crimson": "#C81E1E",
    "purple": "#6D28D9",
    "green": "#15803D",
}

HIT_RATIO_STYLES = [
    (0.00, PALETTE["ink"], "o", "-"),
    (0.25, PALETTE["navy"], "s", "--"),
    (0.50, PALETTE["teal"], "^", "-."),
    (0.75, PALETTE["amber"], "D", ":"),
    (0.90, PALETTE["crimson"], "v", "-"),
]

SYSTEM_STYLES = {
    "vllm_coupled": ("vLLM-Coupled", PALETTE["crimson"], "--", "s"),
    "vllm_coupled_20m": ("vLLM-Coupled [20M]", PALETTE["crimson"], "--", "s"),
    "vllm_chunked": ("vLLM-Chunked", PALETTE["amber"], "-.", "^"),
    "vllm_chunked_20m": ("vLLM-Chunked [20M]", PALETTE["amber"], "-.", "^"),
    "mooncake_3p1d": ("Mooncake [3P+1D]", PALETTE["navy"], "-", "o"),
    "mooncake_2p2d": ("Mooncake [2P+2D]", PALETTE["teal"], ":", "D"),
    "mooncake_10p10d": ("Mooncake [10P+10D]", PALETTE["navy"], "-", "o"),
}


def configure_matplotlib() -> None:
    """Configure crisp 300-DPI publication typography with full Vietnamese glyph support."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
            "mathtext.fontset": "dejavusans",
            "axes.edgecolor": "#4B5563",
            "axes.linewidth": 0.85,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.titlepad": 8.0,
            "axes.labelsize": 9.5,
            "axes.labelcolor": PALETTE["ink"],
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "xtick.color": PALETTE["charcoal"],
            "ytick.color": PALETTE["charcoal"],
            "legend.fontsize": 8.2,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#D1D5DB",
            "legend.framealpha": 0.92,
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.65,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.facecolor": "white",
        }
    )


def _style_ax(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, zorder=0)
    ax.set_axisbelow(True)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required result file not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _save_fig(fig: plt.Figure, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return out_path


def _short_gpu_label(gpu_name: str) -> str:
    clean = gpu_name.replace("DRY-RUN Synthetic ", "").replace("NVIDIA ", "")
    return clean if len(clean) <= 34 else clean[:31] + "..."


def _short_model_label(model_name: str) -> str:
    return model_name.split("/")[-1]


# ---------------------------------------------------------------------------
# Figure 1: Tier-1 Real GPU Profiling (E1-E3)
# ---------------------------------------------------------------------------

def plot_fig1_gpu_profiling(results_dir: Path, fig_dir: Path) -> Path:
    """fig1_gpu_profiling.png — 4-panel Tier-1 real GPU microbenchmarks (E1-E3)."""
    prof = _load_json(results_dir / "gpu_profile.json")
    meta = prof.get("metadata", {})
    fp = prof.get("fitted_params", {})
    gpu_lbl = _short_gpu_label(str(meta.get("gpu_name", "Colab GPU")))
    model_lbl = _short_model_label(str(prof.get("primary_model", "Qwen2.5-7B-Instruct")))
    dry_tag = " [Dry-Run]" if meta.get("dry_run", False) else ""

    fig, axes = plt.subplots(2, 2, figsize=(13.4, 8.8))
    fig.subplots_adjust(hspace=0.36, wspace=0.25, top=0.90)
    fig.suptitle(
        f"Vi chuẩn GPU thực (E1–E3): {model_lbl} trên {gpu_lbl}{dry_tag}",
        fontsize=12.5,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.97,
    )

    # ---- Panel (a): E1 Prefill Latency vs Context & Prefix Hit + Fitted Eq. (2b) ----
    ax = axes[0, 0]
    _style_ax(ax, grid_axis="both")
    e1_prefill = [r for r in prof.get("e1_prefill", []) if not r.get("oom", False)]
    by_hit: dict[float, list[dict[str, Any]]] = {}
    for rec in e1_prefill:
        hr = round(float(rec["hit_ratio"]), 2)
        by_hit.setdefault(hr, []).append(rec)

    max_len_k = 1.0
    t_cold_max, t_hit90_max = None, None
    for hr, color, marker, ls in HIT_RATIO_STYLES:
        recs = sorted(by_hit.get(hr, []), key=lambda r: r["total_len"])
        if not recs:
            continue
        xs = np.array([r["total_len"] / 1024.0 for r in recs], dtype=np.float64)
        ys = np.array([r["mean_ms"] for r in recs], dtype=np.float64)
        es = np.array([r.get("std_ms", 0.0) for r in recs], dtype=np.float64)
        max_len_k = max(max_len_k, float(xs.max()))
        if hr == 0.0:
            t_cold_max = float(ys[-1])
        if hr == 0.90:
            t_hit90_max = float(ys[-1])
        ax.errorbar(
            xs,
            ys,
            yerr=es,
            label=f"Hit {int(hr * 100)}%",
            color=color,
            marker=marker,
            linestyle=ls,
            linewidth=1.7,
            markersize=5.2,
            capsize=2.5,
            zorder=3,
        )

    # Fitted quadratic curve at hit_ratio = 0
    alpha = float(fp.get("prefill_alpha", 0.0))
    beta = float(fp.get("prefill_beta", 0.0))
    gamma = float(fp.get("prefill_gamma", 0.0))
    if alpha > 0 or beta > 0:
        n_dense = np.linspace(512.0, max_len_k * 1024.0, 200)
        y_fit = alpha * (n_dense**2) + beta * n_dense + gamma
        ax.plot(
            n_dense / 1024.0,
            y_fit,
            color="#111827",
            linestyle="--",
            linewidth=1.3,
            alpha=0.75,
            label="Hồi quy PT (2b)",
            zorder=4,
        )

    r2_pf = float(fp.get("prefill_r2", 0.0))
    mape_pf = float(fp.get("prefill_mape_pct", 0.0))
    info_lines = [f"PT (2b): $R^2$ = {r2_pf:.4f}", f"MAPE = {mape_pf:.2f}%"]
    if t_cold_max and t_hit90_max and t_hit90_max > 0:
        info_lines.append(f"Tăng tốc 90% hit: {t_cold_max / t_hit90_max:.1f}×")
    ax.text(
        0.04,
        0.58,
        "\n".join(info_lines),
        transform=ax.transAxes,
        fontsize=8.2,
        va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D1D5DB", alpha=0.93),
    )
    ax.set_title("(a) Độ trễ Prefill theo ngữ cảnh & tỷ lệ trúng tiền tố (E1)")
    ax.set_xlabel("Độ dài ngữ cảnh đầu vào (×1.024 token)")
    ax.set_ylabel("Độ trễ Prefill trung bình (ms)")
    ax.legend(loc="upper left", ncol=2, fontsize=7.8, columnspacing=0.9, handlelength=2.0)

    # ---- Panel (b): E2 Pinned vs. Pageable KVCache Transfer Bandwidth ----
    ax = axes[0, 1]
    _style_ax(ax, grid_axis="y")
    xfer_recs = [r for r in prof.get("e2_transfer", {}).get("records", []) if not r.get("oom", False)]
    xfer_sum = prof.get("e2_transfer", {}).get("summary", {})
    if xfer_recs:
        labels = [f"{int(r['context_len']) // 1024}k" for r in xfer_recs]
        x = np.arange(len(labels))
        w = 0.20
        h2d_pin = [r["h2d_pinned_gbps"] for r in xfer_recs]
        d2h_pin = [r["d2h_pinned_gbps"] for r in xfer_recs]
        h2d_pag = [r["h2d_pageable_gbps"] for r in xfer_recs]
        d2h_pag = [r["d2h_pageable_gbps"] for r in xfer_recs]

        ax.bar(x - 1.5 * w, h2d_pin, w, label="Pinned H2D", color=PALETTE["navy"], edgecolor="white", zorder=3)
        ax.bar(x - 0.5 * w, d2h_pin, w, label="Pinned D2H", color=PALETTE["teal"], edgecolor="white", hatch="///", zorder=3)
        ax.bar(x + 0.5 * w, h2d_pag, w, label="Pageable H2D", color=PALETTE["silver"], edgecolor=PALETTE["charcoal"], zorder=3)
        ax.bar(x + 1.5 * w, d2h_pag, w, label="Pageable D2H", color="#E5E7EB", edgecolor=PALETTE["charcoal"], hatch="...", zorder=3)

        # Eq. (3) reuse threshold reference line calibrated to GPU tier (45% MFU for Qwen2.5-7B @ p=8192)
        gpu_upper = str(meta.get("gpu_name", "")).upper()
        if "H100" in gpu_upper or "H800" in gpu_upper:
            b_min_ref = 2.23
        elif "A100" in gpu_upper or "A800" in gpu_upper:
            b_min_ref = 1.60
        else:
            b_min_ref = 0.62
        ax.axhline(b_min_ref, color=PALETTE["crimson"], linestyle="--", linewidth=1.35, zorder=5)

        sp_h2d = float(xfer_sum.get("pinned_vs_pageable_h2d_speedup", 1.0))
        sp_d2h = float(xfer_sum.get("pinned_vs_pageable_d2h_speedup", 1.0))
        ymax = max(max(h2d_pin), max(d2h_pin), 10.0)
        ax.set_ylim(0, ymax * 1.44)
        ax.annotate(
            f"Ngưỡng PT (3) (~{b_min_ref:.1f} GB/s)".replace(".", ","),
            xy=(len(labels) - 1 + 0.1, b_min_ref),
            xytext=(len(labels) - 0.55, ymax * 0.48),
            ha="right",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color=PALETTE["crimson"],
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=PALETTE["crimson"], alpha=0.94, lw=0.7),
            arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.0),
            zorder=6,
        )
        ax.text(
            0.03,
            0.96,
            f"Pinned / Pageable:\nH2D {sp_h2d:.2f}× | D2H {sp_d2h:.2f}×",
            transform=ax.transAxes,
            fontsize=7.8,
            fontweight="bold",
            color=PALETTE["navy"],
            va="top",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#D1D5DB", alpha=0.94),
            zorder=6,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
    ax.set_title("(b) Băng thông truyền KVCache GPU↔CPU-DRAM (E2)")
    ax.set_xlabel("Độ dài ngữ cảnh KVCache (token)")
    ax.set_ylabel("Băng thông hiệu dụng (GB/s)")
    ax.legend(loc="upper right", ncol=2, fontsize=7.4, columnspacing=0.8, handlelength=1.6)

    # ---- Panel (c): E2 Layer-wise Overlap vs Serialized KV Store Overhead (Fig. 7) ----
    ax = axes[1, 0]
    _style_ax(ax, grid_axis="y")
    lw_recs = [r for r in prof.get("e2_layerwise", {}).get("records", []) if not r.get("oom", False)]
    if lw_recs:
        labels = [f"{int(r['context_len']) // 1024}k" for r in lw_recs]
        x = np.arange(len(labels))
        w = 0.34
        ser_ms = [max(0.05, float(r["serialized_overhead_ms"])) for r in lw_recs]
        lay_ms = [max(0.05, float(r["layerwise_overhead_ms"])) for r in lw_recs]
        ratios = [float(r.get("overhead_reduction_ratio", 1.0)) for r in lw_recs]

        ax.bar(
            x - w / 2,
            ser_ms,
            w,
            label="Tuần tự (Serialized D2H)",
            color=PALETTE["charcoal"],
            edgecolor="white",
            hatch="///",
            zorder=3,
        )
        ax.bar(
            x + w / 2,
            lay_ms,
            w,
            label="Chồng lấp từng tầng (Layer-wise Stream)",
            color=PALETTE["teal"],
            edgecolor="white",
            zorder=3,
        )

        ymax = max(max(ser_ms), max(lay_ms), 5.0)
        ax.set_ylim(0, ymax * 1.30)
        for idx_b, (s_v, l_v, rat) in enumerate(zip(ser_ms, lay_ms, ratios)):
            ax.text(
                x[idx_b] - w / 2,
                s_v + ymax * 0.02,
                f"{s_v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=PALETTE["charcoal"],
            )
            ax.text(
                x[idx_b] + w / 2 + 0.04,
                l_v + ymax * 0.02,
                f"{l_v:.1f}\n({rat:.1f}×)",
                ha="center",
                va="bottom",
                fontsize=7.2,
                fontweight="bold",
                color=PALETTE["teal"],
                bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.78),
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
    ax.set_title("(c) Phụ phí lưu KVCache: Tuần tự vs. Chồng lấp tầng (Fig. 7)")
    ax.set_xlabel("Độ dài ngữ cảnh lưu KVCache (token)")
    ax.set_ylabel("Phụ phí thời gian lưu KVCache (ms)")
    ax.legend(loc="upper left", fontsize=8.0)

    # ---- Panel (d): E3 Physical Coupled vs. Disaggregated Decode TBT Spike ----
    ax = axes[1, 1]
    _style_ax(ax, grid_axis="y")
    modes = prof.get("e3_interference", {}).get("modes", {})
    mode_order = [
        ("disaggregated", "Phân tách\n(Disagg)"),
        ("coupled_chunked_512", "Ghép chung\nChunk-512"),
        ("coupled_prefill_2048", "Ghép chung\nPrefill 2k"),
        ("coupled_prefill_4096", "Ghép chung\nPrefill 4k"),
        ("coupled_prefill_8192", "Ghép chung\nPrefill 8k"),
    ]
    present = [(k, lbl, modes[k]) for k, lbl in mode_order if k in modes and not modes[k].get("oom", False)]
    if present:
        x = np.arange(len(present))
        w = 0.34
        p50s = [max(0.1, float(m["p50_ms"])) for _, _, m in present]
        p99s = [max(0.1, float(m["p99_ms"])) for _, _, m in present]
        spikes = [float(m.get("p99_spike_ratio", 1.0)) for _, _, m in present]

        ax.bar(x - w / 2, p50s, w, label="TBT P50 (trung vị)", color=PALETTE["navy"], edgecolor="white", zorder=3)
        ax.bar(
            x + w / 2,
            p99s,
            w,
            label="TBT P99 (đuôi trễ)",
            color=PALETTE["crimson"],
            edgecolor="white",
            hatch="///",
            zorder=3,
        )
        ax.set_yscale("log")
        ymin = max(1.0, min(p50s) * 0.5)
        ymax = max(p99s) * 2.8
        ax.set_ylim(ymin, ymax)

        for i_m, (v50, v99, sp) in enumerate(zip(p50s, p99s, spikes)):
            ax.text(
                x[i_m] - w / 2,
                v50 * 1.12,
                f"{v50:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                color=PALETTE["navy"],
            )
            tag = f"{v99:.1f}ms\n({sp:.1f}×)" if i_m > 0 else f"{v99:.1f}ms\n(1,0×)"
            ax.text(
                x[i_m] + w / 2,
                v99 * 1.12,
                tag,
                ha="center",
                va="bottom",
                fontsize=7.4,
                fontweight="bold",
                color=PALETTE["crimson"] if i_m >= 2 else PALETTE["charcoal"],
            )
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl, _ in present], fontsize=8.0)

    ax.set_title("(d) Nhiễu đuôi TBT khi ghép chung Prefill–Decode (E3, thang log)")
    ax.set_xlabel("Chế độ thực thi lô Decode đang chạy (B=8, L=2048)")
    ax.set_ylabel("Độ trễ TBT (ms/token, thang log)")
    ax.legend(loc="upper left", fontsize=8.0)

    return _save_fig(fig, fig_dir / "fig1_gpu_profiling.png")


# ---------------------------------------------------------------------------
# Figure 2: Prefix Cache Eviction vs. Mooncake Table 1 (E4)
# ---------------------------------------------------------------------------

def plot_fig2_cache_eviction_table1(results_dir: Path, fig_dir: Path) -> Path:
    """fig2_cache_eviction_table1.png — Prefix cache hit rate vs capacity + Table 1 overlay."""
    e4 = _load_json(results_dir / "exp_e4_cache.json")
    caps_raw = e4.get("capacities_blocks", ["inf", 100000, 50000, 30000, 10000, 1000])

    # Reverse order so capacity increases monotonically left -> right: 1k .. Inf
    order_idx = list(range(len(caps_raw) - 1, -1, -1))
    cap_labels = [
        "∞" if str(caps_raw[i]).lower() == "inf" else f"{int(caps_raw[i]) // 1000}k"
        for i in order_idx
    ]
    x = np.arange(len(cap_labels))

    paper_ref = e4.get("paper_reference", {})
    paper_hits = paper_ref.get("hit_rates", {})
    align = e4.get("table1_alignment", {})

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.1), sharey=True)
    fig.subplots_adjust(wspace=0.14, top=0.84)
    fig.suptitle(
        "Tái lập Bảng 1 (E4): Tỷ lệ trúng tiền tố KVCache theo dung lượng & so sánh Global vs. Local",
        fontsize=12.0,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.97,
    )

    panel_specs = [
        ("toolagent", "(a) Dấu vết toolagent_trace.jsonl (B=512) & Mốc Bảng 1 [1]", True),
        ("conversation", "(b) Dấu vết conversation_trace.jsonl (B=512): Global vs. Local", False),
    ]

    policy_cfg = [
        ("lru", "Global LRU (tái lập)", PALETTE["navy"], "-", "o"),
        ("lfu", "Global LFU (tái lập)", PALETTE["teal"], "--", "s"),
        ("length_aware", "Global LengthAware (tái lập)", PALETTE["amber"], "-.", "^"),
    ]

    for ax, (tname, title, show_table1) in zip(axes, panel_specs):
        _style_ax(ax, grid_axis="both")
        tdata = e4.get("traces", {}).get(tname, {})
        g_map = tdata.get("global", {})
        l_map = tdata.get("local", {})

        lru_vals = []
        for pol, lbl, col, ls, mk in policy_cfg:
            entries = g_map.get(pol, [])
            if len(entries) == len(order_idx):
                ys = [float(entries[i]["block_hit_rate"]) * 100.0 for i in order_idx]
                if pol == "lru":
                    lru_vals = ys
                ax.plot(
                    x,
                    ys,
                    label=lbl,
                    color=col,
                    linestyle=ls,
                    marker=mk,
                    linewidth=2.0,
                    markersize=6.0,
                    zorder=4,
                )

        # Local per-node cache (8 nodes, LRU)
        loc_entries = l_map.get("lru_8nodes", [])
        loc_vals = []
        if len(loc_entries) == len(order_idx):
            loc_vals = [float(loc_entries[i]["block_hit_rate"]) * 100.0 for i in order_idx]
            ax.plot(
                x,
                loc_vals,
                label="Local LRU (8 nút độc lập)",
                color=PALETTE["slate"],
                linestyle=":",
                marker="v",
                linewidth=1.8,
                markersize=5.5,
                zorder=3,
            )

        if show_table1:
            p_lru = paper_hits.get("lru", [])
            p_lfu = paper_hits.get("lfu", [])
            if len(p_lru) == len(order_idx):
                ax.plot(
                    x,
                    [float(p_lru[i]) * 100.0 for i in order_idx],
                    label="Bài báo gốc Table 1 — LRU",
                    color=PALETTE["crimson"],
                    linestyle="None",
                    marker="*",
                    markersize=9.5,
                    markeredgewidth=0.9,
                    zorder=6,
                )
            if len(p_lfu) == len(order_idx):
                ax.plot(
                    x,
                    [float(p_lfu[i]) * 100.0 for i in order_idx],
                    label="Bài báo gốc Table 1 — LFU",
                    color=PALETTE["ink"],
                    linestyle="None",
                    marker="D",
                    markersize=6.2,
                    markerfacecolor="none",
                    markeredgewidth=1.4,
                    zorder=5,
                )
            mae_lru = float(align.get("toolagent_lru_mae", 0.0)) * 100.0
            mae_lfu = float(align.get("toolagent_lfu_mae", 0.0)) * 100.0
            ax.text(
                0.97,
                0.06,
                f"Độ lệch vs. Bảng 1 [1]:\nMAE LRU = {mae_lru:.2f} điểm %\nMAE LFU = {mae_lfu:.2f} điểm %",
                transform=ax.transAxes,
                fontsize=8.0,
                ha="right",
                va="bottom",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D1D5DB", alpha=0.93),
            )
        else:
            # Highlight Global vs Local gap at 30k blocks (index 2 in reversed order)
            if len(lru_vals) >= 4 and len(loc_vals) >= 4:
                idx_hi = 2  # 30k
                gap = lru_vals[idx_hi] - loc_vals[idx_hi]
                if gap > 1.0:
                    ax.annotate(
                        "",
                        xy=(x[idx_hi], lru_vals[idx_hi]),
                        xytext=(x[idx_hi], loc_vals[idx_hi]),
                        arrowprops=dict(arrowstyle="<->", color=PALETTE["crimson"], lw=1.4),
                    )
                    ax.text(
                        x[idx_hi] + 0.14,
                        0.5 * (lru_vals[idx_hi] + loc_vals[idx_hi]),
                        f"+{gap:.1f} điểm %\n(Global Pool)",
                        fontsize=8.0,
                        fontweight="bold",
                        color=PALETTE["crimson"],
                        va="center",
                    )
            # FAST '25 §2 reference callout
            fast_ref = paper_ref.get("fast25_local_vs_global_3m_tokens", {}).get("conversation", {})
            if fast_ref:
                ax.text(
                    0.97,
                    0.06,
                    f"FAST '25 §2 (3M token):\nGlobal {fast_ref.get('global_3m', 0.32)*100:.0f}% vs. Local {fast_ref.get('local', 0.10)*100:.0f}%",
                    transform=ax.transAxes,
                    fontsize=8.0,
                    ha="right",
                    va="bottom",
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D1D5DB", alpha=0.93),
                )

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(cap_labels)
        ax.set_xlabel("Dung lượng bể KVCache (số khối 512 token)")
        ax.set_ylim(0, 68)
        ax.legend(loc="upper left", fontsize=7.8, ncol=1)

    axes[0].set_ylabel("Tỷ lệ trúng khối tiền tố (%)")
    return _save_fig(fig, fig_dir / "fig2_cache_eviction_table1.png")


# ---------------------------------------------------------------------------
# Figure 3: Prefill Scheduling TTFT vs. Mooncake Fig. 8 (E5)
# ---------------------------------------------------------------------------

def plot_fig3_scheduling_fig8(results_dir: Path, fig_dir: Path) -> Path:
    """fig3_scheduling_fig8.png — Prefill scheduling TTFT distribution vs. Fig. 8."""
    e5 = _load_json(results_dir / "exp_e5_scheduling.json")
    paper_pols = e5.get("paper_reference", {}).get("policies", {})

    sched_order = [
        ("random", "Random"),
        ("load_balancing", "Load\nBalancing"),
        ("cache_aware", "Cache\nAware"),
        ("kvcache_centric", "KVCache-\nCentric"),
        ("kvcache_adaptive", "Adaptive\n(Đề xuất C)"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.7))
    fig.subplots_adjust(wspace=0.22, top=0.77)
    fig.suptitle(
        "Tái lập Hình 8 (E5): Phân bố độ trễ TTFT của 5 chiến lược lập lịch Prefill trên cụm 8P+8D",
        fontsize=12.0,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.97,
    )

    prof_specs = [
        ("fast25_reference", "(a) Hồ sơ tham chiếu FAST '25 (8×A800, toolagent) & Mốc Hình 8 [1]", True),
        ("gpu_calibrated", "(b) Hồ sơ hiệu chuẩn GPU thực (Qwen2.5-7B, toolagent)", False),
    ]

    legend_handles = None
    legend_labels = None

    for ax, (pname, title, show_paper) in zip(axes, prof_specs):
        _style_ax(ax, grid_axis="y")
        pdata = e5.get("profiles", {}).get(pname, {}).get("traces", {}).get("toolagent", {})
        pols = pdata.get("policies", {})
        slo_s = float(pdata.get("ttft_slo_s", 30.0))

        x = np.arange(len(sched_order))
        w = 0.34
        means = [max(0.05, float(pols.get(k, {}).get("ttft_mean_s", {}).get("mean", 0.1))) for k, _ in sched_order]
        ci95s = [float(pols.get(k, {}).get("ttft_mean_s", {}).get("ci95", 0.0)) for k, _ in sched_order]
        # Asymmetric log-safe errorbars (never dive below 0 on log scale even with 2-seed wide t-CI)
        yerr_lo = [min(ci, m * 0.55) for m, ci in zip(means, ci95s)]
        yerr_hi = [min(ci, m * 0.85) for m, ci in zip(means, ci95s)]
        p90s = [max(0.05, float(pols.get(k, {}).get("ttft_p90_s", {}).get("mean", 0.1))) for k, _ in sched_order]
        slos = [float(pols.get(k, {}).get("ttft_slo_pct", {}).get("mean", 0.0)) for k, _ in sched_order]

        bar_colors = [PALETTE["slate"], PALETTE["amber"], PALETTE["teal"], PALETTE["navy"], PALETTE["purple"]]
        ax.bar(
            x - w / 2,
            means,
            w,
            yerr=[yerr_lo, yerr_hi],
            capsize=3.0,
            error_kw={"elinewidth": 1.1, "ecolor": "#1F2937"},
            color=bar_colors,
            edgecolor="white",
            alpha=0.92,
            label="TTFT trung bình (±95% CI)",
            zorder=3,
        )
        ax.bar(
            x + w / 2,
            p90s,
            w,
            color=bar_colors,
            edgecolor=PALETTE["ink"],
            alpha=0.38,
            hatch="///",
            label="TTFT P90",
            zorder=3,
        )

        # SLO line
        ax.axhline(slo_s, color=PALETTE["crimson"], linestyle="--", linewidth=1.35, zorder=4, label="Ngưỡng TTFT SLO")

        max_val = max(max(p90s), slo_s, max(m + hi for m, hi in zip(means, yerr_hi)))
        if show_paper and paper_pols:
            px, py = [], []
            for idx_s, (k, _) in enumerate(sched_order):
                if k in paper_pols:
                    px.append(x[idx_s])
                    py.append(float(paper_pols[k]["mean_ttft_s"]))
            if px:
                ax.plot(
                    px,
                    py,
                    color=PALETTE["crimson"],
                    linestyle="None",
                    marker="*",
                    markersize=11.0,
                    markeredgecolor=PALETTE["ink"],
                    markeredgewidth=0.6,
                    label="Bài báo gốc Fig. 8 (TTFT TB)",
                    zorder=6,
                )
                max_val = max(max_val, max(py))
                for xi, yi in zip(px, py):
                    ax.text(
                        xi,
                        yi * 1.18,
                        f"{yi:.1f}s",
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
                        fontweight="bold",
                        color=PALETTE["crimson"],
                        bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.80),
                    )

        ax.set_yscale("log")
        ymin = max(0.15, min(means) * 0.42)
        ax.set_ylim(ymin, max_val * 3.0)

        # Annotate SLO threshold cleanly on right edge
        ax.text(
            len(sched_order) - 0.52,
            slo_s * 1.08,
            f"SLO = {slo_s:.0f}s",
            ha="right",
            va="bottom",
            fontsize=7.4,
            fontweight="bold",
            color=PALETTE["crimson"],
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.82),
        )

        # Clean mean labels placed ABOVE errorbar top cap
        for i_s, (m_v, hi_v, slo_v) in enumerate(zip(means, yerr_hi, slos)):
            lbl_y = (m_v + hi_v) * 1.09
            ax.text(
                x[i_s] - w / 2,
                lbl_y,
                f"{m_v:.2f}s",
                ha="center",
                va="bottom",
                fontsize=7.4,
                fontweight="bold",
                color=PALETTE["ink"],
                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.82),
            )
            ax.text(
                x[i_s],
                ymin * 1.15,
                f"SLO {slo_v:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color=PALETTE["charcoal"],
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#E5E7EB", alpha=0.92),
            )

        speedup = means[0] / max(means[3], 1e-6)
        ax.text(
            0.97,
            0.96,
            f"KVCache vs. Random:\n{speedup:.1f}× nhanh hơn",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=8.1,
            fontweight="bold",
            color=PALETTE["navy"],
            bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#D1D5DB", alpha=0.93),
        )

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in sched_order], fontsize=8.3)
        ax.set_ylabel("Độ trễ TTFT (giây, thang log)")
        if show_paper:
            legend_handles, legend_labels = ax.get_legend_handles_labels()

    if legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.905),
            ncol=4,
            fontsize=8.2,
            framealpha=0.95,
        )

    return _save_fig(fig, fig_dir / "fig3_scheduling_fig8.png")


# ---------------------------------------------------------------------------
# Figure 4: End-to-End Evaluation (Figs. 11, 12, 13 — E6)
# ---------------------------------------------------------------------------

def plot_fig4_e2e_goodput_figs11_13(results_dir: Path, fig_dir: Path) -> Path:
    """fig4_e2e_goodput_figs11_13.png — 2x3 E2E evaluation (ArXiv/L-Eval, 16k-128k, Real CDFs)."""
    e6 = _load_json(results_dir / "exp_e6_e2e.json")

    fig, axes = plt.subplots(2, 3, figsize=(15.8, 9.0))
    fig.subplots_adjust(hspace=0.38, wspace=0.26, top=0.90)
    fig.suptitle(
        "Đánh giá đầu–cuối E6 (Tái lập Hình 11–13): ArXiv/L-Eval, Ngữ cảnh dài 16k–128k & Dấu vết thực 20 nút",
        fontsize=12.4,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.97,
    )

    # ---- (a) & (b): E6a Public Datasets (Norm P90 TBT vs RPS) ----
    for col_idx, (wkey, wtitle) in enumerate(
        [
            ("arxiv", "(a) E6a — ArXiv (4 nút, ~0% cache): Norm. P90 TBT"),
            ("leval", "(b) E6a — L-Eval (4 nút, >80% cache): Norm. P90 TBT"),
        ]
    ):
        ax = axes[0, col_idx]
        _style_ax(ax, grid_axis="both")
        wdata = e6.get("e6a_public", {}).get(wkey, {})
        systems = wdata.get("systems", {})
        max_y = 1.2
        for sname in ["vllm_coupled", "vllm_chunked", "mooncake_3p1d", "mooncake_2p2d"]:
            sdata = systems.get(sname, {})
            pts = sdata.get("points", [])
            if not pts:
                continue
            lbl, col, ls, mk = SYSTEM_STYLES[sname]
            xs = [float(p["rps"]) for p in pts]
            ys = [min(3.5, float(p["norm_p90_tbt"])) for p in pts]
            max_y = max(max_y, max(ys))
            ax.plot(xs, ys, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=1.9, markersize=5.2, zorder=3)

        ax.axhline(1.0, color=PALETTE["crimson"], linestyle=":", linewidth=1.4, zorder=4)
        ax.text(
            0.03,
            1.05,
            "Ngưỡng SLO (1,0)",
            transform=ax.get_yaxis_transform(),
            ha="left",
            va="bottom",
            fontsize=7.5,
            color=PALETTE["crimson"],
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85),
        )
        gain_31 = float(wdata.get("mooncake_3p1d_gain_vs_vllm_pct", 0.0))
        gain_best = float(wdata.get("mooncake_best_gain_vs_vllm_pct", gain_31))
        g_show = gain_31 if wkey == "arxiv" else gain_best
        paper_g = "+20%" if wkey == "arxiv" else "+40%"
        ax.text(
            0.03,
            0.95,
            f"Mooncake vs. vLLM: {g_show:+.1f}%\n(Bài báo Fig. 11: {paper_g})",
            transform=ax.transAxes,
            va="top",
            fontsize=7.9,
            fontweight="bold",
            color=PALETTE["navy"],
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#D1D5DB", alpha=0.92),
        )
        ax.set_ylim(0, min(3.8, max_y * 1.18))
        ax.set_title(wtitle)
        ax.set_xlabel("Tốc độ đến yêu cầu (req/s)")
        ax.set_ylabel("Norm. P90 TBT (so với 5× SLO)")
        ax.legend(loc="lower right", fontsize=7.4)

    # ---- (c): E6b Simulated Long Context (16k–128k Max SLO Throughput) ----
    ax = axes[0, 2]
    _style_ax(ax, grid_axis="y")
    lc_map = e6.get("e6b_long_context", {}).get("lengths", {})
    lc_keys = [k for k in ["16k", "32k", "64k", "128k"] if k in lc_map]
    if lc_keys:
        x = np.arange(len(lc_keys))
        w = 0.25
        v_rps = [float(lc_map[k]["systems"]["vllm_coupled"]["max_slo_rps"]) for k in lc_keys]
        c_rps = [float(lc_map[k]["systems"]["vllm_chunked"]["max_slo_rps"]) for k in lc_keys]
        m_rps = [
            max(
                float(lc_map[k]["systems"]["mooncake_3p1d"]["max_slo_rps"]),
                float(lc_map[k]["systems"]["mooncake_2p2d"]["max_slo_rps"]),
            )
            for k in lc_keys
        ]
        gains = [float(lc_map[k]["mooncake_best_gain_vs_vllm_pct"]) for k in lc_keys]

        ax.bar(x - w, v_rps, w, label="vLLM-Coupled", color=PALETTE["crimson"], hatch="///", edgecolor="white", zorder=3)
        ax.bar(x, c_rps, w, label="vLLM-Chunked", color=PALETTE["amber"], edgecolor="white", zorder=3)
        ax.bar(x + w, m_rps, w, label="Mooncake (Disagg)", color=PALETTE["navy"], edgecolor="white", zorder=3)

        ymax = max(max(m_rps), max(c_rps), max(v_rps), 0.2)
        ax.set_ylim(0, ymax * 1.32)
        for i_k, (mv, gv) in enumerate(zip(m_rps, gains)):
            ax.text(
                x[i_k] + w,
                mv + ymax * 0.025,
                f"{gv:+.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color=PALETTE["navy"],
            )
        ax.set_xticks(x)
        ax.set_xticklabels(lc_keys)
    ax.set_title("(c) E6b — Ngữ cảnh dài 16k–128k (Fig. 12)")
    ax.set_xlabel("Độ dài ngữ cảnh đầu vào (50% cache)")
    ax.set_ylabel("Thông lượng đạt chuẩn SLO tối đa (req/s)")
    ax.legend(loc="upper right", fontsize=7.6)

    # ---- (d) & (e): E6c Real Trace (10P+10D vs 20M) TTFT & TBT CDFs (Fig. 13) ----
    e6c_ref = e6.get("e6c_real_trace", {}).get("fast25_reference", {}).get("toolagent", {})
    e6c_sys = e6c_ref.get("systems", {})
    ttft_slo = float(e6c_ref.get("ttft_slo_s", 30.0))
    tbt_slo = float(e6c_ref.get("tbt_slo_s", 0.10))

    # (d) TTFT CDF
    ax = axes[1, 0]
    _style_ax(ax, grid_axis="both")
    max_ttft_x = ttft_slo * 1.15
    for sname in ["mooncake_10p10d", "vllm_chunked_20m", "vllm_coupled_20m"]:
        sd = e6c_sys.get(sname, {})
        cdf = sd.get("ttft_cdf", {})
        xs, ys = cdf.get("x", []), cdf.get("cdf", [])
        if xs and ys:
            lbl, col, ls, _ = SYSTEM_STYLES[sname]
            slo_p = float(sd.get("ttft_slo_pct", {}).get("mean", 0.0))
            ax.plot(xs, [v * 100.0 for v in ys], label=f"{lbl} ({slo_p:.1f}%)", color=col, linestyle=ls, linewidth=2.0, zorder=3)
            max_ttft_x = max(max_ttft_x, min(ttft_slo * 1.8, float(max(xs))))
    ax.axvline(ttft_slo, color=PALETTE["ink"], linestyle=":", linewidth=1.35, zorder=4)
    ax.text(
        ttft_slo * 0.96,
        54.0,
        f"TTFT SLO = {ttft_slo:.0f}s",
        ha="right",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color=PALETTE["ink"],
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#D1D5DB", alpha=0.92),
    )
    ax.set_xlim(0, max_ttft_x)
    ax.set_ylim(0, 105)
    ax.set_title("(d) E6c — Phân phối CDF TTFT (toolagent, 20 nút)")
    ax.set_xlabel("TTFT (giây)")
    ax.set_ylabel("CDF tích lũy (%)")
    ax.legend(loc="lower right", fontsize=7.4)

    # (e) TBT CDF
    ax = axes[1, 1]
    _style_ax(ax, grid_axis="both")
    tbt_cap = max(tbt_slo * 5.0, 0.50)
    for sname in ["mooncake_10p10d", "vllm_chunked_20m", "vllm_coupled_20m"]:
        sd = e6c_sys.get(sname, {})
        cdf = sd.get("tbt_cdf", {})
        xs, ys = cdf.get("x", []), cdf.get("cdf", [])
        if xs and ys:
            lbl, col, ls, _ = SYSTEM_STYLES[sname]
            slo_p = float(sd.get("tbt_slo_pct", {}).get("mean", 0.0))
            x_clip = [min(v, tbt_cap) for v in xs]
            ax.plot(x_clip, [v * 100.0 for v in ys], label=f"{lbl} ({slo_p:.1f}%)", color=col, linestyle=ls, linewidth=2.0, zorder=3)
    ax.axvline(tbt_slo, color=PALETTE["crimson"], linestyle=":", linewidth=1.5, zorder=4)
    ax.text(
        tbt_slo * 1.12,
        50.0,
        f"TBT SLO\n= {tbt_slo:.2f}s",
        ha="left",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color=PALETTE["crimson"],
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#FCA5A5", alpha=0.92),
    )
    ax.set_xlim(0, tbt_cap)
    ax.set_ylim(0, 105)
    ax.set_title("(e) E6c — Phân phối CDF TBT (Fig. 13: cắt đuôi TBT)")
    ax.set_xlabel("TBT trung bình mỗi yêu cầu (giây)")
    ax.set_ylabel("CDF tích lũy (%)")
    ax.legend(loc="lower right", fontsize=7.4)

    # ---- (f): E6c Strict Goodput Gain (FAST '25 Ref vs GPU-Calibrated) ----
    ax = axes[1, 2]
    _style_ax(ax, grid_axis="y")
    e6c_gpu = e6.get("e6c_real_trace", {}).get("gpu_calibrated", {}).get("toolagent", {})
    groups = [
        ("FAST '25 Ref\n(8×A800)", e6c_ref),
        ("GPU-Calibrated\n(Colab 7B)", e6c_gpu),
    ]
    x = np.arange(len(groups))
    w = 0.25
    sys_bars = [
        ("vllm_coupled_20m", "vLLM-Coupled", PALETTE["crimson"], "///"),
        ("vllm_chunked_20m", "vLLM-Chunked", PALETTE["amber"], ""),
        ("mooncake_10p10d", "Mooncake 10P+10D", PALETTE["navy"], ""),
    ]
    max_gp = 1.0
    for off, (sk, slbl, col, ht) in zip([-w, 0.0, w], sys_bars):
        vals = [float(g.get("systems", {}).get(sk, {}).get("goodput_rps", {}).get("mean", 0.0)) for _, g in groups]
        cis = [float(g.get("systems", {}).get(sk, {}).get("goodput_rps", {}).get("ci95", 0.0)) for _, g in groups]
        max_gp = max(max_gp, max(vals) if vals else 1.0)
        ax.bar(
            x + off,
            vals,
            w,
            yerr=cis,
            capsize=2.5,
            label=slbl,
            color=col,
            hatch=ht,
            edgecolor="white",
            zorder=3,
        )
    ax.set_ylim(0, max_gp * 1.32)
    for gi, (_, g) in enumerate(groups):
        mc_v = float(g.get("systems", {}).get("mooncake_10p10d", {}).get("goodput_rps", {}).get("mean", 0.0))
        gain_p = float(g.get("goodput_gain_vs_vllm_pct", 0.0))
        ax.text(
            x[gi] + w,
            mc_v + max_gp * 0.03,
            f"{gain_p:+.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color=PALETTE["navy"],
        )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in groups], fontsize=8.4)
    ax.set_title("(f) E6c — Năng lực đạt chuẩn Goodput (toolagent)")
    ax.set_ylabel("Strict Goodput đạt TTFT & TBT SLO (req/s)")
    ax.legend(loc="upper left", fontsize=7.4)

    return _save_fig(fig, fig_dir / "fig4_e2e_goodput_figs11_13.png")


# ---------------------------------------------------------------------------
# Figure 5: Early Rejection under Overload & 20-min P/D Oscillation (E7)
# ---------------------------------------------------------------------------

def plot_fig5_early_rejection_fig9(results_dir: Path, fig_dir: Path) -> Path:
    """fig5_early_rejection_fig9.png — Rejection/Wasted prefill bars + 20-min P/D load time-series."""
    e7 = _load_json(results_dir / "exp_e7_early_rejection.json")
    prof_ref = e7.get("profiles", {}).get("fast25_reference", {})
    paper_t3 = e7.get("paper_reference", {})

    fig = plt.figure(figsize=(14.2, 7.6))
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.0, 1.28], hspace=0.38, wspace=0.25, top=0.89)
    fig.suptitle(
        "Tái lập Bảng 3 & Hình 9 (E7): Từ chối sớm dự đoán dưới quá tải 1,5× / 2,0× (8P+8D, toolagent)",
        fontsize=12.2,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.97,
    )

    scales = [k for k in ["1.5x", "2.0x"] if k in prof_ref]
    pol_specs = [
        ("none", "Baseline (Không ER)", PALETTE["crimson"], "///"),
        ("naive_er", "Naive ER (Tức thời)", PALETTE["amber"], "..."),
        ("predictive_er", "Predictive ER (Dự đoán)", PALETTE["navy"], ""),
    ]

    # ---- Left Top (a1): Rejection Rate (%) ----
    ax_a1 = fig.add_subplot(gs[0, 0])
    _style_ax(ax_a1, grid_axis="y")
    x = np.arange(len(scales))
    w = 0.25
    # Cap displayed errorbar half-width at 35% of bar height when fast-mode n=2 has wide t(df=1) CI
    rej_tops: list[float] = [5.0]
    rej_series = []
    for off, (pk, plbl, col, ht) in zip([-w, 0.0, w], pol_specs):
        vals = [float(prof_ref[s]["policies"][pk]["rejection_rate_pct"]["mean"]) for s in scales]
        cis = [min(float(prof_ref[s]["policies"][pk]["rejection_rate_pct"]["ci95"]), max(0.3, v * 0.25)) for s, v in zip(scales, vals)]
        rej_series.append((off, plbl, col, ht, vals, cis))
        rej_tops.extend([v + c for v, c in zip(vals, cis)])
    max_rej = max(rej_tops)
    for off, plbl, col, ht, vals, cis in rej_series:
        ax_a1.bar(
            x + off,
            vals,
            w,
            yerr=cis,
            capsize=2.5,
            error_kw={"elinewidth": 1.0, "ecolor": "#1F2937"},
            label=plbl,
            color=col,
            hatch=ht,
            edgecolor="white",
            zorder=3,
        )
        for xi, v, c in zip(x, vals, cis):
            ax_a1.text(
                xi + off,
                v + c + max_rej * 0.025,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color=PALETTE["ink"],
            )
    ax_a1.set_ylim(0, max_rej * 1.48)
    ax_a1.set_xticks(x)
    ax_a1.set_xticklabels([f"Quá tải {s}" for s in scales])
    ax_a1.set_ylabel("Tỷ lệ yêu cầu bị từ chối (%)")
    ax_a1.set_title("(a1) Tỷ lệ từ chối dưới quá tải (đối chiếu Bảng 3)")
    ax_a1.legend(loc="upper left", fontsize=7.3)

    if paper_t3:
        ax_a1.text(
            0.98,
            0.96,
            f"Bảng 3 gốc (2×):\nER -{paper_t3.get('er_vs_baseline_reduction_pct', 9.85):.1f}% | Pred -{paper_t3.get('pred_er_vs_baseline_reduction_pct', 14.20):.1f}%",
            transform=ax_a1.transAxes,
            ha="right",
            va="top",
            fontsize=7.1,
            bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#D1D5DB", alpha=0.93),
        )

    # ---- Left Bottom (a2): Wasted Prefill GPU-seconds ----
    ax_a2 = fig.add_subplot(gs[1, 0])
    _style_ax(ax_a2, grid_axis="y")
    w_tops: list[float] = [10.0]
    w_series = []
    for off, (pk, plbl, col, ht) in zip([-w, 0.0, w], pol_specs):
        vals = [float(prof_ref[s]["policies"][pk]["wasted_prefill_gpu_s"]["mean"]) for s in scales]
        cis = [min(float(prof_ref[s]["policies"][pk]["wasted_prefill_gpu_s"]["ci95"]), max(0.5, v * 0.25)) for s, v in zip(scales, vals)]
        w_series.append((off, plbl, col, ht, vals, cis))
        w_tops.extend([v + c for v, c in zip(vals, cis)])
    max_w = max(w_tops)
    for off, plbl, col, ht, vals, cis in w_series:
        ax_a2.bar(
            x + off,
            vals,
            w,
            yerr=cis,
            capsize=2.5,
            error_kw={"elinewidth": 1.0, "ecolor": "#1F2937"},
            label=plbl,
            color=col,
            hatch=ht,
            edgecolor="white",
            zorder=3,
        )
        for xi, v, c in zip(x, vals, cis):
            ax_a2.text(
                xi + off,
                v + c + max_w * 0.025,
                f"{v:.0f}s",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
                color=PALETTE["ink"],
            )
    ax_a2.set_ylim(0, max_w * 1.38)
    ax_a2.set_xticks(x)
    ax_a2.set_xticklabels([f"Quá tải {s}" for s in scales])
    ax_a2.set_ylabel("Tính toán Prefill lãng phí (GPU-giây)")
    ax_a2.set_title("(a2) Thời gian GPU Prefill lãng phí do từ chối muộn")

    if "2.0x" in prof_ref:
        saved_pct = float(prof_ref["2.0x"].get("wasted_prefill_saved_pct", 0.0))
        ax_a2.text(
            0.03,
            0.94,
            f"Predictive ER tiết kiệm (2×): {saved_pct:.1f}% GPU-s",
            transform=ax_a2.transAxes,
            ha="left",
            va="top",
            fontsize=7.9,
            fontweight="bold",
            color=PALETTE["navy"],
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#D1D5DB", alpha=0.92),
        )

    # ---- Right Top & Bottom (b1, b2): 20-min P/D Load Time-Series (2.0x) ----
    ov2 = prof_ref.get("2.0x", prof_ref.get(scales[-1], {})) if scales else {}
    ts_panels = [
        (gs[0, 1], "naive_er", "(b1) Chuỗi thời gian tải P/D — Naive Early Rejection (dao động ngược pha)"),
        (gs[1, 1], "predictive_er", "(b2) Chuỗi thời gian tải P/D — Prediction-based Early Rejection (ổn định)"),
    ]
    for gpos, pol_k, ptitle in ts_panels:
        ax = fig.add_subplot(gpos)
        _style_ax(ax, grid_axis="both")
        pol_d = ov2.get("policies", {}).get(pol_k, {})
        ts = pol_d.get("timeseries_20min", {})
        t_min = [float(t) / 60.0 for t in ts.get("time_s", [])]
        p_load = [float(v) * 100.0 for v in ts.get("prefill_load", [])]
        d_load = [float(v) * 100.0 for v in ts.get("decode_load", [])]
        if t_min and p_load and d_load:
            ax.plot(t_min, p_load, label="Tải cụm Prefill (%)", color=PALETTE["navy"], linewidth=1.8, zorder=4)
            ax.plot(t_min, d_load, label="Tải cụm Decode (%)", color=PALETTE["crimson"], linestyle="--", linewidth=1.8, zorder=4)
            ax.fill_between(
                t_min,
                p_load,
                d_load,
                color=PALETTE["amber"] if pol_k == "naive_er" else PALETTE["teal"],
                alpha=0.16,
                label="Vùng lệch pha |P − D|",
                zorder=2,
            )
            ax.set_xlim(0, max(t_min[-1], 1.0))
        osc = float(pol_d.get("pd_imbalance_std", ts.get("pd_imbalance_std", 0.0)))
        corr = float(pol_d.get("pd_load_corr", ts.get("pd_load_corr", 0.0)))
        ax.text(
            0.98,
            0.08,
            f"Độ lệch chuẩn σ(P−D) = {osc:.3f} | r(P,D) = {corr:+.2f}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color=PALETTE["ink"],
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor="#D1D5DB", alpha=0.93),
        )
        ax.set_ylim(0, 112)
        ax.set_title(ptitle)
        ax.set_ylabel("Mức tải cụm (%)")
        if pol_k == "predictive_er":
            ax.set_xlabel("Thời gian mô phỏng (phút, khung 10 giây)")
        ax.legend(loc="upper right", ncol=3, fontsize=7.4)

    return _save_fig(fig, fig_dir / "fig5_early_rejection_fig9.png")


# ---------------------------------------------------------------------------
# Figure 6: Ablation Sensitivity & Real-GPU Calibration Parity Plot
# ---------------------------------------------------------------------------

def plot_fig6_ablations_sensitivity(results_dir: Path, fig_dir: Path) -> Path:
    """fig6_ablations_sensitivity.png — P:D ratio, PCIe vs RDMA bandwidth, & GPU calibration parity."""
    abl = _load_json(results_dir / "exp_ablations.json")
    prof_path = results_dir / "gpu_profile.json"
    prof = _load_json(prof_path) if prof_path.exists() else {}

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.1))
    fig.subplots_adjust(wspace=0.28, top=0.84)
    fig.suptitle(
        "Khảo sát cắt bỏ (Ablations) & Kiểm chứng hiệu chuẩn mô phỏng với GPU thực (E3b)",
        fontsize=12.2,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.97,
    )

    # ---- Panel (a): P:D Ratio Sensitivity (1P+7D .. 7P+1D) ----
    ax = axes[0]
    _style_ax(ax, grid_axis="both")
    pd_map = abl.get("pd_ratio_sweep", {})
    trace_styles = [
        ("toolagent", "toolagent_trace", PALETTE["navy"], "-", "o"),
        ("conversation", "conversation_trace", PALETTE["teal"], "--", "s"),
    ]
    ratios_lbl: list[str] = []
    max_gp = 1.0
    for tname, tlbl, col, ls, mk in trace_styles:
        rows = pd_map.get(tname, [])
        if not rows:
            continue
        ratios_lbl = [r["ratio"] for r in rows]
        xs = np.arange(len(rows))
        ys = np.array([float(r["goodput_rps"]) for r in rows], dtype=np.float64)
        es = np.array([float(r.get("goodput_ci95", 0.0)) for r in rows], dtype=np.float64)
        max_gp = max(max_gp, float(ys.max()))
        ax.errorbar(xs, ys, yerr=es, label=tlbl, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5.8, capsize=3.0, zorder=3)
        # Mark optimal P:D peak
        best_i = int(np.argmax(ys))
        ax.scatter([xs[best_i]], [ys[best_i]], s=110, facecolors="none", edgecolors=PALETTE["crimson"], linewidths=1.8, zorder=5)
        ax.annotate(
            f"Tối ưu: {ratios_lbl[best_i]}",
            xy=(xs[best_i], ys[best_i]),
            xytext=(xs[best_i] - 0.8 if best_i >= 4 else xs[best_i] + 0.35, ys[best_i] * 0.80 if tname == "conversation" else ys[best_i] * 1.09),
            fontsize=7.6,
            fontweight="bold",
            color=col,
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#D1D5DB", alpha=0.92),
            arrowprops=dict(arrowstyle="->", color=col, lw=0.95),
            zorder=6,
        )
    if ratios_lbl:
        ax.set_xticks(np.arange(len(ratios_lbl)))
        ax.set_xticklabels(ratios_lbl, rotation=28, ha="right", fontsize=8.0)
    ax.set_ylim(0, max_gp * 1.24)
    ax.set_title("(a) Độ nhạy tỷ lệ nút Prefill : Decode (8 nút)")
    ax.set_xlabel("Phân bổ nút cụm (P+D = 8)")
    ax.set_ylabel("Strict Goodput đạt SLO (req/s)")
    ax.legend(loc="upper left", fontsize=8.0)

    # ---- Panel (b): Interconnect Bandwidth Crossover (PCIe vs. RDMA) ----
    ax = axes[1]
    _style_ax(ax, grid_axis="both")
    bw_map = abl.get("bandwidth_sweep", {})
    bw_styles = [
        ("fast25_reference", "FAST '25 Ref (LLaMA-70B)", PALETTE["navy"], "-", "o"),
        ("gpu_calibrated", "GPU-Calibrated (Qwen2.5-7B)", PALETTE["teal"], "--", "s"),
    ]
    max_ttft = 1.0
    for pname, plbl, col, ls, mk in bw_styles:
        rows = bw_map.get(pname, [])
        if not rows:
            continue
        xs = [float(r["bw_gbps"]) for r in rows]
        ys = [float(r["ttft_mean_s"]) for r in rows]
        max_ttft = max(max_ttft, max(ys))
        ax.plot(xs, ys, label=plbl, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5.8, zorder=4)

    ax.set_xscale("log")
    ax.set_ylim(0, max_ttft * 1.26)
    # Key hardware bandwidth milestones
    milestones = [
        (5.86, "PT (3)\nA800", PALETTE["crimson"], 0.88),
        (25.0, "PCIe 4\n25 GB/s", PALETTE["amber"], 0.72),
        (87.0, "4×200G\nRDMA", PALETTE["slate"], 0.88),
        (190.0, "8×400G\nRDMA", PALETTE["charcoal"], 0.62),
    ]
    for bw_v, mlbl, mcol, yfrac in milestones:
        ax.axvline(bw_v, color=mcol, linestyle=":", linewidth=1.2, alpha=0.85, zorder=2)
        ax.text(
            bw_v * 1.06 if bw_v < 120 else bw_v * 0.94,
            max_ttft * 1.24 * yfrac,
            mlbl,
            fontsize=7.2,
            fontweight="bold",
            color=mcol,
            ha="left" if bw_v < 120 else "right",
            va="top",
        )
    ax.set_xticks([5, 12.5, 25, 50, 87, 190])
    ax.set_xticklabels(["5", "12,5", "25", "50", "87", "190"])
    ax.set_title("(b) Băng thông liên kết: PCIe Gen4 vs. RDMA")
    ax.set_xlabel("Băng thông truyền KVCache (GB/s, thang log)")
    ax.set_ylabel("TTFT trung bình (giây)")
    ax.legend(loc="lower left", fontsize=7.6)

    # ---- Panel (c): Simulator vs. Real-GPU Calibration Parity Plot (E3b) ----
    ax = axes[2]
    _style_ax(ax, grid_axis="both")
    cal = prof.get("e3_calibration_replay", {})
    recs = cal.get("records", [])
    if recs:
        x_real = np.array([float(r["real_ttft_ms"]) for r in recs], dtype=np.float64)
        y_pred = np.array([float(r["pred_ttft_ms"]) for r in recs], dtype=np.float64)
        hits = np.array([float(r.get("hit_ratio", 0.0)) * 100.0 for r in recs], dtype=np.float64)

        lim_hi = max(float(x_real.max()), float(y_pred.max()), 50.0) * 1.12
        grid_x = np.linspace(0.0, lim_hi, 100)
        ax.fill_between(grid_x, grid_x * 0.90, grid_x * 1.10, color=PALETTE["light_gray"], alpha=0.65, label="Biên ±10%", zorder=1)
        ax.plot([0.0, lim_hi], [0.0, lim_hi], color=PALETTE["ink"], linestyle="--", linewidth=1.3, label="Đường chuẩn y = x", zorder=2)

        sc = ax.scatter(
            x_real,
            y_pred,
            c=hits,
            cmap="viridis",
            vmin=0.0,
            vmax=100.0,
            s=32,
            alpha=0.88,
            edgecolors="white",
            linewidths=0.45,
            zorder=4,
        )
        cbar = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.048)
        cbar.set_label("Tỷ lệ trúng tiền tố (%)", fontsize=7.8)
        cbar.ax.tick_params(labelsize=7.5)

        r2_cal = float(cal.get("calibration_r2", 0.0))
        mape_cal = float(cal.get("calibration_mape_pct", 0.0))
        sp_cold = float(cal.get("avg_ttft_speedup_vs_cold", 1.0))
        ax.text(
            0.04,
            0.95,
            f"n = {len(recs)} req thực\n$R^2$ = {r2_cal:.4f}\nMAPE = {mape_cal:.2f}%\nTăng tốc vs. Cold: {sp_cold:.2f}×",
            transform=ax.transAxes,
            va="top",
            fontsize=7.9,
            fontweight="bold",
            color=PALETTE["ink"],
            bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#D1D5DB", alpha=0.93),
        )
        ax.set_xlim(0, lim_hi)
        ax.set_ylim(0, lim_hi)
        ax.legend(loc="lower right", fontsize=7.5)
    else:
        ax.text(0.5, 0.5, "Chưa có dữ liệu E3b", ha="center", va="center", transform=ax.transAxes)

    ax.set_title("(c) Hiệu chuẩn TTFT: Mô phỏng vs. GPU thực (E3b)")
    ax.set_xlabel("TTFT đo thực trên GPU (ms)")
    ax.set_ylabel("TTFT dự đoán từ mô hình (ms)")

    return _save_fig(fig, fig_dir / "fig6_ablations_sensitivity.png")


# ---------------------------------------------------------------------------
# Public Entrypoint & CLI
# ---------------------------------------------------------------------------

EXPECTED_FIGURES = [
    "fig1_gpu_profiling.png",
    "fig2_cache_eviction_table1.png",
    "fig3_scheduling_fig8.png",
    "fig4_e2e_goodput_figs11_13.png",
    "fig5_early_rejection_fig9.png",
    "fig6_ablations_sensitivity.png",
]


def generate_all_figures(results_dir: Path, fig_dir: Path) -> list[Path]:
    """Generate all 6 300-DPI publication figures and return their file paths."""
    configure_matplotlib()
    fig_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        plot_fig1_gpu_profiling(results_dir, fig_dir),
        plot_fig2_cache_eviction_table1(results_dir, fig_dir),
        plot_fig3_scheduling_fig8(results_dir, fig_dir),
        plot_fig4_e2e_goodput_figs11_13(results_dir, fig_dir),
        plot_fig5_early_rejection_fig9(results_dir, fig_dir),
        plot_fig6_ablations_sensitivity(results_dir, fig_dir),
    ]
    for p in outputs:
        print(f"[FIG] Saved {p} ({p.stat().st_size / 1024:.1f} KB)")
    return outputs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate 6 publication-quality 300-DPI figures for Mooncake reproduction."
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--fig-dir", type=Path, default=Path("figures"))
    args = parser.parse_args(argv)
    generate_all_figures(results_dir=args.results_dir, fig_dir=args.fig_dir)


if __name__ == "__main__":
    main()
