"""Publication-quality 300-DPI figure generator for Mooncake (USENIX FAST '25) reproduction.

Generates 9 figures matching Group 09's IMRaD report and 16:9 defense slides:
  Paper figures (print-proportional canvases 10.6-11.4 in wide -> >=7.5 pt printed on A4):
    1. fig1_gpu_profiling.png          — Tier-1 real GPU microbenchmarks (E1a Prefill, E1b Decode, E2a BW, E2b Overlap, E3 TBT)
    2. fig2_cache_eviction_table1.png  — Prefix cache eviction vs. Mooncake Table 1 incl. 3M-tok (5,859 blk) (E4)
    3. fig3_scheduling_fig8.png        — Prefill scheduling TTFT vs. Mooncake Fig. 8 + Adaptive Proposal C (E5)
    4. fig4_e2e_goodput_figs11_13.png  — End-to-End evaluation: ArXiv/L-Eval (TTFT & TBT), 16k-128k, Real CDFs (E6)
    5. fig5_early_rejection_fig9.png   — Overload Early Rejection & dynamic P/D load stability time-series (E7)
    6. fig6_ablations_sensitivity.png  — P:D ratio, extended PCIe/RDMA bandwidth knee, & unbiased E3b calibration parity
  Slide-optimized large-font 2-panel figures (>=13-16 pt on 11.6x6.2 in canvas for 12.1x6.85 in slot):
    7. slide_fig5_gpu.png              — Slide S05: Real GPU P/D asymmetry & Coupled vs. Disaggregated TBT tail spike
    8. slide_fig6_e2e.png              — Slide S06: Real-trace TBT CDF & Strict Goodput (vLLM vs. Chunked vs. Mooncake)
    9. slide_fig8_er.png               — Slide S08: Overload 2x Rejection/Wasted Prefill & P/D load oscillation curves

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
from matplotlib.ticker import FuncFormatter
import numpy as np

from .paper_benchmarks import MODEL_SPECS, infer_gpu_peak_tflops, min_reuse_bandwidth_gbps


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

EXPECTED_PAPER_FIGURES = [
    "fig1_gpu_profiling.png",
    "fig2_cache_eviction_table1.png",
    "fig3_scheduling_fig8.png",
    "fig4_e2e_goodput_figs11_13.png",
    "fig5_early_rejection_fig9.png",
    "fig6_ablations_sensitivity.png",
]

EXPECTED_SLIDE_FIGURES = [
    "slide_fig5_gpu.png",
    "slide_fig6_e2e.png",
    "slide_fig8_er.png",
]

EXPECTED_FIGURES = EXPECTED_PAPER_FIGURES + EXPECTED_SLIDE_FIGURES


# ---------------------------------------------------------------------------
# Typography, Vietnamese Formatting, and Dynamic Metadata Helpers
# ---------------------------------------------------------------------------

def _vn(val: float, decimals: int = 1, signed: bool = False) -> str:
    """Format a number with Vietnamese decimal comma (e.g. 12,4 or +15,8), normalizing -0.0 -> 0.0."""
    v = float(val)
    if abs(round(v, decimals)) == 0.0:
        v = 0.0
    fmt = f"{{:{'+' if signed else ''}.{decimals}f}}"
    return fmt.format(v).replace(".", ",")


def _vn_tick_fmt(decimals: int = 1) -> FuncFormatter:
    """Axis formatter emitting clean integers when exact, else Vietnamese commas."""
    def _fmt(x: float, _pos: Any) -> str:
        if abs(x - round(x)) < 1e-6:
            return str(int(round(x)))
        return _vn(x, decimals)
    return FuncFormatter(_fmt)


def configure_matplotlib(mode: str = "paper") -> None:
    """Configure crisp 300-DPI typography for A4 print ('paper') or 16:9 lecture hall ('slide')."""
    if mode == "slide":
        rc = {
            "axes.titlesize": 15.0,
            "axes.labelsize": 13.5,
            "xtick.labelsize": 12.2,
            "ytick.labelsize": 12.2,
            "legend.fontsize": 11.8,
            "axes.linewidth": 1.1,
            "axes.titlepad": 10.0,
        }
    else:
        # Sized for 10.6-11.4 in canvases printed at 15.2 cm (~6.0 in -> >=7-8 pt printed)
        rc = {
            "axes.titlesize": 11.4,
            "axes.labelsize": 10.4,
            "xtick.labelsize": 9.4,
            "ytick.labelsize": 9.4,
            "legend.fontsize": 8.9,
            "axes.linewidth": 0.9,
            "axes.titlepad": 8.0,
        }

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
            "mathtext.fontset": "dejavusans",
            "axes.edgecolor": "#4B5563",
            "axes.titleweight": "bold",
            "axes.labelcolor": PALETTE["ink"],
            "xtick.color": PALETTE["charcoal"],
            "ytick.color": PALETTE["charcoal"],
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#D1D5DB",
            "legend.framealpha": 0.94,
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.65,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.facecolor": "white",
            **rc,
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


def _load_json_opt(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save_fig(fig: plt.Figure, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.10)
    plt.close(fig)
    return out_path


def _short_gpu_label(gpu_name: str, max_len: int = 30) -> str:
    clean = (
        gpu_name.replace("DRY-RUN Synthetic ", "")
        .replace("NVIDIA GeForce ", "")
        .replace("NVIDIA ", "")
        .strip()
    )
    return clean if len(clean) <= max_len else clean[: max_len - 3] + "..."


def _short_model_label(model_name: str) -> str:
    return model_name.split("/")[-1].replace("-Instruct", "")


def _extract_model_arch(prof: dict[str, Any]) -> dict[str, Any]:
    """Read real measured model architecture dynamically from gpu_profile.json (zero hardcoding)."""
    if isinstance(prof.get("model_architecture"), dict) and prof["model_architecture"]:
        return prof["model_architecture"]
    pm = str(prof.get("primary_model", ""))
    cfg = prof.get("models", {}).get(pm, {}).get("config", {})
    if isinstance(cfg, dict) and cfg:
        return cfg
    return {}


def _resolve_live_b_min_gbps(prof: dict[str, Any], abl: dict[str, Any]) -> tuple[float, str]:
    """Dynamically resolve Eq. (3) B_min (GB/s) for the measured GPU+model (never hardcoded!)."""
    reuse_map = abl.get("reuse_bw_thresholds", {}) if isinstance(abl, dict) else {}
    # 1. Prefer live measured row emitted directly by experiments.py Wave 1
    for live_key in ("live_measured_gpu", "measured_gpu", "gpu_calibrated"):
        row = reuse_map.get(live_key)
        if isinstance(row, dict):
            val = row.get("b_min_mfu45_gbps", row.get("min_bw_gbps", row.get("b_min_peak_gbps")))
            if isinstance(val, (int, float)) and val > 0:
                tag = "MFU 45%" if "b_min_mfu45_gbps" in row else "Peak"
                return float(val), tag

    # 2. Compute directly via Eq. (3) from model_architecture & detected GPU tier
    arch = _extract_model_arch(prof)
    meta = prof.get("metadata", {})
    pm_lower = str(prof.get("primary_model", "")).lower()
    peak_tflops = infer_gpu_peak_tflops(str(meta.get("gpu_name", "")))

    hidden = int(arch.get("hidden_size", 0))
    n_q = int(arch.get("num_attention_heads", 0))
    n_kv = int(arch.get("num_key_value_heads", 0))
    gqa = float(arch.get("g_qa", (n_q / n_kv) if (n_q and n_kv) else 7.0))
    flops_a = float(arch.get("flops_a", 4.0))
    flops_b = float(arch.get("flops_b", 0.0))

    if hidden <= 0 or flops_b <= 0:
        spec_key = (
            "qwen25_0_5b" if "0.5b" in pm_lower else
            "tinyllama_1_1b" if ("1.1b" in pm_lower or "tinyllama" in pm_lower) else
            "qwen25_3b" if "3b" in pm_lower else
            "qwen25_7b"
        )
        spec = MODEL_SPECS.get(spec_key, MODEL_SPECS["qwen25_7b"])
        hidden = hidden or spec.hidden_size
        gqa = gqa or spec.gqa_ratio
        flops_a = spec.flops_a
        flops_b = spec.flops_b

    dtype_str = str(arch.get("dtype", "bfloat16")).lower()
    s_bytes = 4 if "32" in dtype_str else 2
    b_mfu45 = min_reuse_bandwidth_gbps(
        prefix_len=8192,
        hidden_size=hidden,
        gqa_ratio=gqa,
        compute_tflops=peak_tflops * 0.45,
        dtype_bytes=s_bytes,
        a=flops_a,
        b=flops_b,
    )
    return float(b_mfu45), "MFU 45%"


def _format_p_val(p: Any) -> str:
    if p is None:
        return "p = N/A"
    pv = float(p)
    if pv < 0.001:
        return "p < 0,001"
    if pv < 0.01:
        return "p < 0,01"
    return f"p = {_vn(pv, 3)}"


def _gpu_short_tag_from_summary(results_dir: Path, prof: dict[str, Any]) -> str:
    """Short dynamic label for GPU-calibrated bars (e.g., 'GTX 1650 (0.5B)' or 'H100 (7B)')."""
    meta = prof.get("metadata", {})
    if not meta:
        summ = _load_json_opt(results_dir / "summary_all.json")
        gpu_hp = summ.get("hardware_profiles", {}).get("gpu_calibrated", {})
        gname = str(gpu_hp.get("gpu_name", "GPU thực"))
        mname = str(gpu_hp.get("model_name", "LLM"))
    else:
        gname = str(meta.get("gpu_name", "GPU thực"))
        mname = str(prof.get("primary_model", "LLM"))
    gshort = _short_gpu_label(gname, max_len=16)
    mshort = _short_model_label(mname)
    # Extract compact size token like 0.5B, 1.1B, 3B, 7B
    size_tag = ""
    for tok in mshort.split("-"):
        if tok.upper().endswith("B") and any(ch.isdigit() for ch in tok):
            size_tag = tok
            break
    return f"{gshort}\n({size_tag or mshort[:10]})"


# ---------------------------------------------------------------------------
# Figure 1: Tier-1 Real GPU Profiling (5 Panels: E1a, E1b, E2a, E2b, E3)
# ---------------------------------------------------------------------------

def plot_fig1_gpu_profiling(results_dir: Path, fig_dir: Path) -> Path:
    """fig1_gpu_profiling.png — 5-panel print-sized Tier-1 real GPU microbenchmarks."""
    configure_matplotlib("paper")
    prof = _load_json(results_dir / "gpu_profile.json")
    abl = _load_json_opt(results_dir / "exp_ablations.json")
    meta = prof.get("metadata", {})
    fp = prof.get("fitted_params", {})
    arch = _extract_model_arch(prof)
    gpu_lbl = _short_gpu_label(str(meta.get("gpu_name", "GPU thực")), max_len=28)
    model_lbl = _short_model_label(str(prof.get("primary_model", "LLM")))
    dtype_lbl = str(arch.get("dtype", "bf16" if meta.get("bf16_supported") else "fp16")).upper()
    dry_tag = " [Dry-Run]" if meta.get("dry_run", False) else ""

    fig = plt.figure(figsize=(11.4, 6.9))
    gs = gridspec.GridSpec(2, 6, figure=fig, hspace=0.44, wspace=0.58, top=0.89)
    fig.suptitle(
        f"Vi chuẩn GPU thực (E1–E3): {model_lbl} ({dtype_lbl}) trên {gpu_lbl}{dry_tag}",
        fontsize=12.8,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.97,
    )

    # ---- (a) E1a: Prefill Latency vs Context & Prefix Hit ----
    ax = fig.add_subplot(gs[0, 0:2])
    _style_ax(ax, grid_axis="both")
    e1_prefill = [r for r in prof.get("e1_prefill", []) if not r.get("oom", False)]
    by_hit: dict[float, list[dict[str, Any]]] = {}
    for rec in e1_prefill:
        by_hit.setdefault(round(float(rec["hit_ratio"]), 2), []).append(rec)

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
            xs, ys, yerr=es, label=f"{int(hr * 100)}%", color=color, marker=marker,
            linestyle=ls, linewidth=1.6, markersize=4.6, capsize=2.0, zorder=3,
        )

    alpha = float(fp.get("prefill_alpha", 0.0))
    beta = float(fp.get("prefill_beta", 0.0))
    gamma = float(fp.get("prefill_gamma", 0.0))
    if alpha > 0 or beta > 0:
        n_dense = np.linspace(512.0, max_len_k * 1024.0, 120)
        y_fit = alpha * (n_dense**2) + beta * n_dense + gamma
        ax.plot(n_dense / 1024.0, y_fit, color=PALETTE["ink"], linestyle="--", linewidth=1.2, alpha=0.72, zorder=4)

    r2_pf = float(fp.get("prefill_r2", 0.0))
    mape_pf = float(fp.get("prefill_mape_pct", 0.0))
    box_lines = [f"$R^2$ = {_vn(r2_pf, 4)}", f"MAPE = {_vn(mape_pf, 1)}%"]
    if t_cold_max and t_hit90_max and t_hit90_max > 0:
        box_lines.append(f"90% hit: {_vn(t_cold_max / t_hit90_max, 1)}×")
    ax.text(
        0.04, 0.56, "\n".join(box_lines), transform=ax.transAxes, fontsize=8.3, va="top",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#D1D5DB", alpha=0.93),
    )
    ax.set_title("(a) E1a: Prefill theo ngữ cảnh")
    ax.set_xlabel("Ngữ cảnh đầu vào (×1.024 token)")
    ax.set_ylabel("Độ trễ Prefill (ms)")
    ax.legend(title="Hit", title_fontsize=7.8, loc="upper left", ncol=2, fontsize=7.6, columnspacing=0.6, handlelength=1.4)

    # ---- (b) E1b: Decode Batch-Scaling (Fig. 2 P/D Asymmetry) ----
    ax = fig.add_subplot(gs[0, 2:4])
    _style_ax(ax, grid_axis="both")
    e1_decode = [r for r in prof.get("e1_decode", []) if not r.get("oom", False)]
    by_ctx: dict[int, list[dict[str, Any]]] = {}
    for rec in e1_decode:
        by_ctx.setdefault(int(rec["context_len"]), []).append(rec)

    if by_ctx:
        # Select representative mid/high context length with widest batch sweep
        best_ctx = max(by_ctx.keys(), key=lambda c: (len(by_ctx[c]), c))
        recs = sorted(by_ctx[best_ctx], key=lambda r: int(r["batch_size"]))
        bs = np.array([int(r["batch_size"]) for r in recs], dtype=np.int64)
        lats = np.array([float(r["mean_ms"]) for r in recs], dtype=np.float64)
        tputs = np.array([float(r["throughput_tok_s"]) for r in recs], dtype=np.float64)
        norm_lat = lats / max(float(lats.max()), 1e-6)
        norm_tput = tputs / max(float(tputs.max()), 1e-6)

        x_pos = np.arange(len(bs))
        ax.plot(x_pos, norm_tput, color=PALETTE["navy"], marker="o", linewidth=2.0, markersize=5.2, label="Thông lượng chuẩn hóa", zorder=4)
        ax.plot(x_pos, norm_lat, color=PALETTE["crimson"], marker="s", linestyle="--", linewidth=1.9, markersize=4.8, label="Độ trễ TBT chuẩn hóa", zorder=4)

        lat_ratio = float(lats[-1] / max(lats[0], 1e-6))
        tput_ratio = float(tputs[-1] / max(tputs[0], 1e-6))
        ctx_lbl = f"{best_ctx}" if best_ctx < 1024 else f"{best_ctx // 1024}k"
        dec_r2 = float(fp.get("decode_r2", 0.0))
        dec_mape = fp.get("decode_mape_pct")
        fit_tag = (
            f"MAPE={_vn(float(dec_mape), 1)}%"
            if (dec_r2 < 0.70 and isinstance(dec_mape, (int, float)))
            else f"$R^2$={_vn(dec_r2, 3)}"
        )
        # Place info box in the cleanest open quadrant: middle-left on ultra-flat A100 decode, bottom-right otherwise
        flat_decode = float(norm_lat[0]) > 0.75
        box_xy = (0.04, 0.54) if flat_decode else (0.96, 0.05)
        box_ha, box_va = ("left", "center") if flat_decode else ("right", "bottom")
        ax.text(
            box_xy[0], box_xy[1],
            f"$l_{{\\mathrm{{ctx}}}}$ = {ctx_lbl} | b: {bs[0]}→{bs[-1]}\n"
            f"TBT: {_vn(lats[0], 1)}→{_vn(lats[-1], 1)} ms ({_vn(lat_ratio, 2)}×)\n"
            f"Tput: {_vn(tput_ratio, 1)}× ({fit_tag})",
            transform=ax.transAxes, fontsize=7.8, ha=box_ha, va=box_va,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#D1D5DB", alpha=0.96),
            zorder=6,
        )
        ax.set_xticks(x_pos)
        ax.set_xticklabels([str(b) for b in bs])
        ax.set_ylim(0.0, 1.24)
        ax.yaxis.set_major_formatter(_vn_tick_fmt(1))
    ax.set_title("(b) E1b: Decode theo lô (Fig. 2)")
    ax.set_xlabel("Kích thước lô Decode (b)")
    ax.set_ylabel("Giá trị chuẩn hóa (÷ cực đại)")
    ax.legend(loc="upper left", fontsize=7.8)

    # ---- (c) E2a: Pinned vs Pageable KVCache Bandwidth + Dynamic Eq. (3) ----
    ax = fig.add_subplot(gs[0, 4:6])
    _style_ax(ax, grid_axis="y")
    xfer_recs = [r for r in prof.get("e2_transfer", {}).get("records", []) if not r.get("oom", False)]
    xfer_sum = prof.get("e2_transfer", {}).get("summary", {})
    if xfer_recs:
        # Keep up to 5 context ticks cleanly
        if len(xfer_recs) > 5:
            xfer_recs = xfer_recs[:5]
        labels = [f"{int(r['context_len']) // 1024}k" for r in xfer_recs]
        x = np.arange(len(labels))
        w = 0.20
        h2d_pin = [float(r["h2d_pinned_gbps"]) for r in xfer_recs]
        d2h_pin = [float(r["d2h_pinned_gbps"]) for r in xfer_recs]
        h2d_pag = [float(r["h2d_pageable_gbps"]) for r in xfer_recs]
        d2h_pag = [float(r["d2h_pageable_gbps"]) for r in xfer_recs]

        ax.bar(x - 1.5 * w, h2d_pin, w, label="Pin H2D", color=PALETTE["navy"], edgecolor="white", zorder=3)
        ax.bar(x - 0.5 * w, d2h_pin, w, label="Pin D2H", color=PALETTE["teal"], edgecolor="white", hatch="///", zorder=3)
        ax.bar(x + 0.5 * w, h2d_pag, w, label="Pag H2D", color=PALETTE["silver"], edgecolor=PALETTE["charcoal"], zorder=3)
        ax.bar(x + 1.5 * w, d2h_pag, w, label="Pag D2H", color="#E5E7EB", edgecolor=PALETTE["charcoal"], hatch="...", zorder=3)

        b_min_gbps, b_tag = _resolve_live_b_min_gbps(prof, abl)
        ax.axhline(b_min_gbps, color=PALETTE["crimson"], linestyle="--", linewidth=1.35, zorder=5)

        sp_h2d = float(xfer_sum.get("pinned_vs_pageable_h2d_speedup", 1.0))
        ymax = max(max(h2d_pin), max(d2h_pin), b_min_gbps * 2.0, 8.0)
        ax.set_ylim(0, ymax * 1.62)
        # Put compact info pill cleanly BELOW the top legend (zero overlap with legend or bars!)
        ax.text(
            0.50, 0.74,
            f"Pin/Pag: {_vn(sp_h2d, 2)}× | PT(3) {b_tag}: {_vn(b_min_gbps, 2)} GB/s",
            transform=ax.transAxes, fontsize=7.2, fontweight="bold", color=PALETTE["crimson"],
            ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="#FCA5A5", alpha=0.95),
            zorder=6,
        )
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
    ax.set_title("(c) E2a: Băng thông GPU↔CPU")
    ax.set_xlabel("Ngữ cảnh KVCache (token)")
    ax.set_ylabel("Băng thông (GB/s)")
    ax.legend(loc="upper center", ncol=2, fontsize=7.2, columnspacing=0.6, handlelength=1.2)

    # ---- (d) E2b: Layer-wise Overlap vs Serialized KV Store (Fig. 7) ----
    ax = fig.add_subplot(gs[1, 0:3])
    _style_ax(ax, grid_axis="y")
    lw_recs = [r for r in prof.get("e2_layerwise", {}).get("records", []) if not r.get("oom", False)]
    n_layers = int(arch.get("num_layers", arch.get("num_hidden_layers", 28)))
    if lw_recs:
        labels = [f"{int(r['context_len']) // 1024}k" for r in lw_recs]
        x = np.arange(len(labels))
        w = 0.34
        ser_ms = [max(0.05, float(r["serialized_overhead_ms"])) for r in lw_recs]
        lay_ms = [max(0.05, float(r["layerwise_overhead_ms"])) for r in lw_recs]
        ratios = [float(r.get("overhead_reduction_ratio", 1.0)) for r in lw_recs]

        ax.bar(x - w / 2, ser_ms, w, label="Tuần tự (Serialized D2H)", color=PALETTE["charcoal"], edgecolor="white", hatch="///", zorder=3)
        ax.bar(x + w / 2, lay_ms, w, label=f"Chồng lấp theo lớp ($L_{{layer}}$={n_layers})", color=PALETTE["teal"], edgecolor="white", zorder=3)

        ymax = max(max(ser_ms), max(lay_ms), 2.0)
        ax.set_ylim(0, ymax * 1.34)
        for idx_b, (s_v, l_v, rat) in enumerate(zip(ser_ms, lay_ms, ratios)):
            ax.text(x[idx_b] - w / 2, s_v + ymax * 0.02, _vn(s_v, 1), ha="center", va="bottom", fontsize=8.3, color=PALETTE["charcoal"])
            ax.text(
                x[idx_b] + w / 2 + 0.04, l_v + ymax * 0.02,
                f"{_vn(l_v, 1)}\n({_vn(rat, 1)}×)",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=PALETTE["teal"],
                bbox=dict(boxstyle="round,pad=0.06", facecolor="white", edgecolor="none", alpha=0.80),
            )
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
    ax.set_title("(d) E2b: Chồng lấp theo lớp vs. Tuần tự (Fig. 7)")
    ax.set_xlabel("Độ dài ngữ cảnh lưu KVCache (token)")
    ax.set_ylabel("Phụ phí thời gian (ms)")
    ax.legend(loc="upper left", fontsize=8.5)

    # ---- (e) E3: Physical Coupled vs Disaggregated Decode TBT Spike ----
    ax = fig.add_subplot(gs[1, 3:6])
    _style_ax(ax, grid_axis="y")
    e3_int = prof.get("e3_interference", {})
    modes = e3_int.get("modes", {})
    mode_order = [
        ("disaggregated", "Phân tách"),
        ("coupled_chunked_512", "Chunk-512"),
        ("coupled_prefill_2048", "Ghép 2k"),
        ("coupled_prefill_4096", "Ghép 4k"),
        ("coupled_prefill_8192", "Ghép 8k"),
    ]
    present = [(k, lbl, modes[k]) for k, lbl in mode_order if k in modes and not modes[k].get("oom", False)]
    if present:
        x = np.arange(len(present))
        w = 0.34
        p50s = [max(0.1, float(m["p50_ms"])) for _, _, m in present]
        p99s = [max(0.1, float(m["p99_ms"])) for _, _, m in present]
        spikes = [float(m.get("p99_spike_ratio", 1.0)) for _, _, m in present]

        ax.bar(x - w / 2, p50s, w, label="TBT P50 (trung vị)", color=PALETTE["navy"], edgecolor="white", zorder=3)
        ax.bar(x + w / 2, p99s, w, label="TBT P99 (đuôi trễ)", color=PALETTE["crimson"], edgecolor="white", hatch="///", zorder=3)
        ax.set_yscale("log")
        ymin = max(1.0, min(p50s) * 0.45)
        ymax = max(p99s) * 3.8
        ax.set_ylim(ymin, ymax)

        for i_m, (v50, v99, sp) in enumerate(zip(p50s, p99s, spikes)):
            close_pair = abs(np.log10(v99 / max(v50, 1e-6))) < 0.16
            v50_str = _vn(v50, 1)
            # Keep 4-char labels centered inside dark bar; place wider labels (>=5 chars) cleanly above-left
            if close_pair and len(v50_str) <= 4:
                ax.text(
                    x[i_m] - w / 2,
                    v50 * 0.76,
                    v50_str,
                    ha="center", va="top",
                    fontsize=7.2, color="white", fontweight="bold",
                )
                p99_x = x[i_m] + w / 2
            elif close_pair:
                ax.text(
                    x[i_m] - w / 2 - 0.04,
                    v50 * 1.12,
                    v50_str,
                    ha="right", va="bottom",
                    fontsize=7.4, color=PALETTE["navy"], fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.06", facecolor="white", edgecolor="none", alpha=0.86),
                )
                p99_x = x[i_m] + w / 2 + 0.05
            else:
                ax.text(
                    x[i_m] - w / 2,
                    v50 * 1.12,
                    v50_str,
                    ha="center", va="bottom",
                    fontsize=7.8, color=PALETTE["navy"],
                )
                p99_x = x[i_m] + w / 2
            tag = f"{_vn(v99, 1)} ms\n({_vn(sp, 1)}×)"
            ax.text(
                p99_x,
                v99 * 1.14,
                tag,
                ha="center", va="bottom", fontsize=7.8, fontweight="bold",
                color=PALETTE["crimson"] if i_m >= 2 else PALETTE["charcoal"],
            )
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl, _ in present], fontsize=8.8)

    d_bs = e3_int.get("decode_batch_size", 8)
    d_ctx = e3_int.get("decode_context_len", 2048)
    ax.set_title(f"(e) E3: Nhiễu đuôi TBT (b={d_bs}, $l_{{\\mathrm{{ctx}}}}$={d_ctx})")
    ax.set_xlabel("Chế độ thực thi lô Decode trên GPU")
    ax.set_ylabel("Độ trễ TBT (ms/token, thang log)")
    ax.legend(loc="upper left", fontsize=8.4)

    return _save_fig(fig, fig_dir / "fig1_gpu_profiling.png")


# ---------------------------------------------------------------------------
# Figure 2: Prefix Cache Eviction vs. Mooncake Table 1 (E4)
# ---------------------------------------------------------------------------

def plot_fig2_cache_eviction_table1(results_dir: Path, fig_dir: Path) -> Path:
    """fig2_cache_eviction_table1.png — Prefix hit rate vs capacity (incl. 5,859=3M tok) + Table 1."""
    configure_matplotlib("paper")
    e4 = _load_json(results_dir / "exp_e4_cache.json")
    caps_raw = e4.get("capacities_blocks", ["inf", 100000, 50000, 30000, 10000, 1000])

    # Sort ascending by capacity: 1000 -> 5859 -> 10000 -> 30000 -> 50000 -> 100000 -> inf
    def _cap_sort_key(c: Any) -> float:
        return float("inf") if str(c).lower() == "inf" else float(c)

    order_idx = sorted(range(len(caps_raw)), key=lambda i: _cap_sort_key(caps_raw[i]))
    cap_vals = [caps_raw[i] for i in order_idx]

    def _cap_label(c: Any) -> str:
        if str(c).lower() == "inf":
            return "∞"
        ci = int(c)
        if ci == 5859:
            return "5,9k\n(3M)"
        return f"{ci // 1000}k"

    cap_labels = [_cap_label(c) for c in cap_vals]
    x = np.arange(len(cap_labels))

    paper_ref = e4.get("paper_reference", {})
    paper_caps = paper_ref.get("capacities_blocks", ["inf", 100000, 50000, 30000, 10000, 1000])
    paper_hits = paper_ref.get("hit_rates", {})
    align = e4.get("table1_alignment", {})

    # Map paper Table 1 capacities cleanly onto our sorted x-axis indices
    cap_to_x = {str(c).lower(): idx for idx, c in enumerate(cap_vals)}
    paper_x_idx = []
    paper_src_idx = []
    for src_i, pc in enumerate(paper_caps):
        k = str(pc).lower()
        if k in cap_to_x:
            paper_x_idx.append(cap_to_x[k])
            paper_src_idx.append(src_i)

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.9), sharey=True)
    fig.subplots_adjust(wspace=0.14, top=0.73)
    fig.suptitle(
        "Tái lập Bảng 1 (E4): Tỷ lệ trúng tiền tố KVCache theo dung lượng & Global vs. Local",
        fontsize=12.4,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.97,
    )

    panel_specs = [
        ("toolagent", "(a) toolagent (B=512) & Mốc Bảng 1 [1]", True),
        ("conversation", "(b) conversation (B=512): Global vs. Local", False),
    ]

    policy_cfg = [
        ("lru", "Global LRU", PALETTE["navy"], "-", "o"),
        ("lfu", "Global LFU", PALETTE["teal"], "--", "s"),
        ("length_aware", "Global LengthAware", PALETTE["amber"], "-.", "^"),
    ]

    def _hit_metric(entry: dict[str, Any]) -> float:
        # Prefer strict prefix_hit_rate (S-C5), fallback to block_hit_rate
        return float(entry.get("prefix_hit_rate", entry.get("block_hit_rate", 0.0))) * 100.0

    legend_handles, legend_labels = [], []

    for ax, (tname, title, show_table1) in zip(axes, panel_specs):
        _style_ax(ax, grid_axis="both")
        tdata = e4.get("traces", {}).get(tname, {})
        g_map = tdata.get("global", {})
        l_map = tdata.get("local", {})

        lru_vals = []
        for pol, lbl, col, ls, mk in policy_cfg:
            entries = g_map.get(pol, [])
            if len(entries) == len(order_idx):
                ys = [_hit_metric(entries[i]) for i in order_idx]
                if pol == "lru":
                    lru_vals = ys
                ax.plot(x, ys, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=5.8, zorder=4)

        loc_entries = l_map.get("lru_8nodes", [])
        loc_vals = []
        if len(loc_entries) == len(order_idx):
            loc_vals = [_hit_metric(loc_entries[i]) for i in order_idx]
            ax.plot(x, loc_vals, label="Local LRU (8 nút)", color=PALETTE["slate"], linestyle=":", marker="v", linewidth=1.9, markersize=5.5, zorder=3)

        if show_table1:
            paper_styles = [
                ("lru", "Bảng 1 gốc — LRU", PALETTE["crimson"], "*", 10.0, "full"),
                ("lfu", "Bảng 1 gốc — LFU", PALETTE["ink"], "D", 6.2, "none"),
                ("length_aware", "Bảng 1 gốc — LengthAware", PALETTE["purple"], "x", 7.2, "full"),
            ]
            for pk, plbl, pcol, pmk, pms, pfill in paper_styles:
                p_arr = paper_hits.get(pk, [])
                if p_arr and paper_x_idx:
                    py = [float(p_arr[si]) * 100.0 for si in paper_src_idx]
                    ax.plot(
                        paper_x_idx, py, label=plbl, color=pcol, linestyle="None",
                        marker=pmk, markersize=pms, fillstyle=pfill, markeredgewidth=1.4, zorder=6,
                    )

            mae_lru = float(align.get("toolagent_lru_mae", 0.0)) * 100.0
            mae_lfu = float(align.get("toolagent_lfu_mae", 0.0)) * 100.0
            mae_la = align.get("toolagent_length_aware_mae")
            mae_lines = [
                f"MAE vs. Bảng 1 [1]:",
                f"LRU: {_vn(mae_lru, 2)} đ.% | LFU: {_vn(mae_lfu, 2)} đ.%",
            ]
            if isinstance(mae_la, (int, float)):
                mae_lines.append(f"LengthAware: {_vn(float(mae_la) * 100.0, 2)} đ.%")
            ax.text(
                0.97, 0.05, "\n".join(mae_lines), transform=ax.transAxes,
                fontsize=8.3, ha="right", va="bottom",
                bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#D1D5DB", alpha=0.94),
            )
            legend_handles, legend_labels = ax.get_legend_handles_labels()
        else:
            # Highlight Global vs Local pooling advantage at 5,859 (3M tokens) or 30k in clean upper-left space
            hi_idx = cap_to_x.get("5859", min(2, len(x) - 1))
            if len(lru_vals) > hi_idx and len(loc_vals) > hi_idx:
                gap = lru_vals[hi_idx] - loc_vals[hi_idx]
                if gap > 1.0:
                    ax.annotate(
                        "", xy=(x[hi_idx], lru_vals[hi_idx]), xytext=(x[hi_idx], loc_vals[hi_idx]),
                        arrowprops=dict(arrowstyle="<->", color=PALETTE["crimson"], lw=1.7),
                        zorder=5,
                    )
                    ax.annotate(
                        f"+{_vn(gap, 1)} đ.% (3M tok)\nGlobal vs. Local",
                        xy=(x[hi_idx], lru_vals[hi_idx]),
                        xytext=(max(0.15, x[hi_idx] - 0.65), min(56.0, lru_vals[hi_idx] + 22.0)),
                        fontsize=8.3, fontweight="bold", color=PALETTE["crimson"], ha="left", va="center",
                        bbox=dict(boxstyle="round,pad=0.26", facecolor="white", edgecolor=PALETTE["crimson"], alpha=0.98, lw=0.8),
                        arrowprops=dict(arrowstyle="->", color=PALETTE["crimson"], lw=1.0, connectionstyle="arc3,rad=0.12"),
                        zorder=7,
                    )
            fast_ref = paper_ref.get("fast25_local_vs_global_3m_tokens", {}).get("conversation", {})
            if fast_ref:
                ax.text(
                    0.97, 0.05,
                    f"FAST '25 §2 (3M token):\nGlobal {fast_ref.get('global_3m', 0.32)*100:.0f}% vs. Local {fast_ref.get('local', 0.10)*100:.0f}%",
                    transform=ax.transAxes, fontsize=8.3, ha="right", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#D1D5DB", alpha=0.94),
                )

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(cap_labels, fontsize=8.8)
        ax.set_xlabel("Dung lượng bể KVCache (khối 512 token)")
        ax.set_ylim(0, 66)

    axes[0].set_ylabel("Tỷ lệ trúng tiền tố (%)")
    if legend_handles:
        fig.legend(
            legend_handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 0.895),
            ncol=4, fontsize=8.5, columnspacing=1.0, handlelength=1.8, framealpha=0.95,
        )
    return _save_fig(fig, fig_dir / "fig2_cache_eviction_table1.png")


# ---------------------------------------------------------------------------
# Figure 3: Prefill Scheduling TTFT vs. Mooncake Fig. 8 + Adaptive Proposal C
# ---------------------------------------------------------------------------

def plot_fig3_scheduling_fig8(results_dir: Path, fig_dir: Path) -> Path:
    """fig3_scheduling_fig8.png — Prefill scheduling TTFT + Congested/Adaptive Proposal C."""
    configure_matplotlib("paper")
    e5 = _load_json(results_dir / "exp_e5_scheduling.json")
    prof = _load_json_opt(results_dir / "gpu_profile.json")
    paper_pols = e5.get("paper_reference", {}).get("policies", {})

    sched_order = [
        ("random", "Random"),
        ("load_balancing", "Load\nBal."),
        ("cache_aware", "Cache\nAware"),
        ("kvcache_centric", "KVCache\n(Alg.1)"),
        ("kvcache_adaptive", "Adaptive\n(Prop.C)"),
    ]

    # Check if Wave 1 added an explicit congested/PCIe hotspot profile in E5
    profs = e5.get("profiles", {})
    cong_key = next(
        (k for k in ("congested_pcie", "congested_hotspot", "pcie_congested") if k in profs),
        None,
    )
    has_congested = cong_key is not None

    gpu_short_name = _short_gpu_label(str(prof.get("metadata", {}).get("gpu_name", "GPU thực")), max_len=14)
    gpu_tag = _gpu_short_tag_from_summary(results_dir, prof).replace("\n", " ")

    if has_congested and cong_key is not None:
        prof_specs = [
            ("fast25_reference", "(a) FAST '25 & Hình 8 [1]", True),
            ("gpu_calibrated", f"(b) Hiệu chuẩn {gpu_short_name}", False),
            (cong_key, "(c) Nghẽn PCIe (Đề xuất C)", False),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(11.4, 5.1))
        fig.subplots_adjust(wspace=0.30, top=0.73)
    else:
        prof_specs = [
            ("fast25_reference", "(a) Tham chiếu FAST '25 (8×A800) & Mốc Hình 8 [1]", True),
            ("gpu_calibrated", f"(b) Hiệu chuẩn GPU thực ({gpu_tag})", False),
        ]
        fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.1))
        fig.subplots_adjust(wspace=0.22, top=0.73)

    fig.suptitle(
        "Tái lập Hình 8 (E5): Độ trễ TTFT của 5 chiến lược lập lịch Prefill trên cụm 8P+8D (toolagent)",
        fontsize=12.0,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.97,
    )

    legend_handles, legend_labels = None, None
    bar_colors = [PALETTE["slate"], PALETTE["amber"], PALETTE["teal"], PALETTE["navy"], PALETTE["purple"]]

    for ax, (pname, title, show_paper) in zip(axes, prof_specs):
        _style_ax(ax, grid_axis="y")
        pdata = profs.get(pname, {}).get("traces", {}).get("toolagent", {})
        if not pdata and isinstance(profs.get(pname), dict) and "policies" in profs[pname]:
            pdata = profs[pname]
        pols = pdata.get("policies", {})
        sig = pdata.get("significance", {})
        slo_s = float(pdata.get("ttft_slo_s", 30.0))

        x = np.arange(len(sched_order))
        w = 0.34
        means = [max(0.05, float(pols.get(k, {}).get("ttft_mean_s", {}).get("mean", 0.1))) for k, _ in sched_order]
        ci95s = [float(pols.get(k, {}).get("ttft_mean_s", {}).get("ci95", 0.0)) for k, _ in sched_order]
        yerr_lo = [min(ci, m * 0.50) for m, ci in zip(means, ci95s)]
        yerr_hi = [min(ci, m * 0.80) for m, ci in zip(means, ci95s)]
        p90s = [max(0.05, float(pols.get(k, {}).get("ttft_p90_s", {}).get("mean", 0.1))) for k, _ in sched_order]
        slos = [float(pols.get(k, {}).get("ttft_slo_pct", {}).get("mean", 0.0)) for k, _ in sched_order]

        ax.bar(
            x - w / 2, means, w, yerr=[yerr_lo, yerr_hi], capsize=2.8,
            error_kw={"elinewidth": 1.0, "ecolor": "#1F2937"},
            color=bar_colors, edgecolor="white", alpha=0.92, label="TTFT TB (±95% CI)", zorder=3,
        )
        ax.bar(
            x + w / 2, p90s, w, color=bar_colors, edgecolor=PALETTE["ink"],
            alpha=0.38, hatch="///", label="TTFT P90", zorder=3,
        )
        ax.axhline(slo_s, color=PALETTE["crimson"], linestyle="--", linewidth=1.3, zorder=4, label="Ngưỡng TTFT SLO")

        max_val = max(max(p90s), slo_s, max(m + hi for m, hi in zip(means, yerr_hi)))
        if show_paper and paper_pols:
            px, py = [], []
            for idx_s, (k, _) in enumerate(sched_order):
                if k in paper_pols:
                    px.append(x[idx_s])
                    py.append(float(paper_pols[k]["mean_ttft_s"]))
            if px:
                ax.plot(
                    px, py, color=PALETTE["crimson"], linestyle="None", marker="*", markersize=10.5,
                    markeredgecolor=PALETTE["ink"], markeredgewidth=0.6, label="Bài báo Fig. 8 (TB)", zorder=6,
                )
                max_val = max(max_val, max(py))
                for xi, yi in zip(px, py):
                    ax.text(
                        xi, yi * 1.18, f"{_vn(yi, 1)}s", ha="center", va="bottom",
                        fontsize=8.0, fontweight="bold", color=PALETTE["crimson"],
                        bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.84),
                    )

        ax.set_yscale("log")
        ymin = max(0.10, min(means) * 0.36)
        ax.set_ylim(ymin, max_val * 3.1)

        ax.text(
            len(sched_order) - 0.50, slo_s * 1.08, f"SLO={_vn(slo_s, 0)}s",
            ha="right", va="bottom", fontsize=7.8, fontweight="bold", color=PALETTE["crimson"],
            bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.85),
        )

        for i_s, (m_v, hi_v, slo_v) in enumerate(zip(means, yerr_hi, slos)):
            ax.text(
                x[i_s] - w / 2, (m_v + hi_v) * 1.10, f"{_vn(m_v, 2)}s",
                ha="center", va="bottom", fontsize=7.7, fontweight="bold", color=PALETTE["ink"],
                bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.84),
            )
            ax.text(
                x[i_s], ymin * 1.16, f"{_vn(slo_v, 0)}%",
                ha="center", va="bottom", fontsize=7.6, color=PALETTE["charcoal"],
                bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="#E5E7EB", alpha=0.92),
            )

        speedup = means[0] / max(means[3], 1e-6)
        adp_delta = (means[4] - means[3]) / max(means[3], 1e-6) * 100.0
        sig_kvc = sig.get("kvcache_centric_vs_random", {})
        sig_adp = sig.get("kvcache_adaptive_vs_kvcache_centric", {})
        p_kvc = _format_p_val(sig_kvc.get("wilcoxon_p"))
        p_adp = _format_p_val(sig_adp.get("wilcoxon_p"))
        info_txt = (
            f"KVC vs Rand: {_vn(speedup, 1)}× ({p_kvc})\n"
            f"Adp vs KVC: {_vn(adp_delta, 1, signed=True)}% ({p_adp})"
        )
        ax.text(
            0.97, 0.96, info_txt, transform=ax.transAxes, ha="right", va="top",
            fontsize=7.8, fontweight="bold", color=PALETTE["navy"],
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#D1D5DB", alpha=0.94),
        )

        ax.set_title(title, fontsize=10.4)
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in sched_order], fontsize=7.6 if has_congested else 8.4)
        ax.set_ylabel("TTFT (giây, thang log)")
        if show_paper:
            legend_handles, legend_labels = ax.get_legend_handles_labels()

    if legend_handles:
        fig.legend(
            legend_handles, legend_labels, loc="upper center", bbox_to_anchor=(0.5, 0.895),
            ncol=4, fontsize=8.6, framealpha=0.95,
        )
    return _save_fig(fig, fig_dir / "fig3_scheduling_fig8.png")


# ---------------------------------------------------------------------------
# Figure 4: End-to-End Evaluation (Figs. 11, 12, 13 — E6)
# ---------------------------------------------------------------------------

def plot_fig4_e2e_goodput_figs11_13(results_dir: Path, fig_dir: Path) -> Path:
    """fig4_e2e_goodput_figs11_13.png — 2x3 print-sized E2E evaluation with zero title/legend collisions."""
    configure_matplotlib("paper")
    e6 = _load_json(results_dir / "exp_e6_e2e.json")
    prof = _load_json_opt(results_dir / "gpu_profile.json")
    gpu_lbl = _gpu_short_tag_from_summary(results_dir, prof)

    fig, axes = plt.subplots(2, 3, figsize=(11.5, 7.1))
    fig.subplots_adjust(hspace=0.50, wspace=0.35, top=0.82)
    fig.suptitle(
        "Đánh giá đầu–cuối E6 (Hình 11–13): ArXiv/L-Eval, Ngữ cảnh 16k–128k & Dấu vết thực 20 nút",
        fontsize=12.4,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.97,
    )

    # ---- (a) & (b): E6a Public Datasets (Bottleneck Norm. P90 max(TTFT, TBT) vs RPS) ----
    e6a_handles, e6a_labels = None, None
    for col_idx, (wkey, wtitle) in enumerate(
        [
            ("arxiv", "(a) E6a: ArXiv (~0% cache)"),
            ("leval", "(b) E6a: L-Eval (>80% cache)"),
        ]
    ):
        ax = axes[0, col_idx]
        _style_ax(ax, grid_axis="both")
        wdata = e6.get("e6a_public", {}).get(wkey, {})
        systems = wdata.get("systems", {})
        max_y = 1.35
        for sname in ["vllm_coupled", "vllm_chunked", "mooncake_3p1d", "mooncake_2p2d"]:
            pts = systems.get(sname, {}).get("points", [])
            if not pts:
                continue
            lbl, col, ls, mk = SYSTEM_STYLES[sname]
            xs = [float(p["rps"]) for p in pts]
            # Plot bottleneck SLO ratio max(Norm P90 TTFT, Norm P90 TBT) so both TBT-bound (vLLM)
            # and TTFT-bound (2P+2D on ArXiv) are visually transparent!
            ys = [min(3.4, max(float(p["norm_p90_tbt"]), float(p["norm_p90_ttft"]))) for p in pts]
            max_y = max(max_y, max(ys))
            ax.plot(xs, ys, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=1.9, markersize=5.0, zorder=3)

        ax.axhline(1.0, color=PALETTE["crimson"], linestyle=":", linewidth=1.4, zorder=4)
        ax.text(
            0.98, 1.05, "SLO = 1,0", transform=ax.get_yaxis_transform(), ha="right", va="bottom",
            fontsize=8.0, color=PALETTE["crimson"], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.86),
        )
        gain_31 = float(wdata.get("mooncake_3p1d_gain_vs_vllm_pct", 0.0))
        gain_best = float(wdata.get("mooncake_best_gain_vs_vllm_pct", gain_31))
        g_show = gain_31 if wkey == "arxiv" else gain_best
        paper_g = "+20%" if wkey == "arxiv" else "+40%"
        ax.text(
            0.03, 0.95, f"MC vs vLLM: {_vn(g_show, 1, signed=True)}%\n(Gốc Fig. 11: {paper_g})",
            transform=ax.transAxes, va="top", fontsize=8.0, fontweight="bold", color=PALETTE["navy"],
            bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#D1D5DB", alpha=0.94),
        )
        ax.set_ylim(0, min(3.7, max_y * 1.18))
        ax.yaxis.set_major_formatter(_vn_tick_fmt(1))
        ax.xaxis.set_major_formatter(_vn_tick_fmt(1))
        ax.set_title(wtitle)
        ax.set_xlabel("Tốc độ đến (req/s)")
        ax.set_ylabel("max(Norm P90 TTFT, TBT)")
        if col_idx == 0:
            e6a_handles, e6a_labels = ax.get_legend_handles_labels()

    if e6a_handles:
        fig.legend(
            e6a_handles, e6a_labels, loc="upper center", bbox_to_anchor=(0.36, 0.905),
            ncol=4, fontsize=8.4, columnspacing=0.9, handlelength=1.8, framealpha=0.95,
        )

    # ---- (c) E6b: Simulated Long Context (16k–128k) ----
    ax = axes[0, 2]
    _style_ax(ax, grid_axis="y")
    lc_map = e6.get("e6b_long_context", {}).get("lengths", {})
    lc_keys = [k for k in ["16k", "32k", "64k", "128k"] if k in lc_map]
    if lc_keys:
        x = np.arange(len(lc_keys))
        w = 0.26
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
        ax.bar(x + w, m_rps, w, label="Mooncake", color=PALETTE["navy"], edgecolor="white", zorder=3)

        ymax = max(max(m_rps), max(c_rps), max(v_rps), 0.2)
        ax.set_ylim(0, ymax * 1.44)
        for i_k, (mv, cv, gv) in enumerate(zip(m_rps, c_rps, gains)):
            top_y = max(mv, cv) + ymax * 0.03
            ax.text(
                x[i_k] + w, top_y, f"{_vn(gv, 0, signed=True)}%",
                ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PALETTE["navy"],
                bbox=dict(boxstyle="round,pad=0.06", facecolor="white", edgecolor="none", alpha=0.86),
            )
        ax.set_xticks(x)
        ax.set_xticklabels(lc_keys)
        ax.yaxis.set_major_formatter(_vn_tick_fmt(1))
    ax.set_title("(c) E6b: Ngữ cảnh 16k–128k")
    ax.set_xlabel("Ngữ cảnh (50% cache)")
    ax.set_ylabel("Thông lượng SLO (req/s)")
    ax.legend(loc="upper right", fontsize=7.8)

    # ---- (d) & (e) E6c: Real Trace TTFT & TBT CDFs (20 nodes, Fig. 13) ----
    e6c_ref = e6.get("e6c_real_trace", {}).get("fast25_reference", {}).get("toolagent", {})
    e6c_sys = e6c_ref.get("systems", {})
    ttft_slo = float(e6c_ref.get("ttft_slo_s", 30.0))
    tbt_slo = float(e6c_ref.get("tbt_slo_s", 0.10))

    # (d) TTFT CDF
    ax = axes[1, 0]
    _style_ax(ax, grid_axis="both")
    max_ttft_x = ttft_slo * 1.15
    for sname, short_n in [("mooncake_10p10d", "Mooncake"), ("vllm_chunked_20m", "Chunked"), ("vllm_coupled_20m", "vLLM")]:
        sd = e6c_sys.get(sname, {})
        cdf = sd.get("ttft_cdf", {})
        xs, ys = cdf.get("x", []), cdf.get("cdf", [])
        if xs and ys:
            _, col, ls, _ = SYSTEM_STYLES[sname]
            slo_p = float(sd.get("ttft_slo_pct", {}).get("mean", 0.0))
            ax.plot(xs, [v * 100.0 for v in ys], label=f"{short_n} ({_vn(slo_p, 1)}%)", color=col, linestyle=ls, linewidth=2.0, zorder=3)
            max_ttft_x = max(max_ttft_x, min(ttft_slo * 1.6, float(max(xs))))
    ax.axvline(ttft_slo, color=PALETTE["ink"], linestyle=":", linewidth=1.35, zorder=4)
    ax.text(
        ttft_slo * 0.96, 55.0, f"SLO={_vn(ttft_slo, 0)}s", ha="right", va="center",
        fontsize=8.2, fontweight="bold", color=PALETTE["ink"],
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#D1D5DB", alpha=0.92),
    )
    ax.set_xlim(0, max_ttft_x)
    ax.set_ylim(0, 105)
    ax.set_title("(d) E6c: CDF TTFT (20 nút)")
    ax.set_xlabel("TTFT (giây)")
    ax.set_ylabel("CDF tích lũy (%)")
    ax.legend(loc="lower right", fontsize=7.8)

    # (e) TBT CDF
    ax = axes[1, 1]
    _style_ax(ax, grid_axis="both")
    tbt_cap = max(tbt_slo * 5.0, 0.50)
    for sname, short_n in [("mooncake_10p10d", "Mooncake"), ("vllm_chunked_20m", "Chunked"), ("vllm_coupled_20m", "vLLM")]:
        sd = e6c_sys.get(sname, {})
        cdf = sd.get("tbt_cdf", {})
        xs, ys = cdf.get("x", []), cdf.get("cdf", [])
        if xs and ys:
            _, col, ls, _ = SYSTEM_STYLES[sname]
            slo_p = float(sd.get("tbt_slo_pct", {}).get("mean", 0.0))
            x_clip = [min(v, tbt_cap) for v in xs]
            ax.plot(x_clip, [v * 100.0 for v in ys], label=f"{short_n} ({_vn(slo_p, 1)}%)", color=col, linestyle=ls, linewidth=2.0, zorder=3)
    ax.axvline(tbt_slo, color=PALETTE["crimson"], linestyle=":", linewidth=1.5, zorder=4)
    ax.text(
        tbt_slo * 1.12, 52.0, f"TBT SLO\n= {_vn(tbt_slo, 2)}s", ha="left", va="center",
        fontsize=8.1, fontweight="bold", color=PALETTE["crimson"],
        bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="#FCA5A5", alpha=0.93),
    )
    ax.set_xlim(0, tbt_cap)
    ax.set_ylim(0, 105)
    ax.xaxis.set_major_formatter(_vn_tick_fmt(1))
    ax.set_title("(e) E6c: CDF TBT (Fig. 13)")
    ax.set_xlabel("TBT đại diện yêu cầu (giây)")
    ax.set_ylabel("CDF tích lũy (%)")
    ax.legend(loc="lower right", fontsize=7.8)

    # ---- (f) E6c: Strict Goodput Comparison (FAST '25 Ref vs Dynamic GPU) ----
    ax = axes[1, 2]
    _style_ax(ax, grid_axis="y")
    e6c_gpu = e6.get("e6c_real_trace", {}).get("gpu_calibrated", {}).get("toolagent", {})
    groups = [("FAST '25 Ref\n(8×A800)", e6c_ref), (gpu_lbl, e6c_gpu)]
    x = np.arange(len(groups))
    w = 0.25
    sys_bars = [
        ("vllm_coupled_20m", "vLLM", PALETTE["crimson"], "///"),
        ("vllm_chunked_20m", "Chunked", PALETTE["amber"], ""),
        ("mooncake_10p10d", "Mooncake", PALETTE["navy"], ""),
    ]
    max_gp = 1.0
    for off, (sk, slbl, col, ht) in zip([-w, 0.0, w], sys_bars):
        vals = [float(g.get("systems", {}).get(sk, {}).get("goodput_rps", {}).get("mean", 0.0)) for _, g in groups]
        cis = [min(float(g.get("systems", {}).get(sk, {}).get("goodput_rps", {}).get("ci95", 0.0)), max(0.1, v * 0.2)) for (_, g), v in zip(groups, vals)]
        max_gp = max(max_gp, max(vals) if vals else 1.0)
        ax.bar(x + off, vals, w, yerr=cis, capsize=2.5, label=slbl, color=col, hatch=ht, edgecolor="white", zorder=3)
    ax.set_ylim(0, max_gp * 1.56)
    for gi, (_, g) in enumerate(groups):
        mc_entry = g.get("systems", {}).get("mooncake_10p10d", {}).get("goodput_rps", {})
        mc_v = float(mc_entry.get("mean", 0.0))
        mc_ci = min(float(mc_entry.get("ci95", 0.0)), max(0.1, mc_v * 0.2))
        gain_p = float(g.get("goodput_gain_vs_vllm_pct", 0.0))
        ax.text(
            x[gi] + w, mc_v + mc_ci + max_gp * 0.04, f"{_vn(gain_p, 1, signed=True)}%",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=PALETTE["navy"],
            bbox=dict(boxstyle="round,pad=0.08", facecolor="white", edgecolor="none", alpha=0.90),
        )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in groups], fontsize=8.6)
    ax.set_title("(f) E6c: Goodput (toolagent)")
    ax.set_ylabel("Strict Goodput (req/s)")
    # Compact 1-row top legend sits cleanly in open headroom above BOTH groups (A100 or GTX 1650)!
    ax.legend(loc="upper center", ncol=3, fontsize=7.4, columnspacing=0.65, handlelength=1.35)

    return _save_fig(fig, fig_dir / "fig4_e2e_goodput_figs11_13.png")


# ---------------------------------------------------------------------------
# Figure 5: Early Rejection under Overload & Dynamic P/D Time-Series (E7)
# ---------------------------------------------------------------------------

def plot_fig5_early_rejection_fig9(results_dir: Path, fig_dir: Path) -> Path:
    """fig5_early_rejection_fig9.png — Rejection/Wasted prefill bars + dynamic P/D load time-series."""
    configure_matplotlib("paper")
    e7 = _load_json(results_dir / "exp_e7_early_rejection.json")
    prof_ref = e7.get("profiles", {}).get("fast25_reference", {})
    paper_t3 = e7.get("paper_reference", {})

    fig = plt.figure(figsize=(11.2, 6.7))
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.0, 1.25], hspace=0.45, wspace=0.28, top=0.88)
    fig.suptitle(
        "Tái lập Bảng 3 & Hình 9 (E7): Từ chối sớm dự đoán dưới quá tải 1,5× / 2,0× (8P+8D)",
        fontsize=12.2,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.97,
    )

    scales = [k for k in ["1.5x", "2.0x"] if k in prof_ref]
    scale_labels = [f"Quá tải {s.replace('.', ',')}" for s in scales]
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
    rej_tops: list[float] = [5.0]
    rej_series = []
    for off, (pk, plbl, col, ht) in zip([-w, 0.0, w], pol_specs):
        vals = [float(prof_ref[s]["policies"][pk]["rejection_rate_pct"]["mean"]) for s in scales]
        cis = [min(float(prof_ref[s]["policies"][pk]["rejection_rate_pct"]["ci95"]), max(0.3, v * 0.20)) for s, v in zip(scales, vals)]
        rej_series.append((off, plbl, col, ht, vals, cis))
        rej_tops.extend([v + c for v, c in zip(vals, cis)])
    max_rej = max(rej_tops)
    for off, plbl, col, ht, vals, cis in rej_series:
        ax_a1.bar(
            x + off, vals, w, yerr=cis, capsize=2.5,
            error_kw={"elinewidth": 1.0, "ecolor": "#1F2937"},
            label=plbl, color=col, hatch=ht, edgecolor="white", zorder=3,
        )
        for xi, v, c in zip(x, vals, cis):
            ax_a1.text(xi + off, v + c + max_rej * 0.03, f"{_vn(v, 1)}%", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=PALETTE["ink"])
    ax_a1.set_ylim(0, max_rej * 1.54)
    ax_a1.set_xticks(x)
    ax_a1.set_xticklabels(scale_labels)
    ax_a1.set_ylabel("Tỷ lệ từ chối (%)")
    ax_a1.set_title("(a1) Tỷ lệ từ chối (đối chiếu Bảng 3)")
    ax_a1.legend(loc="upper left", fontsize=7.7)

    if paper_t3:
        ax_a1.text(
            0.98, 0.96,
            f"Bảng 3 (2×): ER -{_vn(paper_t3.get('er_vs_baseline_reduction_pct', 9.85), 1)}%\nPred -{_vn(paper_t3.get('pred_er_vs_baseline_reduction_pct', 14.20), 1)}%",
            transform=ax_a1.transAxes, ha="right", va="top", fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#D1D5DB", alpha=0.93),
        )

    # ---- Left Bottom (a2): Wasted Prefill GPU-seconds ----
    ax_a2 = fig.add_subplot(gs[1, 0])
    _style_ax(ax_a2, grid_axis="y")
    w_tops: list[float] = [10.0]
    w_series = []
    for off, (pk, plbl, col, ht) in zip([-w, 0.0, w], pol_specs):
        vals = [float(prof_ref[s]["policies"][pk]["wasted_prefill_gpu_s"]["mean"]) for s in scales]
        cis = [min(float(prof_ref[s]["policies"][pk]["wasted_prefill_gpu_s"]["ci95"]), max(0.5, v * 0.20)) for s, v in zip(scales, vals)]
        w_series.append((off, plbl, col, ht, vals, cis))
        w_tops.extend([v + c for v, c in zip(vals, cis)])
    max_w = max(w_tops)
    for off, plbl, col, ht, vals, cis in w_series:
        ax_a2.bar(
            x + off, vals, w, yerr=cis, capsize=2.5,
            error_kw={"elinewidth": 1.0, "ecolor": "#1F2937"},
            label=plbl, color=col, hatch=ht, edgecolor="white", zorder=3,
        )
        for xi, v, c in zip(x, vals, cis):
            ax_a2.text(xi + off, v + c + max_w * 0.03, f"{_vn(v, 0)}s", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=PALETTE["ink"])
    ax_a2.set_ylim(0, max_w * 1.42)
    ax_a2.set_xticks(x)
    ax_a2.set_xticklabels(scale_labels)
    ax_a2.set_ylabel("Prefill lãng phí (GPU-s)")
    ax_a2.set_title("(a2) Thời gian GPU Prefill lãng phí")

    if "2.0x" in prof_ref:
        saved_pct = float(prof_ref["2.0x"].get("wasted_prefill_saved_pct", 0.0))
        ax_a2.text(
            0.03, 0.95, f"Predictive ER tiết kiệm (2×): {_vn(saved_pct, 1)}%",
            transform=ax_a2.transAxes, ha="left", va="top", fontsize=8.2, fontweight="bold", color=PALETTE["navy"],
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#D1D5DB", alpha=0.94),
        )

    # ---- Right Top & Bottom (b1, b2): Dynamic Duration P/D Load Time-Series (2.0x) ----
    ov2 = prof_ref.get("2.0x", prof_ref.get(scales[-1], {})) if scales else {}
    sample_ts = ov2.get("policies", {}).get("naive_er", {}).get("timeseries_20min", {})
    t_vals = sample_ts.get("time_s", [])
    win_s = float(sample_ts.get("window_s", t_vals[-1] if t_vals else 1200.0))
    dur_min = win_s / 60.0
    win_lbl = f"{_vn(dur_min, 0)} phút" if dur_min >= 10.0 else f"{_vn(dur_min, 1)} phút"

    ts_panels = [
        (gs[0, 1], "naive_er", f"(b1) Tải P/D ({win_lbl}) — Naive Early Rejection"),
        (gs[1, 1], "predictive_er", f"(b2) Tải P/D ({win_lbl}) — Prediction-based ER"),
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
            ax.plot(t_min, p_load, label="Tải Prefill (%)", color=PALETTE["navy"], linewidth=1.85, zorder=4)
            ax.plot(t_min, d_load, label="Tải Decode (%)", color=PALETTE["crimson"], linestyle="--", linewidth=1.85, zorder=4)
            ax.fill_between(
                t_min, p_load, d_load,
                color=PALETTE["amber"] if pol_k == "naive_er" else PALETTE["teal"],
                alpha=0.16, label="|P − D|", zorder=2,
            )
            ax.set_xlim(0, max(t_min[-1], 0.5))
        osc = float(pol_d.get("pd_imbalance_std", ts.get("pd_imbalance_std", 0.0)))
        corr = float(pol_d.get("pd_load_corr", ts.get("pd_load_corr", 0.0)))
        ax.text(
            0.98, 0.07, f"σ(D) = {_vn(osc, 4)} | r(P,D) = {_vn(corr, 2, signed=True)}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8.2, fontweight="bold", color=PALETTE["ink"],
            bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor="#D1D5DB", alpha=0.94),
        )
        ax.set_ylim(0, 118)
        ax.xaxis.set_major_formatter(_vn_tick_fmt(1))
        ax.set_title(ptitle)
        ax.set_ylabel("Mức tải cụm (%)")
        if pol_k == "predictive_er":
            ax.set_xlabel(f"Thời gian mô phỏng (phút, khung {int(ts.get('bin_s', 10))} giây)")
        ax.legend(loc="upper right", ncol=3, fontsize=7.8, columnspacing=0.8)

    return _save_fig(fig, fig_dir / "fig5_early_rejection_fig9.png")


# ---------------------------------------------------------------------------
# Figure 6: Ablation Sensitivity & Unbiased Real-GPU Calibration Parity Plot
# ---------------------------------------------------------------------------

def plot_fig6_ablations_sensitivity(results_dir: Path, fig_dir: Path) -> Path:
    """fig6_ablations_sensitivity.png — P:D ratio, extended PCIe/RDMA knee, & E3b calibration parity."""
    configure_matplotlib("paper")
    abl = _load_json(results_dir / "exp_ablations.json")
    prof = _load_json_opt(results_dir / "gpu_profile.json")
    gpu_lbl = _gpu_short_tag_from_summary(results_dir, prof).replace("\n", " ")

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 4.7))
    fig.subplots_adjust(wspace=0.52, top=0.82)
    fig.suptitle(
        "Khảo sát cắt bỏ (Ablations) & Kiểm chứng hiệu chuẩn mô phỏng với GPU thực (E3b)",
        fontsize=12.2,
        fontweight="bold",
        color=PALETTE["ink"],
        y=0.97,
    )

    # ---- (a) P:D Ratio Sensitivity (8 nodes) ----
    ax = axes[0]
    _style_ax(ax, grid_axis="both")
    pd_map = abl.get("pd_ratio_sweep", {})
    trace_styles = [
        ("toolagent", "toolagent", PALETTE["navy"], "-", "o"),
        ("conversation", "conversation", PALETTE["teal"], "--", "s"),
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
        ax.errorbar(xs, ys, yerr=es, label=tlbl, color=col, linestyle=ls, marker=mk, linewidth=1.9, markersize=5.4, capsize=2.5, zorder=3)
        best_i = int(np.argmax(ys))
        ax.scatter([xs[best_i]], [ys[best_i]], s=95, facecolors="none", edgecolors=PALETTE["crimson"], linewidths=1.7, zorder=5)
        ax.annotate(
            ratios_lbl[best_i],
            xy=(xs[best_i], ys[best_i]),
            xytext=(xs[best_i] - 0.9 if best_i >= 4 else xs[best_i] + 0.35, ys[best_i] * (0.76 if tname == "conversation" else 1.10)),
            fontsize=8.1, fontweight="bold", color=col,
            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#D1D5DB", alpha=0.93),
            arrowprops=dict(arrowstyle="->", color=col, lw=0.95),
            zorder=6,
        )
    if ratios_lbl:
        ax.set_xticks(np.arange(len(ratios_lbl)))
        ax.set_xticklabels(ratios_lbl, rotation=32, ha="right", fontsize=8.3)
    ax.set_ylim(0, max_gp * 1.28)
    ax.yaxis.set_major_formatter(_vn_tick_fmt(1))
    ax.set_title("(a) Độ nhạy tỷ lệ P:D (8 nút)")
    ax.set_xlabel("Phân bổ nút (P+D = 8)")
    ax.set_ylabel("Strict Goodput (req/s)")
    ax.legend(loc="upper left", fontsize=8.2)

    # ---- (b) Extended Interconnect Bandwidth Knee (1..190 GB/s): TTFT & Goodput ----
    ax = axes[1]
    _style_ax(ax, grid_axis="both")
    bw_map = abl.get("bandwidth_sweep", {})
    bw_styles = [
        ("fast25_reference", "TTFT FAST '25 (70B)", PALETTE["navy"], "-", "o"),
        ("gpu_calibrated", "TTFT GPU hiệu chuẩn", PALETTE["teal"], "--", "s"),
    ]
    max_ttft = 1.0
    min_ttft = 1e9
    min_bw = 5.0
    all_bws: list[float] = []
    for pname, plbl, col, ls, mk in bw_styles:
        rows = bw_map.get(pname, [])
        if not rows:
            continue
        xs = [float(r["bw_gbps"]) for r in rows]
        ys = [max(0.05, float(r["ttft_mean_s"])) for r in rows]
        all_bws = xs
        min_bw = min(min_bw, min(xs))
        max_ttft = max(max_ttft, max(ys))
        min_ttft = min(min_ttft, min(ys))
        ax.plot(xs, ys, label=plbl, color=col, linestyle=ls, marker=mk, linewidth=1.9, markersize=4.8, zorder=4)

    use_log_y = (max_ttft / max(min_ttft, 0.05)) > 12.0
    ax.set_xscale("log")
    ax.set_xlim(min_bw * 0.76, 290.0)
    if use_log_y:
        ax.set_yscale("log")
        ax.set_ylim(max(0.2, min_ttft * 0.5), max_ttft * 5.2)
    else:
        ax.set_ylim(0, max_ttft * 1.38)

    # Overlay FAST '25 Goodput knee cleanly on right Y-axis
    ref_bw_rows = bw_map.get("fast25_reference", [])
    h_all, l_all = ax.get_legend_handles_labels()
    if ref_bw_rows and "goodput_rps" in ref_bw_rows[0]:
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_color(PALETTE["amber"])
        gx = [float(r["bw_gbps"]) for r in ref_bw_rows]
        gy = [float(r["goodput_rps"]) for r in ref_bw_rows]
        ln_gp = ax2.plot(
            gx, gy, label="Goodput FAST '25", color=PALETTE["amber"],
            linestyle="-.", marker="^", linewidth=1.8, markersize=4.8, zorder=5,
        )
        ax2.set_ylabel("Goodput (req/s)", color=PALETTE["amber"], fontsize=9.4, labelpad=3)
        ax2.tick_params(axis="y", colors=PALETTE["amber"], labelsize=8.8)
        ax2.set_ylim(0, max(max(gy), 1.0) * 1.36)
        h_all = h_all + ln_gp
        l_all = l_all + ["Goodput (req/s)"]

    # Place all 4 milestone tags in the dedicated upper sky band (above every TTFT & Goodput curve!)
    milestones = [
        (5.86, "PT(3)\nA800", PALETTE["crimson"], 0.98, "left"),
        (25.0, "PCIe4", PALETTE["slate"], 0.98, "left"),
        (87.0, "4×200G", PALETTE["slate"], 0.89, "right"),
        (190.0, "8×400G", PALETTE["charcoal"], 0.81, "right"),
    ]
    y_lo_ax, y_hi_ax = ax.get_ylim()
    for bw_v, mlbl, mcol, yfrac, align_h in milestones:
        ax.axvline(bw_v, color=mcol, linestyle=":", linewidth=1.1, alpha=0.85, zorder=2)
        if use_log_y:
            y_pos = y_lo_ax * ((y_hi_ax / max(y_lo_ax, 1e-6)) ** yfrac)
        else:
            y_pos = y_lo_ax + (y_hi_ax - y_lo_ax) * yfrac
        x_txt = bw_v * 1.08 if align_h == "left" else bw_v * 0.92
        ax.text(
            x_txt, y_pos, mlbl, fontsize=7.3, fontweight="bold",
            color=mcol, ha=align_h, va="top",
            bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.90),
            zorder=6,
        )
    tick_bws = [b for b in [1.0, 2.5, 5.0, 12.5, 25.0, 50.0, 87.0, 190.0] if not all_bws or b >= min_bw * 0.9]
    ax.set_xticks(tick_bws)
    ax.set_xticklabels([_vn(b, 0) if abs(b - round(b)) < 1e-6 else _vn(b, 1) for b in tick_bws], fontsize=7.9, rotation=26)
    ax.set_title("(b) Băng thông: PCIe vs. RDMA")
    ax.set_xlabel("Băng thông KVCache (GB/s, log)")
    ax.set_ylabel("TTFT TB (giây)" + (" [log]" if use_log_y else ""))
    # Anchor legend cleanly outside plot frame below X-label so zero curves are ever overlapped!
    ax.legend(h_all, l_all, loc="upper center", bbox_to_anchor=(0.50, -0.24), ncol=3, fontsize=7.5, columnspacing=0.8, handlelength=1.5, framealpha=0.95)

    # ---- (c) Unbiased E3b Calibration Parity Plot ----
    ax = axes[2]
    _style_ax(ax, grid_axis="both")
    cal = prof.get("e3_calibration_replay", {})
    recs = cal.get("records", [])
    is_dry = bool(prof.get("metadata", {}).get("dry_run", False))
    if recs:
        x_real = np.array([float(r["real_ttft_ms"]) for r in recs], dtype=np.float64)
        y_pred = np.array([float(r["pred_ttft_ms"]) for r in recs], dtype=np.float64)
        hits = np.array([float(r.get("hit_ratio", 0.0)) * 100.0 for r in recs], dtype=np.float64)

        lim_hi = max(float(x_real.max()), float(y_pred.max()), 50.0) * 1.14
        grid_x = np.linspace(0.0, lim_hi, 80)
        ax.fill_between(grid_x, grid_x * 0.90, grid_x * 1.10, color=PALETTE["light_gray"], alpha=0.65, label="Biên ±10%", zorder=1)
        ax.plot([0.0, lim_hi], [0.0, lim_hi], color=PALETTE["ink"], linestyle="--", linewidth=1.3, label="y = x", zorder=2)

        sc = ax.scatter(
            x_real, y_pred, c=hits, cmap="viridis", vmin=0.0, vmax=100.0,
            s=30, alpha=0.88, edgecolors="white", linewidths=0.45, zorder=4,
        )
        cbar = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.050)
        cbar.set_label("Hit (%)", fontsize=8.4)
        cbar.ax.tick_params(labelsize=7.8)

        r2_cal = float(cal.get("calibration_r2", 0.0))
        mape_cal = float(cal.get("calibration_mape_pct", 0.0))
        p95_err = cal.get("p95_abs_pct_err")
        src_lbl = f"n={len(recs)} ({'Dry-Run' if is_dry else 'GPU thực'})"
        stat_lines = [src_lbl, f"$R^2$ = {_vn(r2_cal, 4)}", f"MAPE = {_vn(mape_cal, 2)}%"]
        if isinstance(p95_err, (int, float)):
            stat_lines.append(f"P95 Err = {_vn(float(p95_err), 1)}%")
        ax.text(
            0.04, 0.95, "\n".join(stat_lines), transform=ax.transAxes, va="top",
            fontsize=8.1, fontweight="bold", color=PALETTE["ink"],
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#D1D5DB", alpha=0.94),
        )
        ax.set_xlim(0, lim_hi)
        ax.set_ylim(0, lim_hi)
        ax.legend(loc="lower right", fontsize=7.9)
    else:
        ax.text(0.5, 0.5, "Chưa có dữ liệu E3b", ha="center", va="center", transform=ax.transAxes)

    ax.set_title("(c) Hiệu chuẩn TTFT (E3b)")
    ax.set_xlabel("TTFT đo thực trên GPU (ms)")
    ax.set_ylabel("TTFT dự đoán (ms)")

    return _save_fig(fig, fig_dir / "fig6_ablations_sensitivity.png")


# ---------------------------------------------------------------------------
# Dedicated Slide-Optimized Large-Font Figures (D-C2: >= 13-16 pt on 16:9)
# ---------------------------------------------------------------------------

def plot_slide_fig5_gpu(results_dir: Path, fig_dir: Path) -> Path:
    """slide_fig5_gpu.png — Large-font 2-panel GPU figure for Slide S05 (12.1x6.85 in slot)."""
    configure_matplotlib("slide")
    prof = _load_json(results_dir / "gpu_profile.json")
    fp = prof.get("fitted_params", {})
    meta = prof.get("metadata", {})
    gpu_lbl = _short_gpu_label(str(meta.get("gpu_name", "GPU thực")), max_len=24)
    model_lbl = _short_model_label(str(prof.get("primary_model", "LLM")))

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 6.2))
    fig.subplots_adjust(wspace=0.28, top=0.84, bottom=0.14)
    fig.suptitle(f"Đo đạc GPU thực: {model_lbl} trên {gpu_lbl}", fontsize=16.5, fontweight="bold", color=PALETTE["ink"], y=0.96)

    # Left: E1 Prefill Latency (0%, 50%, 90% hit)
    ax = axes[0]
    _style_ax(ax, grid_axis="both")
    e1_pf = [r for r in prof.get("e1_prefill", []) if not r.get("oom", False)]
    by_hit: dict[float, list[dict[str, Any]]] = {}
    for r in e1_pf:
        by_hit.setdefault(round(float(r["hit_ratio"]), 2), []).append(r)

    for hr, col, mk, ls in [(0.0, PALETTE["ink"], "o", "-"), (0.50, PALETTE["teal"], "^", "-."), (0.90, PALETTE["crimson"], "v", "-")]:
        recs = sorted(by_hit.get(hr, []), key=lambda r: r["total_len"])
        if not recs:
            continue
        xs = [r["total_len"] / 1024.0 for r in recs]
        ys = [r["mean_ms"] for r in recs]
        ax.plot(xs, ys, label=f"Hit {int(hr * 100)}%", color=col, marker=mk, linestyle=ls, linewidth=2.6, markersize=7.5, zorder=4)

    ax.text(
        0.04, 0.56,
        f"Hồi quy PT (2b):\n$R^2$ = {_vn(fp.get('prefill_r2', 0.0), 4)}\nMAPE = {_vn(fp.get('prefill_mape_pct', 0.0), 1)}%",
        transform=ax.transAxes, fontsize=12.0, fontweight="bold", va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#D1D5DB", alpha=0.95),
    )
    ax.xaxis.set_major_formatter(_vn_tick_fmt(1))
    ax.set_title("(a) Độ trễ Prefill vs. Khớp tiền tố (E1)")
    ax.set_xlabel("Ngữ cảnh đầu vào (×1.024 token)")
    ax.set_ylabel("Độ trễ Prefill (ms)")
    ax.legend(loc="upper left", fontsize=11.8)

    # Right: E3 Physical TBT Tail Spike
    ax = axes[1]
    _style_ax(ax, grid_axis="y")
    modes = prof.get("e3_interference", {}).get("modes", {})
    m_specs = [
        ("disaggregated", "Phân tách"),
        ("coupled_chunked_512", "Chunk-512"),
        ("coupled_prefill_2048", "Ghép 2k"),
        ("coupled_prefill_4096", "Ghép 4k"),
        ("coupled_prefill_8192", "Ghép 8k"),
    ]
    present = [(k, lbl, modes[k]) for k, lbl in m_specs if k in modes and not modes[k].get("oom", False)]
    if present:
        x = np.arange(len(present))
        w = 0.36
        p50s = [max(0.1, float(m["p50_ms"])) for _, _, m in present]
        p99s = [max(0.1, float(m["p99_ms"])) for _, _, m in present]
        spikes = [float(m.get("p99_spike_ratio", 1.0)) for _, _, m in present]
        ax.bar(x - w / 2, p50s, w, label="TBT P50", color=PALETTE["navy"], edgecolor="white", zorder=3)
        ax.bar(x + w / 2, p99s, w, label="TBT P99", color=PALETTE["crimson"], edgecolor="white", hatch="///", zorder=3)
        ax.set_yscale("log")
        ax.set_ylim(max(1.0, min(p50s) * 0.45), max(p99s) * 3.8)
        for i_m, (v99, sp) in enumerate(zip(p99s, spikes)):
            ax.text(
                x[i_m] + w / 2, v99 * 1.15, f"{_vn(v99, 0)} ms\n({_vn(sp, 1)}×)",
                ha="center", va="bottom", fontsize=11.0, fontweight="bold",
                color=PALETTE["crimson"] if i_m >= 2 else PALETTE["charcoal"],
            )
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl, _ in present], fontsize=11.2, rotation=12)
    ax.set_title("(b) Nhiễu đuôi TBT khi ghép chung (E3)")
    ax.set_xlabel("Chế độ thực thi lô Decode")
    ax.set_ylabel("Độ trễ TBT (ms, thang log)")
    ax.legend(loc="upper left", fontsize=11.8)

    return _save_fig(fig, fig_dir / "slide_fig5_gpu.png")


def plot_slide_fig6_e2e(results_dir: Path, fig_dir: Path) -> Path:
    """slide_fig6_e2e.png — Large-font 2-panel E6c figure for Slide S06."""
    configure_matplotlib("slide")
    e6 = _load_json(results_dir / "exp_e6_e2e.json")
    prof = _load_json_opt(results_dir / "gpu_profile.json")
    gpu_lbl = _gpu_short_tag_from_summary(results_dir, prof)

    e6c_ref = e6.get("e6c_real_trace", {}).get("fast25_reference", {}).get("toolagent", {})
    e6c_gpu = e6.get("e6c_real_trace", {}).get("gpu_calibrated", {}).get("toolagent", {})
    e6c_sys = e6c_ref.get("systems", {})
    tbt_slo = float(e6c_ref.get("tbt_slo_s", 0.10))

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 6.2))
    fig.subplots_adjust(wspace=0.26, top=0.84, bottom=0.15)
    fig.suptitle("Đánh giá đầu–cuối E6c trên dấu vết thực toolagent (20 nút)", fontsize=16.5, fontweight="bold", color=PALETTE["ink"], y=0.96)

    # Left: TBT CDF
    ax = axes[0]
    _style_ax(ax, grid_axis="both")
    tbt_cap = max(tbt_slo * 5.0, 0.50)
    for sname, slbl in [("mooncake_10p10d", "Mooncake [10P+10D]"), ("vllm_chunked_20m", "vLLM-Chunked [20M]"), ("vllm_coupled_20m", "vLLM-Coupled [20M]")]:
        sd = e6c_sys.get(sname, {})
        cdf = sd.get("tbt_cdf", {})
        xs, ys = cdf.get("x", []), cdf.get("cdf", [])
        if xs and ys:
            _, col, ls, _ = SYSTEM_STYLES[sname]
            slo_p = float(sd.get("tbt_slo_pct", {}).get("mean", 0.0))
            ax.plot([min(v, tbt_cap) for v in xs], [v * 100.0 for v in ys], label=f"{slbl} ({_vn(slo_p, 1)}%)", color=col, linestyle=ls, linewidth=2.8, zorder=4)
    ax.axvline(tbt_slo, color=PALETTE["crimson"], linestyle=":", linewidth=2.0, zorder=5)
    ax.text(
        tbt_slo * 1.12, 54.0, f"TBT SLO\n= {_vn(tbt_slo, 2)} s", ha="left", va="center",
        fontsize=12.0, fontweight="bold", color=PALETTE["crimson"],
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#FCA5A5", alpha=0.95),
    )
    ax.set_xlim(0, tbt_cap)
    ax.set_ylim(0, 105)
    ax.xaxis.set_major_formatter(_vn_tick_fmt(1))
    ax.set_title("(a) Phân phối CDF TBT (cắt đuôi trễ)")
    ax.set_xlabel("TBT đại diện yêu cầu (giây)")
    ax.set_ylabel("CDF tích lũy (%)")
    ax.legend(loc="lower right", fontsize=11.0)

    # Right: Strict Goodput Comparison
    ax = axes[1]
    _style_ax(ax, grid_axis="y")
    groups = [("FAST '25 Ref\n(8×A800)", e6c_ref), (gpu_lbl, e6c_gpu)]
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
        max_gp = max(max_gp, max(vals) if vals else 1.0)
        ax.bar(x + off, vals, w, label=slbl, color=col, hatch=ht, edgecolor="white", zorder=3)
    ax.set_ylim(0, max_gp * 1.38)
    for gi, (_, g) in enumerate(groups):
        mc_v = float(g.get("systems", {}).get("mooncake_10p10d", {}).get("goodput_rps", {}).get("mean", 0.0))
        gain_p = float(g.get("goodput_gain_vs_vllm_pct", 0.0))
        ax.text(
            x[gi] + w, mc_v + max_gp * 0.04, f"{_vn(gain_p, 1, signed=True)}%",
            ha="center", va="bottom", fontsize=13.0, fontweight="bold", color=PALETTE["navy"],
        )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in groups], fontsize=12.0)
    ax.set_title("(b) Năng lực đạt chuẩn Strict Goodput")
    ax.set_ylabel("Strict Goodput (req/s)")
    ax.legend(loc="upper left", fontsize=11.0)

    return _save_fig(fig, fig_dir / "slide_fig6_e2e.png")


def plot_slide_fig8_er(results_dir: Path, fig_dir: Path) -> Path:
    """slide_fig8_er.png — Large-font 2-panel E7 figure for Slide S08."""
    configure_matplotlib("slide")
    e7 = _load_json(results_dir / "exp_e7_early_rejection.json")
    prof_ref = e7.get("profiles", {}).get("fast25_reference", {})
    ov2 = prof_ref.get("2.0x", {})
    pols = ov2.get("policies", {})

    fig = plt.figure(figsize=(11.6, 6.2))
    gs = gridspec.GridSpec(2, 2, figure=fig, width_ratios=[1.0, 1.25], hspace=0.42, wspace=0.28, top=0.84, bottom=0.12)
    fig.suptitle("Từ chối sớm dự đoán dưới quá tải 2,0× (E7 — Bảng 3 & Hình 9)", fontsize=16.2, fontweight="bold", color=PALETTE["ink"], y=0.96)

    # Left (spanning both rows): Rejection Rate (%) & Wasted Prefill Normalized Comparison
    ax_l = fig.add_subplot(gs[:, 0])
    _style_ax(ax_l, grid_axis="y")
    p_keys = [("none", "Baseline"), ("naive_er", "Naive ER"), ("predictive_er", "Predictive\nER")]
    x = np.arange(len(p_keys))
    rej_pcts = [float(pols.get(k, {}).get("rejection_rate_pct", {}).get("mean", 0.0)) for k, _ in p_keys]
    wasted_s = [float(pols.get(k, {}).get("wasted_prefill_gpu_s", {}).get("mean", 0.0)) for k, _ in p_keys]
    cols = [PALETTE["crimson"], PALETTE["amber"], PALETTE["navy"]]
    hatches = ["///", "...", ""]
    bars = ax_l.bar(x, rej_pcts, width=0.52, color=cols, edgecolor="white", zorder=3)
    for b, h in zip(bars, hatches):
        b.set_hatch(h)
    ymax = max(max(rej_pcts), 5.0)
    ax_l.set_xlim(-0.62, 2.62)
    ax_l.set_ylim(0, ymax * 1.46)
    ax_l.yaxis.set_major_formatter(_vn_tick_fmt(1))
    for xi, r_v, w_v in zip(x, rej_pcts, wasted_s):
        ax_l.text(
            xi, r_v + ymax * 0.03,
            f"{_vn(r_v, 1)}%\n({_vn(w_v, 0)}s)",
            ha="center", va="bottom", fontsize=11.0, fontweight="bold", color=PALETTE["ink"],
        )
    saved = float(ov2.get("wasted_prefill_saved_pct", 0.0))
    rej_delta = float(ov2.get("pred_er_vs_baseline_rej_delta_pct", 0.0))
    ax_l.text(
        0.50, 0.95,
        f"Predictive vs Baseline:\nTừ chối {_vn(rej_delta, 1, signed=True)}% | Tiết kiệm {_vn(saved, 1)}% GPU-s",
        transform=ax_l.transAxes, ha="center", va="top", fontsize=11.2, fontweight="bold", color=PALETTE["navy"],
        bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor="#D1D5DB", alpha=0.95),
    )
    ax_l.set_xticks(x)
    ax_l.set_xticklabels([lbl for _, lbl in p_keys], fontsize=12.0)
    ax_l.set_ylabel("Tỷ lệ từ chối (%)")
    ax_l.set_title("(a) Từ chối & Lãng phí Prefill (2×)")

    # Right Top & Bottom: P/D Load Oscillation Curves
    for row_i, (pk, ptitle, shade_c) in enumerate(
        [
            ("naive_er", "(b1) Naive ER — Dao động tải P/D", PALETTE["amber"]),
            ("predictive_er", "(b2) Predictive ER — Ổn định tải P/D", PALETTE["teal"]),
        ]
    ):
        ax = fig.add_subplot(gs[row_i, 1])
        _style_ax(ax, grid_axis="both")
        pd = pols.get(pk, {})
        ts = pd.get("timeseries_20min", {})
        t_min = [float(t) / 60.0 for t in ts.get("time_s", [])]
        p_load = [float(v) * 100.0 for v in ts.get("prefill_load", [])]
        d_load = [float(v) * 100.0 for v in ts.get("decode_load", [])]
        if t_min and p_load and d_load:
            ax.plot(t_min, p_load, label="Prefill", color=PALETTE["navy"], linewidth=2.3, zorder=4)
            ax.plot(t_min, d_load, label="Decode", color=PALETTE["crimson"], linestyle="--", linewidth=2.3, zorder=4)
            ax.fill_between(t_min, p_load, d_load, color=shade_c, alpha=0.18, zorder=2)
            ax.set_xlim(0, max(t_min[-1], 0.5))
        osc = float(pd.get("pd_imbalance_std", ts.get("pd_imbalance_std", 0.0)))
        ax.text(
            0.98, 0.10, f"σ(D) = {_vn(osc, 4)}", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=11.6, fontweight="bold", color=PALETTE["ink"],
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#D1D5DB", alpha=0.95),
        )
        ax.set_ylim(0, 118)
        ax.xaxis.set_major_formatter(_vn_tick_fmt(1))
        ax.set_ylabel("Tải (%)")
        ax.set_title(ptitle, fontsize=13.5)
        if row_i == 0:
            ax.legend(loc="upper right", ncol=2, fontsize=11.0)
        else:
            ax.set_xlabel("Thời gian (phút)")

    return _save_fig(fig, fig_dir / "slide_fig8_er.png")


# ---------------------------------------------------------------------------
# Public Entrypoint & CLI
# ---------------------------------------------------------------------------

def generate_all_figures(results_dir: Path, fig_dir: Path) -> list[Path]:
    """Generate all 6 paper figures + 3 slide-optimized large-font figures at 300 DPI."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        plot_fig1_gpu_profiling(results_dir, fig_dir),
        plot_fig2_cache_eviction_table1(results_dir, fig_dir),
        plot_fig3_scheduling_fig8(results_dir, fig_dir),
        plot_fig4_e2e_goodput_figs11_13(results_dir, fig_dir),
        plot_fig5_early_rejection_fig9(results_dir, fig_dir),
        plot_fig6_ablations_sensitivity(results_dir, fig_dir),
        plot_slide_fig5_gpu(results_dir, fig_dir),
        plot_slide_fig6_e2e(results_dir, fig_dir),
        plot_slide_fig8_er(results_dir, fig_dir),
    ]
    for p in outputs:
        print(f"[FIG] Saved {p} ({p.stat().st_size / 1024:.1f} KB)")
    return outputs


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Generate 6 publication-quality A4 figures + 3 slide-optimized figures (300 DPI)."
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--fig-dir", type=Path, default=Path("figures"))
    args = parser.parse_args(argv)
    generate_all_figures(results_dir=args.results_dir, fig_dir=args.fig_dir)


if __name__ == "__main__":
    main()
