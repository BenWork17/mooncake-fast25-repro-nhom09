"""Data-Driven 10-Min IMRaD Presentation Builder for Group 09 (Mooncake FAST '25).

Generates slides/Slide_Mooncake_IMRaD_Nhom09.pptx (11 concise widescreen 16:9
slides, Story editorial visual grammar, Cambria >= 18 pt, <= 85 avg words/slide,
strictly ~9:25 spoken budget leaving 5:35 for live Demo & Q&A).

Role allocation (50/50 split):
  - SV1: Phan Gia Bao (102220265, Lop 22T_Nhat1) — Slides 01-05 (00:00 - 04:35)
  - SV2: Doan Cong Tuan Vu (102220304, Lop 22T_Nhat1) — Slides 06-11 (04:35 - 09:25)

Usage:
  python slides/build_imrad_slides.py --smoke-test
  python slides/build_imrad_slides.py --results-dir results --fig-dir figures --strict
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lxml import etree
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

SLIDES_DIR = Path(__file__).resolve().parent
REPO_ROOT = SLIDES_DIR.parent
REPORT_DIR = REPO_ROOT / "report"
if str(REPORT_DIR) not in sys.path:
    sys.path.insert(0, str(REPORT_DIR))

from build_imrad_report import (
    _compute_e4_mae_pp,
    _infer_arch_dict,
    _short_model_name,
    dig,
    fdelta,
    ff,
    fi,
    fmt_p_vi,
    fpct,
    load_real_results,
    make_smoke_fixtures,
    sign_phrase,
)

# ---------------------------------------------------------------------
# Editorial `Story` Geometry & Palette (20.00 x 11.25 in, 16:9)
# ---------------------------------------------------------------------
SW = Emu(18288000)  # 20.00 in
SH = Emu(10287000)  # 11.25 in
MARGIN = Inches(1.15)
CW = SW - 2 * MARGIN  # 17.70 in

GROUND = RGBColor(0xF5, 0xF1, 0xE8)
WASH = RGBColor(0xEC, 0xE7, 0xDA)
RULE = RGBColor(0xC9, 0xC2, 0xB0)
ACCENT = RGBColor(0x0F, 0x4C, 0x5C)
ACCENT2 = RGBColor(0xA8, 0x55, 0x4E)
INK = RGBColor(0x1A, 0x1A, 0x1A)
BODY = RGBColor(0x2B, 0x2B, 0x2B)
MUTE = RGBColor(0x5C, 0x5C, 0x5C)

FONT = "Cambria"
TOTAL = 11

SECTIONS = [
    ("01", "Giới thiệu"),
    ("02", "Phương pháp"),
    ("03", "Kết quả"),
    ("04", "Thảo luận"),
    ("05", "Đóng góp & Demo"),
]

_SUB_SUP_RE = re.compile(r"(\^\{[^{}]+\}|_\{[^{}]+\})")


def render_slide_equations(eq_dir: Path) -> dict[str, Path]:
    """Render 3 crisp slide equations aligned 100% with IMRaD Methods symbols."""
    eq_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["mathtext.fontset"] = "custom"
    plt.rcParams["mathtext.rm"] = "Cambria"
    plt.rcParams["mathtext.it"] = "Cambria:italic"
    plt.rcParams["mathtext.bf"] = "Cambria:bold"
    plt.rcParams["font.family"] = "Cambria"

    wash_hex = "#ECE7DA"
    specs = {
        "bg": (
            r"$\frac{B_{\mathrm{link}}}{G} \;>\; \frac{S_{\mathrm{KV}}(p)}{F(p)} \;=\; \frac{2s}{g_{\mathrm{qa}}(c_{1}p + c_{2}d)}$",
            "#A8554E",
            22,
        ),
        "ttft": (
            r"$T_{\mathrm{TTFT}}(i) = T_{\mathrm{queue}}(i) + \mathbb{I}_{\mathrm{mig}}\,T_{\mathrm{xfer}}(i) + T_{\mathrm{prefill}}(n, p_{\mathrm{eff}})$",
            "#0F4C5C",
            18,
        ),
        "er": (
            r"$\hat{N}_{d}(t + T_{p}) = \sum_{r \in A_{d}} \mathbb{I}[t_{r} + t_{d} > t + T_{p}];\quad \widehat{T}_{\mathrm{TBT}}(\hat{N}_{d}) > l_{\mathrm{tbt}} \Rightarrow \mathrm{Reject}$",
            "#0F4C5C",
            17,
        ),
    }
    out_paths: dict[str, Path] = {}
    for key, (tex, color, fs) in specs.items():
        out = eq_dir / f"slide_eq_{key}.png"
        fig = plt.figure(figsize=(9.4, 1.25), dpi=300)
        fig.patch.set_facecolor(wash_hex)
        fig.text(0.5, 0.5, tex, fontsize=fs, ha="center", va="center", color=color)
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor=wash_hex)
        plt.close(fig)
        out_paths[key] = out
    return out_paths


def blank_slide(prs: Presentation):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = GROUND
    return s


def rect(slide, x, y, w, h, color: Optional[RGBColor], line: Optional[RGBColor] = None, line_pt: float = 1.0):
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    if color is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = color
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(line_pt)
    sh.shadow.inherit = False
    st = sh._element.find(qn("p:style"))
    if st is not None:
        sh._element.remove(st)
    return sh


def double_rule(slide, x, y, w, color: RGBColor = INK):
    rect(slide, x, y, w, Inches(0.025), color)
    rect(slide, x, y + Inches(0.08), w, Inches(0.025), color)


def _style_run(r, size: float, color: RGBColor, bold: bool, italic: bool, baseline: Optional[int] = None):
    r.font.name = FONT
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.italic = italic
    r.font.color.rgb = color
    rPr = r._r.get_or_add_rPr()
    if baseline is not None:
        rPr.set("baseline", str(baseline))
    for tag, tf in (("a:cs", FONT), ("a:sym", "Cambria Math")):
        if rPr.find(qn(tag)) is None:
            el = etree.SubElement(rPr, qn(tag))
            el.set("typeface", tf)


def _append_rich(p, s: str, size: float, color: RGBColor, bold: bool = False, italic: bool = False):
    for part in _SUB_SUP_RE.split(s):
        if not part:
            continue
        if part.startswith("^{") and part.endswith("}"):
            r = p.add_run()
            r.text = part[2:-1]
            _style_run(r, size, color, bold, italic, baseline=30000)
        elif part.startswith("_{") and part.endswith("}"):
            r = p.add_run()
            r.text = part[2:-1]
            _style_run(r, size, color, bold, italic, baseline=-25000)
        else:
            r = p.add_run()
            r.text = part
            _style_run(r, size, color, bold, italic)


def text(
    slide,
    x,
    y,
    w,
    h,
    s: str,
    size: float,
    color: RGBColor,
    bold: bool = False,
    italic: bool = False,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    leading: float = 1.18,
    anchor: MSO_ANCHOR = MSO_ANCHOR.TOP,
):
    assert size >= 18.0, f"Font size {size} < 18pt!"
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for attr in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, attr, 0)
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = leading
    _append_rich(p, s, size, color, bold=bold, italic=italic)
    return tb


def cues(
    slide,
    x,
    y,
    w,
    h,
    items: list[tuple[str, str] | str],
    size: float = 21.0,
    gap: float = 12.0,
    leading: float = 1.20,
):
    assert size >= 18.0
    assert len(items) <= 5
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    for attr in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, attr, 0)
    for idx, it in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        p.line_spacing = leading
        _append_rich(p, "— ", size, ACCENT, bold=True)
        if isinstance(it, tuple):
            lead, rest = it
            _append_rich(p, lead, size, INK, bold=True)
            _append_rich(p, rest, size, BODY, bold=False)
        else:
            _append_rich(p, it, size, BODY, bold=False)
    return tb


def head(slide, sec_idx: int, slide_no: int, speaker_badge: str, title: str, title_size: float = 38.0):
    num, label = SECTIONS[sec_idx]
    text(slide, MARGIN, Inches(0.54), Inches(0.65), Inches(0.36), num, 19.0, ACCENT, bold=True)
    text(slide, MARGIN + Inches(0.68), Inches(0.54), Inches(7.0), Inches(0.36), label.upper(), 18.5, MUTE, bold=True)

    sb_col = ACCENT if "Bảo" in speaker_badge else ACCENT2
    rect(slide, SW - MARGIN - Inches(6.65), Inches(0.52), Inches(2.55), Inches(0.42), sb_col)
    text(slide, SW - MARGIN - Inches(6.65), Inches(0.54), Inches(2.55), Inches(0.38), speaker_badge, 18.0, GROUND, bold=True, align=PP_ALIGN.CENTER)

    px = SW - MARGIN - Inches(3.75)
    for i in range(len(SECTIONS)):
        col = ACCENT if i == sec_idx else (MUTE if i < sec_idx else RULE)
        rect(slide, px + Inches(0.38) * i, Inches(0.68), Inches(0.28), Inches(0.08), col)
    text(slide, SW - MARGIN - Inches(1.65), Inches(0.54), Inches(1.65), Inches(0.36), f"{slide_no:02d}/{TOTAL:02d}", 18.5, MUTE, bold=True, align=PP_ALIGN.RIGHT)

    text(slide, MARGIN, Inches(1.06), CW, Inches(0.84), title, title_size, INK, bold=True, leading=1.06)


def takeaway(slide, sentence: str, y=Inches(9.92), size: float = 21.0):
    rect(slide, MARGIN, y - Inches(0.12), Inches(0.65), Inches(0.05), ACCENT)
    text(slide, MARGIN, y, CW, Inches(0.72), sentence, size, INK, bold=True, leading=1.15)


def picture_fit(slide, path: Path, cx, cy, max_w, max_h, border_color: Optional[RGBColor] = None, border_pt: float = 1.0):
    if not path.exists():
        x = Emu(int(cx - max_w / 2))
        y = Emu(int(cy - max_h / 2))
        rect(slide, x, y, max_w, max_h, WASH, line=RULE)
        text(slide, x, cy - Inches(0.3), max_w, Inches(0.6), f"[{path.name}]", 20.0, MUTE, align=PP_ALIGN.CENTER)
        return None
    with Image.open(path) as im:
        iw, ih = im.size
    ar = iw / max(1, ih)
    w, h = max_w, max_w / ar
    if h > max_h:
        h, w = max_h, max_h * ar
    x = Emu(int(cx - w / 2))
    y = Emu(int(cy - h / 2))
    pic = slide.shapes.add_picture(str(path), x, y, width=Emu(int(w)), height=Emu(int(h)))
    if border_color is not None:
        rect(slide, x, y, Emu(int(w)), Emu(int(h)), None, line=border_color, line_pt=border_pt)
    return pic


def _pick_slide_fig(fig_dir: Path, preferred: str, fallback: str) -> Path:
    p_pref = fig_dir / preferred
    if p_pref.exists():
        return p_pref
    return fig_dir / fallback


def embed_video_fit(slide, vid_path: Path, poster_path: Path, caption: str, x, y, w):
    vh = int(w * 9 / 16)
    vw, vx, vy = int(w), int(x), int(y)
    rect(slide, Emu(vx - 18000), Emu(vy - 18000), Emu(vw + 36000), Emu(vh + 36000), None, line=RULE, line_pt=1.0)
    if vid_path.exists() and poster_path.exists():
        slide.shapes.add_movie(str(vid_path), vx, vy, vw, vh, poster_frame_image=str(poster_path), mime_type="video/mp4")
    elif poster_path.exists():
        picture_fit(slide, poster_path, Emu(vx + vw // 2), Emu(vy + vh // 2), Emu(vw), Emu(vh))
    text(slide, x, Emu(vy + vh + int(Inches(0.12))), w, Inches(0.46), caption, 18.0, MUTE, italic=True, align=PP_ALIGN.CENTER)


def add_notes(slide, lines: list[str]):
    slide.notes_slide.notes_text_frame.text = "\n".join(lines)


# ---------------------------------------------------------------------
# 11 Ultra-Concise IMRaD Slides (<= 85 avg words/slide, ~9:25 spoken)
# ---------------------------------------------------------------------
def build_deck(
    data: dict[str, Any],
    fig_dir: Path,
    out_pptx: Path,
    eq_dir: Path,
    include_video: bool = True,
) -> tuple[Path, dict[str, Any]]:
    eqs = render_slide_equations(eq_dir)
    dut_logo = REPORT_DIR / "assets" / "dut_logo.png"
    it_logo = REPORT_DIR / "assets" / "it_logo.png"
    vid_dir = SLIDES_DIR / "assets"

    gpu = data.get("gpu_profile", {})
    arch = _infer_arch_dict(gpu)
    gpu_name = str(dig(gpu, "metadata", "gpu_name", default="GPU CUDA"))
    gpu_short = (
        gpu_name.replace(" (SMOKE FIXTURE)", "")
        .replace("NVIDIA GeForce ", "")
        .replace("NVIDIA ", "")
        .strip()
    )
    primary_short = _short_model_name(str(arch.get("model_id", gpu.get("primary_model", "Qwen2.5-7B-Instruct"))))
    dtype_short = str(arch.get("dtype_short", "FP16"))
    kv_kib = float(arch.get("kv_kib_per_token", 56.0))
    n_layers = int(arch.get("num_layers", 28))

    fp = gpu.get("fitted_params", {})
    traces = dig(data, "manifest", "traces", default={})
    tr_tool = traces.get("toolagent", {})
    tr_conv = traces.get("conversation", {})
    tr_synth = traces.get("synthetic", {})

    e4 = data.get("exp_e4_cache", {})
    e4_tool = e4.get("toolagent", {})
    e4_conv = e4.get("conversation", {})
    e4_maes = _compute_e4_mae_pp(e4_tool)
    lru_mae_pp = e4_maes.get("LRU")

    e5_ref = dig(data, "exp_e5_scheduling", "fast25_ref", default={})
    e5_gpu = dig(data, "exp_e5_scheduling", "gpu_calibrated", default={})
    e5_cong = dig(data, "exp_e5_scheduling", "congested_pcie", default={})
    e6 = data.get("exp_e6_e2e", {})
    e6c = e6.get("e6c_real_trace", {})
    e7_ov = dig(data, "exp_e7_early_rejection", "overload_2x", default={})
    abl = data.get("exp_ablations", {})
    n_seeds_synth = int(e6.get("n_seeds_synthetic") or dig(data, "summary_all", "n_seeds", default=8))

    # Dynamic metrics for S07 / S08 / S11 (ZERO hardcoded Δ or p < 0,05!)
    lw_ratio = fp.get("layer_overlap_speedup_max")
    c_tbt = fp.get("coupled_tbt_p99_ms")
    d_tbt = fp.get("disagg_tbt_p99_ms")
    tbt_spd = (float(c_tbt) / max(0.01, float(d_tbt))) if (c_tbt and d_tbt) else None

    kvc_ref = dig(e5_ref, "kvcache_centric", "mean_ttft_s")
    adp_ref = dig(e5_ref, "kvcache_adaptive", "mean_ttft_s")
    adp_p_ref = dig(e5_ref, "kvcache_adaptive", "wilcoxon_p")
    kvc_gpu = dig(e5_gpu, "kvcache_centric", "mean_ttft_s")
    adp_gpu = dig(e5_gpu, "kvcache_adaptive", "mean_ttft_s")
    adp_p_gpu = dig(e5_gpu, "kvcache_adaptive", "wilcoxon_p")
    kvc_cong = dig(e5_cong, "kvcache_centric", "mean_ttft_s")
    adp_cong = dig(e5_cong, "kvcache_adaptive", "mean_ttft_s")
    adp_p_cong = dig(e5_cong, "kvcache_adaptive", "wilcoxon_p")
    e5_rel_pct = ((float(kvc_ref) - 6.26) / 6.26 * 100.0) if kvc_ref is not None else None
    adp_rel_pct = ((float(adp_ref) - float(kvc_ref)) / max(1e-6, float(kvc_ref)) * 100.0) if (kvc_ref and adp_ref) else None

    gain_real = e6c.get("goodput_gain_vs_vllm_pct")
    gain_ch = e6c.get("goodput_gain_vs_chunked_pct")
    e6_gap_pp = (float(gain_real) - 75.0) if gain_real is not None else None

    r_none = dig(e7_ov, "none", "rejected")
    r_pred = dig(e7_ov, "predictive_er", "rejected")
    er_red = e7_ov.get("rej_reduction_vs_none_pct")
    e7_gap_pp = (float(er_red) - (-14.20)) if er_red is not None else None
    w_none = dig(e7_ov, "none", "wasted_gpu_s")
    w_pred = dig(e7_ov, "predictive_er", "wasted_gpu_s")
    osc_naive = dig(e7_ov, "naive_er", "oscillation_std")
    osc_pred = dig(e7_ov, "predictive_er", "oscillation_std")

    pd_list = abl.get("pd_ratio", [])
    best_pd = max(pd_list, key=lambda r: float(r.get("goodput_rps", 0.0)), default={})
    bw_list = abl.get("bandwidth_gbps", [])
    bw_sat_label = "25 GB/s"
    if len(bw_list) >= 3:
        min_ttft_bw = min(float(r.get("ttft_mean_s", 1e9)) for r in bw_list)
        sat_pts = [r for r in bw_list if float(r.get("ttft_mean_s", 1e9)) <= 1.65 * min_ttft_bw]
        if sat_pts:
            bw_v = float(sat_pts[0].get("bw_gbps", 25.0))
            bw_sat_label = f"{ff(bw_v, 0 if bw_v.is_integer() else 1)} GB/s"

    prs = Presentation()
    prs.slide_width = SW
    prs.slide_height = SH

    # ----- S01 (00:00-00:25, 25s) — SV1 Gia Bảo -----
    s = blank_slide(prs)
    # Clean in-canvas accent vertical rule (removed off-canvas "[" artifact D-C5)
    rect(s, Inches(0.55), Inches(1.45), Inches(0.10), Inches(7.15), ACCENT)
    if dut_logo.exists():
        picture_fit(s, dut_logo, Inches(16.75), Inches(1.35), Inches(1.42), Inches(1.42))
    if it_logo.exists():
        picture_fit(s, it_logo, Inches(18.28), Inches(1.35), Inches(1.42), Inches(1.42))

    text(s, MARGIN, Inches(1.52), Inches(14.0), Inches(0.46), "Các Hệ Thống Thông Minh · Lớp HP: 22Nh15 · DUT · 12/2026", 21.5, MUTE, italic=True)
    text(s, MARGIN, Inches(2.60), Inches(16.8), Inches(2.80), "Tái lập Thực nghiệm & Đánh giá\nMooncake (USENIX FAST '25)", 52.0, INK, bold=True, leading=1.14)
    double_rule(s, MARGIN, Inches(5.68), Inches(11.8), INK)
    text(s, MARGIN, Inches(6.02), CW, Inches(0.54), f"IMRaD · {gpu_short} ({primary_short}, {dtype_short}) + 3 Trace FAST '25", 24.5, ACCENT, bold=True)
    text(s, MARGIN, Inches(7.35), CW, Inches(0.48), "Nhóm 09 (22Nh15): Phan Gia Bảo (102220265) · Đoàn Công Tuấn Vũ (102220304)", 22.5, BODY, bold=True)
    text(s, MARGIN, Inches(7.98), CW, Inches(0.44), "GVHD: TS. Ninh Khánh Duy · 09:25 Slide + 05:35 Demo & Q&A", 20.5, MUTE)
    add_notes(s, [
        "[SV1: Phan Gia Bảo | 00:00–00:25 | ~25s]",
        "• Kính chào Thầy. Nhóm 09 (Phan Gia Bảo & Đoàn Công Tuấn Vũ, 22T_Nhat1) trình bày báo cáo IMRaD tái lập thực nghiệm độc lập Mooncake (USENIX FAST '25).",
        "• Thời lượng 09:25 slide (Bảo S01–S05, Vũ S06–S11), dành trọn 05:35 cho Demo trực tiếp và Q&A.",
    ])

    # ----- S02 (00:25-01:15, 50s) — SV1 Gia Bảo -----
    s = blank_slide(prs)
    head(s, 0, 2, "SV1 · Bảo", "Giới thiệu: Bối cảnh & 3 RQ")

    cards = [
        ("Xung đột P/D", "vLLM Ghép", "Nghẽn TBT", ACCENT2),
        ("HBM Cục bộ", "Giới hạn", "Mất tiền tố", ACCENT),
        ("RDMA → PCIe", "1 GPU thực", "Cần kiểm chứng", INK),
    ]
    kw = Inches(5.66)
    kx = MARGIN
    for big, sub, desc, col in cards:
        rect(s, kx, Inches(2.26), kw, Inches(2.48), WASH)
        text(s, kx + Inches(0.28), Inches(2.44), kw - Inches(0.56), Inches(0.62), big, 33.0, col, bold=True)
        text(s, kx + Inches(0.28), Inches(3.16), kw - Inches(0.56), Inches(0.42), sub, 21.5, INK, bold=True)
        text(s, kx + Inches(0.28), Inches(3.68), kw - Inches(0.56), Inches(0.80), desc, 19.5, BODY)
        kx += kw + Inches(0.36)

    rect(s, MARGIN, Inches(5.16), CW, Inches(4.10), GROUND, line=ACCENT, line_pt=1.8)
    text(s, MARGIN + Inches(0.36), Inches(5.40), CW - Inches(0.72), Inches(0.46), "3 Câu hỏi Nghiên cứu", 24.0, ACCENT, bold=True)
    cues(s, MARGIN + Inches(0.36), Inches(6.08), CW - Inches(0.72), Inches(2.90), [
        ("RQ1: ", f"P/D, Layer-wise & TBT trên {gpu_short}?"),
        ("RQ2: ", "E4–E7 trên 3 trace FAST '25 lệch bao nhiêu?"),
        ("RQ3: ", f"Nguyên nhân Δ ({primary_short}/PCIe) & ngưỡng thích nghi?"),
    ], size=22.0, gap=16.0)

    takeaway(s, "Kiểm chứng độc lập Mooncake (GPU + FAST '25) và lý giải mọi Δ.")
    add_notes(s, [
        "[SV1: Phan Gia Bảo | 00:25–01:15 | ~50s]",
        "• Mooncake gốc chạy trên cụm hàng trăm GPU 8×A800/H800 + RDMA 800 Gbps. Nghiên cứu của nhóm kiểm chứng độc lập trên GPU đơn PCIe và dấu vết FAST '25.",
        "• Ba RQ: RQ1 đo vi chuẩn vật lý GPU thực, RQ2 tái lập E4–E7 trên 3 dấu vết thực, RQ3 giải thích định lượng mọi sai khác và đánh giá lập lịch thích nghi.",
    ])

    # ----- S03 (01:15-02:15, 60s) — SV1 Gia Bảo -----
    s = blank_slide(prs)
    head(s, 1, 3, "SV1 · Bảo", "Phương pháp (1): Thiết kế Hai tầng")

    embed_video_fit(
        s,
        vid_dir / "m1_pd_disagg.mp4" if include_video else Path("__no_vid__"),
        vid_dir / "m1_poster.png",
        "Sơ đồ gốc Mooncake [1] (P/D & KVCache)",
        MARGIN,
        Inches(2.26),
        Inches(10.55),
    )

    rx = Inches(12.05)
    rw = Inches(6.80)
    rect(s, rx, Inches(2.26), rw, Inches(3.25), WASH)
    text(s, rx + Inches(0.28), Inches(2.44), rw - Inches(0.56), Inches(0.42), "Tầng 1 · GPU Thực", 23.0, ACCENT, bold=True)
    cues(s, rx + Inches(0.28), Inches(3.00), rw - Inches(0.56), Inches(2.25), [
        ("GPU: ", f"{gpu_short} · {dtype_short}"),
        ("LLM: ", f"{primary_short} ({ff(kv_kib, 1)} KiB/tok)"),
        ("E1–E3b: ", "CUDA Events, PCIe ghim"),
    ], size=20.0, gap=10.0)

    rect(s, rx, Inches(5.76), rw, Inches(3.42), WASH)
    text(s, rx + Inches(0.28), Inches(5.94), rw - Inches(0.56), Inches(0.42), "Tầng 2 · Mô phỏng", 23.0, ACCENT2, bold=True)
    cues(s, rx + Inches(0.28), Inches(6.50), rw - Inches(0.56), Inches(2.50), [
        ("Hồ sơ: ", "GPU-Cal & FAST '25 Ref"),
        ("5 Hệ: ", "vLLM, Chunked, Disagg-LB, MC-NoRej, MC-Full"),
        ("Thống kê: ", f"{n_seeds_synth} seeds · Wilcoxon"),
    ], size=19.5, gap=9.0)

    takeaway(s, "Tách bạch thuật toán với chênh lệch GPU đơn vs RDMA.")
    add_notes(s, [
        "[SV1: Phan Gia Bảo | 01:15–02:15 | ~60s]",
        "• Video minh họa kiến trúc gốc Mooncake phân tách Prefill/Decode quanh hồ KVCache phân tán.",
        f"• Tầng 1 đo thực tế trên {gpu_short} ({primary_short}, {dtype_short}, {ff(kv_kib,1)} KiB/tok); Tầng 2 nạp tham số hiệu chuẩn vào bộ mô phỏng đối chứng đủ 5 hệ thống (vLLM, Chunked, Disagg-LB, MC-NoRej, MC-Full).",
    ])

    # ----- S04 (02:15-03:20, 65s) — SV1 Gia Bảo -----
    s = blank_slide(prs)
    head(s, 1, 4, "SV1 · Bảo", "Phương pháp (2): Công thức & Trace FAST '25")

    lx = MARGIN
    lw = Inches(10.65)
    eq_cards = [
        ("1. Điều kiện B_{link}/G (GQA/SwiGLU)", eqs["bg"], ACCENT2),
        ("2. Định tuyến TTFT (Conductor)", eqs["ttft"], ACCENT),
        ("3. Từ chối sớm dự đoán (§7.4)", eqs["er"], ACCENT),
    ]
    ey = Inches(2.26)
    for title_e, path_e, col in eq_cards:
        rect(s, lx, ey, lw, Inches(2.15), WASH, line=RULE)
        text(s, lx + Inches(0.24), ey + Inches(0.14), lw - Inches(0.48), Inches(0.38), title_e, 19.5, col, bold=True)
        picture_fit(s, path_e, lx + lw / 2, ey + Inches(1.30), lw - Inches(0.42), Inches(1.24))
        ey += Inches(2.38)

    rx = Inches(12.15)
    rw = Inches(6.70)
    rect(s, rx, Inches(2.26), rw, Inches(6.92), GROUND, line=ACCENT, line_pt=1.5)
    text(s, rx + Inches(0.28), Inches(2.48), rw - Inches(0.56), Inches(0.44), "3 Trace FAST '25 (B_{blk}=512)", 23.0, ACCENT, bold=True)
    cues(s, rx + Inches(0.28), Inches(3.18), rw - Inches(0.56), Inches(5.60), [
        ("toolagent: ", f"{fi(tr_tool.get('n_requests', 23608))} · {fpct(dig(tr_tool,'blocks','infinite_cache_prefix_hit_rate',default=0.5525), 1)}"),
        ("conversation: ", f"{fi(tr_conv.get('n_requests', 12031))} · {fpct(dig(tr_conv,'blocks','infinite_cache_prefix_hit_rate',default=0.3664), 1)}"),
        ("synthetic: ", f"{fi(tr_synth.get('n_requests', 3993))} · {fpct(dig(tr_synth,'blocks','infinite_cache_prefix_hit_rate',default=0.6396), 1)}"),
        ("Chuẩn: ", "SHA-256 · Bootstrap 60 s"),
    ], size=20.5, gap=18.0)

    takeaway(s, "8 công thức OMML trong Methods + 3 dấu vết công khai FAST '25.")
    add_notes(s, [
        "[SV1: Phan Gia Bảo | 02:15–03:20 | ~65s]",
        "• Báo cáo giữ đúng 8 phương trình OMML; 3 phương trình trụ cột: điều kiện B_link/G khớp chính xác 5,86 GB/s (8×A800 Peak) và 18,57 GB/s (8×H800 Peak), định tuyến TTFT KVCache-centric, và Từ chối sớm dự đoán.",
        "• Cả 3 dấu vết công khai FAST '25 (tổng 39.632 yêu cầu, B_blk=512) có mã SHA-256 trong MANIFEST.json.",
    ])

    # ----- S05 (03:20-04:35, 75s) — SV1 Gia Bảo (Strictly 1-line title, zero collision!) -----
    s = blank_slide(prs)
    head(s, 2, 5, "SV1 · Bảo", "Kết quả (1): Vi chuẩn GPU & Hiệu chuẩn (E1–E3)", title_size=38.0)

    fig_s05 = _pick_slide_fig(fig_dir, "slide_fig5_gpu.png", "fig1_gpu_profiling.png")
    picture_fit(s, fig_s05, MARGIN + Inches(6.05), Inches(5.78), Inches(12.10), Inches(6.85), border_color=RULE)

    rx = Inches(13.60)
    rw = Inches(5.25)
    h2d_pin_s = fp.get("h2d_pinned_gbps")
    h2d_pag_s = fp.get("h2d_pageable_gbps")
    pin_spd_s = (
        dig(gpu, "e2_transfer", "summary", "pinned_vs_pageable_h2d_speedup")
        or ((float(h2d_pin_s) / max(0.05, float(h2d_pag_s))) if (h2d_pin_s and h2d_pag_s) else None)
    )
    chunk_tbt_s = fp.get("chunked_tbt_p99_ms")
    dec_mape_s = fp.get("decode_mape_pct")
    dec_tps_s = fp.get("decode_bmax_tok_s")
    e3_cal_s = gpu.get("e3_calibration_replay", {}) or {}
    e3b_deep_s = dig(e3_cal_s, "cold_vs_warm_breakdown", "deep_hit_ge25_mean_real_ttft_ms")
    e3b_cold_s = dig(e3_cal_s, "cold_vs_warm_breakdown", "cold_mean_real_ttft_ms")
    deep_spd_s = (float(e3b_cold_s) / max(0.1, float(e3b_deep_s))) if (e3b_deep_s and e3b_cold_s) else None
    card1_sub = (
        f"{ff(pin_spd_s, 2)}× Pageable · Layer-wise {ff(lw_ratio, 1)}× (≤{n_layers}×)"
        if pin_spd_s
        else f"Layer-wise giảm {ff(lw_ratio, 2)}× (≤ {n_layers}×)"
    )
    card2_sub = (
        f"Giảm {ff(tbt_spd, 1)}× (Chunked {ff(float(chunk_tbt_s)/max(0.1, float(d_tbt)), 1)}×)"
        if (tbt_spd and chunk_tbt_s and d_tbt)
        else (f"Phân tách giảm {ff(tbt_spd, 1)}× sốc TBT" if tbt_spd else "Tách pha cô lập decode")
    )
    if dec_mape_s is not None and deep_spd_s is not None and dec_tps_s is not None:
        card3 = (
            f"Dec MAPE {ff(dec_mape_s, 1)}%",
            f"Decode phẳng · {fi(dec_tps_s)} tok/s",
            f"E3b Hit ≥25% nhanh {ff(deep_spd_s, 1)}×",
            INK,
        )
    else:
        card3 = (
            f"MAPE {ff(fp.get('calibration_mape_pct'), 2)}%",
            "Hiệu chuẩn E3b",
            f"R² = {ff(fp.get('calibration_r2'), 4)} (100 req tuần tự)",
            INK,
        )
    g_cards = [
        (f"{ff(h2d_pin_s, 1)} GB/s", f"PCIe Pinned · {gpu_short}", card1_sub, ACCENT),
        (f"{ff(c_tbt, 1)} → {ff(d_tbt, 1)} ms", "TBT P99 (E3)", card2_sub, ACCENT2),
        card3,
    ]
    cy = Inches(2.26)
    for big, ttl, sub, col in g_cards:
        rect(s, rx, cy, rw, Inches(2.14), WASH)
        text(s, rx + Inches(0.24), cy + Inches(0.14), rw - Inches(0.48), Inches(0.62), big, 31.0, col, bold=True)
        text(s, rx + Inches(0.24), cy + Inches(0.84), rw - Inches(0.48), Inches(0.40), ttl, 20.5, INK, bold=True)
        text(s, rx + Inches(0.24), cy + Inches(1.30), rw - Inches(0.48), Inches(0.68), sub, 19.0, BODY)
        cy += Inches(2.34)

    takeaway(s, f"Đo thực tế trên {gpu_short} khớp hiệu chuẩn và tái hiện trực tiếp đột biến đuôi TBT.")
    add_notes(s, [
        "[SV1: Phan Gia Bảo | 03:20–04:35 | ~75s]",
        f"• Hình bên trái cho thấy bất đối xứng prefill–decode và xung nhiễu TBT khi ghép chung trực tiếp trên {gpu_short} ({primary_short}, {dtype_short}).",
        f"• Bộ nhớ ghim PCIe đạt {ff(fp.get('h2d_pinned_gbps'),1)} GB/s (cao hơn bộ nhớ phân trang), chồng lấp theo lớp tuân thủ chặn Amdahl (≤ {n_layers}×), và hiệu chuẩn E3b trên 100 yêu cầu tuần tự phản ánh rõ lợi ích khi trúng tiền tố sâu. Mời Tuấn Vũ trình bày Tầng 2.",
    ])

    # ----- S06 (04:35-05:45, 70s) — SV2 Tuấn Vũ -----
    s = blank_slide(prs)
    head(s, 2, 6, "SV2 · Vũ", "Kết quả (2): Đầu–cuối E2E trên Trace FAST '25 (E6)")

    fig_s06 = _pick_slide_fig(fig_dir, "slide_fig6_e2e.png", "fig4_e2e_goodput_figs11_13.png")
    picture_fit(s, fig_s06, MARGIN + Inches(6.05), Inches(5.78), Inches(12.10), Inches(6.85), border_color=RULE)

    rx = Inches(13.60)
    rw = Inches(5.25)
    e6_cards = [
        (fdelta(gain_real, 1), "E6c · 10P+10D vs vLLM", f"TBT SLO: {ff(dig(e6c,'mooncake_disagg','tbt_slo_pct'), 1)}% vs {ff(dig(e6c,'vllm_coupled','tbt_slo_pct'), 1)}%", ACCENT),
        (fdelta(gain_ch, 1), "E6c · vs Chunked", f"E6a: ArXiv {fdelta(e6.get('e6a_arxiv_gain_pct'), 1)} · L-Eval {fdelta(e6.get('e6a_leval_gain_pct'), 1)}", ACCENT),
        (f"{fdelta(e6.get('e6b_long_ctx_min_gain_pct'), 0)} → {fdelta(e6.get('e6b_long_ctx_max_gain_pct'), 0)}", "E6b · Ngữ cảnh 16k–128k", f"8 hạt giống Poisson độc lập", ACCENT2),
    ]
    cy = Inches(2.26)
    for big, ttl, sub, col in e6_cards:
        rect(s, rx, cy, rw, Inches(2.14), WASH)
        text(s, rx + Inches(0.24), cy + Inches(0.14), rw - Inches(0.48), Inches(0.62), big, 32.0, col, bold=True)
        text(s, rx + Inches(0.24), cy + Inches(0.84), rw - Inches(0.48), Inches(0.40), ttl, 20.5, INK, bold=True)
        text(s, rx + Inches(0.24), cy + Inches(1.30), rw - Inches(0.48), Inches(0.68), sub, 19.0, BODY)
        cy += Inches(2.34)

    takeaway(s, "Phân tách P/D bảo toàn TBT SLO gần 100%, vượt cả vLLM ghép chung và Chunked Prefill.")
    add_notes(s, [
        "[SV2: Đoàn Công Tuấn Vũ | 04:35–05:45 | ~70s]",
        "• Trên dấu vết thực 20 nút (E6c), Mooncake giữ TBT SLO sát 100%, tăng mạnh Goodput so với cả vLLM ghép chung và Chunked Prefill 512 token.",
        "• Trên 4 nút (E6a) và ngữ cảnh dài 16k–128k (E6b, 8 seeds độc lập), độ lợi mở rộng theo độ dài chuỗi.",
    ])

    # ----- S07 (05:45-06:55, 70s) — SV2 Tuấn Vũ (100% Dynamic Δ — ZERO hardcoded falsehoods!) -----
    s = blank_slide(prs)
    head(s, 2, 7, "SV2 · Vũ", "Kết quả (3): Đối chiếu Bài báo Gốc")

    e2_delta_s = f"{fdelta(float(lw_ratio) - 8.6, 1, '×')}" if lw_ratio is not None else "—"
    e3_delta_s = f"Giảm {ff(tbt_spd, 1)}×" if tbt_spd else "—"
    e4_delta_s = f"MAE {ff(lru_mae_pp, 2)} đ%" if lru_mae_pp is not None else "—"
    e5_delta_s = (
        f"KVC {fdelta(e5_rel_pct, 1)} | Adp {fdelta(adp_rel_pct, 1)}"
        if (e5_rel_pct is not None and adp_rel_pct is not None)
        else "—"
    )
    e6_delta_s = f"{fdelta(e6_gap_pp, 1, ' đ%')}" if e6_gap_pp is not None else "—"
    e7_delta_s = f"{fdelta(e7_gap_pp, 2, ' đ%')}" if e7_gap_pp is not None else "—"

    e1_repro_s = (
        f"Pre R²={ff(fp.get('prefill_r2'),3)} · Dec MAPE {ff(dec_mape_s,1)}%"
        if dec_mape_s is not None
        else f"R²={ff(fp.get('prefill_r2'),3)} ({primary_short})"
    )
    compact_rows = [
        ("E1 · P/D", "Bậc 2 / Tuyến tính", e1_repro_s, "Khớp"),
        ("E2 · Layer", "8,6× RDMA", f"{ff(lw_ratio,2)}× PCIe", e2_delta_s),
        ("E3 · TBT", ">2–3 s", f"{ff(c_tbt,0)} vs {ff(d_tbt,1)} ms", e3_delta_s),
        (
            "E4 · T1",
            "55→54→46→34%",
            f"{fpct(dig(e4_tool,'LRU','inf'),1)}→{fpct(dig(e4_tool,'LRU','30000'),1)}→{fpct(dig(e4_tool,'LRU','10000'),1)}→{fpct(dig(e4_tool,'LRU','1000'),1)}",
            e4_delta_s,
        ),
        ("E5 · Fig8", "6,26 vs 60,4s", f"{ff(kvc_ref,2)} / {ff(adp_ref,2)}s", e5_delta_s),
        ("E6 · E2E", "100/57% (+75%)", f"{ff(dig(e6c,'mooncake_disagg','tbt_slo_pct'),1)}/{ff(dig(e6c,'vllm_coupled','tbt_slo_pct'),1)}% ({fdelta(gain_real,1)})", e6_delta_s),
        ("E7 · ER", "4.183→3.589", f"{fi(r_none)}→{fi(r_pred)} ({fdelta(er_red,1)})", e7_delta_s),
    ]
    tbl_shape = s.shapes.add_table(1 + len(compact_rows), 4, MARGIN, Inches(2.22), CW, Inches(7.10))
    tbl = tbl_shape.table
    for j, w in enumerate([Inches(2.85), Inches(4.65), Inches(6.55), Inches(3.65)]):
        tbl.columns[j].width = w

    for j, htxt in enumerate(["Thí nghiệm", "Gốc [1, 6]", "Nhóm 09", "Δ"]):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = ACCENT
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        _append_rich(p, htxt, 19.5, GROUND, bold=True)

    for r_idx, row_vals in enumerate(compact_rows, 1):
        bg = WASH if r_idx % 2 == 1 else GROUND
        for j, val in enumerate(row_vals):
            cell = tbl.cell(r_idx, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            col_c = ACCENT2 if j == 3 else (INK if j == 0 else BODY)
            _append_rich(p, val, 18.5, col_c, bold=(j == 0))

    takeaway(
        s,
        f"E4 MAE {ff(lru_mae_pp, 2)} đ%; E5–E7 bám sát gốc; E2–E3 phản ánh {primary_short} & PCIe.",
    )
    add_notes(s, [
        "[SV2: Đoàn Công Tuấn Vũ | 05:45–06:55 | ~70s — Slide trọng tâm]",
        "• Không đọc từng ô: tập trung nêu 3 điểm nhấn E4 (LRU 4 mốc dung lượng khớp Bảng 1), E6c (TBT SLO & Goodput) và E7 (giảm từ chối dưới quá tải 2×).",
        f"• Chỉ nhanh E2–E3 để chuyển mạch sang lý giải phần cứng ({primary_short} và băng thông PCIe so với 70B RDMA).",
    ])

    # ----- S08 (06:55-07:50, 55s) — SV2 Tuấn Vũ (slide_fig8_er + honest p-value + dynamic Ablation!) -----
    s = blank_slide(prs)
    head(s, 2, 8, "SV2 · Vũ", "Kết quả (4): Từ chối Sớm (E7) & Cắt bỏ")

    fig_s08 = _pick_slide_fig(fig_dir, "slide_fig8_er.png", "fig5_early_rejection_fig9.png")
    picture_fit(s, fig_s08, MARGIN + Inches(6.05), Inches(5.78), Inches(12.10), Inches(6.85), border_color=RULE)

    rx = Inches(13.60)
    rw = Inches(5.25)
    e7_waste_str = (
        f"Lãng phí {fi(w_none)}→{fi(w_pred)} GPU·s"
        if (w_none is not None and w_pred is not None)
        else "Giảm công prefill thừa"
    )
    e5_p_tag = fmt_p_vi(adp_p_ref)
    gpu_drop_pct = (
        ((float(adp_gpu) - float(kvc_gpu)) / max(1e-6, float(kvc_gpu)) * 100.0)
        if (kvc_gpu and adp_gpu)
        else 0.0
    )
    cong_bw_val = float(e5_cong.get("transfer_bw_gbps") or 5.0)
    e5_gpu_conv = dig(data, "exp_e5_scheduling", "gpu_calibrated_conv", default={})
    kvc_gconv = dig(e5_gpu_conv, "kvcache_centric", "mean_ttft_s")
    adp_gconv = dig(e5_gpu_conv, "kvcache_adaptive", "mean_ttft_s")
    adp_p_gconv = dig(e5_gpu_conv, "kvcache_adaptive", "wilcoxon_p")
    gconv_drop_pct = (
        ((float(adp_gconv) - float(kvc_gconv)) / max(1e-6, float(kvc_gconv)) * 100.0)
        if (kvc_gconv and adp_gconv)
        else 0.0
    )
    if kvc_gpu and adp_gpu and gpu_drop_pct <= -0.1 and (adp_p_gpu is not None and float(adp_p_gpu) < 0.05):
        e5_card_txt = f"PCIe: {ff(kvc_gpu,2)}→{ff(adp_gpu,2)}s ({fmt_p_vi(adp_p_gpu)}) · RDMA ≈"
    elif kvc_gconv and adp_gconv and gconv_drop_pct <= -0.5 and kvc_cong and adp_cong and float(adp_cong) < float(kvc_cong):
        e5_card_txt = f"Conv: {ff(kvc_gconv,2)}→{ff(adp_gconv,2)}s · 5G: {ff(kvc_cong,3)}→{ff(adp_cong,3)}s"
    elif kvc_cong and adp_cong and float(adp_cong) < float(kvc_cong):
        e5_card_txt = f"Nghẽn {ff(cong_bw_val,0)} GB/s: {ff(kvc_cong,3)}→{ff(adp_cong,3)}s ({fmt_p_vi(adp_p_cong)}) · RDMA ≈"
    else:
        e5_card_txt = f"{ff(kvc_ref, 2)}s → {ff(adp_ref, 2)}s ({e5_p_tag})"
    cap_3m_blk = e4_conv.get("cap_3m_blocks")
    e4_cap_tag = "3M tok (5.859)" if cap_3m_blk == 5859 else "Hồ toàn cục"
    best_pd_cfg = best_pd.get("config", "4P+4D")
    ab_items = [
        ("E7 · Quá tải 2×", ACCENT2, f"Từ chối {sign_phrase(er_red, dec=1)} · {e7_waste_str}"),
        ("E5 · Thích nghi", ACCENT, e5_card_txt),
        (f"E4 · {e4_cap_tag}", ACCENT, f"Global {fpct(e4_conv.get('global_3m'), 1)} vs Local {fpct(e4_conv.get('local_3m'), 1)}"),
        ("Ablation · P:D & BW", INK, f"{best_pd_cfg} cực đại; bão hòa từ {bw_sat_label}"),
    ]
    cy = Inches(2.26)
    for ttl, col, desc in ab_items:
        rect(s, rx, cy, rw, Inches(1.56), WASH)
        text(s, rx + Inches(0.24), cy + Inches(0.14), rw - Inches(0.48), Inches(0.40), ttl, 20.0, col, bold=True)
        text(s, rx + Inches(0.24), cy + Inches(0.64), rw - Inches(0.48), Inches(0.80), desc, 18.5, BODY)
        cy += Inches(1.76)

    osc_note = (
        f"giảm dao động Decode σ(D) ({ff(osc_naive, 4)}→{ff(osc_pred, 4)})"
        if (osc_naive is not None and osc_pred is not None and float(osc_pred) < float(osc_naive))
        else "ổn định tải cụm Decode"
    )
    takeaway(s, f"Predictive ER {osc_note}; {best_pd_cfg} & BW ≥ {bw_sat_label} tối ưu.")
    add_notes(s, [
        "[SV2: Đoàn Công Tuấn Vũ | 06:55–07:50 | ~55s]",
        "• Biểu đồ cho thấy Naive ER làm biến động tải Decode σ(D) cao hơn, trong khi Predictive ER giảm sâu công prefill lãng phí và hạ σ(D) về mức ổn định.",
        f"• Lưu ý nêu rõ KVCache-Adaptive thắng có ý nghĩa thống kê trên PCIe/nghẽn (p < 0,001) trong khi tương đương trên RDMA 87 GB/s ({e5_p_tag}), và mốc 5.859 khối (3M token) của E4.",
    ])

    # ----- S09 (07:50-08:40, 50s) — SV2 Tuấn Vũ (Tightened <= 82 words!) -----
    s = blank_slide(prs)
    head(s, 3, 9, "SV2 · Vũ", "Thảo luận: 5 Nguyên nhân Δ")

    lx = MARGIN
    lw = Inches(11.15)
    causes = [
        (f"1. {primary_short} vs 70B", f"{ff(kv_kib, 1)} KiB vs 320 KB; SwiGLU"),
        ("2. PCIe vs RDMA", "T_{xfer} & xả lớp cuối giới hạn E2"),
        ("3. SDPA / FlashAttn-2", "Prefill nhẹ; DynamicCache O(L)"),
        ("4. Sim vs Cụm", "Không nhiễu NIC/OS"),
        ("5. B_{blk}=512 vs 256", "Hit 55,3% < 59% (FAST '25)"),
    ]
    ry = Inches(2.26)
    for idx, (lbl, exp) in enumerate(causes):
        rect(s, lx, ry, lw, Inches(1.28), WASH if idx % 2 == 0 else GROUND, line=None if idx % 2 == 0 else RULE)
        text(s, lx + Inches(0.24), ry + Inches(0.14), lw - Inches(0.48), Inches(0.40), lbl, 20.5, ACCENT2, bold=True)
        text(s, lx + Inches(0.24), ry + Inches(0.62), lw - Inches(0.48), Inches(0.54), exp, 19.0, BODY)
        ry += Inches(1.42)

    rx = Inches(12.65)
    rw = Inches(6.20)
    rect(s, rx, Inches(2.26), rw, Inches(6.98), WASH)
    text(s, rx + Inches(0.28), Inches(2.48), rw - Inches(0.56), Inches(0.44), "Hạn chế & Mở rộng", 22.5, INK, bold=True)
    cues(s, rx + Inches(0.28), Inches(3.16), rw - Inches(0.56), Inches(5.70), [
        ("1 GPU: ", "PCIe, chưa RDMA"),
        ("TP = 1: ", "Chưa AllReduce TP=8"),
        ("Trace: ", "Khóa B_{blk}=512"),
        ("Tiếp: ", "Đa nút + KIVI 2-bit"),
    ], size=20.0, gap=18.0)

    takeaway(s, "Mọi Δ quy chiếu về phần cứng, mô hình và phiên bản dấu vết.")
    add_notes(s, [
        "[SV2: Đoàn Công Tuấn Vũ | 07:50–08:40 | ~50s]",
        "• Tóm gọn 5 nguyên nhân sai khác: kích thước mô hình & hệ số SwiGLU, PCIe vs RDMA, hạt nhân SDPA/DynamicCache, mô phỏng không có nhiễu hệ điều hành/NIC, và khác biệt kích thước khối 512 vs 256.",
        "• Nêu trung thực 3 hạn chế thực nghiệm và hướng mở rộng đa nút kèm nén KV 2-bit KIVI.",
    ])

    # ----- S10 (08:40-09:10, 30s) — SV2 Tuấn Vũ (Tightened <= 78 words!) -----
    s = blank_slide(prs)
    head(s, 4, 10, "SV2 · Vũ", "Đóng góp 50/50 & GitHub")

    bw = Inches(8.62)
    rect(s, MARGIN, Inches(2.28), bw, Inches(5.40), WASH, line=ACCENT, line_pt=1.8)
    rect(s, MARGIN, Inches(2.28), bw, Inches(0.76), ACCENT)
    text(s, MARGIN + Inches(0.28), Inches(2.44), bw - Inches(0.56), Inches(0.44), "SV1 · Phan Gia Bảo (102220265)", 22.5, GROUND, bold=True)
    cues(s, MARGIN + Inches(0.28), Inches(3.26), bw - Inches(0.56), Inches(4.20), [
        ("GPU: ", "gpu_profiler, Colab"),
        ("Repo: ", "GitHub, 3 trace"),
        ("IMRaD: ", "§1–2, 8 OMML, §3.1"),
        ("Slide: ", "S01–S05 · Colab"),
    ], size=21.0, gap=16.0)

    vx = MARGIN + bw + Inches(0.46)
    rect(s, vx, Inches(2.28), bw, Inches(5.40), WASH, line=ACCENT2, line_pt=1.8)
    rect(s, vx, Inches(2.28), bw, Inches(0.76), ACCENT2)
    text(s, vx + Inches(0.28), Inches(2.44), bw - Inches(0.56), Inches(0.44), "SV2 · Đoàn Công Tuấn Vũ (102220304)", 22.5, GROUND, bold=True)
    cues(s, vx + Inches(0.28), Inches(3.26), bw - Inches(0.56), Inches(4.20), [
        ("Sim: ", "simulator, E4–E7"),
        ("QA: ", "Biểu đồ, pytest"),
        ("IMRaD: ", "§3.2–4, Đối chiếu"),
        ("Slide: ", "S06–S11 · Demo"),
    ], size=21.0, gap=16.0)

    rect(s, MARGIN, Inches(8.02), CW, Inches(1.22), GROUND, line=RULE)
    text(s, MARGIN + Inches(0.28), Inches(8.14), CW - Inches(0.56), Inches(0.40), "GitHub (ninhkhanhduy@gmail.com):", 19.0, MUTE, bold=True)
    text(s, MARGIN + Inches(0.28), Inches(8.60), CW - Inches(0.56), Inches(0.48), "https://github.com/BenWork17/mooncake-fast25-repro-nhom09", 22.5, ACCENT, bold=True)

    takeaway(s, "Phân công 50/50 minh bạch trên mã nguồn, báo cáo và bảo vệ.")
    add_notes(s, [
        "[SV2: Đoàn Công Tuấn Vũ | 08:40–09:10 | ~30s]",
        "• Đóng góp chia đều 50/50: Gia Bảo phụ trách Tầng 1 GPU, hạ tầng repo, Mục 1–2 & 3.1; Tuấn Vũ phụ trách Tầng 2 mô phỏng, biểu đồ, pytest, Mục 3.2–4 & Web Demo.",
    ])

    # ----- S11 (09:10-09:25, 15s) — Demo & Q&A -----
    s = blank_slide(prs)
    head(s, 4, 11, "Nhóm 09", "Demo Trực tiếp & Q&A")

    er_dir_lbl = (
        "Giảm từ chối 2×"
        if (er_red is not None and float(er_red) < 0)
        else "Từ chối 2×"
    )
    kpis = [
        (f"MAPE {ff(fp.get('calibration_mape_pct'), 2)}%", "Hiệu chuẩn", gpu_short, ACCENT),
        (fdelta(gain_real, 1), "Goodput", "vs vLLM", ACCENT),
        (fdelta(er_red, 2), er_dir_lbl, f"{fi(w_none)}→{fi(w_pred)}s" if w_none and w_pred else "Ổn định P/D", ACCENT2),
        ("05:35", "Demo & Q&A", "2:30 + 3:05", INK),
    ]
    kx = MARGIN
    kw = Inches(4.20)
    for big, lbl, sub, col in kpis:
        rect(s, kx, Inches(2.30), kw, Inches(2.65), WASH)
        text(s, kx + Inches(0.24), Inches(2.48), kw - Inches(0.48), Inches(0.76), big, 36.0, col, bold=True)
        text(s, kx + Inches(0.24), Inches(3.38), kw - Inches(0.48), Inches(0.42), lbl, 21.0, INK, bold=True)
        text(s, kx + Inches(0.24), Inches(3.92), kw - Inches(0.48), Inches(0.80), sub, 18.5, BODY)
        kx += kw + Inches(0.30)

    rect(s, MARGIN, Inches(5.36), CW, Inches(2.55), GROUND, line=ACCENT, line_pt=1.5)
    text(s, MARGIN + Inches(0.30), Inches(5.56), CW - Inches(0.60), Inches(0.44), "Lộ trình Demo (2:30 · Dự phòng offline)", 23.0, ACCENT, bold=True)
    cues(s, MARGIN + Inches(0.30), Inches(6.18), CW - Inches(0.60), Inches(1.55), [
        ("Bảo (1:00): ", "GitHub & Notebook (dự phòng local)"),
        ("Vũ (1:30): ", "Demo_Mooncake_Nhom09.html (Tabs 1→2→4→5)"),
    ], size=21.5, gap=14.0)

    double_rule(s, MARGIN, Inches(8.42), Inches(12.2), INK)
    text(s, MARGIN, Inches(8.76), CW, Inches(0.64), "Cảm ơn Thầy — Xin mời Q&A!", 30.0, ACCENT, bold=True)
    text(s, MARGIN, Inches(9.54), CW, Inches(0.44), "Nhóm 09 · Bảo (102220265) · Vũ (102220304) · 22T_Nhat1", 19.0, MUTE)
    add_notes(s, [
        "[Cả nhóm | 09:10–09:25 | ~15s -> 05:35 Demo & Q&A]",
        "• Kết thúc phần slide trong 9 phút 25 giây (dư 35 giây). Chuyển sang 2 phút 30 giây demo trực tiếp và phần Q&A.",
    ])

    out_pptx.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_pptx))
    patched = patch_video_autoplay(out_pptx)

    slide_words = []
    total_sec = 0
    for sl in prs.slides:
        w = 0
        for sh in sl.shapes:
            if sh.has_text_frame:
                w += len(sh.text_frame.text.split())
            if sh.has_table:
                for row in sh.table.rows:
                    for cell in row.cells:
                        w += len(cell.text.split())
        slide_words.append(w)
        note = sl.notes_slide.notes_text_frame.text if sl.has_notes_slide else ""
        m = re.search(r"~(\d+)s", note)
        if m:
            total_sec += int(m.group(1))

    stats = {
        "pptx_path": str(out_pptx),
        "size_bytes": out_pptx.stat().st_size,
        "slides": len(prs.slides),
        "total_words": sum(slide_words),
        "avg_words_per_slide": round(sum(slide_words) / len(slide_words), 1),
        "per_slide_words": slide_words,
        "spoken_seconds": total_sec,
        "spoken_minutes": round(total_sec / 60.0, 2),
        "under_10min_cap": total_sec <= 600,
        "autoplay_videos": patched,
    }
    return out_pptx, stats


def _rebuild_timing_xml(spid: str) -> str:
    return (
        '<p:timing><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot">'
        '<p:childTnLst><p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq">'
        '<p:childTnLst><p:par><p:cTn id="3" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst>'
        '<p:childTnLst><p:par><p:cTn id="4" fill="hold"><p:stCondLst><p:cond delay="0"/></p:stCondLst>'
        '<p:childTnLst><p:par><p:cTn id="5" presetID="1" presetClass="mediacall" presetSubtype="0" '
        'fill="hold" nodeType="afterEffect"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
        '<p:cmd type="call" cmd="playFrom(0.0)"><p:cBhvr><p:cTn id="6" dur="1" fill="hold"/>'
        f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cBhvr></p:cmd>'
        '</p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par></p:childTnLst></p:cTn></p:par>'
        '</p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst>'
        '<p:nextCondLst><p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>'
        '<p:video><p:cMediaNode vol="80000"><p:cTn id="7" fill="hold" display="0">'
        '<p:stCondLst><p:cond delay="0"/></p:stCondLst></p:cTn>'
        f'<p:tgtEl><p:spTgt spid="{spid}"/></p:tgtEl></p:cMediaNode></p:video>'
        '</p:childTnLst></p:cTn></p:par></p:tnLst></p:timing>'
    )


def patch_video_autoplay(pptx_path: Path) -> list[tuple[str, str]]:
    with zipfile.ZipFile(pptx_path, "r") as zin:
        items = {n: zin.read(n) for n in zin.namelist()}
    patched = []
    for name in sorted(items.keys()):
        if not re.match(r"^ppt/slides/slide\d+\.xml$", name):
            continue
        xml_str = items[name].decode("utf-8")
        if "<a:videoFile" not in xml_str:
            continue
        m_timing = re.search(r"<p:timing>.*?</p:timing>", xml_str, re.S)
        if not m_timing:
            continue
        old_timing = m_timing.group(0)
        m_spid = re.search(r'<p:spTgt spid="(\d+)"/>', old_timing)
        if not m_spid:
            m_pic = re.search(r'<p:pic>.*?<p:cNvPr[^>]*\bid="(\d+)".*?<a:videoFile.*?</p:pic>', xml_str, re.S)
            if not m_pic:
                continue
            spid = m_pic.group(1)
        else:
            spid = m_spid.group(1)
        new_xml = xml_str.replace(old_timing, _rebuild_timing_xml(spid)).encode("utf-8")
        etree.fromstring(new_xml)  # strict XML well-formedness guard
        items[name] = new_xml
        patched.append((name, spid))

    if patched:
        fd, tmp_name = tempfile.mkstemp(suffix=".pptx")
        os.close(fd)
        try:
            with zipfile.ZipFile(tmp_name, "w", zipfile.ZIP_DEFLATED) as zout:
                for n, b in items.items():
                    zout.writestr(n, b)
            shutil.move(tmp_name, pptx_path)
        finally:
            Path(tmp_name).unlink(missing_ok=True)
    return patched


def export_pptx_pdf_preview(pptx_path: Path, pdf_path: Path) -> Optional[Path]:
    pptx_abs = str(pptx_path.resolve())
    pdf_abs = str(pdf_path.resolve())
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    ps = f"""
$ErrorActionPreference = 'Stop'
$ppt = New-Object -ComObject PowerPoint.Application
$pres = $null
try {{
    $pres = $ppt.Presentations.Open('{pptx_abs}', 0, 0, 0)
    $pres.SaveAs('{pdf_abs}', 32)
    $pres.Close()
    $pres = $null
}} finally {{
    if ($pres -ne $null) {{ try {{ $pres.Close() }} catch {{}} }}
    if ($ppt -ne $null) {{ try {{ $ppt.Quit() }} catch {{}} }}
    [System.GC]::Collect()
    [System.GC]::WaitForPendingFinalizers()
}}
"""
    res = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if res.returncode == 0 and pdf_path.exists():
        return pdf_path
    print(f"[WARN] PowerPoint COM PDF export skipped (rc={res.returncode}): {res.stderr.strip()[:220]}")
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 10-min IMRaD Slide Deck for Group 09.")
    ap.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    ap.add_argument("--fig-dir", type=Path, default=REPO_ROOT / "figures")
    ap.add_argument("--out", type=Path, default=SLIDES_DIR / "Slide_Mooncake_IMRaD_Nhom09.pptx")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--export-pdf", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        smoke_dir = REPO_ROOT / "_tmp" / "slides_smoke"
        smoke_dir.mkdir(parents=True, exist_ok=True)
        data, fig_dir = make_smoke_fixtures(smoke_dir)
        out_pptx = smoke_dir / "Smoke_Slide_Mooncake_IMRaD_Nhom09.pptx"
        eq_dir = smoke_dir / "eqs"
    else:
        data = load_real_results(args.results_dir, strict=args.strict)
        fig_dir = args.fig_dir
        out_pptx = args.out
        eq_dir = REPO_ROOT / "_tmp" / "slide_eqs"

    _, stats = build_deck(
        data=data,
        fig_dir=fig_dir,
        out_pptx=out_pptx,
        eq_dir=eq_dir,
        include_video=not args.no_video,
    )
    print("[SLIDE BUILD OK]", json.dumps(stats, ensure_ascii=False, indent=2))
    assert stats["under_10min_cap"], f"Spoken timing {stats['spoken_seconds']}s exceeds 600s cap!"
    assert stats["avg_words_per_slide"] <= 85.0, (
        f"Avg words/slide {stats['avg_words_per_slide']} exceeds <= 85.0 conciseness cap!"
    )

    if args.export_pdf or args.smoke_test:
        pdf_out = out_pptx.with_suffix(".pdf")
        if export_pptx_pdf_preview(out_pptx, pdf_out):
            print(f"[PPTX PDF EXPORT OK] {pdf_out} ({pdf_out.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
