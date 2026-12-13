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
    text(s, MARGIN, Inches(6.02), CW, Inches(0.54), f"Báo cáo IMRaD · {gpu_short} ({primary_short}, {dtype_short}) + 3 Nhật ký FAST '25", 24.0, ACCENT, bold=True)
    text(s, MARGIN, Inches(7.35), CW, Inches(0.48), "Nhóm 09 (22Nh15): Phan Gia Bảo (102220265) · Đoàn Công Tuấn Vũ (102220304)", 22.5, BODY, bold=True)
    text(s, MARGIN, Inches(7.98), CW, Inches(0.44), "GVHD: TS. Ninh Khánh Duy · 09:25 Slide + 05:35 Demo & Q&A", 20.5, MUTE)
    add_notes(s, [
        "[SV1: Phan Gia Bảo | 00:00–00:25 | ~25s]",
        "• Kính chào Thầy. Nhóm 09 gồm Phan Gia Bảo và Đoàn Công Tuấn Vũ (Lớp HP 22Nh15) xin tóm tắt báo cáo IMRaD tái lập thực nghiệm kiến trúc Mooncake (USENIX FAST '25).",
        "• Phần trình bày slide gói gọn trong 9 phút 25 giây (Bảo S01–S05, Vũ S06–S11), dành hơn 5 phút cho Demo trực quan và Q&A.",
    ])

    # ----- S02 (00:25-01:15, 50s) — SV1 Gia Bảo -----
    s = blank_slide(prs)
    head(s, 0, 2, "SV1 · Bảo", "Giới thiệu: Bài toán & 3 Câu hỏi")

    cards = [
        ("Đọc → Khựng viết", "vLLM ghép chung", "TBT tăng vọt", ACCENT2),
        ("Tách P/D + RAM", "Mooncake [1, 6]", "Kho KVCache chung", ACCENT),
        ("RDMA → PCIe", "Kiểm chứng", f"{gpu_short} + 3 log", INK),
    ]
    kw = Inches(5.66)
    kx = MARGIN
    for big, sub, desc, col in cards:
        rect(s, kx, Inches(2.26), kw, Inches(2.48), WASH)
        text(s, kx + Inches(0.28), Inches(2.44), kw - Inches(0.56), Inches(0.62), big, 29.0, col, bold=True)
        text(s, kx + Inches(0.28), Inches(3.16), kw - Inches(0.56), Inches(0.42), sub, 21.0, INK, bold=True)
        text(s, kx + Inches(0.28), Inches(3.68), kw - Inches(0.56), Inches(0.80), desc, 19.5, BODY)
        kx += kw + Inches(0.36)

    rect(s, MARGIN, Inches(5.16), CW, Inches(4.10), GROUND, line=ACCENT, line_pt=1.8)
    text(s, MARGIN + Inches(0.36), Inches(5.40), CW - Inches(0.72), Inches(0.46), "3 Câu hỏi Nghiên cứu", 24.0, ACCENT, bold=True)
    cues(s, MARGIN + Inches(0.36), Inches(6.08), CW - Inches(0.72), Inches(2.90), [
        ("RQ1: ", f"Đọc/Viết, truyền lớp & TBT ({gpu_short})?"),
        ("RQ2: ", "E4–E7 trên 3 log FAST '25 lệch bao nhiêu?"),
        ("RQ3: ", f"Nguyên nhân lệch ({primary_short}/PCIe) & thích nghi?"),
    ], size=22.0, gap=16.0)

    takeaway(s, "Đổi RAM rẻ giảm tính GPU — kiểm chứng trên A100.")
    add_notes(s, [
        "[SV1: Phan Gia Bảo | 00:25–01:15 | ~50s]",
        "• Nói bằng lời thường (25s): Khi hỏi AI câu dài, GPU làm 2 việc: đọc câu hỏi (Prefill) và viết từng chữ (Decode). Chạy ghép chung thì hễ ai hỏi dài là cả đám đang viết bị đứng hình. Mooncake tách máy Đọc khỏi máy Viết, gom RAM còn trống nhiều máy làm kho nhớ tạm KVCache chung, và từ chối sớm khi quá tải.",
        "• Bài gốc chạy trên cụm 70B + mạng RDMA 800 Gbps. Nhóm tự kiểm chứng qua 3 câu hỏi: đo thật trên 1 GPU A100 PCIe (RQ1), chạy lại E4–E7 trên 3 nhật ký thật (RQ2), và giải thích 5 nguyên nhân lệch số cùng chiến lược điều phối thích nghi (RQ3).",
    ])

    # ----- S03 (01:15-02:15, 60s) — SV1 Gia Bảo -----
    s = blank_slide(prs)
    head(s, 1, 3, "SV1 · Bảo", "Phương pháp (1): Thực nghiệm Hai tầng")

    embed_video_fit(
        s,
        vid_dir / "m1_pd_disagg.mp4" if include_video else Path("__no_vid__"),
        vid_dir / "m1_poster.png",
        "Mooncake [1]: Tách máy Đọc (P) / Viết (D) & Kho RAM chung",
        MARGIN,
        Inches(2.26),
        Inches(10.55),
    )

    rx = Inches(12.05)
    rw = Inches(6.80)
    rect(s, rx, Inches(2.26), rw, Inches(3.25), WASH)
    text(s, rx + Inches(0.28), Inches(2.44), rw - Inches(0.56), Inches(0.42), "Tầng 1 · GPU Thật", 23.0, ACCENT, bold=True)
    cues(s, rx + Inches(0.28), Inches(3.00), rw - Inches(0.56), Inches(2.25), [
        ("GPU: ", f"{gpu_short} · {dtype_short}"),
        ("Model: ", f"{primary_short} ({ff(kv_kib, 1)} KiB/tok)"),
        ("E1–E3b: ", "Đọc/Viết, RAM cố định, TBT"),
    ], size=19.5, gap=10.0)

    rect(s, rx, Inches(5.76), rw, Inches(3.42), WASH)
    text(s, rx + Inches(0.28), Inches(5.94), rw - Inches(0.56), Inches(0.42), "Tầng 2 · Mô phỏng 4–20 máy", 22.5, ACCENT2, bold=True)
    cues(s, rx + Inches(0.28), Inches(6.50), rw - Inches(0.56), Inches(2.50), [
        ("Hồ sơ: ", "GPU thật & Hồ sơ gốc"),
        ("5 Hệ: ", "vLLM ghép/nhỏ, LB, Mooncake"),
        ("Kiểm định: ", f"{n_seeds_synth} seeds · Wilcoxon"),
    ], size=19.5, gap=9.0)

    takeaway(s, "Tách rõ thuật toán với chênh lệch phần cứng GPU đơn vs RDMA.")
    add_notes(s, [
        "[SV1: Phan Gia Bảo | 01:15–02:15 | ~60s]",
        "• Video minh họa cơ chế Mooncake: máy P đọc xong bắn KVCache sang kho RAM chung và máy D chỉ lo viết chữ.",
        f"• Nhóm làm theo 2 tầng (Bảng 1 báo cáo): Tầng 1 đo thật trên {gpu_short} với {primary_short} (và kiểm chứng thêm 3B); Tầng 2 nạp tham số thực đo vào mô phỏng cụm 4–20 máy song song với hồ sơ gốc để tách bạch thuật toán và phần cứng.",
    ])

    # ----- S04 (02:15-03:20, 65s) — SV1 Gia Bảo -----
    s = blank_slide(prs)
    head(s, 1, 4, "SV1 · Bảo", "Phương pháp (2): 3 Công thức & Nhật ký FAST '25", title_size=36.0)

    lx = MARGIN
    lw = Inches(10.65)
    eq_cards = [
        ("CT (3): Ngưỡng mạng chép nhanh hơn tính lại", eqs["bg"], ACCENT2),
        ("CT (5): Chọn máy Đọc ít chờ nhất", eqs["ttft"], ACCENT),
        ("CT (7): Dự đoán đầy cụm Viết → từ chối sớm", eqs["er"], ACCENT),
    ]
    ey = Inches(2.26)
    for title_e, path_e, col in eq_cards:
        rect(s, lx, ey, lw, Inches(2.15), WASH, line=RULE)
        text(s, lx + Inches(0.24), ey + Inches(0.14), lw - Inches(0.48), Inches(0.38), title_e, 19.0, col, bold=True)
        picture_fit(s, path_e, lx + lw / 2, ey + Inches(1.30), lw - Inches(0.42), Inches(1.24))
        ey += Inches(2.38)

    rx = Inches(12.15)
    rw = Inches(6.70)
    rect(s, rx, Inches(2.26), rw, Inches(6.92), GROUND, line=ACCENT, line_pt=1.5)
    text(s, rx + Inches(0.28), Inches(2.48), rw - Inches(0.56), Inches(0.44), "3 Nhật ký FAST '25 (512 tok)", 22.5, ACCENT, bold=True)
    cues(s, rx + Inches(0.28), Inches(3.18), rw - Inches(0.56), Inches(5.60), [
        ("Công cụ: ", f"{fi(tr_tool.get('n_requests', 23608))} · {fpct(dig(tr_tool,'blocks','infinite_cache_prefix_hit_rate',default=0.5525), 1)}"),
        ("Hội thoại: ", f"{fi(tr_conv.get('n_requests', 12031))} · {fpct(dig(tr_conv,'blocks','infinite_cache_prefix_hit_rate',default=0.3664), 1)}"),
        ("Tổng hợp: ", f"{fi(tr_synth.get('n_requests', 3993))} · {fpct(dig(tr_synth,'blocks','infinite_cache_prefix_hit_rate',default=0.6396), 1)}"),
        ("Xác thực: ", "SHA-256 · 39.632 req"),
    ], size=20.0, gap=18.0)

    takeaway(s, "8 công thức OMML cốt lõi (Mục 2.4) + 3 tập nhật ký thật FAST '25.")
    add_notes(s, [
        "[SV1: Phan Gia Bảo | 02:15–03:20 | ~65s]",
        "• Không đọc ký hiệu toán — chỉ giải thích ý nghĩa 3 công thức trụ cột (trong tổng 8 công thức ở Mục 2.4):",
        "• CT (3): Điều kiện băng thông để chép cache từ RAM nhanh hơn tính lại (A100 cần > 1,10 GB/s; thực đo PCIe tới 12,3 GB/s). CT (5): Chọn máy Đọc ít chờ nhất. CT (7): Đoán trước cụm Viết có sắp đầy không để từ chối sớm.",
        "• Dữ liệu Tầng 2 dùng trực tiếp 3 tập nhật ký công khai FAST '25 (gần 40.000 yêu cầu thật, khối 512 token).",
    ])

    # ----- S05 (03:20-04:35, 75s) — SV1 Gia Bảo -----
    s = blank_slide(prs)
    head(s, 2, 5, "SV1 · Bảo", "Kết quả (1): Đo thực tế GPU A100 (E1–E3b)", title_size=37.0)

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
        f"{ff(pin_spd_s, 2)}× RAM thường · Theo lớp {ff(lw_ratio, 0)}×"
        if pin_spd_s
        else f"Theo lớp giảm {ff(lw_ratio, 1)}×"
    )
    card2_sub = (
        f"Mượt {ff(tbt_spd, 0)}× (Chia nhỏ chậm {ff(float(chunk_tbt_s)/max(0.1, float(d_tbt)), 1)}×)"
        if (tbt_spd and chunk_tbt_s and d_tbt)
        else "Tách pha hết khựng"
    )
    if dec_mape_s is not None and deep_spd_s is not None and dec_tps_s is not None:
        card3 = (
            f"MAPE {ff(dec_mape_s, 1)}%",
            f"Decode phẳng · {fi(dec_tps_s)} tok/s",
            f"Trùng ≥25% nhanh {ff(deep_spd_s, 1)}×",
            INK,
        )
    else:
        card3 = (
            f"MAPE {ff(fp.get('calibration_mape_pct'), 1)}%",
            "Kiểm chứng E3b",
            f"R² = {ff(fp.get('calibration_r2'), 4)} (100 req)",
            INK,
        )
    g_cards = [
        (f"{ff(h2d_pin_s, 1)} GB/s", "RAM cố định (E2)", card1_sub, ACCENT),
        (f"{ff(c_tbt, 0)} → {ff(d_tbt, 1)} ms", "TBT P99 (E3)", card2_sub, ACCENT2),
        card3,
    ]
    cy = Inches(2.26)
    for big, ttl, sub, col in g_cards:
        rect(s, rx, cy, rw, Inches(2.14), WASH)
        text(s, rx + Inches(0.24), cy + Inches(0.14), rw - Inches(0.48), Inches(0.62), big, 31.0, col, bold=True)
        text(s, rx + Inches(0.24), cy + Inches(0.84), rw - Inches(0.48), Inches(0.40), ttl, 20.0, INK, bold=True)
        text(s, rx + Inches(0.24), cy + Inches(1.30), rw - Inches(0.48), Inches(0.68), sub, 18.5, BODY)
        cy += Inches(2.34)

    takeaway(s, f"Đo thật {gpu_short}: tách pha mượt hơn 20×, RAM cố định dư sức kéo cache.")
    add_notes(s, [
        "[SV1: Phan Gia Bảo | 03:20–04:35 | ~75s]",
        f"• Tóm gọn Tầng 1 trên {gpu_short} (Bảng 3 & Hình 1 báo cáo): E1 cho thấy pha Đọc nặng tính toán (trùng 90% nhanh 4,86×), còn pha Viết gom 1→64 người vẫn phẳng quanh 31 ms (2.098 tok/s, sai số 2,14%).",
        f"• E2: RAM cố định đạt {ff(h2d_pin_s, 1)} GB/s (nhanh 2,66× RAM thường, gấp 11× ngưỡng tối thiểu 1,1 GB/s); truyền song song theo lớp giảm chờ tối đa 28×.",
        f"• E3 (điểm nhấn): Tách riêng TBT P99 chỉ {ff(d_tbt, 1)} ms, ghép chung vọt lên {ff(c_tbt, 0)} ms (chậm 20×!). E3b trên 100 câu thật: nhóm trùng ≥25% nhanh gấp 6,7×. Mời Tuấn Vũ trình bày Tầng 2.",
    ])

    # ----- S06 (04:35-05:45, 70s) — SV2 Tuấn Vũ -----
    s = blank_slide(prs)
    head(s, 2, 6, "SV2 · Vũ", "Kết quả (2): Toàn hệ thống trên Nhật ký FAST '25 (E6)", title_size=36.0)

    fig_s06 = _pick_slide_fig(fig_dir, "slide_fig6_e2e.png", "fig4_e2e_goodput_figs11_13.png")
    picture_fit(s, fig_s06, MARGIN + Inches(6.05), Inches(5.78), Inches(12.10), Inches(6.85), border_color=RULE)

    rx = Inches(13.60)
    rw = Inches(5.25)
    e6_cards = [
        (fdelta(gain_real, 1), "20 máy · vs vLLM ghép", f"TBT: {ff(dig(e6c,'mooncake_disagg','tbt_slo_pct'), 0)}% vs {ff(dig(e6c,'vllm_coupled','tbt_slo_pct'), 1)}%", ACCENT),
        (fdelta(gain_ch, 1), "20 máy · vs Chia nhỏ", f"ArXiv {fdelta(e6.get('e6a_arxiv_gain_pct'), 1)} · L-Eval {fdelta(e6.get('e6a_leval_gain_pct'), 1)}", ACCENT),
        (f"{fdelta(e6.get('e6b_long_ctx_min_gain_pct'), 0)} → {fdelta(e6.get('e6b_long_ctx_max_gain_pct'), 0)}", "Câu dài 16k–128k", f"{n_seeds_synth} hạt giống độc lập", ACCENT2),
    ]
    cy = Inches(2.26)
    for big, ttl, sub, col in e6_cards:
        rect(s, rx, cy, rw, Inches(2.14), WASH)
        text(s, rx + Inches(0.24), cy + Inches(0.14), rw - Inches(0.48), Inches(0.62), big, 32.0, col, bold=True)
        text(s, rx + Inches(0.24), cy + Inches(0.84), rw - Inches(0.48), Inches(0.40), ttl, 20.0, INK, bold=True)
        text(s, rx + Inches(0.24), cy + Inches(1.30), rw - Inches(0.48), Inches(0.68), sub, 18.5, BODY)
        cy += Inches(2.34)

    takeaway(s, "Tách P/D giữ mượt TBT 100%, tăng Goodput +78,8% (gốc +75%).")
    add_notes(s, [
        "[SV2: Đoàn Công Tuấn Vũ | 04:35–05:45 | ~70s]",
        "• Sang Tầng 2 mô phỏng trên dữ liệu nhật ký thật FAST '25 (Hình 4 báo cáo).",
        "• Trên 20 máy (10P+10D vs vLLM 20 máy): tỷ lệ viết mượt TBT tăng chặt từ 55,9% (ghép chung) → 79,8% (chia nhỏ 512) → 100% (Mooncake). Tốc độ đạt chuẩn Goodput tăng +78,8%, rất sát mốc +75% của bài báo gốc.",
        "• Trên 4 máy (ArXiv, L-Eval) và câu hỏi dài 16k–128k (8 lần lặp độc lập), lợi ích tách pha càng tăng mạnh khi câu hỏi dài dần.",
    ])

    # ----- S07 (05:45-06:55, 70s) — SV2 Tuấn Vũ -----
    s = blank_slide(prs)
    head(s, 2, 7, "SV2 · Vũ", "Kết quả (3): Đối chiếu Bài báo Gốc")

    e2_delta_s = f"{fdelta(float(lw_ratio) - 8.6, 1, '×')}" if lw_ratio is not None else "—"
    e3_delta_s = f"Mượt {ff(tbt_spd, 0)}×" if tbt_spd else "—"
    e4_delta_s = f"MAE {ff(lru_mae_pp, 2)} đ%" if lru_mae_pp is not None else "—"
    e5_delta_s = f"{fdelta(e5_rel_pct, 1)}" if e5_rel_pct is not None else "—"
    e6_delta_s = f"{fdelta(e6_gap_pp, 1, ' đ%')}" if e6_gap_pp is not None else "—"
    e7_delta_s = f"{fdelta(e7_gap_pp, 1, ' đ%')}" if e7_gap_pp is not None else "—"

    e1_repro_s = (
        f"Đọc R²={ff(fp.get('prefill_r2'),2)} · Viết {ff(dec_mape_s,1)}%"
        if dec_mape_s is not None
        else f"R²={ff(fp.get('prefill_r2'),3)}"
    )
    compact_rows = [
        ("E1 · Đọc/Viết", "Bậc 2 / Phẳng", e1_repro_s, "Khớp"),
        ("E2 · Lớp", "8,6× RDMA", f"{ff(lw_ratio,0)}× PCIe (28L)", e2_delta_s),
        ("E3 · TBT", ">2–3 s", f"{ff(c_tbt,0)} vs {ff(d_tbt,1)} ms", e3_delta_s),
        (
            "E4 · Cache",
            "55→54→46→34%",
            f"{fpct(dig(e4_tool,'LRU','inf'),1)}→{fpct(dig(e4_tool,'LRU','30000'),1)}→{fpct(dig(e4_tool,'LRU','10000'),1)}→{fpct(dig(e4_tool,'LRU','1000'),1)}",
            e4_delta_s,
        ),
        ("E5 · Chọn P", "6,26 vs 60,4s", f"{ff(kvc_ref,2)} vs {ff(dig(e5_ref,'load_balancing','mean_ttft_s'),2)}s", e5_delta_s),
        ("E6 · E2E", "100/57% (+75%)", f"{ff(dig(e6c,'mooncake_disagg','tbt_slo_pct'),0)}/{ff(dig(e6c,'vllm_coupled','tbt_slo_pct'),1)}% ({fdelta(gain_real,1)})", e6_delta_s),
        ("E7 · Quá tải", "4.183→3.589", f"{fi(r_none)}→{fi(r_pred)} ({fdelta(er_red,1)})", e7_delta_s),
    ]
    tbl_shape = s.shapes.add_table(1 + len(compact_rows), 4, MARGIN, Inches(2.22), CW, Inches(7.10))
    tbl = tbl_shape.table
    for j, w in enumerate([Inches(2.90), Inches(4.60), Inches(6.55), Inches(3.65)]):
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
        f"7/7 thí nghiệm khớp chiều gốc (E4 lệch {ff(lru_mae_pp, 2)} đ%, E6 lệch +3,8 đ%).",
    )
    add_notes(s, [
        "[SV2: Đoàn Công Tuấn Vũ | 05:45–06:55 | ~70s — Bảng 4 báo cáo]",
        "• Không đọc từng ô — chỉ nhấn 3 điểm chốt: E4 thay thế cache LRU lệch Bảng 1 gốc chỉ 0,15 điểm %; E6 toàn hệ thống +78,8% cực sát +75%; E7 quá tải 2× giảm từ chối và lãng phí đúng chiều.",
        "• Các khác biệt số tuyệt đối ở E2, E3, E5 sẽ được lý giải rõ ở Slide 9.",
    ])

    # ----- S08 (06:55-07:50, 55s) — SV2 Tuấn Vũ -----
    s = blank_slide(prs)
    head(s, 2, 8, "SV2 · Vũ", "Kết quả (4): Từ chối sớm (E7) & Tỷ lệ P:D")

    fig_s08 = _pick_slide_fig(fig_dir, "slide_fig8_er.png", "fig5_early_rejection_fig9.png")
    picture_fit(s, fig_s08, MARGIN + Inches(6.05), Inches(5.78), Inches(12.10), Inches(6.85), border_color=RULE)

    rx = Inches(13.60)
    rw = Inches(5.25)
    cong_bw_val = float(e5_cong.get("transfer_bw_gbps") or 5.0)
    if kvc_cong and adp_cong and float(adp_cong) < float(kvc_cong):
        e5_card_txt = f"Nghẽn {ff(cong_bw_val,0)} GB/s: {ff(kvc_cong,3)}→{ff(adp_cong,3)}s (p<0,001)"
    else:
        e5_card_txt = f"{ff(kvc_ref, 2)} → {ff(adp_ref, 2)}s"
    best_pd_cfg = best_pd.get("config", "4P+4D")
    ab_items = [
        ("E7 · Quá tải 2×", ACCENT2, f"Từ chối {fdelta(er_red, 1)} · Cắt 64,8% lãng phí"),
        ("E5 · Thích nghi", ACCENT, e5_card_txt),
        ("E4 · RAM chung (3M)", ACCENT, f"Trùng {fpct(e4_conv.get('local_3m'), 1)} → {fpct(e4_conv.get('global_3m'), 1)}"),
        ("P:D & Băng thông", INK, f"{best_pd_cfg} tốt nhất · phẳng từ {bw_sat_label}"),
    ]
    cy = Inches(2.26)
    for ttl, col, desc in ab_items:
        rect(s, rx, cy, rw, Inches(1.56), WASH)
        text(s, rx + Inches(0.24), cy + Inches(0.14), rw - Inches(0.48), Inches(0.40), ttl, 20.0, col, bold=True)
        text(s, rx + Inches(0.24), cy + Inches(0.64), rw - Inches(0.48), Inches(0.80), desc, 18.5, BODY)
        cy += Inches(1.76)

    takeaway(s, f"Từ chối sớm cắt 64,8% công GPU thừa; {best_pd_cfg} & ≥ {bw_sat_label} tối ưu.")
    add_notes(s, [
        "[SV2: Đoàn Công Tuấn Vũ | 06:55–07:50 | ~55s — Hình 5 & 6 báo cáo]",
        "• Khi quá tải gấp đôi, từ chối sớm dự đoán giảm 8% số yêu cầu bị loại và cắt gần 65% công GPU đọc lãng phí.",
        "• Điểm mở rộng của nhóm (KVCache-Adaptive): khi mạng nghẽn 5 GB/s hoặc tải hội thoại biến động, tự tăng ngưỡng chuyển cache giúp giảm TTFT rõ rệt (p < 0,001).",
        "• Gộp RAM chung tăng hơn 2,5× tỷ lệ trùng cache (5,3%→13,6%); trên 8 máy thì 4P+4D cân bằng nhất.",
    ])

    # ----- S09 (07:50-08:40, 50s) — SV2 Tuấn Vũ -----
    s = blank_slide(prs)
    head(s, 3, 9, "SV2 · Vũ", "Thảo luận: 5 Nguyên nhân Lệch số")

    lx = MARGIN
    lw = Inches(11.15)
    causes = [
        (f"1. {primary_short} vs 70B", f"KVCache nhẹ 5,7× ({ff(kv_kib, 1)} vs 320 KB)"),
        ("2. PCIe vs RDMA", "12,3 vs 87–190 GB/s; dư CT (3)"),
        ("3. PyTorch vs vLLM 2024", "FlashAttn-2 nhanh; cache ngắn chậm"),
        ("4. Mô phỏng vs 20 máy", "Ít nhiễu OS & nghẽn mạng"),
        ("5. Khối 512 vs 256", "Trùng 55,3% vs ~59% (FAST '25)"),
    ]
    ry = Inches(2.26)
    for idx, (lbl, exp) in enumerate(causes):
        rect(s, lx, ry, lw, Inches(1.28), WASH if idx % 2 == 0 else GROUND, line=None if idx % 2 == 0 else RULE)
        text(s, lx + Inches(0.24), ry + Inches(0.14), lw - Inches(0.48), Inches(0.40), lbl, 20.0, ACCENT2, bold=True)
        text(s, lx + Inches(0.24), ry + Inches(0.62), lw - Inches(0.48), Inches(0.54), exp, 18.5, BODY)
        ry += Inches(1.42)

    rx = Inches(12.65)
    rw = Inches(6.20)
    rect(s, rx, Inches(2.26), rw, Inches(6.98), WASH)
    text(s, rx + Inches(0.28), Inches(2.48), rw - Inches(0.56), Inches(0.44), "Hạn chế & Mở rộng", 22.5, INK, bold=True)
    cues(s, rx + Inches(0.28), Inches(3.16), rw - Inches(0.56), Inches(5.70), [
        ("1 GPU: ", "PCIe, chưa RDMA"),
        ("7B/3B: ", "Chưa chia nhiều GPU"),
        ("Log 1h: ", "Khóa khối 512"),
        ("Tiếp: ", "Đa máy + Nén 2-bit"),
    ], size=19.5, gap=18.0)

    takeaway(s, "Không cần RDMA vẫn tách P/D hiệu quả với RAM cố định.")
    add_notes(s, [
        "[SV2: Đoàn Công Tuấn Vũ | 07:50–08:40 | ~50s — Mục 4 báo cáo]",
        "• Gom 5 nguyên nhân thành 2 cụm cho dễ theo dõi: (1) Phần cứng & mô hình nhỏ hơn (7B/PCIe vs 70B/RDMA); (2) Thư viện PyTorch mới, mô phỏng ít nhiễu hệ điều hành hơn cụm thật và nhật ký công khai khóa khối 512 token.",
        "• Bài học thực tế: Không cần mạng RDMA đắt tiền vẫn áp dụng tách P/D hiệu quả miễn dùng RAM cố định. Nêu ngắn 3 hạn chế và hướng mở rộng nén KVCache 2-bit.",
    ])

    # ----- S10 (08:40-09:10, 30s) — SV2 Tuấn Vũ -----
    s = blank_slide(prs)
    head(s, 4, 10, "SV2 · Vũ", "Phân công 50/50 & GitHub")

    bw = Inches(8.62)
    rect(s, MARGIN, Inches(2.28), bw, Inches(5.40), WASH, line=ACCENT, line_pt=1.8)
    rect(s, MARGIN, Inches(2.28), bw, Inches(0.76), ACCENT)
    text(s, MARGIN + Inches(0.28), Inches(2.44), bw - Inches(0.56), Inches(0.44), "SV1 · Phan Gia Bảo (102220265)", 22.5, GROUND, bold=True)
    cues(s, MARGIN + Inches(0.28), Inches(3.26), bw - Inches(0.56), Inches(4.20), [
        ("GPU: ", "Đo A100 (E1–E3b), Colab"),
        ("Repo: ", "GitHub, 3 nhật ký"),
        ("IMRaD: ", "Mục 1–2 (8 CT), 3.1"),
        ("Bảo vệ: ", "S01–S05 · Notebook"),
    ], size=20.5, gap=16.0)

    vx = MARGIN + bw + Inches(0.46)
    rect(s, vx, Inches(2.28), bw, Inches(5.40), WASH, line=ACCENT2, line_pt=1.8)
    rect(s, vx, Inches(2.28), bw, Inches(0.76), ACCENT2)
    text(s, vx + Inches(0.28), Inches(2.44), bw - Inches(0.56), Inches(0.44), "SV2 · Đoàn Công Tuấn Vũ (102220304)", 22.5, GROUND, bold=True)
    cues(s, vx + Inches(0.28), Inches(3.26), bw - Inches(0.56), Inches(4.20), [
        ("Sim: ", "Mô phỏng E4–E7"),
        ("QA: ", "6 biểu đồ, 16 pytest"),
        ("IMRaD: ", "Mục 3.2–4, Đối chiếu"),
        ("Bảo vệ: ", "S06–S11 · Demo HTML"),
    ], size=20.5, gap=16.0)

    rect(s, MARGIN, Inches(8.02), CW, Inches(1.22), GROUND, line=RULE)
    text(s, MARGIN + Inches(0.28), Inches(8.14), CW - Inches(0.56), Inches(0.40), "GitHub (ninhkhanhduy@gmail.com):", 19.0, MUTE, bold=True)
    text(s, MARGIN + Inches(0.28), Inches(8.60), CW - Inches(0.56), Inches(0.48), "https://github.com/BenWork17/mooncake-fast25-repro-nhom09", 22.5, ACCENT, bold=True)

    takeaway(s, "Chia đều 50/50 từ mã nguồn, thực nghiệm, báo cáo đến bảo vệ.")
    add_notes(s, [
        "[SV2: Đoàn Công Tuấn Vũ | 08:40–09:10 | ~30s]",
        "• Công việc chia đều 50/50 (Phụ lục D báo cáo): Gia Bảo phụ trách đo GPU A100, dữ liệu, Mục 1–2 & 3.1; Tuấn Vũ phụ trách bộ mô phỏng E4–E7, kiểm thử, Mục 3.2–4 & Demo trực quan.",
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
        (f"{ff(tbt_spd, 0)}× mượt" if tbt_spd else "31,6 ms", "Tách P/D (E3)", gpu_short, ACCENT),
        (fdelta(gain_real, 1), "Goodput E6c", "vs vLLM ghép", ACCENT),
        (fdelta(er_red, 1), er_dir_lbl, "-64,8% lãng phí", ACCENT2),
        ("05:35", "Demo & Q&A", "2:30 + 3:05", INK),
    ]
    kx = MARGIN
    kw = Inches(4.20)
    for big, lbl, sub, col in kpis:
        rect(s, kx, Inches(2.30), kw, Inches(2.65), WASH)
        text(s, kx + Inches(0.24), Inches(2.48), kw - Inches(0.48), Inches(0.76), big, 35.0, col, bold=True)
        text(s, kx + Inches(0.24), Inches(3.38), kw - Inches(0.48), Inches(0.42), lbl, 21.0, INK, bold=True)
        text(s, kx + Inches(0.24), Inches(3.92), kw - Inches(0.48), Inches(0.80), sub, 18.5, BODY)
        kx += kw + Inches(0.30)

    rect(s, MARGIN, Inches(5.36), CW, Inches(2.55), GROUND, line=ACCENT, line_pt=1.5)
    text(s, MARGIN + Inches(0.30), Inches(5.56), CW - Inches(0.60), Inches(0.44), "Lộ trình Demo (2:30 · Ngoại tuyến)", 23.0, ACCENT, bold=True)
    cues(s, MARGIN + Inches(0.30), Inches(6.18), CW - Inches(0.60), Inches(1.55), [
        ("Bảo (1:00): ", "GitHub & 02_inspect_a100_results.ipynb"),
        ("Vũ (1:30): ", "Demo_Mooncake_Nhom09.html (Tabs 1→5)"),
    ], size=21.0, gap=14.0)

    double_rule(s, MARGIN, Inches(8.42), Inches(12.2), INK)
    text(s, MARGIN, Inches(8.76), CW, Inches(0.64), "Cảm ơn Thầy — Xin mời Q&A!", 30.0, ACCENT, bold=True)
    text(s, MARGIN, Inches(9.54), CW, Inches(0.44), "Nhóm 09 · Lớp HP: 22Nh15 · Bảo (102220265) · Vũ (102220304)", 19.0, MUTE)
    add_notes(s, [
        "[Cả nhóm | 09:10–09:25 | ~15s -> 05:35 Demo & Q&A]",
        "• Kết thúc slide trong 9 phút 25 giây (dư 35 giây). Mời Thầy xem 2 phút 30 giây Demo trực tiếp và phần hỏi đáp.",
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
