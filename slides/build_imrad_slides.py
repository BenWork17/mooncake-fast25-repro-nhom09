"""Data-Driven 10-Min IMRaD Presentation Builder for Group 09 (Mooncake FAST '25).

Generates slides/Slide_Mooncake_IMRaD_Nhom09.pptx (11 concise widescreen 16:9
slides, Story editorial visual grammar, Cambria >= 18 pt, <= 95 avg words/slide,
strictly 9:30 spoken budget leaving 5:30 for live Demo & Q&A).

Role allocation (50/50 split):
  - SV1: Phan Gia Bao (102220265, Lop 22T_Nhat1) — Slides 01-05 (00:00 - 04:40)
  - SV2: Doan Cong Tuan Vu (102220304, Lop 22T_Nhat1) — Slides 06-11 (04:40 - 09:30)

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

from build_imrad_report import dig, fdelta, ff, fi, fpct, load_real_results, make_smoke_fixtures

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
    eq_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["mathtext.fontset"] = "custom"
    plt.rcParams["mathtext.rm"] = "Cambria"
    plt.rcParams["mathtext.it"] = "Cambria:italic"
    plt.rcParams["mathtext.bf"] = "Cambria:bold"
    plt.rcParams["font.family"] = "Cambria"

    wash_hex = "#ECE7DA"
    specs = {
        "bg": (
            r"$\frac{B}{G} \;>\; \frac{S_{\mathrm{KV}}(p)}{F(p)} \;=\; \frac{2s}{g_{\mathrm{qa}}(ap + bd)}$",
            "#A8554E",
            22,
        ),
        "ttft": (
            r"$T_{\mathrm{TTFT}}(i) = T_{\mathrm{queue}}(i) + \mathbb{I}_{\mathrm{mig}}\,T_{\mathrm{xfer}}(i) + T_{\mathrm{prefill}}(n, p_{\mathrm{eff}})$",
            "#0F4C5C",
            19,
        ),
        "er": (
            r"$\hat{N}_{d}(t + T_{p}) = \sum_{r \in A_{d}} \mathbb{I}[t_{r} + t_{d} > t + T_{p}];\quad \widehat{\mathrm{TBT}}(\hat{N}_{d}) > l_{\mathrm{tbt}} \Rightarrow \mathrm{Reject}$",
            "#0F4C5C",
            17,
        ),
    }
    out_paths: dict[str, Path] = {}
    for key, (tex, color, fs) in specs.items():
        out = eq_dir / f"slide_eq_{key}.png"
        fig = plt.figure(figsize=(9.2, 1.25), dpi=300)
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
    leading: float = 1.22,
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


def head(slide, sec_idx: int, slide_no: int, speaker_badge: str, title: str, title_size: float = 40.0):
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


def takeaway(slide, sentence: str, y=Inches(9.92), size: float = 21.5):
    rect(slide, MARGIN, y - Inches(0.12), Inches(0.65), Inches(0.05), ACCENT)
    text(slide, MARGIN, y, CW, Inches(0.72), sentence, size, INK, bold=True, leading=1.16)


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


def embed_video_fit(slide, vid_path: Path, poster_path: Path, caption: str, x, y, w):
    vh = int(w * 9 / 16)
    vw, vx, vy = int(w), int(x), int(y)
    rect(slide, Emu(vx - 18000), Emu(vy - 18000), Emu(vw + 36000), Emu(vh + 36000), None, line=RULE, line_pt=1.0)
    if vid_path.exists() and poster_path.exists():
        slide.shapes.add_movie(str(vid_path), vx, vy, vw, vh, poster_frame_image=str(poster_path), mime_type="video/mp4")
    elif poster_path.exists():
        picture_fit(slide, poster_path, Emu(vx + vw // 2), Emu(vy + vh // 2), Emu(vw), Emu(vh))
    text(slide, x, Emu(vy + vh + int(Inches(0.12))), w, Inches(0.42), caption, 18.0, MUTE, italic=True, align=PP_ALIGN.CENTER)


def add_notes(slide, lines: list[str]):
    slide.notes_slide.notes_text_frame.text = "\n".join(lines)


# ---------------------------------------------------------------------
# 11 Ultra-Concise IMRaD Slides (<= 95 avg words/slide, 9:30 spoken)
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
    gpu_name = dig(gpu, "metadata", "gpu_name", default="Colab H100 80GB")
    gpu_short = gpu_name.replace(" (SMOKE FIXTURE)", "").replace("NVIDIA ", "")
    primary_model = gpu.get("primary_model", "Qwen2.5-7B-Instruct").split("/")[-1]
    fp = gpu.get("fitted_params", {})
    traces = dig(data, "manifest", "traces", default={})
    tr_tool = traces.get("toolagent", {})
    tr_conv = traces.get("conversation", {})
    tr_synth = traces.get("synthetic", {})

    e4 = data.get("exp_e4_cache", {})
    e5_ref = dig(data, "exp_e5_scheduling", "fast25_ref", default={})
    e6 = data.get("exp_e6_e2e", {})
    e6c = e6.get("e6c_real_trace", {})
    e7_ov = dig(data, "exp_e7_early_rejection", "overload_2x", default={})

    prs = Presentation()
    prs.slide_width = SW
    prs.slide_height = SH

    # ----- S01 (00:00-00:25, 25s) — SV1 Gia Bảo -----
    s = blank_slide(prs)
    text(s, Inches(-2.1), Inches(-0.72), Inches(5.8), Inches(5.8), "[", 460.0, RULE)
    if dut_logo.exists():
        picture_fit(s, dut_logo, Inches(16.75), Inches(1.35), Inches(1.42), Inches(1.42))
    if it_logo.exists():
        picture_fit(s, it_logo, Inches(18.28), Inches(1.35), Inches(1.42), Inches(1.42))

    text(s, MARGIN, Inches(1.52), Inches(14.0), Inches(0.46), "Các Hệ Thống Thông Minh (K22) · DUT · 12/2026", 21.5, MUTE, italic=True)
    text(s, MARGIN, Inches(2.60), Inches(16.8), Inches(2.80), "Tái lập Thực nghiệm & Hiệu chuẩn GPU\nMooncake (USENIX FAST '25)", 54.0, INK, bold=True, leading=1.14)
    double_rule(s, MARGIN, Inches(5.70), Inches(11.8), INK)
    text(s, MARGIN, Inches(6.04), CW, Inches(0.54), f"IMRaD · {gpu_short} ({primary_model}) + 3 Trace FAST '25", 25.0, ACCENT, bold=True)
    text(s, MARGIN, Inches(7.35), CW, Inches(0.48), "Nhóm 09 (22T_Nhat1): Phan Gia Bảo (102220265) · Đoàn Công Tuấn Vũ (102220304)", 23.0, BODY, bold=True)
    text(s, MARGIN, Inches(7.98), CW, Inches(0.44), "GVHD: TS. Ninh Khánh Duy · 09:30 Slide + 05:30 Demo & Q&A", 21.0, MUTE)
    add_notes(s, [
        "[SV1: Phan Gia Bảo | 00:00–00:25 | ~25s]",
        "• Kính chào Thầy. Nhóm 09 (Phan Gia Bảo & Đoàn Công Tuấn Vũ) trình bày báo cáo IMRaD tái lập thực nghiệm độc lập kiến trúc Mooncake (USENIX FAST '25).",
        "• Thời lượng 09:30 slide (Bảo S01–S05, Vũ S06–S11), dành trọn 05:30 cho Demo trực tiếp và Q&A.",
    ])

    # ----- S02 (00:25-01:15, 50s) — SV1 Gia Bảo -----
    s = blank_slide(prs)
    head(s, 0, 2, "SV1 · Bảo", "Giới thiệu: Khoảng trống & 3 RQ")

    cards = [
        ("Xung đột P / D", "vLLM Ghép chung", "Prefill dài nghẽn đuôi TBT", ACCENT2),
        ("Giới hạn VRAM", "Cache cục bộ", "Thiếu HBM giữ tiền tố", ACCENT),
        ("Khoảng trống", "1000 vs 1 GPU", "Kiểm chứng RDMA → PCIe", INK),
    ]
    kw = Inches(5.66)
    kx = MARGIN
    for big, sub, desc, col in cards:
        rect(s, kx, Inches(2.26), kw, Inches(2.55), WASH)
        text(s, kx + Inches(0.28), Inches(2.44), kw - Inches(0.56), Inches(0.64), big, 34.0, col, bold=True)
        text(s, kx + Inches(0.28), Inches(3.20), kw - Inches(0.56), Inches(0.42), sub, 22.0, INK, bold=True)
        text(s, kx + Inches(0.28), Inches(3.72), kw - Inches(0.56), Inches(0.85), desc, 20.0, BODY)
        kx += kw + Inches(0.36)

    rect(s, MARGIN, Inches(5.22), CW, Inches(4.10), GROUND, line=ACCENT, line_pt=1.8)
    text(s, MARGIN + Inches(0.36), Inches(5.46), CW - Inches(0.72), Inches(0.46), "3 Câu hỏi Nghiên cứu (Không tóm tắt gốc)", 24.0, ACCENT, bold=True)
    cues(s, MARGIN + Inches(0.36), Inches(6.16), CW - Inches(0.72), Inches(2.90), [
        ("RQ1 (GPU): ", f"P/D, Layer-wise & sốc TBT có khớp trên {gpu_short}?"),
        ("RQ2 (Trace): ", "E4–E7 trên 3 trace FAST '25 lệch gốc bao nhiêu?"),
        ("RQ3 (Lý giải Δ): ", "PCIe vs RDMA, 7B vs 70B & lợi ích ngưỡng thích nghi?"),
    ], size=22.0, gap=16.0)

    takeaway(s, "Kiểm chứng độc lập Mooncake bằng GPU thực + trace FAST '25 và giải thích mọi Δ.")
    add_notes(s, [
        "[SV1: Phan Gia Bảo | 00:25–01:15 | ~50s]",
        "• Không tóm tắt lại bài báo gốc, nhóm giải quyết khoảng trống thực nghiệm: Mooncake gốc chạy trên cụm hàng trăm GPU 8×A800/H800 + RDMA 800 Gbps, cần kiểm chứng tính bảo toàn trên GPU đơn PCIe.",
        "• Ba câu hỏi nghiên cứu: RQ1 kiểm chứng vật lý trên GPU thực, RQ2 tái lập E4–E7 trên dấu vết FAST '25, RQ3 lý giải nguyên nhân sai khác và đề xuất lập lịch thích nghi.",
    ])

    # ----- S03 (01:15-02:15, 60s) — SV1 Gia Bảo -----
    s = blank_slide(prs)
    head(s, 1, 3, "SV1 · Bảo", "Phương pháp (1): Kiến trúc Hai tầng")

    embed_video_fit(
        s,
        vid_dir / "m1_pd_disagg.mp4" if include_video else Path("__no_vid__"),
        vid_dir / "m1_poster.png",
        "Manim · Phân tách P/D & KVCache",
        MARGIN,
        Inches(2.26),
        Inches(10.55),
    )

    rx = Inches(12.05)
    rw = Inches(6.80)
    rect(s, rx, Inches(2.26), rw, Inches(3.25), WASH)
    text(s, rx + Inches(0.28), Inches(2.44), rw - Inches(0.56), Inches(0.42), "Tầng 1 · GPU Thực", 23.0, ACCENT, bold=True)
    cues(s, rx + Inches(0.28), Inches(3.02), rw - Inches(0.56), Inches(2.25), [
        ("GPU: ", f"{gpu_short} · BF16"),
        ("LLM: ", f"{primary_model} (56 KiB/tok)"),
        ("E1–E3b: ", "Prefill, PCIe, TBT, MAPE"),
    ], size=20.5, gap=10.0)

    rect(s, rx, Inches(5.78), rw, Inches(3.40), WASH)
    text(s, rx + Inches(0.28), Inches(5.96), rw - Inches(0.56), Inches(0.42), "Tầng 2 · Cụm Hiệu chuẩn", 23.0, ACCENT2, bold=True)
    cues(s, rx + Inches(0.28), Inches(6.54), rw - Inches(0.56), Inches(2.40), [
        ("2 Hồ sơ: ", "GPU-Cal & FAST '25 Ref"),
        ("5 Hệ: ", "vLLM, Chunk, LB, Mooncake"),
        ("Test: ", "5 seeds · CI 95% · Wilcoxon"),
    ], size=20.5, gap=10.0)

    takeaway(s, "Tách bạch hiệu ứng thuật toán và chênh lệch phần cứng GPU đơn vs cụm Kimi.")
    add_notes(s, [
        "[SV1: Phan Gia Bảo | 01:15–02:15 | ~60s]",
        "• Hoạt ảnh Manim minh họa kiến trúc phân tách cụm Prefill/Decode và hồ KVCache dùng chung.",
        "• Tầng 1 đo vật lý trực tiếp trên Colab GPU với Qwen2.5-7B (56 KiB/tok) qua sự kiện CUDA và bộ nhớ ghim PCIe; Tầng 2 nạp tham số vừa hiệu chuẩn vào mô phỏng 4–20 nút chạy 5 hạt giống.",
    ])

    # ----- S04 (02:15-03:25, 70s) — SV1 Gia Bảo -----
    s = blank_slide(prs)
    head(s, 1, 4, "SV1 · Bảo", "Phương pháp (2): Công thức & Trace FAST '25")

    lx = MARGIN
    lw = Inches(10.65)
    eq_cards = [
        ("1. Điều kiện B/G (hiệu chỉnh GQA)", eqs["bg"], ACCENT2),
        ("2. Định tuyến TTFT nhận biết KVCache", eqs["ttft"], ACCENT),
        ("3. Từ chối sớm dự đoán (ER)", eqs["er"], ACCENT),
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
    text(s, rx + Inches(0.28), Inches(2.48), rw - Inches(0.56), Inches(0.44), "3 Trace FAST '25 (B=512)", 23.0, ACCENT, bold=True)
    cues(s, rx + Inches(0.28), Inches(3.18), rw - Inches(0.56), Inches(5.60), [
        ("toolagent: ", f"{fi(tr_tool.get('n_requests', 23608))} · Hit {fpct(dig(tr_tool,'blocks','infinite_cache_prefix_hit_rate',default=0.5525), 1)}"),
        ("conversation: ", f"{fi(tr_conv.get('n_requests', 12031))} · Hit {fpct(dig(tr_conv,'blocks','infinite_cache_prefix_hit_rate',default=0.3664), 1)}"),
        ("synthetic: ", f"{fi(tr_synth.get('n_requests', 3993))} · Hit {fpct(dig(tr_synth,'blocks','infinite_cache_prefix_hit_rate',default=0.6396), 1)}"),
        ("Kiểm chứng: ", "SHA-256 (MANIFEST.json)"),
    ], size=21.0, gap=18.0)

    takeaway(s, "8 công thức OMML trong Methods + 100% dấu vết công khai FAST '25.")
    add_notes(s, [
        "[SV1: Phan Gia Bảo | 02:15–03:25 | ~70s]",
        "• Báo cáo IMRaD giữ đúng 8 công thức lõi; 3 công thức chính gồm điều kiện B/G đã hiệu chỉnh nhân tử GQA (khớp 5,86 GB/s A800 & 18,57 GB/s H800), định tuyến TTFT và quy tắc Từ chối sớm dự đoán.",
        "• Toàn bộ 3 dấu vết công khai FAST '25 (tổng ~40k yêu cầu, B=512) được lưu trong repo kèm kiểm chứng SHA-256.",
    ])

    # ----- S05 (03:25-04:40, 75s) — SV1 Gia Bảo -----
    s = blank_slide(prs)
    head(s, 2, 5, "SV1 · Bảo", f"Kết quả (1): Vi chuẩn {gpu_short} & Hiệu chuẩn (E1–E3)")

    picture_fit(s, fig_dir / "fig1_gpu_profiling.png", MARGIN + Inches(6.05), Inches(5.78), Inches(12.10), Inches(6.85), border_color=RULE)

    rx = Inches(13.60)
    rw = Inches(5.25)
    g_cards = [
        (f"{ff(fp.get('h2d_pinned_gbps'), 1)} GB/s", "PCIe Pinned H2D", f"Layer-wise giảm phụ phí {ff(fp.get('layer_overlap_speedup_max'), 2)}×", ACCENT),
        (f"{ff(fp.get('coupled_tbt_p99_ms'), 1)} → {ff(fp.get('disagg_tbt_p99_ms'), 1)} ms", "TBT P99 (E3)", "Phân tách triệt sốc prefill", ACCENT2),
        (f"MAPE {ff(fp.get('calibration_mape_pct'), 2)}%", "Hiệu chuẩn E3b", f"R² = {ff(fp.get('calibration_r2'), 4)} (100 req thực)", INK),
    ]
    cy = Inches(2.26)
    for big, ttl, sub, col in g_cards:
        rect(s, rx, cy, rw, Inches(2.14), WASH)
        text(s, rx + Inches(0.24), cy + Inches(0.14), rw - Inches(0.48), Inches(0.62), big, 32.0, col, bold=True)
        text(s, rx + Inches(0.24), cy + Inches(0.84), rw - Inches(0.48), Inches(0.40), ttl, 21.0, INK, bold=True)
        text(s, rx + Inches(0.24), cy + Inches(1.30), rw - Inches(0.48), Inches(0.68), sub, 19.0, BODY)
        cy += Inches(2.34)

    takeaway(s, "Đo GPU thực khớp mô hình hiệu chuẩn và tái hiện trực tiếp đột biến TBT khi ghép chung.")
    add_notes(s, [
        "[SV1: Phan Gia Bảo | 03:25–04:40 | ~75s]",
        "• Hình 1 tổng hợp vi chuẩn đo trực tiếp trên Colab GPU: prefill tăng bậc hai, truyền bộ nhớ ghim PCIe nhanh gấp đôi phân trang và chồng lấp theo lớp giảm rõ phụ phí.",
        "• Khi chèn prefill vào lô decode trên cùng GPU (E3), TBT P99 tăng vọt so với phân tách. Hiệu chuẩn E3b đạt MAPE thấp. Mời Tuấn Vũ trình bày tiếp Tầng 2 và đối chiếu bài báo gốc.",
    ])

    # ----- S06 (04:40-05:50, 70s) — SV2 Tuấn Vũ -----
    s = blank_slide(prs)
    head(s, 2, 6, "SV2 · Vũ", "Kết quả (2): Đầu–cuối E2E trên Trace FAST '25 (E6)")

    picture_fit(s, fig_dir / "fig4_e2e_goodput_figs11_13.png", MARGIN + Inches(6.05), Inches(5.78), Inches(12.10), Inches(6.85), border_color=RULE)

    rx = Inches(13.60)
    rw = Inches(5.25)
    e6_cards = [
        (fdelta(e6c.get("goodput_gain_vs_vllm_pct"), 1), "Goodput 10P+10D", f"TBT SLO: {ff(dig(e6c,'mooncake_disagg','tbt_slo_pct'), 1)}% vs {ff(dig(e6c,'vllm_coupled','tbt_slo_pct'), 1)}%", ACCENT),
        (f"{fdelta(e6.get('e6a_arxiv_gain_pct'), 1)} / {fdelta(e6.get('e6a_leval_gain_pct'), 1)}", "ArXiv / L-Eval", "3P+1D vượt vLLM trên 4 nút", ACCENT),
        (f"{fdelta(e6.get('e6b_long_ctx_min_gain_pct'), 0)} → {fdelta(e6.get('e6b_long_ctx_max_gain_pct'), 0)}", "Ngữ cảnh 16k–128k", f"Vượt Chunked {fdelta(e6c.get('goodput_gain_vs_chunked_pct'), 1)}", ACCENT2),
    ]
    cy = Inches(2.26)
    for big, ttl, sub, col in e6_cards:
        rect(s, rx, cy, rw, Inches(2.14), WASH)
        text(s, rx + Inches(0.24), cy + Inches(0.14), rw - Inches(0.48), Inches(0.62), big, 33.0, col, bold=True)
        text(s, rx + Inches(0.24), cy + Inches(0.84), rw - Inches(0.48), Inches(0.40), ttl, 21.0, INK, bold=True)
        text(s, rx + Inches(0.24), cy + Inches(1.30), rw - Inches(0.48), Inches(0.68), sub, 19.0, BODY)
        cy += Inches(2.34)

    takeaway(s, "Phân tách P/D giữ TBT SLO gần 100%, vượt mạnh cả vLLM ghép chung và Chunked Prefill.")
    add_notes(s, [
        "[SV2: Đoàn Công Tuấn Vũ | 04:40–05:50 | ~70s]",
        "• Trên 4 nút (E6a), 3P+1D vượt vLLM cả khi cache thấp (ArXiv) lẫn cao (L-Eval). Trên ngữ cảnh 16k–128k (E6b), lợi ích tăng mạnh do vLLM bị ép giảm batch.",
        "• Trên dấu vết thực 20 nút (E6c), Mooncake bảo toàn TBT SLO gần 100% và tăng mạnh Goodput so với cả vLLM và Chunked Prefill.",
    ])

    # ----- S07 (05:50-07:00, 70s) — SV2 Tuấn Vũ -----
    s = blank_slide(prs)
    head(s, 2, 7, "SV2 · Vũ", "Kết quả (3): Đối chiếu Trực tiếp Bài báo Gốc")

    compact_rows = [
        ("E1 · P/D", "Prefill bậc 2; Decode +25%", f"R²={ff(fp.get('prefill_r2'),3)} (7B GPU)", "Khớp"),
        ("E2 · Layer-wise", "Giảm 8,6× @128k RDMA", f"Giảm {ff(fp.get('layer_overlap_speedup_max'),2)}× @PCIe", "Do PCIe"),
        ("E3 · TBT Spike", "vLLM đuôi >2–3s", f"P99 {ff(fp.get('coupled_tbt_p99_ms'),0)} vs {ff(fp.get('disagg_tbt_p99_ms'),1)}ms", "Khớp"),
        ("E4 · Cache T1", "LRU 55→54→46→34%", f"{fpct(dig(e4,'toolagent','LRU','inf'),1)}→{fpct(dig(e4,'toolagent','LRU','30000'),1)}→{fpct(dig(e4,'toolagent','LRU','1000'),1)}", "Δ < 0,4%"),
        ("E5 · Fig 8", "KVC 6,26s vs LB 60,4s", f"KVC {ff(dig(e5_ref,'kvcache_centric','mean_ttft_s'),2)}s / Adp {ff(dig(e5_ref,'kvcache_adaptive','mean_ttft_s'),2)}s", "Adp -8,8%"),
        ("E6 · E2E Real", "TBT ~100% vs 57% (+75%)", f"{ff(dig(e6c,'mooncake_disagg','tbt_slo_pct'),1)}% vs {ff(dig(e6c,'vllm_coupled','tbt_slo_pct'),1)}% ({fdelta(e6c.get('goodput_gain_vs_vllm_pct'),1)})", "Δ ≈ -3%"),
        ("E7 · Early Rej", "4.183→3.589 (-14,20%)", f"{fi(dig(e7_ov,'none','rejected'))}→{fi(dig(e7_ov,'predictive_er','rejected'))} ({fdelta(e7_ov.get('rej_reduction_vs_none_pct'),2)})", "Δ ≈ -0,2%"),
    ]
    tbl_shape = s.shapes.add_table(1 + len(compact_rows), 4, MARGIN, Inches(2.22), CW, Inches(7.10))
    tbl = tbl_shape.table
    for j, w in enumerate([Inches(3.25), Inches(5.05), Inches(6.20), Inches(3.20)]):
        tbl.columns[j].width = w

    for j, htxt in enumerate(["Thí nghiệm", "Gốc [1, 6]", "Tái lập Nhóm 09", "Δ"]):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = ACCENT
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        _append_rich(p, htxt, 20.0, GROUND, bold=True)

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
            _append_rich(p, val, 19.0, col_c, bold=(j == 0))

    takeaway(s, "E4–E7 khớp rất sát (< 0,4–3%); chênh lệch E2–E3 phản ánh quy mô 7B & PCIe.")
    add_notes(s, [
        "[SV2: Đoàn Công Tuấn Vũ | 05:50–07:00 | ~70s — Slide trọng tâm]",
        "• Đối chiếu trực tiếp đủ 7 thí nghiệm: trên cùng dấu vết FAST '25 (E4–E7), độ lệch dưới 0,4 đến 3,5 điểm phần trăm.",
        "• Các phép đo vật lý E2–E3 tái hiện đúng chiều hướng nhưng khác biên độ tuyệt đối do mô hình 7B và băng thông PCIe.",
    ])

    # ----- S08 (07:00-07:55, 55s) — SV2 Tuấn Vũ -----
    s = blank_slide(prs)
    head(s, 2, 8, "SV2 · Vũ", "Kết quả (4): Từ chối Sớm (E7) & Cắt giảm")

    picture_fit(s, fig_dir / "fig5_early_rejection_fig9.png", MARGIN + Inches(6.05), Inches(5.78), Inches(12.10), Inches(6.85), border_color=RULE)

    rx = Inches(13.60)
    rw = Inches(5.25)
    ab_items = [
        ("E7 · Quá tải 2×", ACCENT2, f"Từ chối {fdelta(e7_ov.get('rej_reduction_vs_none_pct'), 2)} · Dập dao động P/D"),
        ("E5 · Ngưỡng thích nghi", ACCENT, f"{ff(dig(e5_ref,'kvcache_centric','mean_ttft_s'), 2)}s → {ff(dig(e5_ref,'kvcache_adaptive','mean_ttft_s'), 2)}s (p < 0,05)"),
        ("E4 · Cache toàn cục", ACCENT, f"Global {fpct(dig(e4,'conversation','global_3m'), 1)} vs Local {fpct(dig(e4,'conversation','local_3m'), 1)}"),
        ("Ablation · P:D & BW", INK, "4P+4D tối ưu; bão hòa từ 25 GB/s"),
    ]
    cy = Inches(2.26)
    for ttl, col, desc in ab_items:
        rect(s, rx, cy, rw, Inches(1.56), WASH)
        text(s, rx + Inches(0.24), cy + Inches(0.14), rw - Inches(0.48), Inches(0.40), ttl, 20.5, col, bold=True)
        text(s, rx + Inches(0.24), cy + Inches(0.66), rw - Inches(0.48), Inches(0.76), desc, 19.0, BODY)
        cy += Inches(1.76)

    takeaway(s, "Prediction-based ER dập tắt dao động ngược pha P/D; ngưỡng thích nghi giảm thêm TTFT không cần chỉnh tay.")
    add_notes(s, [
        "[SV2: Đoàn Công Tuấn Vũ | 07:00–07:55 | ~55s]",
        "• Hình 5 cho thấy Naive ER gây dao động tải ngược pha P/D mạnh, còn Prediction-based ER ổn định hóa tải và giảm sâu công prefill lãng phí.",
        "• Biến thể KVCache-Adaptive giảm thêm TTFT có ý nghĩa thống kê (Wilcoxon p < 0,05), còn khảo sát băng thông xác nhận PCIe Gen4 đạt vùng hiệu quả cho 7B.",
    ])

    # ----- S09 (07:55-08:45, 50s) — SV2 Tuấn Vũ -----
    s = blank_slide(prs)
    head(s, 3, 9, "SV2 · Vũ", "Thảo luận: 5 Nguyên nhân Δ & Hạn chế")

    lx = MARGIN
    lw = Inches(11.15)
    causes = [
        ("1. 7B vs 70B", "56 KiB vs 320 KB → trễ nhỏ, vượt PCIe"),
        ("2. PCIe vs RDMA", "T_{xfer} chi phối → Layer-wise < 8,6×"),
        ("3. FlashAttn-2", "Độ dốc prefill nhẹ hơn vLLM '24"),
        ("4. Sim vs Cụm", "Không nhiễu NIC/OS → đuôi gọn hơn"),
        ("5. B=512 vs 256", "Hit 55% (v5) < 59% (FAST '25)"),
    ]
    ry = Inches(2.26)
    for idx, (lbl, exp) in enumerate(causes):
        rect(s, lx, ry, lw, Inches(1.28), WASH if idx % 2 == 0 else GROUND, line=None if idx % 2 == 0 else RULE)
        text(s, lx + Inches(0.24), ry + Inches(0.14), lw - Inches(0.48), Inches(0.40), lbl, 21.0, ACCENT2, bold=True)
        text(s, lx + Inches(0.24), ry + Inches(0.62), lw - Inches(0.48), Inches(0.54), exp, 19.5, BODY)
        ry += Inches(1.42)

    rx = Inches(12.65)
    rw = Inches(6.20)
    rect(s, rx, Inches(2.26), rw, Inches(6.98), WASH)
    text(s, rx + Inches(0.28), Inches(2.48), rw - Inches(0.56), Inches(0.44), "Hạn chế & Mở rộng", 23.0, INK, bold=True)
    cues(s, rx + Inches(0.28), Inches(3.16), rw - Inches(0.56), Inches(5.70), [
        ("1 GPU: ", "PCIe cục bộ, chưa đo RDMA đa nút"),
        ("7B GQA: ", "Chưa đo AllReduce TP=8"),
        ("Trace: ", "Khóa B=512 (ẩn văn bản)"),
        ("Mở rộng: ", "vLLM đa nút + KV FP8"),
    ], size=20.5, gap=18.0)

    takeaway(s, "Mọi độ lệch quy chiếu minh bạch về 5 yếu tố phần cứng, mô hình & dấu vết.")
    add_notes(s, [
        "[SV2: Đoàn Công Tuấn Vũ | 07:55–08:45 | ~50s]",
        "• Năm nguyên nhân định lượng giải thích toàn bộ độ lệch: mô hình 7B vs 70B, PCIe vs RDMA, FlashAttention-2, mô phỏng không có nhiễu NIC/OS, và khác biệt kích thước khối B=512 vs B=256.",
        "• Nhóm cũng nêu trung thực 3 hạn chế thực nghiệm và định hướng triển khai đa nút + lượng tử hóa KVCache.",
    ])

    # ----- S10 (08:45-09:15, 30s) — SV2 Tuấn Vũ -----
    s = blank_slide(prs)
    head(s, 4, 10, "SV2 · Vũ", "Đóng góp Nhóm 09 (50/50) & GitHub")

    bw = Inches(8.62)
    rect(s, MARGIN, Inches(2.28), bw, Inches(5.40), WASH, line=ACCENT, line_pt=1.8)
    rect(s, MARGIN, Inches(2.28), bw, Inches(0.76), ACCENT)
    text(s, MARGIN + Inches(0.28), Inches(2.44), bw - Inches(0.56), Inches(0.44), "SV1 · Phan Gia Bảo (102220265)", 23.0, GROUND, bold=True)
    cues(s, MARGIN + Inches(0.28), Inches(3.26), bw - Inches(0.56), Inches(4.20), [
        ("Repo: ", "GitHub, 3 trace FAST '25"),
        ("GPU: ", "gpu_profiler (E1–E3b), Colab"),
        ("IMRaD: ", "Mục 1–2, 8 OMML, Mục 3.1"),
        ("Bảo vệ: ", "S01–S05 & Demo Colab"),
    ], size=21.5, gap=16.0)

    vx = MARGIN + bw + Inches(0.46)
    rect(s, vx, Inches(2.28), bw, Inches(5.40), WASH, line=ACCENT2, line_pt=1.8)
    rect(s, vx, Inches(2.28), bw, Inches(0.76), ACCENT2)
    text(s, vx + Inches(0.28), Inches(2.44), bw - Inches(0.56), Inches(0.44), "SV2 · Đoàn Công Tuấn Vũ (102220304)", 23.0, GROUND, bold=True)
    cues(s, vx + Inches(0.28), Inches(3.26), bw - Inches(0.56), Inches(4.20), [
        ("Sim: ", "simulator, experiments (E4–E7)"),
        ("QA: ", "6 hình 300 DPI, pytest"),
        ("IMRaD: ", "Mục 3.2–4, Đối chiếu, Demo"),
        ("Bảo vệ: ", "S06–S11 & Demo Web"),
    ], size=21.5, gap=16.0)

    rect(s, MARGIN, Inches(8.02), CW, Inches(1.22), GROUND, line=RULE)
    text(s, MARGIN + Inches(0.28), Inches(8.14), CW - Inches(0.56), Inches(0.40), "GitHub (chia sẻ TS. Ninh Khánh Duy · README + Trace + Commits):", 19.5, MUTE, bold=True)
    text(s, MARGIN + Inches(0.28), Inches(8.60), CW - Inches(0.56), Inches(0.48), "https://github.com/BenWork17/mooncake-fast25-repro-nhom09", 23.0, ACCENT, bold=True)

    takeaway(s, "Đóng góp 50/50 minh bạch trên từng module, commit GitHub và phần bảo vệ.")
    add_notes(s, [
        "[SV2: Đoàn Công Tuấn Vũ | 08:45–09:15 | ~30s]",
        "• Đóng góp phân định rõ 50/50 giữa Gia Bảo (hạ tầng repo, Tầng 1 GPU Colab, Mục 1–2 & 3.1) và Tuấn Vũ (Tầng 2 mô phỏng, biểu đồ, kiểm thử, Mục 3.2–4 & Web Demo), thể hiện rõ qua lịch sử commit trên GitHub.",
    ])

    # ----- S11 (09:15-09:30, 15s) — Demo & Q&A -----
    s = blank_slide(prs)
    head(s, 4, 11, "Nhóm 09", "Trình diễn (Demo) & Hỏi đáp (Q&A)")

    kpis = [
        (f"MAPE {ff(fp.get('calibration_mape_pct'), 2)}%", "Hiệu chuẩn GPU", gpu_short, ACCENT),
        (fdelta(e6c.get("goodput_gain_vs_vllm_pct"), 1), "Goodput vs vLLM", "Trace FAST '25", ACCENT),
        (fdelta(e7_ov.get("rej_reduction_vs_none_pct"), 2), "Từ chối 2×", "Ổn định P/D", ACCENT2),
        ("05:30", "Demo & Q&A", "2:30 + 3:00", INK),
    ]
    kx = MARGIN
    kw = Inches(4.20)
    for big, lbl, sub, col in kpis:
        rect(s, kx, Inches(2.30), kw, Inches(2.65), WASH)
        text(s, kx + Inches(0.24), Inches(2.48), kw - Inches(0.48), Inches(0.76), big, 38.0, col, bold=True)
        text(s, kx + Inches(0.24), Inches(3.38), kw - Inches(0.48), Inches(0.42), lbl, 21.5, INK, bold=True)
        text(s, kx + Inches(0.24), Inches(3.92), kw - Inches(0.48), Inches(0.80), sub, 19.0, BODY)
        kx += kw + Inches(0.30)

    rect(s, MARGIN, Inches(5.36), CW, Inches(2.55), GROUND, line=ACCENT, line_pt=1.5)
    text(s, MARGIN + Inches(0.30), Inches(5.56), CW - Inches(0.60), Inches(0.44), "Lộ trình Demo (2:30)", 23.0, ACCENT, bold=True)
    cues(s, MARGIN + Inches(0.30), Inches(6.18), CW - Inches(0.60), Inches(1.55), [
        ("Gia Bảo (1:00): ", "GitHub commits & Colab GPU Notebook"),
        ("Tuấn Vũ (1:30): ", "Demo_Mooncake_Nhom09.html (offline)"),
    ], size=22.0, gap=14.0)

    double_rule(s, MARGIN, Inches(8.42), Inches(12.2), INK)
    text(s, MARGIN, Inches(8.76), CW, Inches(0.64), "Trân trọng cảm ơn Thầy — Xin mời Q&A!", 30.0, ACCENT, bold=True)
    text(s, MARGIN, Inches(9.54), CW, Inches(0.44), "Nhóm 09 · Bảo (102220265) · Vũ (102220304) · 22T_Nhat1", 19.0, MUTE)
    add_notes(s, [
        "[Cả nhóm | 09:15–09:30 | ~15s -> 05:30 Demo & Q&A]",
        "• Kết thúc phần slide đúng 9 phút 30 giây. Nhóm xin chuyển sang 2 phút 30 giây demo trực tiếp và phần hỏi đáp.",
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
    assert stats["avg_words_per_slide"] <= 95.0, (
        f"Avg words/slide {stats['avg_words_per_slide']} exceeds <= 95.0 conciseness cap!"
    )

    if args.export_pdf or args.smoke_test:
        pdf_out = out_pptx.with_suffix(".pdf")
        if export_pptx_pdf_preview(out_pptx, pdf_out):
            print(f"[PPTX PDF EXPORT OK] {pdf_out} ({pdf_out.stat().st_size:,} B)")


if __name__ == "__main__":
    main()
