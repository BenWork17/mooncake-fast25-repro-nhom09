"""DUT Typography, Cover Layout & OOXML Helpers for Mooncake IMRaD Report.

Visual/typography tokens extracted from reference file:
  E:\\2026\\DUT\\DSS\\SauGK\\22Nh15-DSS-102220265-102220267\\22Nh15-DSS-BaoCao-102220265-102220267.docx
Hardened against Round 1 Defense Critique (A-C4, A-C10, A-C11):
  - Nested inline rich-run parsing (`code`, _{sub}, ^{sup} INSIDE **bold**/*italic*)
  - Strict leak verification (catches **, `, _{, ^{, ![ , ```, None, NaN, DRY-RUN)
  - Full-width readable figure embedding (15.3 cm wide, max_height_cm 8.5-9.5 cm)
  - Keep-together support for short tables (zero awkward 1+5 or 1+1 page splits)
  - Unified typography defaults (12.0 pt / 1.28 line spacing) targeting 13-14 main pages
"""

from __future__ import annotations

import io
import re
import subprocess
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

from omml_helper import insert_equation_table

# ---------------------------------------------------------------------
# Verified DUT Page & Typography Tokens
# ---------------------------------------------------------------------
PAGE_W_CM = 21.0
PAGE_H_CM = 29.7
MARGIN_TOP_CM = 2.5
MARGIN_BOTTOM_CM = 2.5
MARGIN_LEFT_CM = 3.5
MARGIN_RIGHT_CM = 2.0
USABLE_WIDTH_CM = 15.5
MAX_FIG_HEIGHT_CM = 18.5
HEADER_DIST_CM = 1.27
FOOTER_DIST_CM = 1.27

DEFAULT_BODY_PT = 12.0
DEFAULT_LINE_SPACING = 1.13

FONT_MAIN = "Times New Roman"
FONT_CODE = "Courier New"
BLACK = RGBColor(0x00, 0x00, 0x00)
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


@dataclass(frozen=True)
class PaperMeta:
    course_title: str = "Học phần: Các Hệ Thống Thông Minh (K22)"
    report_label: str = "BÁO CÁO KẾT THÚC HỌC PHẦN"
    paper_title_vi: str = (
        "Tái lập thực nghiệm và đánh giá hiệu chuẩn GPU kiến trúc phân tán "
        "lấy KVCache làm trung tâm (Mooncake) cho phục vụ mô hình ngôn ngữ lớn"
    )
    paper_title_en: str = (
        "GPU-Calibrated Experimental Reproduction and Comparative Evaluation of "
        "Mooncake: A KVCache-Centric Disaggregated Architecture for LLM Serving"
    )
    advisor: str = "TS. Ninh Khánh Duy"
    group_label: str = "Nhóm 09"
    class_name: str = "22T_Nhat1"
    students: tuple[tuple[str, str, str], ...] = (
        ("Phan Gia Bảo", "22T_Nhat1", "102220265"),
        ("Đoàn Công Tuấn Vũ", "22T_Nhat1", "102220304"),
    )
    location_date: str = "ĐÀ NẴNG, 12/2026"
    header_running: str = "Báo Cáo Kết Thúc Học Phần — Các Hệ Thống Thông Minh (Nhóm 09)"
    footer_authors: str = "Phan Gia Bảo – Đoàn Công Tuấn Vũ (Nhóm 09)"
    repo_url: str = "https://github.com/BenWork17/mooncake-fast25-repro-nhom09"


# ---------------------------------------------------------------------
# Low-level XML Font / Style / Border Utilities
# ---------------------------------------------------------------------
def _set_rfonts(rPr, font_name: str = FONT_MAIN) -> None:
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rFonts.set(qn(attr), font_name)
    for theme_attr in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if qn(theme_attr) in rFonts.attrib:
            del rFonts.attrib[qn(theme_attr)]


def _set_run_font(
    run,
    name: str = FONT_MAIN,
    size_pt: Optional[float] = None,
    bold: Optional[bool] = None,
    italic: Optional[bool] = None,
    underline: Optional[bool] = None,
) -> None:
    run.font.name = name
    run.font.color.rgb = BLACK
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if underline is not None:
        run.underline = underline
    rPr = run._r.get_or_add_rPr()
    _set_rfonts(rPr, name)
    col = rPr.find(qn("w:color"))
    if col is None:
        col = OxmlElement("w:color")
        rPr.append(col)
    col.set(qn("w:val"), "000000")
    if qn("w:themeColor") in col.attrib:
        del col.attrib[qn("w:themeColor")]


def _configure_style(
    style,
    size_pt: float,
    bold: bool = False,
    italic: bool = False,
    all_caps: bool = False,
    font_name: str = FONT_MAIN,
) -> None:
    style.font.name = font_name
    style.font.size = Pt(size_pt)
    style.font.bold = bold
    style.font.italic = italic
    style.font.all_caps = all_caps
    style.font.color.rgb = BLACK
    rPr = style.element.get_or_add_rPr()
    _set_rfonts(rPr, font_name)
    col = rPr.find(qn("w:color"))
    if col is None:
        col = OxmlElement("w:color")
        rPr.append(col)
    col.set(qn("w:val"), "000000")
    if qn("w:themeColor") in col.attrib:
        del col.attrib[qn("w:themeColor")]


def _set_doc_defaults(doc: Document, body_pt: float = DEFAULT_BODY_PT) -> None:
    styles_el = doc.styles.element
    docDefaults = styles_el.find(qn("w:docDefaults"))
    if docDefaults is None:
        docDefaults = OxmlElement("w:docDefaults")
        styles_el.insert(0, docDefaults)
    rPrDefault = docDefaults.find(qn("w:rPrDefault"))
    if rPrDefault is None:
        rPrDefault = OxmlElement("w:rPrDefault")
        docDefaults.insert(0, rPrDefault)
    rPr = rPrDefault.find(qn("w:rPr"))
    if rPr is None:
        rPr = OxmlElement("w:rPr")
        rPrDefault.append(rPr)
    _set_rfonts(rPr, FONT_MAIN)
    half_pt = str(int(round(body_pt * 2)))
    for tag in ("w:sz", "w:szCs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = OxmlElement(tag)
            rPr.append(el)
        el.set(qn("w:val"), half_pt)
    col = rPr.find(qn("w:color"))
    if col is None:
        col = OxmlElement("w:color")
        rPr.append(col)
    col.set(qn("w:val"), "000000")


def _get_or_add_style(doc: Document, name: str, stype=WD_STYLE_TYPE.PARAGRAPH):
    try:
        return doc.styles[name]
    except KeyError:
        return doc.styles.add_style(name, stype)


def setup_styles(
    doc: Document,
    body_pt: float = DEFAULT_BODY_PT,
    line_spacing: float = DEFAULT_LINE_SPACING,
) -> None:
    """Configure clean monochrome Times New Roman styles matching DUT reference."""
    _set_doc_defaults(doc, body_pt=body_pt)

    normal = doc.styles["Normal"]
    _configure_style(normal, body_pt, bold=False, italic=False)
    npf = normal.paragraph_format
    npf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    npf.first_line_indent = Cm(0.95)
    npf.line_spacing = line_spacing
    npf.space_before = Pt(0)
    npf.space_after = Pt(1.5)

    h1 = doc.styles["Heading 1"]
    _configure_style(h1, 14.5, bold=True, all_caps=True)
    h1pf = h1.paragraph_format
    h1pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h1pf.first_line_indent = Cm(0)
    h1pf.left_indent = Cm(0)
    h1pf.line_spacing = 1.20
    h1pf.space_before = Pt(8)
    h1pf.space_after = Pt(3)
    h1pf.keep_with_next = True
    h1pf.keep_together = True
    h1pf.page_break_before = False

    h2 = doc.styles["Heading 2"]
    _configure_style(h2, 13.0, bold=True)
    h2pf = h2.paragraph_format
    h2pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h2pf.first_line_indent = Cm(0)
    h2pf.left_indent = Cm(0)
    h2pf.line_spacing = 1.18
    h2pf.space_before = Pt(6)
    h2pf.space_after = Pt(2)
    h2pf.keep_with_next = True

    h3 = doc.styles["Heading 3"]
    _configure_style(h3, 12.0, bold=True, italic=True)
    h3pf = h3.paragraph_format
    h3pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    h3pf.first_line_indent = Cm(0)
    h3pf.left_indent = Cm(0)
    h3pf.line_spacing = 1.22
    h3pf.space_before = Pt(5)
    h3pf.space_after = Pt(2)
    h3pf.keep_with_next = True

    cap = _get_or_add_style(doc, "Caption", WD_STYLE_TYPE.PARAGRAPH)
    _configure_style(cap, 11.0, bold=True, italic=True)
    cpf = cap.paragraph_format
    cpf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cpf.first_line_indent = Cm(0)
    cpf.left_indent = Cm(0)
    cpf.line_spacing = 1.15
    cpf.space_before = Pt(2.5)
    cpf.space_after = Pt(4)

    for hname in ("Hyperlink", "FollowedHyperlink"):
        hst = _get_or_add_style(doc, hname, WD_STYLE_TYPE.CHARACTER)
        _configure_style(hst, body_pt, bold=False, italic=False)
        hst.font.underline = False


def configure_section_geometry(section) -> None:
    section.page_width = Cm(PAGE_W_CM)
    section.page_height = Cm(PAGE_H_CM)
    section.top_margin = Cm(MARGIN_TOP_CM)
    section.bottom_margin = Cm(MARGIN_BOTTOM_CM)
    section.left_margin = Cm(MARGIN_LEFT_CM)
    section.right_margin = Cm(MARGIN_RIGHT_CM)
    section.gutter = Cm(0.0)
    section.header_distance = Cm(HEADER_DIST_CM)
    section.footer_distance = Cm(FOOTER_DIST_CM)


def set_section_pg_num_start(section, start: int = 1) -> None:
    sectPr = section._sectPr
    pgNumType = sectPr.find(qn("w:pgNumType"))
    if pgNumType is None:
        pgNumType = OxmlElement("w:pgNumType")
        sectPr.append(pgNumType)
    pgNumType.set(qn("w:fmt"), "decimal")
    pgNumType.set(qn("w:start"), str(start))


def add_complex_field(
    paragraph,
    instr: str,
    placeholder: str = "",
    size_pt: float = 10.0,
    bold: bool = False,
    italic: bool = False,
    dirty: bool = False,
) -> None:
    r_begin = paragraph.add_run()
    _set_run_font(r_begin, size_pt=size_pt, bold=bold, italic=italic)
    fb = OxmlElement("w:fldChar")
    fb.set(qn("w:fldCharType"), "begin")
    if dirty:
        fb.set(qn("w:dirty"), "true")
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" {instr} "
    fs = OxmlElement("w:fldChar")
    fs.set(qn("w:fldCharType"), "separate")
    r_begin._r.extend([fb, it, fs])

    r_val = paragraph.add_run(placeholder)
    _set_run_font(r_val, size_pt=size_pt, bold=bold, italic=italic)

    r_end = paragraph.add_run()
    _set_run_font(r_end, size_pt=size_pt, bold=bold, italic=italic)
    fe = OxmlElement("w:fldChar")
    fe.set(qn("w:fldCharType"), "end")
    r_end._r.append(fe)


def set_table_borders(table, border_sz: int = 4, none: bool = False) -> None:
    tblPr = table._tbl.tblPr
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    if none:
        xml = (
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="none"/><w:left w:val="none"/>'
            '<w:bottom w:val="none"/><w:right w:val="none"/>'
            '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
            "</w:tblBorders>"
        )
    else:
        xml = (
            f'<w:tblBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="{border_sz}" w:space="0" w:color="000000"/>'
            f'<w:left w:val="single" w:sz="{border_sz}" w:space="0" w:color="000000"/>'
            f'<w:bottom w:val="single" w:sz="{border_sz}" w:space="0" w:color="000000"/>'
            f'<w:right w:val="single" w:sz="{border_sz}" w:space="0" w:color="000000"/>'
            f'<w:insideH w:val="single" w:sz="{border_sz}" w:space="0" w:color="000000"/>'
            f'<w:insideV w:val="single" w:sz="{border_sz}" w:space="0" w:color="000000"/>'
            "</w:tblBorders>"
        )
    tblPr.append(parse_xml(xml))


def set_fixed_table_layout(table, widths_cm: list[float]) -> None:
    table.autofit = False
    tblPr = table._tbl.tblPr
    for tag in ("w:tblW", "w:tblLayout"):
        old = tblPr.find(qn(tag))
        if old is not None:
            tblPr.remove(old)
    total_dxa = int(round(sum(widths_cm) * 567.0))
    tblPr.append(parse_xml(f'<w:tblW {nsdecls("w")} w:w="{total_dxa}" w:type="dxa"/>'))
    tblPr.append(parse_xml(f'<w:tblLayout {nsdecls("w")} w:type="fixed"/>'))

    tblGrid = table._tbl.tblGrid
    if tblGrid is not None:
        for gc in list(tblGrid):
            tblGrid.remove(gc)
        for w in widths_cm:
            gc = OxmlElement("w:gridCol")
            gc.set(qn("w:w"), str(int(round(w * 567.0))))
            tblGrid.append(gc)

    for row in table.rows:
        for cell, w in zip(row.cells, widths_cm):
            cell.width = Cm(w)
            tcPr = cell._tc.get_or_add_tcPr()
            old_w = tcPr.find(qn("w:tcW"))
            if old_w is not None:
                tcPr.remove(old_w)
            tcPr.append(
                parse_xml(
                    f'<w:tcW {nsdecls("w")} w:w="{int(round(w * 567.0))}" w:type="dxa"/>'
                )
            )


def set_cell_margins(cell, top: int = 45, bottom: int = 45, left: int = 75, right: int = 75) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    old = tcPr.find(qn("w:tcMar"))
    if old is not None:
        tcPr.remove(old)
    tcPr.append(
        parse_xml(
            f'<w:tcMar {nsdecls("w")}>'
            f'<w:top w:w="{top}" w:type="dxa"/>'
            f'<w:left w:w="{left}" w:type="dxa"/>'
            f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
            f'<w:right w:w="{right}" w:type="dxa"/>'
            "</w:tcMar>"
        )
    )


def set_row_flags(row, is_header: bool = False) -> None:
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))
    if is_header:
        trPr.append(OxmlElement("w:tblHeader"))


def _enable_update_fields(doc: Document) -> None:
    settings = doc.settings.element
    uf = settings.find(qn("w:updateFields"))
    if uf is None:
        uf = OxmlElement("w:updateFields")
        settings.append(uf)
    uf.set(qn("w:val"), "true")


# ---------------------------------------------------------------------
# High-Level IMRaD Document Builder (DUT Cover + IMRaD Paper + Appendix)
# ---------------------------------------------------------------------
class IMRaDReportDoc:
    def __init__(
        self,
        meta: PaperMeta,
        assets_dir: Path,
        body_pt: float = DEFAULT_BODY_PT,
        line_spacing: float = DEFAULT_LINE_SPACING,
    ) -> None:
        self.meta = meta
        self.assets_dir = Path(assets_dir)
        self.body_pt = body_pt
        self.line_spacing = line_spacing

        self.doc = Document()
        setup_styles(self.doc, body_pt=body_pt, line_spacing=line_spacing)
        configure_section_geometry(self.doc.sections[0])
        self.doc.sections[0].different_first_page_header_footer = False

        self.fig_count = 0
        self.tab_count = 0
        self.app_tab_counts: dict[str, int] = {}
        self.eq_main_count = 0
        self.eq_app_count = 0
        self.omml_count = 0
        self.inline_citations: set[int] = set()

    # --- Section 0: DUT Reference Cover Page -------------------------
    def build_dut_cover_page(self) -> None:
        dut_logo = self.assets_dir / "dut_logo.png"
        it_logo = self.assets_dir / "it_logo.png"
        if not dut_logo.exists() or not it_logo.exists():
            raise FileNotFoundError(
                f"Missing DUT/IT logos in {self.assets_dir}. Expected dut_logo.png and it_logo.png."
            )

        hdr_tbl = self.doc.add_table(rows=1, cols=3)
        hdr_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_borders(hdr_tbl, none=True)
        widths = [2.75, 10.0, 2.75]
        set_fixed_table_layout(hdr_tbl, widths)
        row = hdr_tbl.rows[0]
        set_row_flags(row)

        c0, c1, c2 = row.cells
        for c in (c0, c1, c2):
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(c, 20, 20, 20, 20)

        p0 = c0.paragraphs[0]
        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p0.paragraph_format.first_line_indent = Cm(0)
        p0.paragraph_format.space_before = Pt(0)
        p0.paragraph_format.space_after = Pt(0)
        p0.add_run().add_picture(str(dut_logo), width=Cm(2.50), height=Cm(2.49))

        p_uni = c1.paragraphs[0]
        p_uni.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_uni.paragraph_format.first_line_indent = Cm(0)
        p_uni.paragraph_format.line_spacing = 1.2
        p_uni.paragraph_format.space_before = Pt(0)
        p_uni.paragraph_format.space_after = Pt(4)
        _set_run_font(
            p_uni.add_run("Đại học Bách khoa, Đại học Đà Nẵng (DUT)"),
            size_pt=13.5,
            bold=True,
        )

        p_fac = c1.add_paragraph()
        p_fac.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_fac.paragraph_format.first_line_indent = Cm(0)
        p_fac.paragraph_format.line_spacing = 1.2
        p_fac.paragraph_format.space_before = Pt(0)
        p_fac.paragraph_format.space_after = Pt(0)
        _set_run_font(p_fac.add_run("KHOA CÔNG NGHỆ THÔNG TIN"), size_pt=16.0, bold=True)

        p2 = c2.paragraphs[0]
        p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p2.paragraph_format.first_line_indent = Cm(0)
        p2.paragraph_format.space_before = Pt(0)
        p2.paragraph_format.space_after = Pt(0)
        p2.add_run().add_picture(str(it_logo), width=Cm(2.40), height=Cm(2.41))

        def _cover_p(
            text: str,
            size_pt: float,
            bold: bool = True,
            italic: bool = False,
            space_before: float = 0,
            space_after: float = 6,
            line_spacing: float = 1.35,
        ) -> None:
            p = self.doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = line_spacing
            p.paragraph_format.space_before = Pt(space_before)
            p.paragraph_format.space_after = Pt(space_after)
            _set_run_font(p.add_run(text), size_pt=size_pt, bold=bold, italic=italic)

        _cover_p(self.meta.report_label, 20.0, bold=True, space_before=44, space_after=8)
        _cover_p(self.meta.course_title, 18.0, bold=True, space_before=0, space_after=30)
        _cover_p("Tên Đề Tài:", 15.0, bold=True, space_before=0, space_after=10)
        _cover_p(self.meta.paper_title_vi, 15.5, bold=True, space_before=0, space_after=8, line_spacing=1.35)
        _cover_p(self.meta.paper_title_en, 12.5, bold=False, italic=True, space_before=0, space_after=48, line_spacing=1.25)

        _cover_p(
            f"Giảng viên hướng dẫn:    {self.meta.advisor}",
            14.0,
            bold=True,
            space_before=0,
            space_after=8,
        )
        _cover_p(
            f"Nhóm thực hiện:    {self.meta.group_label}",
            13.5,
            bold=True,
            space_before=0,
            space_after=14,
        )

        stu_tbl = self.doc.add_table(rows=1 + len(self.meta.students), cols=3)
        stu_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_borders(stu_tbl, border_sz=4, none=False)
        stu_widths = [6.0, 4.5, 5.0]
        set_fixed_table_layout(stu_tbl, stu_widths)

        rows_data = [["HỌ VÀ TÊN", "Lớp Học Phần", "Mã Sinh Viên"]] + [
            list(s) for s in self.meta.students
        ]
        for r_idx, r_data in enumerate(rows_data):
            row_obj = stu_tbl.rows[r_idx]
            set_row_flags(row_obj, is_header=(r_idx == 0))
            for c_idx, val in enumerate(r_data):
                cell = row_obj.cells[c_idx]
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                set_cell_margins(cell, 85, 85, 80, 80)
                cp = cell.paragraphs[0]
                cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cp.paragraph_format.first_line_indent = Cm(0)
                cp.paragraph_format.line_spacing = 1.2
                cp.paragraph_format.space_before = Pt(0)
                cp.paragraph_format.space_after = Pt(0)
                _set_run_font(cp.add_run(val), size_pt=13.0, bold=(r_idx == 0))

        _cover_p(self.meta.location_date, 14.0, bold=False, space_before=56, space_after=0)

    # --- Section 1: Main IMRaD Body + Appendix -----------------------
    def start_paper_section(self) -> None:
        sec1 = self.doc.add_section(WD_SECTION.NEW_PAGE)
        configure_section_geometry(sec1)
        set_section_pg_num_start(sec1, start=1)
        sec1.different_first_page_header_footer = False
        sec1.header.is_linked_to_previous = False
        sec1.footer.is_linked_to_previous = False

        hp = sec1.header.paragraphs[0]
        hp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        hp.paragraph_format.first_line_indent = Cm(0)
        hp.paragraph_format.space_before = Pt(0)
        hp.paragraph_format.space_after = Pt(0)
        _set_run_font(hp.add_run(self.meta.header_running), size_pt=10.0, italic=True)

        for p_old in list(sec1.footer.paragraphs):
            p_old._element.getparent().remove(p_old._element)
        ftbl = sec1.footer.add_table(rows=1, cols=2, width=Cm(USABLE_WIDTH_CM))
        ftbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_borders(ftbl, none=True)
        fwidths = [12.5, 3.0]
        set_fixed_table_layout(ftbl, fwidths)
        frow = ftbl.rows[0]
        set_row_flags(frow)
        fc0, fc1 = frow.cells
        set_cell_margins(fc0, 0, 0, 0, 0)
        set_cell_margins(fc1, 0, 0, 0, 0)

        fp0 = fc0.paragraphs[0]
        fp0.alignment = WD_ALIGN_PARAGRAPH.LEFT
        fp0.paragraph_format.first_line_indent = Cm(0)
        fp0.paragraph_format.space_before = Pt(0)
        fp0.paragraph_format.space_after = Pt(0)
        _set_run_font(fp0.add_run(self.meta.footer_authors), size_pt=10.0, italic=True)

        fp1 = fc1.paragraphs[0]
        fp1.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        fp1.paragraph_format.first_line_indent = Cm(0)
        fp1.paragraph_format.space_before = Pt(0)
        fp1.paragraph_format.space_after = Pt(0)
        add_complex_field(fp1, "PAGE", placeholder="1", size_pt=10.0, italic=True)

    # --- Paper Header Block (IMRaD Front Matter on Page 1) -----------
    def build_imrad_title_abstract(self, abstract_text: str, keywords: list[str]) -> None:
        p_t = self.doc.add_paragraph()
        p_t.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_t.paragraph_format.first_line_indent = Cm(0)
        p_t.paragraph_format.line_spacing = 1.22
        p_t.paragraph_format.space_before = Pt(0)
        p_t.paragraph_format.space_after = Pt(3)
        _set_run_font(p_t.add_run(self.meta.paper_title_vi), size_pt=14.5, bold=True)

        p_en = self.doc.add_paragraph()
        p_en.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_en.paragraph_format.first_line_indent = Cm(0)
        p_en.paragraph_format.line_spacing = 1.18
        p_en.paragraph_format.space_before = Pt(0)
        p_en.paragraph_format.space_after = Pt(5)
        _set_run_font(p_en.add_run(self.meta.paper_title_en), size_pt=11.0, italic=True)

        authors_line = ", ".join(f"{name} ({sid})" for name, _, sid in self.meta.students)
        p_auth = self.doc.add_paragraph()
        p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_auth.paragraph_format.first_line_indent = Cm(0)
        p_auth.paragraph_format.line_spacing = 1.15
        p_auth.paragraph_format.space_before = Pt(0)
        p_auth.paragraph_format.space_after = Pt(2)
        _set_run_font(p_auth.add_run(f"{self.meta.group_label}: {authors_line}"), size_pt=11.0, bold=True)

        p_aff = self.doc.add_paragraph()
        p_aff.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_aff.paragraph_format.first_line_indent = Cm(0)
        p_aff.paragraph_format.line_spacing = 1.15
        p_aff.paragraph_format.space_before = Pt(0)
        p_aff.paragraph_format.space_after = Pt(1)
        _set_run_font(
            p_aff.add_run("Khoa Công nghệ Thông tin, Trường Đại học Bách khoa — Đại học Đà Nẵng"),
            size_pt=10.5,
            italic=True,
        )

        p_adv = self.doc.add_paragraph()
        p_adv.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_adv.paragraph_format.first_line_indent = Cm(0)
        p_adv.paragraph_format.line_spacing = 1.15
        p_adv.paragraph_format.space_before = Pt(0)
        p_adv.paragraph_format.space_after = Pt(6)
        _set_run_font(
            p_adv.add_run(f"Giảng viên hướng dẫn: {self.meta.advisor}"),
            size_pt=10.5,
            italic=True,
        )

        # Clean framed monochrome Abstract block (single thin horizontal rules top & bottom)
        abs_tbl = self.doc.add_table(rows=1, cols=1)
        abs_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_fixed_table_layout(abs_tbl, [USABLE_WIDTH_CM])
        tblPr = abs_tbl._tbl.tblPr
        old = tblPr.find(qn("w:tblBorders"))
        if old is not None:
            tblPr.remove(old)
        tblPr.append(
            parse_xml(
                f'<w:tblBorders {nsdecls("w")}>'
                '<w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
                '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
                '<w:left w:val="none"/><w:right w:val="none"/>'
                '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
                "</w:tblBorders>"
            )
        )
        cell = abs_tbl.rows[0].cells[0]
        set_cell_margins(cell, 75, 75, 110, 110)
        set_row_flags(abs_tbl.rows[0])

        p_abs = cell.paragraphs[0]
        p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_abs.paragraph_format.first_line_indent = Cm(0)
        p_abs.paragraph_format.line_spacing = 1.20
        p_abs.paragraph_format.space_before = Pt(0)
        p_abs.paragraph_format.space_after = Pt(3)
        _set_run_font(p_abs.add_run("Tóm tắt — "), size_pt=11.0, bold=True)
        self._add_rich_runs(p_abs, abstract_text, size_pt=11.0)

        p_kw = cell.add_paragraph()
        p_kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p_kw.paragraph_format.first_line_indent = Cm(0)
        p_kw.paragraph_format.line_spacing = 1.18
        p_kw.paragraph_format.space_before = Pt(2)
        p_kw.paragraph_format.space_after = Pt(0)
        _set_run_font(p_kw.add_run("Từ khóa: "), size_pt=11.0, bold=True)
        _set_run_font(p_kw.add_run("; ".join(keywords) + "."), size_pt=11.0, italic=True)

    # --- Content Primitives ------------------------------------------
    def h1(self, text: str, page_break_before: bool = False) -> None:
        p = self.doc.add_paragraph(style="Heading 1")
        p.paragraph_format.page_break_before = page_break_before
        self._add_rich_runs(p, text, size_pt=14.5, base_bold=True)

    def h2(self, text: str) -> None:
        p = self.doc.add_paragraph(style="Heading 2")
        self._add_rich_runs(p, text, size_pt=13.0, base_bold=True)

    def h3(self, text: str) -> None:
        p = self.doc.add_paragraph(style="Heading 3")
        self._add_rich_runs(p, text, size_pt=12.0, base_bold=True, base_italic=True)

    def _track_citations(self, text: str) -> None:
        for grp in re.findall(r"\[([0-9,\s\-–]+)\]", text):
            for part in grp.split(","):
                part = part.strip()
                if "-" in part or "–" in part:
                    sep = "–" if "–" in part else "-"
                    b = [x.strip() for x in part.split(sep)]
                    if len(b) == 2 and b[0].isdigit() and b[1].isdigit():
                        for k in range(int(b[0]), int(b[1]) + 1):
                            self.inline_citations.add(k)
                elif part.isdigit():
                    self.inline_citations.add(int(part))

    def _emit_inline_atoms(
        self,
        para,
        text: str,
        size_pt: float,
        bold: bool = False,
        italic: bool = False,
    ) -> None:
        """Render nested `code`, _{sub}, and ^{sup} atoms while preserving bold/italic."""
        atoms = re.split(r"(`[^`]+`|_\{[^{}]+\}|\^\{[^{}]+\})", text)
        for atom in atoms:
            if not atom:
                continue
            if atom.startswith("`") and atom.endswith("`"):
                _set_run_font(
                    para.add_run(atom[1:-1]),
                    name=FONT_CODE,
                    size_pt=max(9.0, size_pt - 1.5),
                    bold=bold,
                    italic=italic,
                )
            elif atom.startswith("_{") and atom.endswith("}"):
                r = para.add_run(atom[2:-1])
                r.font.subscript = True
                _set_run_font(r, size_pt=size_pt, bold=bold, italic=italic)
            elif atom.startswith("^{") and atom.endswith("}"):
                r = para.add_run(atom[2:-1])
                r.font.superscript = True
                _set_run_font(r, size_pt=size_pt, bold=bold, italic=italic)
            else:
                _set_run_font(para.add_run(atom), size_pt=size_pt, bold=bold, italic=italic)

    def _add_rich_runs(
        self,
        para,
        text: str,
        size_pt: float,
        base_bold: bool = False,
        base_italic: bool = False,
    ) -> None:
        """Parse **bold** and *italic* wrappers, recursively rendering `code`/sub/sup inside."""
        tokens = re.split(r"(\*\*(?:(?!\*\*).)+?\*\*|\*(?:(?!\*).)+?\*)", text)
        for tok in tokens:
            if not tok:
                continue
            if tok.startswith("**") and tok.endswith("**"):
                self._emit_inline_atoms(para, tok[2:-2], size_pt=size_pt, bold=True, italic=base_italic)
            elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
                self._emit_inline_atoms(para, tok[1:-1], size_pt=size_pt, bold=base_bold, italic=True)
            else:
                self._emit_inline_atoms(para, tok, size_pt=size_pt, bold=base_bold, italic=base_italic)

    def p(self, text: str, indent: bool = True, keep_with_next: bool = False) -> None:
        self._track_citations(text)
        para = self.doc.add_paragraph(style="Normal")
        if not indent:
            para.paragraph_format.first_line_indent = Cm(0)
        if keep_with_next:
            para.paragraph_format.keep_with_next = True
        self._add_rich_runs(para, text, size_pt=self.body_pt)

    def bullet(self, text: str) -> None:
        self._track_citations(text)
        para = self.doc.add_paragraph(style="Normal")
        pf = para.paragraph_format
        pf.left_indent = Cm(0.85)
        pf.first_line_indent = Cm(-0.35)
        pf.space_before = Pt(0)
        pf.space_after = Pt(1.2)
        pf.line_spacing = max(1.10, self.line_spacing - 0.03)
        self._add_rich_runs(para, "\u2022  " + text, size_pt=self.body_pt)

    def equation(self, mathml: str, fallback: str, appendix: bool = False) -> str:
        if appendix:
            self.eq_app_count += 1
            label = f"A.{self.eq_app_count}"
        else:
            self.eq_main_count += 1
            label = str(self.eq_main_count)
        used_omml = insert_equation_table(
            self.doc,
            mathml=mathml,
            eq_label=label,
            fallback_text=fallback,
            usable_width_cm=USABLE_WIDTH_CM,
        )
        if used_omml:
            self.omml_count += 1
        return label

    def code_block(self, code_text: str, font_size: float = 8.4) -> None:
        tbl = self.doc.add_table(rows=1, cols=1)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_borders(tbl, border_sz=4, none=False)
        set_fixed_table_layout(tbl, [USABLE_WIDTH_CM])
        set_row_flags(tbl.rows[0])
        cell = tbl.rows[0].cells[0]
        set_cell_margins(cell, 55, 55, 95, 95)
        lines = code_text.strip("\n").splitlines()
        for idx, ln in enumerate(lines):
            p = cell.paragraphs[0] if idx == 0 else cell.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.10
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            _set_run_font(p.add_run(ln if ln else " "), name=FONT_CODE, size_pt=font_size)

        sp = self.doc.add_paragraph()
        sp.paragraph_format.first_line_indent = Cm(0)
        sp.paragraph_format.space_before = Pt(0)
        sp.paragraph_format.space_after = Pt(2.5)

    def table(
        self,
        caption: str,
        headers: list[str],
        rows: list[list[Any]],
        widths_cm: list[float],
        font_size: float = 9.5,
        col_alignments: Optional[list[WD_ALIGN_PARAGRAPH]] = None,
        pad_tb: int = 36,
        appendix_prefix: Optional[str] = None,
        keep_together_rows: bool = False,
    ) -> str:
        self._track_citations(caption)
        if appendix_prefix:
            cnt = self.app_tab_counts.get(appendix_prefix, 0) + 1
            self.app_tab_counts[appendix_prefix] = cnt
            num_str = f"{appendix_prefix}{cnt}"
        else:
            self.tab_count += 1
            num_str = str(self.tab_count)

        p_cap = self.doc.add_paragraph(style="Caption")
        p_cap.paragraph_format.keep_with_next = True
        p_cap.paragraph_format.space_before = Pt(4)
        p_cap.paragraph_format.space_after = Pt(2.5)
        self._add_rich_runs(p_cap, f"Bảng {num_str}. {caption}", size_pt=11.0, base_bold=True, base_italic=True)

        total_w = sum(widths_cm)
        norm_w = [round(w * USABLE_WIDTH_CM / total_w, 2) for w in widths_cm]
        norm_w[-1] = round(USABLE_WIDTH_CM - sum(norm_w[:-1]), 2)

        tbl = self.doc.add_table(rows=1 + len(rows), cols=len(headers))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_borders(tbl, border_sz=4, none=False)
        set_fixed_table_layout(tbl, norm_w)

        hrow = tbl.rows[0]
        set_row_flags(hrow, is_header=True)
        for j, htxt in enumerate(headers):
            c = hrow.cells[j]
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(c, pad_tb, pad_tb, 60, 60)
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.10
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            if keep_together_rows:
                p.paragraph_format.keep_with_next = True
            self._add_rich_runs(p, str(htxt), size_pt=font_size, base_bold=True)

        last_idx = len(rows) - 1
        for r_idx, rdata in enumerate(rows):
            row_obj = tbl.rows[1 + r_idx]
            set_row_flags(row_obj, is_header=False)
            for j, val in enumerate(rdata):
                c = row_obj.cells[j]
                c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                set_cell_margins(c, pad_tb, pad_tb, 60, 60)
                p = c.paragraphs[0]
                if col_alignments and j < len(col_alignments):
                    p.alignment = col_alignments[j]
                else:
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.first_line_indent = Cm(0)
                p.paragraph_format.line_spacing = 1.10
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                if keep_together_rows and r_idx < last_idx:
                    p.paragraph_format.keep_with_next = True
                self._add_rich_runs(p, str(val), size_pt=font_size)

        sp = self.doc.add_paragraph()
        sp.paragraph_format.first_line_indent = Cm(0)
        sp.paragraph_format.space_before = Pt(0)
        sp.paragraph_format.space_after = Pt(2)
        return num_str

    def figure(
        self,
        img_path: Path,
        caption: str,
        width_cm: float = 15.3,
        max_height_cm: float = 9.2,
    ) -> str:
        """Embed full-width readable figure (A-C4: avoid shrinking wide plots to 10 cm!)."""
        self._track_citations(caption)
        self.fig_count += 1
        p_img = self.doc.add_paragraph()
        p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_img.paragraph_format.first_line_indent = Cm(0)
        p_img.paragraph_format.space_before = Pt(3)
        p_img.paragraph_format.space_after = Pt(1.5)
        p_img.paragraph_format.keep_with_next = True

        if img_path.exists():
            with Image.open(img_path) as im:
                iw, ih = im.size
            ar = iw / max(1, ih)
            w_cm = min(width_cm, USABLE_WIDTH_CM)
            h_cm = w_cm / ar
            if h_cm > max_height_cm:
                h_cm = max_height_cm
                w_cm = h_cm * ar
            p_img.add_run().add_picture(str(img_path), width=Cm(w_cm), height=Cm(h_cm))
        else:
            _set_run_font(
                p_img.add_run(f"[Hình chưa sinh: {img_path.name}]"),
                size_pt=10.5,
                italic=True,
            )

        p_cap = self.doc.add_paragraph(style="Caption")
        p_cap.paragraph_format.space_before = Pt(1)
        p_cap.paragraph_format.space_after = Pt(4)
        self._add_rich_runs(p_cap, f"Hình {self.fig_count}. {caption}", size_pt=11.0, base_bold=True, base_italic=True)
        return str(self.fig_count)

    def add_references(self, refs: list[str]) -> None:
        self.h1("TÀI LIỆU THAM KHẢO")
        for ref in refs:
            p = self.doc.add_paragraph(style="Normal")
            pf = p.paragraph_format
            pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            pf.left_indent = Cm(0.80)
            pf.first_line_indent = Cm(-0.80)
            pf.line_spacing = 1.06
            pf.space_before = Pt(0)
            pf.space_after = Pt(0.5)
            _set_run_font(p.add_run(ref), size_pt=9.0)

    def verify_clean_text(self, allow_smoke: bool = False) -> list[str]:
        """Strict QA scan for leaked Markdown, raw markup, None/NaN, or DRY-RUN strings."""
        bad_tokens = ["**", "`", "![", "```", "_{", "^{", "None", "NaN", "nan%"]
        if not allow_smoke:
            bad_tokens.extend(["DRY-RUN", "SMOKE FIXTURE", "SMOKE PREVIEW"])
        leaks: list[str] = []
        for p in self.doc.paragraphs:
            t = p.text
            for tok in bad_tokens:
                if tok in t:
                    leaks.append(f"[{tok}] {t[:100]}")
                    break
        for tbl in self.doc.tables:
            # Skip monospace algorithm/CLI code blocks where underscores are expected
            if len(tbl.rows) == 1 and len(tbl.columns) == 1:
                c0 = tbl.rows[0].cells[0]
                if c0.paragraphs and c0.paragraphs[0].runs and c0.paragraphs[0].runs[0].font.name == FONT_CODE:
                    continue
            for row in tbl.rows:
                for c in row.cells:
                    t = c.text
                    for tok in bad_tokens:
                        if tok in t:
                            leaks.append(f"[TBL:{tok}] {t[:100]}")
                            break
        return leaks

    def save(self, out_path: Path) -> Path:
        _enable_update_fields(self.doc)
        buf = io.BytesIO()
        self.doc.save(buf)
        buf.seek(0)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(buf, "r") as zin, zipfile.ZipFile(
            out_path, "w", compression=zipfile.ZIP_DEFLATED
        ) as zout:
            for item in zin.infolist():
                if item.filename.endswith("/"):
                    continue
                data = zin.read(item.filename)
                if item.filename == "word/theme/theme1.xml":
                    txt = data.decode("utf-8")
                    txt = re.sub(
                        r'typeface="(Calibri Light|Calibri|Cambria)"',
                        f'typeface="{FONT_MAIN}"',
                        txt,
                    )
                    data = txt.encode("utf-8")
                zout.writestr(item, data)
        return out_path


# ---------------------------------------------------------------------
# Word COM Repagination, PDF Export & Page Budget Verification
# ---------------------------------------------------------------------
def export_pdf_and_measure_pages(
    docx_path: Path,
    pdf_path: Optional[Path] = None,
    appendix_marker: str = "PHỤ LỤC A",
) -> dict[str, Any]:
    """Update Word fields via WINWORD.EXE COM, export PDF, and measure exact
    Cover / Main IMRaD / Appendix page counts.
    """
    docx_abs = str(docx_path.resolve())
    if pdf_path is None:
        pdf_path = docx_path.with_suffix(".pdf")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_abs = str(pdf_path.resolve())

    ps_script = f"""
$ErrorActionPreference = 'Stop'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
$doc = $null
try {{
    $doc = $word.Documents.Open('{docx_abs}', $false, $false)
    [void]$doc.Fields.Update()
    $doc.Repaginate()
    $totalPages = $doc.ComputeStatistics(2)
    $doc.Save()
    $doc.ExportAsFixedFormat('{pdf_abs}', 17, $false, 0, 0, 1, 1, 0, $true, $true, 1)
    $doc.Close(0)
    $doc = $null
    Write-Output "WORD_TOTAL_PAGES:$totalPages"
}} finally {{
    if ($doc -ne $null) {{ try {{ $doc.Close(0) }} catch {{}} }}
    if ($word -ne $null) {{ try {{ $word.Quit(0) }} catch {{}} }}
    [System.GC]::Collect()
    [System.GC]::WaitForPendingFinalizers()
}}
"""
    res = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script],
        capture_output=True,
        text=True,
        check=True,
        timeout=180,
    )
    word_pages = None
    for line in res.stdout.splitlines():
        if line.startswith("WORD_TOTAL_PAGES:"):
            word_pages = int(line.split(":")[1].strip())

    time.sleep(0.3)

    cover_pages = 1
    total_pdf_pages = word_pages or 0
    appendix_start_pdf_page = None

    try:
        import pymupdf

        with pymupdf.open(str(pdf_path)) as pdf_doc:
            total_pdf_pages = len(pdf_doc)
            for idx, page in enumerate(pdf_doc, 1):
                txt = page.get_text("text") or ""
                if appendix_start_pdf_page is None and appendix_marker in txt:
                    appendix_start_pdf_page = idx
    except Exception:
        try:
            import pypdf

            reader = pypdf.PdfReader(str(pdf_path))
            total_pdf_pages = len(reader.pages)
            for idx, page in enumerate(reader.pages, 1):
                txt = page.extract_text() or ""
                if appendix_start_pdf_page is None and appendix_marker in txt:
                    appendix_start_pdf_page = idx
        except Exception:
            pass

    if appendix_start_pdf_page is not None:
        main_paper_pages = appendix_start_pdf_page - 1 - cover_pages
        appendix_pages = total_pdf_pages - appendix_start_pdf_page + 1
    else:
        main_paper_pages = max(0, total_pdf_pages - cover_pages)
        appendix_pages = 0

    binding_rec = (
        "Đóng bìa mềm (soft-bound, tổng > 15 trang)"
        if total_pdf_pages > 15
        else "Bấm kim góc (corner-stapled, tổng <= 15 trang)"
    )

    return {
        "word_total_pages": word_pages,
        "pdf_total_pages": total_pdf_pages,
        "cover_pages": cover_pages,
        "main_paper_pages": main_paper_pages,
        "appendix_pages": appendix_pages,
        "appendix_start_pdf_page": appendix_start_pdf_page,
        "main_in_range_12_15": 12 <= main_paper_pages <= 15,
        "appendix_le_20": appendix_pages <= 20,
        "binding_recommendation": binding_rec,
        "pdf_path": str(pdf_path),
    }
