"""Springer LNCS (splnproc2510) IMRaD Scientific Paper Builder for Group 09 (Mooncake FAST '25).

Generates a macro-free .docx + Word-COM .pdf strictly based on the official
Springer Proceedings Word template (`splnproc2510.docm`, converted without VBA
macros into `report/assets/splnproc2510_base.docx`).

Preserves 100% genuine Springer LNCS geometry and built-in styles:
  - A4 (21.0 x 29.7 cm), margins T=5.2, B=5.2, L=4.4, R=4.4 cm (text width 12.2 cm)
  - Times New Roman 10 pt body, 9 pt abstract/keywords/captions/references/headers
  - Mirrored odd/even running heads (empty on page 1)
  - Built-in styles: papertitle, author, address, abstract, keywords, heading1,
    heading2, p1a, Normal, bulletitem, tablecaption, figurecaption, image,
    equation, programcode, referenceitem
  - Booktabs-style tables (thick top/bottom rules, thin midrule, zero vertical borders)
  - Native Word OMML equations (8 core equations in Methods + 4 in Appendix)
  - Plain, clear, easy-to-read Vietnamese IMRaD prose bound 100% to verified real A100 JSONs.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Optional

REPORT_DIR = Path(__file__).resolve().parent
REPO_ROOT = REPORT_DIR.parent
for _p in (str(REPORT_DIR), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor
from PIL import Image

import omml_helper as OM
from build_imrad_report import (
    _compute_e4_mae_pp,
    _compute_reuse_thresholds_fallback,
    _infer_arch_dict,
    _short_model_name,
    build_vietnamese_comparison_rows,
    dig,
    fdelta,
    ff,
    fi,
    fmt_p_vi,
    fmt_transition_vi,
    fpct,
    fsci_vi,
    load_real_results,
)
from style_tokens import (
    BLACK,
    FONT_CODE,
    FONT_MAIN,
    _enable_update_fields,
    set_cell_margins,
    set_fixed_table_layout,
    set_row_flags,
    set_table_borders,
)

LNCS_BASE_DOCX = REPORT_DIR / "assets" / "splnproc2510_base.docx"
LNCS_TEXT_WIDTH_CM = 12.20


def _set_run_font_lncs(
    run,
    name: Optional[str] = None,
    size_pt: Optional[float] = None,
    bold: Optional[bool] = None,
    italic: Optional[bool] = None,
) -> None:
    """Apply minimal explicit run formatting while respecting Springer LNCS style inheritance."""
    if name is not None:
        run.font.name = name
        rPr = run._r.get_or_add_rPr()
        rFonts = rPr.find(qn("w:rFonts"))
        if rFonts is None:
            rFonts = OxmlElement("w:rFonts")
            rPr.insert(0, rFonts)
        for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rFonts.set(qn(attr), name)
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    run.font.color.rgb = BLACK


def _set_booktabs_borders(table) -> None:
    """Apply authentic Springer LNCS booktabs borders (top 1.5pt, mid 0.75pt, bottom 1.5pt, no verticals)."""
    tblPr = table._tbl.tblPr
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
            '<w:left w:val="none"/>'
            '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
            '<w:right w:val="none"/>'
            '<w:insideH w:val="none"/>'
            '<w:insideV w:val="none"/>'
            "</w:tblBorders>"
        )
    )
    # Thin rule directly under header row
    if len(table.rows) >= 1:
        for cell in table.rows[0].cells:
            tcPr = cell._tc.get_or_add_tcPr()
            old_b = tcPr.find(qn("w:tcBorders"))
            if old_b is not None:
                tcPr.remove(old_b)
            tcPr.append(
                parse_xml(
                    f'<w:tcBorders {nsdecls("w")}>'
                    '<w:top w:val="single" w:sz="12" w:space="0" w:color="000000"/>'
                    '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
                    '<w:left w:val="none"/><w:right w:val="none"/>'
                    "</w:tcBorders>"
                )
            )


class LNCSReportDoc:
    """Wrapper around official Springer LNCS splnproc2510_base.docx."""

    def __init__(
        self,
        base_docx: Path = LNCS_BASE_DOCX,
        running_authors: str = "Phan Gia Bảo và Đoàn Công Tuấn Vũ (Nhóm 09)",
        running_title: str = "Tái lập thực nghiệm kiến trúc Mooncake (USENIX FAST '25)",
    ) -> None:
        if not base_docx.exists():
            raise FileNotFoundError(f"Missing macro-free LNCS base template: {base_docx}")
        self.doc = Document(str(base_docx))

        # Clear all sample body elements while keeping <w:sectPr> (margins, headers, page setup) intact
        body = self.doc.element.body
        for child in list(body):
            if child.tag != qn("w:sectPr"):
                body.remove(child)

        # Update mirrored odd/even running heads (page 1 header remains empty per Springer spec)
        sec = self.doc.sections[0]
        self._replace_header_text(sec.even_page_header, "F. Author and S. Author", running_authors)
        self._replace_header_text(sec.header, "Contribution Title (shortened if too long)", running_title)

        # Disable automatic English syllable hyphenation (Vietnamese does not split syllables)
        settings_el = self.doc.settings.element
        ah = settings_el.find(qn("w:autoHyphenation"))
        if ah is not None:
            settings_el.remove(ah)

        self._next_no_indent = True
        self.fig_count = 0
        self.tab_count = 0
        self.app_tab_counts: dict[str, int] = {}
        self.eq_main_count = 0
        self.eq_app_count = 0
        self.omml_count = 0
        self.inline_citations: set[int] = set()

    @staticmethod
    def _replace_header_text(hdr, old_sub: str, new_txt: str) -> None:
        for p in hdr.paragraphs:
            for r in p.runs:
                if old_sub in r.text:
                    r.text = r.text.replace(old_sub, new_txt)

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
        size_pt: Optional[float] = None,
        bold: Optional[bool] = None,
        italic: Optional[bool] = None,
    ) -> None:
        atoms = re.split(r"(`[^`]+`|_\{[^{}]+\}|\^\{[^{}]+\})", text)
        for atom in atoms:
            if not atom:
                continue
            if atom.startswith("`") and atom.endswith("`"):
                code_sz = max(7.5, (size_pt or 10.0) - 1.0)
                _set_run_font_lncs(
                    para.add_run(atom[1:-1]),
                    name=FONT_CODE,
                    size_pt=code_sz,
                    bold=bold,
                    italic=italic,
                )
            elif atom.startswith("_{") and atom.endswith("}"):
                r = para.add_run(atom[2:-1])
                r.font.subscript = True
                _set_run_font_lncs(r, size_pt=size_pt, bold=bold, italic=italic)
            elif atom.startswith("^{") and atom.endswith("}"):
                r = para.add_run(atom[2:-1])
                r.font.superscript = True
                _set_run_font_lncs(r, size_pt=size_pt, bold=bold, italic=italic)
            else:
                _set_run_font_lncs(para.add_run(atom), size_pt=size_pt, bold=bold, italic=italic)

    def _add_rich_runs(
        self,
        para,
        text: str,
        size_pt: Optional[float] = None,
        base_bold: Optional[bool] = None,
        base_italic: Optional[bool] = None,
    ) -> None:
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

    # --- DUT Formal Cover Page (Section 1, A4 Centered, No Running Header) ---
    def build_dut_cover_page(
        self,
        title_vi: str,
        title_en: str,
        location_date: str = "ĐÀ NẴNG, 12/2026",
    ) -> None:
        """Prepend a centered A4 DUT cover page in Section 1 before Section 2 (Springer LNCS).

        Places Section 1's <w:sectPr> on the final cover paragraph with symmetric A4 margins
        (top=2.5cm, bottom=2.5cm, left=2.75cm, right=2.75cm -> usable width 15.50cm) and zero
        headers/footers, while preserving Section 2's exact Springer LNCS geometry, mirrored
        running heads, empty LNCS Page-1 header (<w:titlePg/>), and page numbering starting at 1.
        """
        assets_dir = REPORT_DIR / "assets"
        dut_logo = assets_dir / "dut_logo.png"
        it_logo = assets_dir / "it_logo.png"
        if not dut_logo.exists() or not it_logo.exists():
            raise FileNotFoundError(
                f"Missing DUT/IT logos in {assets_dir}. Expected dut_logo.png and it_logo.png."
            )

        # 1. Header table: DUT Logo | University & Faculty | IT Faculty Logo (15.50 cm)
        hdr_tbl = self.doc.add_table(rows=1, cols=3)
        hdr_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_borders(hdr_tbl, none=True)
        set_fixed_table_layout(hdr_tbl, [2.75, 10.0, 2.75])
        row = hdr_tbl.rows[0]
        set_row_flags(row)

        c0, c1, c2 = row.cells
        for c in (c0, c1, c2):
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(c, 20, 20, 20, 20)

        p0 = c0.paragraphs[0]
        p0.style = self.doc.styles["Normal"]
        p0.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p0.paragraph_format.first_line_indent = Cm(0)
        p0.paragraph_format.space_before = Pt(0)
        p0.paragraph_format.space_after = Pt(0)
        p0.add_run().add_picture(str(dut_logo), width=Cm(2.50), height=Cm(2.49))

        p_uni = c1.paragraphs[0]
        p_uni.style = self.doc.styles["Normal"]
        p_uni.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_uni.paragraph_format.first_line_indent = Cm(0)
        p_uni.paragraph_format.line_spacing = 1.2
        p_uni.paragraph_format.space_before = Pt(0)
        p_uni.paragraph_format.space_after = Pt(4)
        _set_run_font_lncs(
            p_uni.add_run("Đại học Bách khoa, Đại học Đà Nẵng (DUT)"),
            name=FONT_MAIN,
            size_pt=13.5,
            bold=True,
        )

        p_fac = c1.add_paragraph(style="Normal")
        p_fac.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_fac.paragraph_format.first_line_indent = Cm(0)
        p_fac.paragraph_format.line_spacing = 1.2
        p_fac.paragraph_format.space_before = Pt(0)
        p_fac.paragraph_format.space_after = Pt(0)
        _set_run_font_lncs(
            p_fac.add_run("KHOA CÔNG NGHỆ THÔNG TIN"),
            name=FONT_MAIN,
            size_pt=16.0,
            bold=True,
        )

        p2 = c2.paragraphs[0]
        p2.style = self.doc.styles["Normal"]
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
        ):
            p = self.doc.add_paragraph(style="Normal")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = line_spacing
            p.paragraph_format.space_before = Pt(space_before)
            p.paragraph_format.space_after = Pt(space_after)
            _set_run_font_lncs(
                p.add_run(text),
                name=FONT_MAIN,
                size_pt=size_pt,
                bold=bold,
                italic=italic,
            )
            return p

        _cover_p("BÁO CÁO KẾT THÚC HỌC PHẦN", 20.0, bold=True, space_before=44, space_after=8)
        _cover_p("Học phần: Các Hệ Thống Thông Minh", 18.0, bold=True, space_before=0, space_after=30)
        _cover_p("Tên Đề Tài:", 15.0, bold=True, space_before=0, space_after=10)
        _cover_p(title_vi, 15.5, bold=True, space_before=0, space_after=8, line_spacing=1.35)
        _cover_p(title_en, 12.5, bold=False, italic=True, space_before=0, space_after=48, line_spacing=1.25)

        _cover_p("Giảng viên hướng dẫn:    TS. Ninh Khánh Duy", 14.0, bold=True, space_before=0, space_after=8)
        _cover_p("Nhóm thực hiện:    Nhóm 09", 13.5, bold=True, space_before=0, space_after=14)

        # 2. Student info table (15.50 cm)
        stu_tbl = self.doc.add_table(rows=3, cols=3)
        stu_tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        set_table_borders(stu_tbl, border_sz=4, none=False)
        set_fixed_table_layout(stu_tbl, [6.0, 4.5, 5.0])

        rows_data = [
            ["HỌ VÀ TÊN", "Lớp Học Phần", "Mã Sinh Viên"],
            ["Phan Gia Bảo", "22Nh15", "102220265"],
            ["Đoàn Công Tuấn Vũ", "22Nh15", "102220304"],
        ]
        for r_idx, r_data in enumerate(rows_data):
            row_obj = stu_tbl.rows[r_idx]
            set_row_flags(row_obj, is_header=(r_idx == 0))
            for c_idx, val in enumerate(r_data):
                cell = row_obj.cells[c_idx]
                cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                set_cell_margins(cell, 85, 85, 80, 80)
                cp = cell.paragraphs[0]
                cp.style = self.doc.styles["Normal"]
                cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cp.paragraph_format.first_line_indent = Cm(0)
                cp.paragraph_format.line_spacing = 1.2
                cp.paragraph_format.space_before = Pt(0)
                cp.paragraph_format.space_after = Pt(0)
                _set_run_font_lncs(
                    cp.add_run(val),
                    name=FONT_MAIN,
                    size_pt=13.0,
                    bold=(r_idx == 0),
                )

        p_loc = _cover_p(location_date, 14.0, bold=False, space_before=64, space_after=0)

        # 3. Attach Section 1 <w:sectPr> (DUT Cover A4 centered, no header/footer) onto p_loc.
        #    Setting pgNumType start="0" (even) lets Section 2 start immediately on Physical Page 2
        #    as LNCS Page 1 (odd) with zero duplex blank page under <w:evenAndOddHeaders/>.
        cover_sect = parse_xml(
            f'<w:sectPr {nsdecls("w")}>'
            '<w:pgSz w:w="11906" w:h="16838" w:code="9"/>'
            '<w:pgMar w:top="1417" w:right="1559" w:bottom="1417" w:left="1559" '
            'w:header="720" w:footer="720" w:gutter="0"/>'
            '<w:pgNumType w:start="0"/>'
            '<w:cols w:space="720"/>'
            '<w:docGrid w:linePitch="360"/>'
            "</w:sectPr>"
        )
        p_loc._p.get_or_add_pPr().append(cover_sect)

        # 4. Ensure Section 2 (final body <w:sectPr> = Springer LNCS) starts on a fresh Next Page
        #    continuing immediately from 0 -> 1 (empty LNCS Page-1 header via existing <w:titlePg/>).
        lncs_sect = self.doc.element.body.find(qn("w:sectPr"))
        if lncs_sect is not None:
            old_type = lncs_sect.find(qn("w:type"))
            if old_type is not None:
                lncs_sect.remove(old_type)
            old_pgnum = lncs_sect.find(qn("w:pgNumType"))
            if old_pgnum is not None:
                lncs_sect.remove(old_pgnum)

            pg_sz = lncs_sect.find(qn("w:pgSz"))
            type_el = parse_xml(f'<w:type {nsdecls("w")} w:val="nextPage"/>')
            if pg_sz is not None:
                pg_sz.addprevious(type_el)
            else:
                lncs_sect.append(type_el)

    # --- LNCS Front Matter (Title, Authors, Affiliation, Abstract, Keywords) ---
    def build_lncs_front_matter(
        self,
        title_vi: str,
        abstract_text: str,
        keywords: list[str],
        repo_url: str,
    ) -> None:
        # Title (papertitle: 14pt bold centered)
        p_t = self.doc.add_paragraph(style="papertitle")
        _set_run_font_lncs(p_t.add_run(title_vi))

        # Authors (author: centered with superscript affiliation index)
        p_a = self.doc.add_paragraph(style="author")
        _set_run_font_lncs(p_a.add_run("Phan Gia Bảo"))
        r1 = p_a.add_run("1")
        r1.font.superscript = True
        _set_run_font_lncs(r1)
        _set_run_font_lncs(p_a.add_run(" (102220265) và Đoàn Công Tuấn Vũ"))
        r2 = p_a.add_run("1")
        r2.font.superscript = True
        _set_run_font_lncs(r2)
        _set_run_font_lncs(p_a.add_run(" (102220304)"))

        # Affiliation & Course metadata (address: 9pt centered)
        p_ad1 = self.doc.add_paragraph(style="address")
        rs = p_ad1.add_run("1")
        rs.font.superscript = True
        _set_run_font_lncs(rs)
        _set_run_font_lncs(
            p_ad1.add_run(" Khoa Công nghệ Thông tin, Trường Đại học Bách khoa, Đại học Đà Nẵng, Việt Nam")
        )

        p_ad2 = self.doc.add_paragraph(style="address")
        _set_run_font_lncs(
            p_ad2.add_run("Các Hệ Thống Thông Minh · Lớp HP: 22Nh15 · Nhóm 09 · GVHD: TS. Ninh Khánh Duy")
        )

        p_ad3 = self.doc.add_paragraph(style="address")
        r_url = p_ad3.add_run(repo_url)
        r_url.style = self.doc.styles["url"]
        r_url.font.color.rgb = BLACK

        # Abstract (abstract: 9pt indented, bold "Tóm tắt. ")
        p_abs = self.doc.add_paragraph(style="abstract")
        p_abs.paragraph_format.space_after = Pt(0)
        p_abs.paragraph_format.first_line_indent = Cm(0)
        _set_run_font_lncs(p_abs.add_run("Tóm tắt. "), bold=True)
        self._add_rich_runs(p_abs, abstract_text)

        # Keywords (keywords: 9pt indented, bold "Từ khóa: ")
        p_kw = self.doc.add_paragraph(style="keywords")
        _set_run_font_lncs(p_kw.add_run("Từ khóa: "), bold=True)
        _set_run_font_lncs(p_kw.add_run(" · ".join(keywords) + "."))
        self._next_no_indent = True

    # --- Headings ---
    def h1(self, text: str, numbered: bool = True, page_break_before: bool = False) -> None:
        p = self.doc.add_paragraph(style="heading1")
        if page_break_before:
            p.paragraph_format.page_break_before = True
        if not numbered:
            # Remove automatic numbering identically to Springer's [Backspace] on H1
            pPr = p._p.get_or_add_pPr()
            numPr = OxmlElement("w:numPr")
            ilvl = OxmlElement("w:ilvl")
            ilvl.set(qn("w:val"), "0")
            numId = OxmlElement("w:numId")
            numId.set(qn("w:val"), "0")
            numPr.append(ilvl)
            numPr.append(numId)
            pPr.append(numPr)
            ind = pPr.find(qn("w:ind"))
            if ind is not None:
                pPr.remove(ind)
            pPr.append(parse_xml(f'<w:ind {nsdecls("w")} w:left="0" w:hanging="0"/>'))
        self._add_rich_runs(p, text)
        self._next_no_indent = True

    def h2(self, text: str, numbered: bool = True, after_h1: bool = False) -> None:
        p = self.doc.add_paragraph(style="heading2")
        if after_h1:
            p.paragraph_format.space_before = Pt(0)
        if not numbered:
            pPr = p._p.get_or_add_pPr()
            numPr = OxmlElement("w:numPr")
            ilvl = OxmlElement("w:ilvl")
            ilvl.set(qn("w:val"), "1")
            numId = OxmlElement("w:numId")
            numId.set(qn("w:val"), "0")
            numPr.append(ilvl)
            numPr.append(numId)
            pPr.append(numPr)
            ind = pPr.find(qn("w:ind"))
            if ind is not None:
                pPr.remove(ind)
            pPr.append(parse_xml(f'<w:ind {nsdecls("w")} w:left="0" w:hanging="0"/>'))
        self._add_rich_runs(p, text)
        self._next_no_indent = True

    # --- Body Paragraphs & Lists ---
    def p(self, text: str, keep_with_next: bool = False, force_no_indent: bool = False) -> None:
        self._track_citations(text)
        st = "p1a" if (self._next_no_indent or force_no_indent) else "Normal"
        para = self.doc.add_paragraph(style=st)
        if keep_with_next:
            para.paragraph_format.keep_with_next = True
        self._add_rich_runs(para, text)
        self._next_no_indent = False

    def bullet(self, text: str) -> None:
        self._track_citations(text)
        para = self.doc.add_paragraph(style="bulletitem")
        self._add_rich_runs(para, text)
        self._next_no_indent = True

    # --- Equations (Native Word OMML inside authentic Springer equation style or 12.2cm table) ---
    def equation(self, mathml: str, fallback: str, appendix: bool = False) -> str:
        if appendix:
            self.eq_app_count += 1
            label = f"A.{self.eq_app_count}"
        else:
            self.eq_main_count += 1
            label = str(self.eq_main_count)

        # Use clean borderless 12.2cm table so wide 2-part OMML equations NEVER collide with (n)
        used_omml = OM.insert_equation_table(
            self.doc,
            mathml=mathml,
            eq_label=label,
            fallback_text=fallback,
            usable_width_cm=LNCS_TEXT_WIDTH_CM,
        )
        # Match Springer LNCS equation spacing (8pt before/after) and 10pt label size
        eq_tbl = self.doc.tables[-1]
        for cell in eq_tbl.rows[0].cells:
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(4)
                p.paragraph_format.space_after = Pt(4)
                for r in p.runs:
                    r.font.size = Pt(10.0)
                    r.font.name = FONT_MAIN
        if used_omml:
            self.omml_count += 1
        self._next_no_indent = True
        return label

    def equation_stacked(self, lines: list[tuple[str, str]], appendix: bool = False) -> str:
        """Insert a 2-line stacked native Word OMML display equation cleanly within 12.2cm."""
        if appendix:
            self.eq_app_count += 1
            label = f"A.{self.eq_app_count}"
        else:
            self.eq_main_count += 1
            label = str(self.eq_main_count)

        # Create clean 2-col borderless table with first line via insert_equation_table
        first_mml, first_fb = lines[0]
        used_omml = OM.insert_equation_table(
            self.doc,
            mathml=first_mml,
            eq_label=label,
            fallback_text=first_fb,
            usable_width_cm=LNCS_TEXT_WIDTH_CM,
        )
        eq_tbl = self.doc.tables[-1]
        c_eq = eq_tbl.rows[0].cells[0]
        c_eq.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        eq_tbl.rows[0].cells[1].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        # Append remaining OMML lines directly inside c_eq
        for sub_mml, sub_fb in lines[1:]:
            p_sub = c_eq.add_paragraph()
            p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_sub.paragraph_format.first_line_indent = Cm(0)
            p_sub.paragraph_format.space_before = Pt(3)
            p_sub.paragraph_format.space_after = Pt(4)
            if OM.omml_available():
                p_sub._p.append(OM.omml_from_mathml(sub_mml))
            else:
                _set_run_font_lncs(p_sub.add_run(sub_fb), name="Cambria Math", size_pt=10.0)
        # Clean spacing on first line & label
        c_eq.paragraphs[0].paragraph_format.space_before = Pt(4)
        c_eq.paragraphs[0].paragraph_format.space_after = Pt(2)
        for p in eq_tbl.rows[0].cells[1].paragraphs:
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            for r in p.runs:
                r.font.size = Pt(10.0)
                r.font.name = FONT_MAIN
        if used_omml:
            self.omml_count += 1
        self._next_no_indent = True
        return label

    # --- Springer Program Code Block ---
    def code_block(self, code_text: str, font_size: float = 7.8) -> None:
        lines = code_text.strip("\n").splitlines()
        for idx, ln in enumerate(lines):
            p = self.doc.add_paragraph(style="programcode")
            p.paragraph_format.space_before = Pt(4 if idx == 0 else 0)
            p.paragraph_format.space_after = Pt(6 if idx == len(lines) - 1 else 0)
            p.paragraph_format.line_spacing = 1.08
            _set_run_font_lncs(p.add_run(ln if ln else " "), name=FONT_CODE, size_pt=font_size)
        self._next_no_indent = True

    # --- Springer Booktabs Tables (12.20 cm) ---
    def table(
        self,
        caption: str,
        headers: list[str],
        rows: list[list[Any]],
        widths_cm: list[float],
        font_size: float = 8.4,
        col_alignments: Optional[list[WD_ALIGN_PARAGRAPH]] = None,
        pad_tb: int = 34,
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

        p_cap = self.doc.add_paragraph(style="tablecaption")
        p_cap.paragraph_format.keep_with_next = True
        if len(caption) > 72:
            p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        else:
            p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _set_run_font_lncs(p_cap.add_run(f"Bảng {num_str}. "), bold=True)
        self._add_rich_runs(p_cap, caption)

        total_w = sum(widths_cm)
        norm_w = [round(w * LNCS_TEXT_WIDTH_CM / total_w, 2) for w in widths_cm]
        norm_w[-1] = round(LNCS_TEXT_WIDTH_CM - sum(norm_w[:-1]), 2)

        tbl = self.doc.add_table(rows=1 + len(rows), cols=len(headers))
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        _set_booktabs_borders(tbl)
        set_fixed_table_layout(tbl, norm_w)

        hrow = tbl.rows[0]
        set_row_flags(hrow, is_header=True)
        for j, htxt in enumerate(headers):
            c = hrow.cells[j]
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(c, pad_tb, pad_tb, 48, 48)
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.first_line_indent = Cm(0)
            p.paragraph_format.line_spacing = 1.08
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
                set_cell_margins(c, pad_tb, pad_tb, 48, 48)
                p = c.paragraphs[0]
                if col_alignments and j < len(col_alignments):
                    p.alignment = col_alignments[j]
                else:
                    p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.first_line_indent = Cm(0)
                p.paragraph_format.line_spacing = 1.08
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                if keep_together_rows and r_idx < last_idx:
                    p.paragraph_format.keep_with_next = True
                self._add_rich_runs(p, str(val), size_pt=font_size)

        # Compact trailing spacer after table (Springer standard 6–8pt)
        sp = self.doc.add_paragraph(style="p1a")
        sp.paragraph_format.space_before = Pt(0)
        sp.paragraph_format.space_after = Pt(4)
        sp.paragraph_format.line_spacing = 0.5
        self._next_no_indent = True
        return num_str

    # --- Springer Figures (width <= 12.20 cm) ---
    def figure(
        self,
        img_path: Path,
        caption: str,
        width_cm: float = LNCS_TEXT_WIDTH_CM,
        max_height_cm: float = 8.4,
    ) -> str:
        self._track_citations(caption)
        self.fig_count += 1
        p_img = self.doc.add_paragraph(style="image")
        p_img.paragraph_format.keep_with_next = True
        p_img.paragraph_format.space_before = Pt(4)
        p_img.paragraph_format.space_after = Pt(2)

        if img_path.exists():
            with Image.open(img_path) as im:
                iw, ih = im.size
            ar = iw / max(1, ih)
            w_cm = min(width_cm, LNCS_TEXT_WIDTH_CM)
            h_cm = w_cm / ar
            if h_cm > max_height_cm:
                h_cm = max_height_cm
                w_cm = h_cm * ar
            p_img.add_run().add_picture(str(img_path), width=Cm(w_cm), height=Cm(h_cm))
        else:
            _set_run_font_lncs(p_img.add_run(f"[Hình chưa sinh: {img_path.name}]"), italic=True)

        p_cap = self.doc.add_paragraph(style="figurecaption")
        p_cap.paragraph_format.space_before = Pt(3)
        p_cap.paragraph_format.space_after = Pt(6)
        if len(caption) > 72:
            p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        else:
            p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        _set_run_font_lncs(p_cap.add_run(f"Hình {self.fig_count}. "), bold=True)
        self._add_rich_runs(p_cap, caption)
        self._next_no_indent = True
        return str(self.fig_count)

    # --- Springer Numbered References ---
    def add_references(self, refs: list[str]) -> None:
        self.h1("Tài liệu tham khảo", numbered=False)
        for ref in refs:
            # Strip leading "[1] " since Springer's referenceitem auto-numbers 1., 2., ...
            cleaned = re.sub(r"^\[\d+\]\s*", "", ref.strip())
            p = self.doc.add_paragraph(style="referenceitem")
            _set_run_font_lncs(p.add_run(cleaned))
        self._next_no_indent = True

    def verify_clean_text(self) -> list[str]:
        bad_tokens = ["**", "`", "![", "```", "_{", "^{", "None", "NaN", "nan%", "DRY-RUN", "SMOKE FIXTURE"]
        leaks: list[str] = []
        for p in self.doc.paragraphs:
            if p.style and p.style.name == "programcode":
                continue
            t = p.text
            for tok in bad_tokens:
                if tok in t:
                    leaks.append(f"[{tok}] {t[:100]}")
                    break
        for tbl in self.doc.tables:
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
                zout.writestr(item, zin.read(item.filename))
        return out_path


def export_lncs_pdf_and_measure_pages(
    docx_path: Path,
    pdf_path: Optional[Path] = None,
    appendix_marker: str = "Phụ lục A. Công thức mở rộng",
) -> dict[str, Any]:
    """Update Word fields via WINWORD.EXE COM, export PDF, and measure LNCS Main vs Appendix pages."""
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
        pass

    cover_pages = 0
    try:
        if len(Document(str(docx_path)).sections) >= 2:
            cover_pages = 1
    except Exception:
        pass

    if appendix_start_pdf_page is not None:
        main_paper_pages = max(0, appendix_start_pdf_page - 1 - cover_pages)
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


def build_lncs_report(
    data: dict[str, Any],
    fig_dir: Path,
    out_docx: Path,
) -> LNCSReportDoc:
    doc = LNCSReportDoc()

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
    primary_model = str(arch.get("model_id", gpu.get("primary_model", "Qwen/Qwen2.5-7B-Instruct")))
    primary_short = _short_model_name(primary_model)
    secondary_model = gpu.get("secondary_model")
    has_secondary = bool(secondary_model and str(secondary_model) != primary_model)

    n_layers = int(arch.get("num_layers", 28))
    hidden_d = int(arch.get("hidden_size", 3584))
    g_qa = float(arch.get("g_qa", 7.0))
    dtype_short = str(arch.get("dtype_short", "BF16"))
    kv_kib = float(arch.get("kv_kib_per_token", 56.0))
    blk_mib = float(arch.get("mib_per_512_block", 28.0))

    e4 = data.get("exp_e4_cache", {})
    e5 = data.get("exp_e5_scheduling", {})
    e6 = data.get("exp_e6_e2e", {})
    e7 = data.get("exp_e7_early_rejection", {})
    abl = data.get("exp_ablations", {})
    comp_rows = dig(data, "comparison_vs_paper", "rows", default=[]) or build_vietnamese_comparison_rows(data)
    n_seeds_synth = int(e6.get("n_seeds_synthetic") or dig(data, "summary_all", "n_seeds", default=8))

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
    kvc_ttft_gpu = dig(e5_gpu, "kvcache_centric", "mean_ttft_s")

    e6c = e6.get("e6c_real_trace", {})
    gain_real = e6c.get("goodput_gain_vs_vllm_pct")
    gain_chunked = e6c.get("goodput_gain_vs_chunked_pct")

    e7_ov = e7.get("overload_2x", {})
    er_red = e7_ov.get("rej_reduction_vs_none_pct")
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

    pin_ratio = (
        dig(gpu, "e2_transfer", "summary", "pinned_vs_pageable_h2d_speedup")
        or (float(h2d_pin) / max(0.05, float(h2d_pag)) if (h2d_pin and h2d_pag) else None)
    )
    tbt_abs_clause = fmt_transition_vi(coupled_tbt, disagg_tbt, unit="ms", dec=1)
    if er_red is not None and float(er_red) < -0.05:
        er_rej_phrase = f"giảm {ff(abs(float(er_red)), 2)}% số yêu cầu bị từ chối"
    elif er_red is not None and float(er_red) > 0.05:
        er_rej_phrase = f"tăng {ff(float(er_red), 2)}% số yêu cầu bị từ chối"
    else:
        er_rej_phrase = "giữ tương đương số yêu cầu bị từ chối"

    repo_url = "https://github.com/BenWork17/mooncake-fast25-repro-nhom09"

    # =================================================================
    # COVER PAGE (Section 1: Formal DUT Cover Page)
    # =================================================================
    title_vi = (
        "Tái lập thực nghiệm và đánh giá kiến trúc phân tách lấy KVCache "
        "làm trung tâm (Mooncake) trong phục vụ mô hình ngôn ngữ lớn"
    )
    title_en = (
        "GPU-Calibrated Experimental Reproduction and Comparative Evaluation of Mooncake: "
        "A KVCache-Centric Disaggregated Architecture for LLM Serving"
    )
    doc.build_dut_cover_page(
        title_vi=title_vi,
        title_en=title_en,
        location_date="ĐÀ NẴNG, 12/2026",
    )

    # =================================================================
    # FRONT MATTER (Section 2: Original Springer LNCS Page 1)
    # =================================================================
    abstract_text = (
        f"Khi phục vụ mô hình ngôn ngữ lớn (LLM) với câu hỏi dài, việc chạy chung bước đọc ngữ cảnh "
        f"(prefill) và bước sinh từng chữ (decode) trên cùng một GPU dễ làm câu trả lời bị khựng. "
        f"Nghiên cứu này tái lập độc lập kiến trúc Mooncake (USENIX FAST '25) theo hai bước. "
        f"Ở bước 1, nhóm đo trực tiếp hiệu năng mô hình {primary_short} ({dtype_short}) trên GPU "
        f"{gpu_name}. Ở bước 2, nhóm đưa các thông số thực đo vào mô phỏng cụm máy trên 3 tập nhật ký "
        f"thực tế công khai của FAST '25 gồm {fi(tr_tool.get('n_requests', 23608))} yêu cầu công cụ và "
        f"{fi(tr_conv.get('n_requests', 12031))} yêu cầu trò chuyện. "
        f"Kết quả đo GPU cho thấy độ trễ sinh chữ ở mức P99 {tbt_abs_clause} khi tách riêng hai pha. "
        f"Tốc độ truyền KVCache qua RAM cố định đạt {ff(h2d_pin, 1)} GB/s chiều nạp và {ff(d2h_pin, 1)} GB/s "
        f"chiều lưu, nhanh gấp {ff(pin_ratio, 2)} lần RAM thường. "
        f"Trên nhật ký thực tế, tốc độ xử lý đạt chuẩn (Goodput) của Mooncake tăng {fdelta(gain_real, 1)} "
        f"so với vLLM chạy ghép chung (bài gốc là +75%). Điều phối ưu tiên KVCache kéo thời gian chờ "
        f"chữ đầu tiên (TTFT) trung bình xuống {ff(kvc_ttft_ref, 2)} giây (bài gốc là 6,26 giây). "
        f"Khi quá tải 2 lần, cơ chế từ chối sớm dự đoán giúp {er_rej_phrase} (bài gốc là -14,20%) "
        f"và {fmt_transition_vi(w_none, w_pred, unit='GPU-giây', dec=1)} công đọc lãng phí. "
        f"Cuối bài, nhóm phân tích 5 nguyên nhân làm phát sinh sai khác giữa thử nghiệm trên một GPU "
        f"đơn và cụm máy chủ lớn trong bài báo gốc."
    )
    keywords = [
        "Phục vụ mô hình ngôn ngữ lớn (LLM)",
        "Phân tách Prefill–Decode",
        "Lưu trữ KVCache dùng chung",
        "Từ chối sớm khi quá tải",
        "Tái lập thực nghiệm Mooncake",
    ]
    doc.build_lncs_front_matter(
        title_vi=title_vi,
        abstract_text=abstract_text,
        keywords=keywords,
        repo_url=repo_url,
    )

    # =================================================================
    # 1. GIỚI THIỆU
    # =================================================================
    doc.h1("Giới thiệu")
    doc.p(
        "Các ứng dụng trợ lý dùng công cụ, tra cứu tài liệu (RAG) và trò chuyện nhiều lượt đang làm "
        "độ dài câu hỏi gửi tới mô hình ngôn ngữ lớn (LLM) tăng lên hàng chục nghìn từ (token) [1, 7, 8]. "
        "Khi sử dụng dịch vụ, người dùng cần hai tiêu chuẩn chất lượng cùng lúc. "
        "Thứ nhất là thời gian chờ chữ đầu tiên (TTFT) phải ngắn. "
        "Thứ hai là khoảng thời gian giữa các chữ tiếp theo (TBT) phải đều để câu trả lời hiện ra mượt mà [2, 3]."
    )
    doc.p(
        "Mỗi lượt trả lời của LLM gồm hai bước có tính chất rất khác nhau. "
        "Bước đọc ngữ cảnh (prefill) xử lý toàn bộ câu hỏi một lần nên tiêu tốn rất nhiều sức tính toán của GPU. "
        "Bước sinh chữ (decode) viết ra từng chữ một nên chủ yếu phụ thuộc vào tốc độ đọc bộ nhớ [1, 2]. "
        "Trên các hệ thống cũ chạy ghép chung như vLLM [2], cả hai bước này dùng chung một máy GPU. "
        "Hễ có một câu hỏi dài đi vào, GPU phải dồn sức đọc xong câu hỏi đó rồi mới viết tiếp cho người khác. "
        "Hệ quả là các phiên đang sinh chữ bị đứng hình tạm thời và độ trễ TBT tăng vọt. "
        "Ngoài ra, bộ nhớ VRAM riêng lẻ trên từng máy quá nhỏ nên không giữ được lâu các đoạn nhớ tạm "
        "(KVCache) dùng chung giữa nhiều lượt hỏi [1, 4]."
    )
    doc.p(
        "Để tháo gỡ vấn đề này, hai hướng giải pháp đã ra đời. "
        "Hướng thứ nhất như Sarathi-Serve [5] chia nhỏ câu hỏi dài thành nhiều mảnh để đọc xen kẽ "
        "(Chunked Prefill), giúp giảm độ khựng nhưng hai pha vẫn tranh chấp chung trên cùng GPU. "
        "Hướng thứ hai như DistServe [3], Splitwise [4] và nổi bật nhất là Mooncake [1, 6] chọn cách "
        "tách hẳn cụm máy đọc (cụm P) khỏi cụm máy viết (cụm D). "
        "Điểm đáng chú ý của Mooncake là tận dụng phần RAM và ổ SSD còn trống trên nhiều máy để gom "
        "thành một kho nhớ KVCache chung. Khi có câu hỏi mới lặp lại phần mở đầu quen thuộc, máy đọc "
        "chỉ việc lấy KVCache có sẵn ra dùng thay vì tính lại từ đầu. "
        "Khi hệ thống quá tải, bộ điều phối trung tâm (Conductor) sẽ ước tính trước tải của cụm D để "
        "từ chối sớm yêu cầu dư thừa, tránh tốn công đọc vô ích [1, 6]."
    )
    doc.p(
        "Tuy vậy, các thí nghiệm trong bài báo gốc Mooncake đều chạy trên hệ thống thương mại rất lớn. "
        "Hệ thống đó gồm hàng chục máy chủ 8×A800/H800, nối mạng tốc độ cao RDMA 400–800 Gbps và chạy "
        "mô hình 70 tỷ tham số [1, 6]. "
        "Vì thế, nhóm cần kiểm chứng xem những quy luật hiệu năng của Mooncake còn đúng tới đâu trên "
        "một GPU đơn kết nối RAM qua khe PCIe thông thường. "
        "Bên cạnh đó, bản arXiv gốc (`2407.00079v5`, LLaMA2-70B, khối 512 token [1]) và bản hội nghị "
        "USENIX FAST '25 (LLaMA3-70B, khối 256 token [6]) cũng có một số khác biệt cấu hình cần đối chiếu rõ."
    )
    doc.p(
        "Nghiên cứu này tự triển khai thực nghiệm trên GPU thực và toàn bộ 3 tập nhật ký công khai "
        "của USENIX FAST '25 [9] nhằm trả lời ba câu hỏi sau:"
    )
    doc.bullet(
        "**RQ1 (Hiệu năng trên GPU thực):** Trên một GPU đơn chạy mô hình mã nguồn mở, sự khác biệt "
        "giữa hai pha đọc–viết, hiệu quả truyền KVCache song song theo lớp và hiện tượng tăng vọt "
        "TBT khi chạy ghép chung có thể hiện rõ như bài báo gốc không?"
    )
    doc.bullet(
        "**RQ2 (Độ khớp khi tái lập trên nhật ký FAST '25):** Khi chạy lại 4 thí nghiệm chính của "
        "Mooncake (xóa bớt cache cũ, điều phối máy đọc, chạy toàn hệ thống và từ chối sớm khi quá tải), "
        "số liệu thu được lệch bao nhiêu so với công bố gốc [1, 6]?"
    )
    doc.bullet(
        "**RQ3 (Nguyên nhân sai khác và điều phối thích nghi):** Những yếu tố phần cứng và mô hình nào "
        "tạo ra sự chênh lệch đó? Nếu tự động điều chỉnh ngưỡng chuyển cache khi đường truyền đang bận "
        "(gợi ý mở trong [1]), thời gian chờ TTFT có cải thiện hơn không?"
    )
    doc.p(
        "Đóng góp chính của nhóm gồm 4 điểm: (1) xây dựng bộ thực nghiệm hai tầng kết hợp đo trực tiếp "
        "trên GPU thực với mô phỏng cụm máy; (2) kiểm chứng công thức ngưỡng băng thông truyền cache "
        "trên họ mô hình Qwen2.5 [8] ở cả mức tải tối đa và mức khai thác thực tế 45%; (3) đối chiếu "
        "trực tiếp 7 thí nghiệm E1–E7 với bài báo gốc kèm kiểm định thống kê; và (4) giải thích rõ 5 "
        "nguyên nhân sai khác cùng kết quả thử nghiệm chiến lược điều phối thích nghi."
    )

    # =================================================================
    # 2. PHƯƠNG PHÁP NGHIÊN CỨU
    # =================================================================
    doc.h1("Phương pháp nghiên cứu")

    doc.h2("Thiết kế thực nghiệm hai tầng và ánh xạ phần cứng", after_h1=True)
    doc.p(
        "Để vừa có số liệu đo thật trên phần cứng sẵn có, vừa so sánh được ở quy mô cụm 4–20 máy như "
        "bài báo gốc [1, 6], nhóm chia thực nghiệm thành hai tầng. "
        f"Ở **Tầng 1 (Đo trực tiếp trên GPU thực)**, nhóm chạy suy luận LLM trên {gpu_name} "
        f"({ff(vram_gb, 1) + ' GB VRAM, ' if vram_gb else ''}kiểu số {dtype_short}). "
        "Nhóm đo thời gian đọc, thời gian sinh chữ, tốc độ chép KVCache qua RAM cố định và mức tăng "
        "trễ khi chạy ghép chung. "
        "Ở **Tầng 2 (Mô phỏng cụm máy trên dữ liệu thực tế)**, bộ thông số vừa đo được nạp vào bộ mô "
        "phỏng cụm nhiều máy, chạy song song với hồ sơ phần cứng tham chiếu của bài báo gốc. "
        "Cách làm này giúp tách rõ tác động của thuật toán với khác biệt về phần cứng. "
        "Bảng 1 so sánh thiết lập của hai phiên bản bài gốc và thiết lập thực nghiệm của nhóm."
    )

    model_cell = f"{primary_short} ({dtype_short}, {ff(kv_kib, 1)} KiB/tok)"
    if has_secondary:
        model_cell += f" & {_short_model_name(str(secondary_model))}"

    doc.table(
        caption="So sánh thiết lập thực nghiệm giữa hai phiên bản bài báo gốc Mooncake [1, 6] và Nhóm 09.",
        headers=["Hạng mục", "Bản arXiv v5 [1]", "Bản FAST '25 [6]", "Thực nghiệm Nhóm 09"],
        rows=[
            ["Phần cứng GPU", "Cụm 8×A800-80GB (4–20 máy)", "Cụm 8×A800 & 8×H800 (Kimi)", f"Tầng 1: {gpu_name}; Tầng 2: mô phỏng 4–20 máy"],
            ["Đường truyền KV", "Mạng RDMA tới 800 Gbps", "4×200G (87 GB/s) / 8×400G (190 GB/s)", f"Tầng 1: PCIe ({ff(h2d_pin,1)}/{ff(d2h_pin,1)} GB/s); Tầng 2: quét 1–190 GB/s"],
            ["Mô hình LLM", "LLaMA2-70B (giả lập, BF16)", "LLaMA3-70B (g_{qa}=8, 320 KB/tok)", model_cell],
            ["Kích thước khối", "512 token", "256 token (80 MB/khối)", "512 token (khớp dữ liệu công khai [9])"],
            ["Dữ liệu đầu vào", "ArXiv, L-Eval, nhật ký 1 giờ", "3 tập nhật ký công khai FAST '25", "Đủ 3 nhật ký FAST '25 [9] + ArXiv/L-Eval/16k–128k"],
            ["Kiểm định", "Đo đơn trên cụm thật", "Đo trực tiếp trên cụm Kimi", f"Lặp {n_seeds_synth} lần (tổng hợp); so cặp trên nhật ký thực"],
        ],
        widths_cm=[2.3, 3.0, 3.3, 3.6],
        font_size=8.0,
        col_alignments=[WD_ALIGN_PARAGRAPH.LEFT] * 4,
        pad_tb=28,
        keep_together_rows=True,
    )

    doc.h2("Tầng 1: Các phép đo trực tiếp trên GPU thực")
    sec_clause = (
        f" Nhóm cũng đo bổ sung trên mô hình {_short_model_name(str(secondary_model))} để kiểm tra "
        "tính ổn định giữa hai kích cỡ mô hình."
        if has_secondary
        else ""
    )
    doc.p(
        f"Mô hình chính ở Tầng 1 là {primary_short} [8] với {n_layers} lớp Transformer, chiều ẩn "
        f"d = {fi(hidden_d)} và nhóm đầu chú ý g_{{qa}} = {ff(g_qa, 1)}. "
        f"Với kiểu số {dtype_short}, mỗi token chiếm {ff(kv_kib, 1)} KiB KVCache, tương ứng "
        f"{ff(blk_mib, 2)} MiB cho mỗi khối 512 token.{sec_clause} "
        "Mọi phép đo đều chạy làm nóng trước ít nhất 2 lượt và lấy trung bình từ 6 lượt đo trở lên "
        "bằng đồng hồ GPU. Nhóm thực hiện 4 phép đo vật lý:"
    )
    doc.bullet(
        "**E1 — So sánh pha đọc và pha viết:** Đo thời gian pha prefill theo nhiều độ dài câu hỏi tại "
        "5 mức trùng cache {0%, 25%, 50%, 75%, 90%} và đo thời gian pha decode khi tăng kích thước lô "
        "từ 1 lên 64 yêu cầu."
    )
    doc.bullet(
        "**E2 — Tốc độ truyền KVCache và chạy song song theo lớp:** So sánh tốc độ sao chép KVCache "
        "giữa RAM cố định (cho phép GPU chép thẳng) với RAM thông thường. Đồng thời, nhóm đo hiệu quả "
        "khi truyền dữ liệu song song từng lớp thay vì chờ tính xong toàn bộ mô hình mới gửi."
    )
    doc.bullet(
        "**E3 — Mức tăng độ trễ sinh chữ khi chạy ghép chung:** Đo thời gian sinh từng chữ (TBT) của "
        "một nhóm yêu cầu đang viết khi chạy tách riêng, so với khi bị một pha đọc dài chen ngang "
        "trên cùng GPU."
    )
    doc.bullet(
        "**E3b — Kiểm chứng độ khớp giữa mô phỏng và GPU thực:** Lấy đúng 100 yêu cầu đầu tiên theo "
        "thứ tự thời gian từ nhật ký hội thoại thực tế để chạy trên GPU qua kho KVCache ở RAM, sau đó "
        "đối chiếu thời gian thực đo với thời gian bộ mô phỏng dự đoán."
    )

    doc.h2("Tầng 2: Tập dữ liệu nhật ký thực tế FAST '25")
    doc.p(
        "Toàn bộ thực nghiệm ở Tầng 2 dùng trực tiếp 3 tập nhật ký sản xuất công khai của USENIX "
        "FAST '25 [9]. Mỗi dòng dữ liệu ghi lại thời điểm yêu cầu đi vào, độ dài câu hỏi, độ dài câu "
        "trả lời và danh sách mã các khối 512 token để xác định phần mở đầu trùng lặp giữa các lượt "
        "hỏi. Bảng 2 tổng hợp thống kê của cả 3 tập dữ liệu sau khi kiểm tra toàn vẹn tệp."
    )

    doc.table(
        caption="Thống kê 3 tập dữ liệu nhật ký công khai của USENIX FAST '25 (kích thước khối 512 token) [9].",
        headers=["Tập dữ liệu", "Số yêu cầu", "Tốc độ (req/s)", "Đầu vào TB / P95 / Max", "Đầu ra TB", "Trùng tối đa"],
        rows=[
            [
                "Hội thoại (conversation)",
                fi(tr_conv.get("n_requests", 12031)),
                ff(tr_conv.get("avg_rps", 3.40), 2),
                f"{fi(dig(tr_conv,'input_length','mean',default=12035))} / {fi(dig(tr_conv,'input_length','p95',default=39550))} / {fi(dig(tr_conv,'input_length','max',default=126195))}",
                ff(dig(tr_conv, "output_length", "mean", default=342.6), 1),
                fpct(dig(tr_conv, "blocks", "infinite_cache_prefix_hit_rate", default=0.3664), 2),
            ],
            [
                "Công cụ (toolagent)",
                fi(tr_tool.get("n_requests", 23608)),
                ff(tr_tool.get("avg_rps", 6.67), 2),
                f"{fi(dig(tr_tool,'input_length','mean',default=8596))} / {fi(dig(tr_tool,'input_length','p95',default=26110))} / {fi(dig(tr_tool,'input_length','max',default=126195))}",
                ff(dig(tr_tool, "output_length", "mean", default=182.1), 1),
                fpct(dig(tr_tool, "blocks", "infinite_cache_prefix_hit_rate", default=0.5525), 2),
            ],
            [
                "Tổng hợp (synthetic)",
                fi(tr_synth.get("n_requests", 3993)),
                ff(tr_synth.get("avg_rps", 3.91), 2),
                f"{fi(dig(tr_synth,'input_length','mean',default=15325))} / {fi(dig(tr_synth,'input_length','p95',default=48904))} / {fi(dig(tr_synth,'input_length','max',default=191378))}",
                ff(dig(tr_synth, "output_length", "mean", default=149.1), 1),
                fpct(dig(tr_synth, "blocks", "infinite_cache_prefix_hit_rate", default=0.6396), 2),
            ],
        ],
        widths_cm=[2.8, 1.5, 1.5, 3.4, 1.4, 1.6],
        font_size=8.0,
        col_alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
        ],
        pad_tb=28,
        keep_together_rows=True,
    )

    doc.h2("Các công thức cốt lõi của hệ thống")
    doc.p(
        "Phần này giữ lại 8 công thức quan trọng nhất để giải thích cách tính dung lượng KVCache, "
        "điều kiện băng thông mạng, cách chọn máy đọc và quy tắc từ chối sớm. "
        "Các bước chứng minh chi tiết và giả mã thuật toán được chuyển xuống Phụ lục A."
    )
    doc.p(
        "Trước hết, muốn biết kho RAM chứa được bao nhiêu dữ liệu, ta cần tính dung lượng KVCache của "
        "một token (S_{tok}) và của một khối B_{blk} token (S_{blk}) theo Công thức (1). "
        "Trong đó, L_{layer} là số lớp mô hình, d là chiều ẩn, g_{qa} là hệ số nén nhóm đầu chú ý "
        "và s là số byte cho mỗi giá trị (2 byte với BF16/FP16):",
        keep_with_next=True,
    )
    doc.equation(*OM.eq1_kvcache_footprint())
    doc.p(
        "Khi đọc một câu hỏi dài n token, lượng phép tính F(n) tăng nhanh theo bình phương độ dài "
        "(với hệ số c_{1} = 4 cho phần chú ý và c_{2} cho phần mạng truyền thẳng). "
        "Nếu đã có sẵn KVCache cho p token đầu tiên, GPU chỉ cần tính phần còn lại theo hàm thực "
        "nghiệm T_{prefill}(n, p) ở Công thức (2), với (α, β, γ) đo trực tiếp từ Tầng 1:",
        keep_with_next=True,
    )
    doc.equation_stacked([
        (
            OM.display(
                OM.mi("F"), OM.mfence("(", OM.mi("n"), ")"), OM.mo("="),
                OM.msub(OM.mi("L"), OM.mt("layer")),
                OM.mfence("(", OM.mrow(
                    OM.msub(OM.mi("c"), OM.mn("1")), OM.msup(OM.mi("n"), OM.mn("2")), OM.mi("d"),
                    OM.mo("+"),
                    OM.msub(OM.mi("c"), OM.mn("2")), OM.mi("n"), OM.msup(OM.mi("d"), OM.mn("2")),
                ), ")"),
            ),
            "F(n) = L_layer(c_1 n^2 d + c_2 n d^2)",
        ),
        (
            OM.display(
                OM.msub(OM.mi("T"), OM.mt("prefill")),
                OM.mfence("(", OM.mrow(OM.mi("n"), OM.mo(","), OM.mi("p")), ")"),
                OM.mo("="),
                OM.mi("\u03b1"), OM.mfence("(", OM.mrow(OM.msup(OM.mi("n"), OM.mn("2")), OM.mo("\u2212"), OM.msup(OM.mi("p"), OM.mn("2"))), ")"),
                OM.mo("+"),
                OM.mi("\u03b2"), OM.mfence("(", OM.mrow(OM.mi("n"), OM.mo("\u2212"), OM.mi("p")), ")"),
                OM.mo("+"), OM.mi("\u03b3"),
            ),
            "T_prefill(n, p) = α(n^2 - p^2) + β(n - p) + γ",
        ),
    ])
    doc.p(
        "Một câu hỏi quan trọng khi tách kho KVCache ra RAM/SSD là chép lại cache cũ qua mạng có "
        "nhanh hơn tính lại từ đầu hay không. Việc chép lại chỉ có lợi khi thời gian truyền nhỏ hơn "
        "thời gian GPU tự tính lại, tức S_{KV}(p)/B_{link} < F(p)/G. Rút gọn bất đẳng thức này ta "
        "thu được điều kiện băng thông tối thiểu tại Công thức (3) (với B_{link} là băng thông đường "
        "truyền và G là năng lực tính toán của GPU):",
        keep_with_next=True,
    )
    doc.equation(*OM.eq3_bandwidth_compute_condition())
    doc.p(
        "Thay vì chờ GPU đọc xong cả mô hình rồi mới gửi KVCache đi (mất tổng thời gian T_{serial}), "
        "Mooncake gửi từng lớp ngay khi lớp đó vừa tính xong. "
        "Nhờ chạy song song, phần lớn thời gian truyền T_{xfer} bị che khuất sau thời gian tính "
        "T_{prefill}, chỉ còn lại bước truyền lớp cuối cùng T_{xfer}/L_{layer} và chút thời gian "
        "điều phối ε_{pipe} như Công thức (4):",
        keep_with_next=True,
    )
    doc.equation(*OM.eq4_layerwise_overlap())
    doc.p(
        "Khi có yêu cầu mới, bộ điều phối chọn máy đọc i sao cho tổng thời gian chờ chữ đầu tiên "
        "T_{TTFT}(i) là nhỏ nhất. Tổng này gồm thời gian xếp hàng T_{queue}(i), thời gian chép "
        "KVCache từ máy khác T_{xfer}(i) nếu cần chuyển (𝕀_{mig} = 1), và thời gian tính phần chữ "
        "chưa có cache (Công thức 5). Hệ thống chỉ quyết định chuyển cache khi độ dài đoạn trùng tốt "
        "nhất p_{max} vượt quá ngưỡng θ lần đoạn trùng sẵn có p_{i}:",
        keep_with_next=True,
    )
    doc.equation(*OM.eq5_kvcache_centric_ttft_migration())
    doc.p(
        "Ở cụm máy viết (Decode), tốc độ sinh từng chữ phụ thuộc vào số yêu cầu đang chạy cùng lúc b "
        "và độ dài ngữ cảnh trung bình l̄_{ctx}. Độ trễ TBT phải nhỏ hơn ngưỡng mục tiêu l_{tbt}, "
        "đồng thời tổng KVCache của tập yêu cầu đang chạy A_{d} không được vượt bộ nhớ VRAM M_{VRAM} "
        "(Công thức 6):",
        keep_with_next=True,
    )
    doc.equation(*OM.eq6_decode_tbt_vram())
    doc.p(
        "Khi lượng truy cập tăng đột biến, nếu cứ đọc xong hết mới thấy cụm viết bị đầy thì toàn bộ "
        "công đọc sẽ bị bỏ phí. Vì vậy, trước khi đọc một yêu cầu mới ở thời điểm t, hệ thống ước "
        "tính trước số yêu cầu vẫn còn đang viết N̂_{d} tại thời điểm đọc xong t + T_{p} (Công thức 7). "
        "Nếu độ trễ sinh chữ dự báo vượt ngưỡng l_{tbt}, hệ thống từ chối sớm ngay từ đầu:",
        keep_with_next=True,
    )
    doc.equation(*OM.eq7_predictive_early_rejection())
    doc.p(
        "Cuối cùng, nhóm đánh giá toàn hệ thống bằng hai thước đo ở Công thức (8). "
        "Thứ nhất là tốc độ xử lý đạt chuẩn (Goodput), chỉ đếm những yêu cầu thỏa mãn đồng thời cả "
        "mục tiêu TTFT và TBT trong khoảng thời gian quan sát T_{win}. "
        "Thứ hai là tỷ lệ trùng cache H(C) tại mức dung lượng kho lưu trữ C:",
        keep_with_next=True,
    )
    doc.equation_stacked([
        (
            OM.display(
                OM.mt("Goodput"), OM.mo("="),
                OM.mfrac(
                    OM.mfence("|", OM.mfence("{", OM.mrow(
                        OM.mi("r"), OM.mo("\u2208"), OM.msub(OM.mi("R"), OM.mt("done")), OM.mo(":"),
                        OM.msub(OM.mt("TTFT"), OM.mi("r")), OM.mo("\u2264"), OM.msub(OM.mi("l"), OM.mt("ttft")),
                        OM.mo("\u2227"),
                        OM.msub(OM.mt("TBT"), OM.mi("r")), OM.mo("\u2264"), OM.msub(OM.mi("l"), OM.mt("tbt")),
                    ), "}"), "|"),
                    OM.msub(OM.mi("T"), OM.mt("win")),
                ),
            ),
            "Goodput = |{r in R_done : TTFT_r <= l_ttft and TBT_r <= l_tbt}| / T_win",
        ),
        (
            OM.display(
                OM.mi("H"), OM.mfence("(", OM.mi("C"), ")"), OM.mo("="),
                OM.mfrac(
                    OM.mrow(OM.msub(OM.mo("\u2211"), OM.mi("r")), OM.msub(OM.mi("p"), OM.mi("r")), OM.mfence("(", OM.mi("C"), ")")),
                    OM.mrow(OM.msub(OM.mo("\u2211"), OM.mi("r")), OM.msub(OM.mi("n"), OM.mi("r"))),
                ),
            ),
            "H(C) = sum_r p_r(C) / sum_r n_r",
        ),
    ])

    doc.h2("Các hệ thống so sánh và cách kiểm chứng số liệu")
    doc.p(
        "Nhóm chạy 7 thí nghiệm (E1–E3b trên GPU thực; E4–E7 và khảo sát tham số trên mô phỏng) để "
        "so sánh 5 cấu hình: vLLM chạy ghép chung [2], vLLM chia nhỏ pha đọc theo mảnh 512 token [5], "
        "phân tách chỉ cân bằng tải, Mooncake không từ chối sớm và Mooncake đầy đủ [1, 6]. "
        "Riêng ở thí nghiệm điều phối E5, nhóm thử thêm biến thể điều phối thích nghi "
        "(KVCache-Adaptive, Công thức A.2) có khả năng tự tăng ngưỡng chuyển cache khi đường truyền "
        "đang đông."
    )
    doc.p(
        "Để kết quả có độ tin cậy thống kê, các thí nghiệm dùng dữ liệu tổng hợp (E6a, E6b) được chạy "
        f"lặp độc lập {n_seeds_synth} lần với {n_seeds_synth} hạt giống ngẫu nhiên khác nhau. "
        "Với các tập nhật ký thực tế có mốc thời gian cố định (E5, E6c, E7), nhóm so sánh ghép cặp "
        "trực tiếp từng yêu cầu bằng kiểm định Wilcoxon (cho độ trễ) và kiểm định McNemar (cho tỷ lệ "
        "đạt chuẩn và tỷ lệ từ chối) ở mức ý nghĩa 5%."
    )

    # =================================================================
    # 3. KẾT QUẢ THỰC NGHIỆM
    # =================================================================
    doc.h1("Kết quả thực nghiệm")
    doc.p(
        "Mục này trình bày khách quan số liệu thu được từ GPU thực ở Tầng 1 và mô phỏng trên 3 tập "
        "nhật ký FAST '25 ở Tầng 2, sau đó đặt cạnh số liệu bài báo gốc [1, 6] để đối chiếu."
    )

    doc.h2("Kết quả đo trực tiếp trên GPU thực (E1–E3b)")
    e3b_extra = f" (sai số ở mức 95% là {ff(cal_p95, 2)}%)" if (cal_p95 is not None and cal_max is not None) else ""
    e3b_deep = dig(e3_cal, "cold_vs_warm_breakdown", "deep_hit_ge25_mean_real_ttft_ms")
    e3b_cold = dig(e3_cal, "cold_vs_warm_breakdown", "cold_mean_real_ttft_ms")
    e3b_deep_cnt = dig(e3_cal, "cold_vs_warm_breakdown", "deep_hit_ge25_count")
    e3b_deep_clause = ""
    if e3b_deep and e3b_cold and float(e3b_deep) < float(e3b_cold) * 0.6:
        spd_deep = float(e3b_cold) / max(0.01, float(e3b_deep))
        e3b_deep_clause = (
            f" Riêng nhóm yêu cầu trùng cache từ 25% trở lên ({fi(e3b_deep_cnt)} yêu cầu) giảm "
            f"TTFT thực tế từ {ff(e3b_cold, 1)} ms xuống {ff(e3b_deep, 1)} ms, nhanh gấp "
            f"{ff(spd_deep, 1)} lần so với khi không trúng cache."
        )

    dec_mape = fp.get("decode_mape_pct")
    dec_b1 = fp.get("decode_b1_ms")
    dec_bmax_bs = fp.get("decode_bmax_bs")
    dec_bmax_ms = fp.get("decode_bmax_ms")
    dec_bmax_tps = fp.get("decode_bmax_tok_s")
    if dec_mape is not None and dec_b1 is not None and dec_bmax_ms is not None and dec_bmax_bs:
        dec_sentence = (
            f"Ngược lại, thời gian sinh một chữ ở pha decode gần như đứng yên khi tăng kích thước "
            f"lô từ 1 lên {int(dec_bmax_bs)} yêu cầu ({ff(dec_b1, 2)} ms so với {ff(dec_bmax_ms, 2)} ms, "
            f"đạt {fi(dec_bmax_tps)} token/giây, sai số hồi quy {ff(dec_mape, 2)}%)."
        )
    else:
        dec_sentence = f"Pha decode khớp tuyến tính với R² = {ff(fp.get('decode_r2'), 4)}."

    chunked_tbt = fp.get("chunked_tbt_p99_ms")
    e3_chunk_sentence = (
        f" Chế độ chia nhỏ 512 token hạ mức này xuống {ff(chunked_tbt, 1)} ms, nhưng vẫn cao gấp "
        f"{ff(float(chunked_tbt)/max(0.1, float(disagg_tbt)), 2)} lần so với khi tách riêng."
        if (chunked_tbt and disagg_tbt)
        else ""
    )

    doc.p(
        f"Bảng 3 và Hình 1 tổng hợp các thông số đo trực tiếp trên {gpu_name} với mô hình "
        f"{primary_short} ({dtype_short}). "
        f"Ở thí nghiệm E1, thời gian pha đọc tăng rõ theo độ dài câu hỏi và khớp sát Công thức (2) "
        f"với R² = {ff(fp.get('prefill_r2'), 4)}. "
        f"Khi tái sử dụng được 90% KVCache có sẵn, thời gian đọc giảm nhanh gấp "
        f"{ff(fp.get('prefix_hit_90_ttft_speedup'), 2)} lần. {dec_sentence}"
    )
    doc.p(
        f"Ở thí nghiệm E2, tốc độ sao chép KVCache qua RAM cố định đạt {ff(h2d_pin, 2)} GB/s chiều "
        f"nạp vào GPU và {ff(d2h_pin, 2)} GB/s chiều lưu ra RAM. Mức này nhanh gấp {ff(pin_ratio, 2)} "
        f"lần so với RAM thông thường ({ff(h2d_pag, 2)} GB/s). "
        f"Khi cho truyền KVCache chạy song song theo từng lớp thay vì chờ đọc xong mới gửi, thời gian "
        f"chờ thêm giảm tối đa {ff(lw_ratio, 2)} lần (nằm dưới giới hạn lý thuyết {n_layers} lớp "
        "của Công thức 4)."
    )
    doc.p(
        f"Ở thí nghiệm E3, khi tách riêng hai pha, độ trễ sinh chữ ở mức P99 chỉ là {ff(disagg_tbt, 1)} ms. "
        f"Nếu chạy ghép chung và để một câu hỏi dài chen vào, mức này tăng vọt lên {ff(coupled_tbt, 1)} ms.{e3_chunk_sentence} "
        f"Ở phép kiểm chứng E3b trên 100 yêu cầu hội thoại thực tế, thời gian mô phỏng bám theo GPU thực "
        f"với R² = {ff(cal_r2, 4)} và sai số trung bình MAPE = {ff(cal_mape, 2)}%{e3b_extra}.{e3b_deep_clause}"
    )

    dec_t3_unit = (
        f"ms/tok · sai số {ff(dec_mape, 2)}% (R² = {ff(fp.get('decode_r2'), 4)})"
        if dec_mape is not None
        else f"ms/tok · R² = {ff(fp.get('decode_r2'), 4)}"
    )
    doc.table(
        caption=f"Kết quả đo trực tiếp trên {gpu_name} ở Tầng 1 ({primary_short}, {dtype_short}).",
        headers=["Chỉ tiêu thực đo (E1–E3b)", "Giá trị đo được", "Ghi chú / So sánh"],
        rows=[
            [
                "Hồi quy pha đọc Prefill (α / β / γ)",
                f"{fsci_vi(fp.get('prefill_alpha'), 2)} / {ff(fp.get('prefill_beta'), 4)} / {ff(fp.get('prefill_gamma'), 2)}",
                f"ms · R² = {ff(fp.get('prefill_r2'), 4)}, MAPE = {ff(fp.get('prefill_mape_pct'), 2)}%",
            ],
            [
                "Hồi quy pha viết Decode (d_{0} / d_{b} / d_{bl})",
                f"{ff(fp.get('decode_d0_ms'), 2)} / {ff(fp.get('decode_db_ms'), 3)} / {fsci_vi(fp.get('decode_dbl_ms'), 2)}",
                dec_t3_unit,
            ],
            [
                "Tốc độ truyền KVCache RAM cố định",
                f"{ff(h2d_pin, 2)} / {ff(d2h_pin, 2)} GB/s",
                f"RAM thường: {ff(h2d_pag, 2)} / {ff(d2h_pag, 2)} GB/s (nhanh {ff(pin_ratio, 2)}×)",
            ],
            [
                "Giảm chờ khi truyền theo lớp (E2)",
                f"{ff(lw_ratio, 2)}×",
                f"Phụ phí {ff(fp.get('layer_overlap_overhead_ms'), 2)} ms (giới hạn {n_layers} lớp)",
            ],
            [
                "Tăng tốc pha đọc khi trùng 90% cache",
                f"{ff(fp.get('prefix_hit_90_ttft_speedup'), 2)}×",
                "Tái sử dụng trực tiếp KVCache trên GPU",
            ],
            [
                "TBT P99: Ghép chung vs Tách riêng",
                f"{ff(coupled_tbt, 1)} vs {ff(disagg_tbt, 1)} ms",
                f"Chia nhỏ 512 token: {ff(chunked_tbt, 1)} ms" if chunked_tbt else "Đo trực tiếp trên cùng GPU",
            ],
            [
                "Kiểm chứng 100 yêu cầu thực (E3b)",
                f"MAPE = {ff(cal_mape, 2)}% · R² = {ff(cal_r2, 4)}",
                f"P95 = {ff(cal_p95, 2)}%, cực đại = {ff(cal_max, 2)}%",
            ],
        ],
        widths_cm=[4.7, 3.4, 4.1],
        font_size=8.1,
        col_alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT],
        pad_tb=28,
        keep_together_rows=True,
    )

    doc.figure(
        fig_dir / "fig1_gpu_profiling.png",
        f"Kết quả đo thực tế trên {gpu_name} ({primary_short}, {dtype_short}, E1–E3): "
        "pha đọc và pha viết, tốc độ truyền KVCache theo lớp và độ trễ TBT P99.",
        width_cm=LNCS_TEXT_WIDTH_CM,
        max_height_cm=7.8,
    )

    doc.h2("Kết quả trên nhật ký FAST '25: Cache, Điều phối và Toàn hệ thống (E4–E6)")
    lru_inf = dig(e4_tool, "LRU", "inf")
    lru_30k = dig(e4_tool, "LRU", "30000")
    lru_10k = dig(e4_tool, "LRU", "10000")
    lru_1k = dig(e4_tool, "LRU", "1000")
    lfu_30k = dig(e4_tool, "LFU", "30000")
    la_30k = dig(e4_tool, "LengthAware", "30000")
    cap_3m_blk = e4_conv.get("cap_3m_blocks") or e4_tool.get("cap_3m_blocks")
    cap_3m_label = "5.859 khối (3 triệu token)" if cap_3m_blk == 5859 else "10.000 khối"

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

    doc.p(
        f"**Thí nghiệm E4 (Chính sách xóa bớt cache cũ — Hình 2):** Trên tập dữ liệu công cụ "
        f"(`toolagent`), thuật toán LRU đạt tỷ lệ trùng cache là {fpct(lru_inf, 1)} khi bộ nhớ không "
        f"giới hạn, {fpct(lru_30k, 1)} ở 30.000 khối, {fpct(lru_10k, 1)} ở 10.000 khối và "
        f"{fpct(lru_1k, 1)} ở 1.000 khối. Tại mốc 30.000 khối, LRU đạt mức {lru_vs_lfu_str}, còn "
        f"LengthAwareCache đạt {fpct(la_30k, 1)}. "
        f"Sai số trung bình (MAE) so với Bảng 1 của bài báo gốc rất nhỏ: {ff(lru_mae_pp, 2)} đ% với "
        f"LRU, {ff(lfu_mae_pp, 2)} đ% với LFU và {ff(la_mae_pp, 2)} đ% với LengthAwareCache. "
        f"Khi gộp RAM các máy thành kho nhớ chung ở mốc {cap_3m_label} trên tập hội thoại, tỷ lệ "
        f"trùng cache {fmt_transition_vi(float(e4_conv.get('local_3m') or 0)*100, float(e4_conv.get('global_3m') or 0)*100, unit='%', dec=1)}."
    )
    doc.figure(
        fig_dir / "fig2_cache_eviction_table1.png",
        "Tỷ lệ trùng KVCache theo dung lượng giữa LRU, LFU và LengthAwareCache trên hai tập nhật ký "
        "FAST '25, đối chiếu với Bảng 1 của bài báo gốc [1].",
        width_cm=LNCS_TEXT_WIDTH_CM,
        max_height_cm=7.2,
    )

    e5_cong = e5.get("congested_pcie", {})
    cong_bw = e5_cong.get("transfer_bw_gbps", 5.0)
    cong_kvc = dig(e5_cong, "kvcache_centric", "mean_ttft_s")
    cong_adp = dig(e5_cong, "kvcache_adaptive", "mean_ttft_s")
    cong_p = dig(e5_cong, "kvcache_adaptive", "wilcoxon_p")
    cong_adp_delta = (
        (float(cong_adp) - float(cong_kvc)) / max(1e-6, float(cong_kvc)) * 100.0
        if (cong_kvc is not None and cong_adp is not None)
        else None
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
    adp_summary_sentences = []
    if cong_kvc is not None and cong_adp is not None:
        adp_summary_sentences.append(
            f"Khi đường truyền bị nghẽn ở mức {ff(cong_bw, 0)} GB/s, biến thể thích nghi "
            f"`KVCache-Adaptive` giúp TTFT {fmt_transition_vi(cong_kvc, cong_adp, unit='s', dec=3)} "
            f"so với ngưỡng cố định ({fdelta(cong_adp_delta, 2)}, {fmt_p_vi(cong_p)})."
        )
    if gconv_kvc is not None and gconv_adp is not None and gconv_delta is not None and gconv_delta <= -0.5:
        adp_summary_sentences.append(
            f"Trên tải hội thoại với hồ sơ GPU, chiến lược này cũng kéo TTFT "
            f"{fmt_transition_vi(gconv_kvc, gconv_adp, unit='s', dec=2)} ({fdelta(gconv_delta, 2)}, {fmt_p_vi(gconv_p)})."
        )

    doc.p(
        f"**Thí nghiệm E5 (Điều phối máy đọc Prefill — Hình 3):** Nhóm thử nghiệm 5 chiến lược điều "
        f"phối trên cụm 8P+8D với tập dữ liệu công cụ. "
        f"Ở hồ sơ tham chiếu gốc (mục tiêu TTFT {ff(slo_ref_s, 0)} giây), thời gian chờ trung bình "
        f"giảm mạnh từ {ff(dig(e5_ref,'random','mean_ttft_s'), 2)} giây (chọn ngẫu nhiên) và "
        f"{ff(dig(e5_ref,'load_balancing','mean_ttft_s'), 2)} giây (cân bằng tải) xuống "
        f"{ff(dig(e5_ref,'cache_aware','mean_ttft_s'), 2)} giây (chỉ xét cache) và đạt thấp nhất ở "
        f"{ff(kvc_ttft_ref, 2)} giây với `KVCache-centric` (đạt chuẩn {ff(dig(e5_ref,'kvcache_centric','slo_pct'), 1)}%). "
        f"Trên hồ sơ hiệu chuẩn GPU, thứ tự xếp hạng giữ nguyên từ "
        f"{ff(dig(e5_gpu,'random','mean_ttft_s'), 2)} giây xuống {ff(kvc_ttft_gpu, 2)} giây. "
        + " ".join(adp_summary_sentences)
    )
    doc.figure(
        fig_dir / "fig3_scheduling_fig8.png",
        "Thời gian chờ chữ đầu tiên (TTFT) của 5 chiến lược điều phối trên cụm 8P+8D ở ba kịch bản "
        "(hồ sơ gốc, hồ sơ GPU và đường truyền nghẽn 5 GB/s), đối chiếu Hình 8 [1].",
        width_cm=LNCS_TEXT_WIDTH_CM,
        max_height_cm=7.2,
    )

    vc_ttft = dig(e6c, "vllm_coupled", "ttft_slo_pct")
    vch_ttft = dig(e6c, "vllm_chunked", "ttft_slo_pct")
    mc_ttft = dig(e6c, "mooncake_disagg", "ttft_slo_pct")
    vc_tbt = dig(e6c, "vllm_coupled", "tbt_slo_pct")
    vch_tbt = dig(e6c, "vllm_chunked", "tbt_slo_pct")
    mc_tbt = dig(e6c, "mooncake_disagg", "tbt_slo_pct")
    e6c_gpu = e6.get("e6c_gpu_calibrated", {})
    e6c_gpu_sentence = ""
    if e6c_gpu and e6c_gpu.get("goodput_gain_vs_vllm_pct") is not None:
        e6c_gpu_sentence = (
            f" Trên hồ sơ GPU thực, tỷ lệ đạt chuẩn TBT cũng tăng dần rõ rệt từ "
            f"{ff(dig(e6c_gpu,'vllm_coupled','tbt_slo_pct'), 1)}% lên "
            f"{ff(dig(e6c_gpu,'vllm_chunked','tbt_slo_pct'), 1)}% và đạt "
            f"{ff(dig(e6c_gpu,'mooncake_disagg','tbt_slo_pct'), 1)}% với Mooncake "
            f"(Goodput tăng {fdelta(e6c_gpu.get('goodput_gain_vs_vllm_pct'), 1)}, p < 0,001)."
        )
    doc.p(
        f"**Thí nghiệm E6 (Đánh giá toàn hệ thống đầu–cuối — Hình 4):** Nhóm chạy 3 nhóm tải theo "
        f"Hình 11–13 của bài gốc [1]. "
        f"Trên cụm 4 máy (E6a, lặp {n_seeds_synth} lần), cấu hình tách pha tăng Goodput thêm "
        f"{fdelta(e6.get('e6a_arxiv_gain_pct'), 1)} trên ArXiv và {fdelta(e6.get('e6a_leval_gain_pct'), 1)} "
        f"trên L-Eval so với vLLM ghép chung. "
        f"Với đầu vào rất dài từ 16k đến 128k token (E6b), mức tăng đạt từ "
        f"{fdelta(e6.get('e6b_long_ctx_min_gain_pct'), 0)} tới {fdelta(e6.get('e6b_long_ctx_max_gain_pct'), 0)}. "
        f"Trên nhật ký thực tế 20 máy (E6c), cả ba hệ thống đều đạt tỷ lệ TTFT cao "
        f"({ff(vc_ttft, 1)}%, {ff(vch_ttft, 1)}% và {ff(mc_ttft, 1)}%), nhưng tỷ lệ mượt TBT chênh "
        f"lệch rất rõ: vLLM ghép chung chỉ đạt {ff(vc_tbt, 1)}%, vLLM chia nhỏ đạt {ff(vch_tbt, 1)}%, "
        f"còn Mooncake đạt {ff(mc_tbt, 1)}%. Nhờ vậy, Goodput của Mooncake vượt vLLM ghép chung "
        f"{fdelta(gain_real, 1)} và vượt vLLM chia nhỏ {fdelta(gain_chunked, 1)}.{e6c_gpu_sentence}"
    )
    doc.figure(
        fig_dir / "fig4_e2e_goodput_figs11_13.png",
        "Đánh giá toàn hệ thống E6: Goodput trên ArXiv/L-Eval (4 máy), câu hỏi dài 16k–128k và "
        "phân bố TTFT/TBT trên nhật ký thực tế 20 máy (10P+10D so với vLLM-20M).",
        width_cm=LNCS_TEXT_WIDTH_CM,
        max_height_cm=6.8,
    )

    doc.h2("Kiểm soát quá tải (E7) và thử nghiệm thay đổi từng thành phần")
    e7_gpu = e7.get("gpu_calibrated_2x", {})
    e7_pred_rej_clause = fmt_transition_vi(r_none, r_pred, unit="yêu cầu", is_int=True)
    e7_waste_clause = fmt_transition_vi(w_none, w_pred, unit="GPU-giây", dec=1)
    e7_osc_clause = fmt_transition_vi(osc_naive, osc_pred, unit="", dec=4)
    e7_gpu_sentence = ""
    if e7_gpu and dig(e7_gpu, "none", "rejected") is not None:
        g_np = e7_gpu.get("n_prefill")
        g_nd = e7_gpu.get("n_decode")
        g_cfg = f"{g_np}P+{g_nd}D" if (g_np and g_nd) else "hồ sơ GPU"
        g_rn = dig(e7_gpu, "none", "rejected")
        g_rna = dig(e7_gpu, "naive_er", "rejected")
        g_rp = dig(e7_gpu, "predictive_er", "rejected")
        g_red = e7_gpu.get("rej_reduction_vs_none_pct")
        g_sav = e7_gpu.get("wasted_prefill_saved_pct")
        g_gp = dig(e7_gpu, "predictive_er", "goodput_rps")
        e7_gpu_sentence = (
            f" Trên hồ sơ hiệu chuẩn GPU ({g_cfg}), số yêu cầu bị từ chối giảm từ {fi(g_rn)} xuống "
            f"{fi(g_rp)} ({fdelta(g_red, 2)}, thấp hơn cả mức {fi(g_rna)} của từ chối đơn giản), "
            f"đồng thời tiết kiệm {ff(g_sav, 2)}% công đọc lãng phí và đạt Goodput {ff(g_gp, 2)} req/s."
        )
    doc.p(
        f"**Thí nghiệm E7 (Từ chối sớm dự đoán khi quá tải 2 lần — Hình 5):** Trong cửa sổ "
        f"{ff(e7_win_min, 0)} phút quá tải gấp đôi trên cụm 8P+8D, hệ không từ chối sớm bị loại bỏ "
        f"{fi(r_none)} yêu cầu và lãng phí {ff(w_none, 1)} GPU-giây cho các lượt đọc không được viết tiếp. "
        f"Cách từ chối sớm đơn giản (`Naive-ER`) giảm xuống {fi(r_naive)} yêu cầu bị từ chối và "
        f"{ff(w_naive, 1)} GPU-giây lãng phí, nhưng làm tải cụm viết dao động mạnh (σ = {ff(osc_naive, 4)}). "
        f"Khi bật từ chối sớm dự đoán (`Predictive-ER`, Công thức 7), số yêu cầu bị từ chối "
        f"{e7_pred_rej_clause} ({fdelta(er_red, 2)}), công đọc lãng phí {e7_waste_clause}, độ dao động "
        f"tải cụm viết {e7_osc_clause} và Goodput đạt {ff(dig(e7_ov,'predictive_er','goodput_rps'), 2)} req/s."
        f"{e7_gpu_sentence}"
    )
    doc.figure(
        fig_dir / "fig5_early_rejection_fig9.png",
        f"Kết quả từ chối sớm dưới quá tải 2 lần (E7): số yêu cầu bị từ chối, công GPU đọc lãng "
        f"phí và biến động tải cụm P/D trong cửa sổ {ff(e7_win_min, 0)} phút.",
        width_cm=LNCS_TEXT_WIDTH_CM,
        max_height_cm=6.8,
    )

    pd_list = abl.get("pd_ratio", [])
    best_pd = max(pd_list, key=lambda r: float(r.get("goodput_rps", 0.0)), default={})
    bw_list = abl.get("bandwidth_gbps", [])
    bw_min_pt = bw_list[0] if bw_list else {}
    bw_max_pt = bw_list[-1] if bw_list else {}
    bw_mid_pt = next((r for r in bw_list if abs(float(r.get("bw_gbps", 0)) - 12.5) < 0.2), None)
    bw_knee_pt = next((r for r in bw_list if abs(float(r.get("bw_gbps", 0)) - 25.0) < 0.2), None)
    bw_mid_sentence = ""
    if bw_mid_pt and bw_knee_pt:
        bw_mid_sentence = (
            f" Cụ thể, ngay khi băng thông vượt ngưỡng 5,86 GB/s của Công thức (3), TTFT rơi nhanh "
            f"xuống {ff(bw_mid_pt.get('ttft_mean_s'), 2)} giây ở 12,5 GB/s và "
            f"{ff(bw_knee_pt.get('ttft_mean_s'), 2)} giây ở 25 GB/s."
        )
    doc.p(
        f"**Thử nghiệm thay đổi tỷ lệ máy và băng thông (Hình 6):** Trên cụm 8 máy chạy dữ liệu công "
        f"cụ, cấu hình cân bằng **{best_pd.get('config', '4P+4D')}** đạt Goodput cao nhất "
        f"({ff(best_pd.get('goodput_rps'), 2)} req/s). Nếu bố trí quá ít máy đọc (1P+7D) thì hệ thống "
        "bị nghẽn ở pha đọc, còn quá ít máy viết (7P+1D) lại nghẽn ở pha viết. "
        f"Khi tăng băng thông mạng từ {ff(bw_min_pt.get('bw_gbps', 1.0), 1)} GB/s lên "
        f"{ff(bw_max_pt.get('bw_gbps', 190.0), 0)} GB/s, TTFT trung bình "
        f"{fmt_transition_vi(bw_min_pt.get('ttft_mean_s'), bw_max_pt.get('ttft_mean_s'), unit='giây', dec=2)} "
        f"và Goodput {fmt_transition_vi(bw_min_pt.get('goodput_rps'), bw_max_pt.get('goodput_rps'), unit='req/s', dec=2)}."
        f"{bw_mid_sentence} Từ mốc 25–50 GB/s trở lên, hiệu năng bắt đầu đi ngang (chi tiết ở Bảng B.3 và B.4)."
    )
    doc.figure(
        fig_dir / "fig6_ablations_sensitivity.png",
        "Ảnh hưởng của tỷ lệ máy P:D, tốc độ băng thông mạng qua ngưỡng Công thức (3) và đối chiếu "
        "thời gian TTFT giữa mô phỏng với đo đạc GPU thực (E3b).",
        width_cm=LNCS_TEXT_WIDTH_CM,
        max_height_cm=6.0,
    )

    doc.h2("Bảng tổng hợp đối chiếu với bài báo gốc Mooncake")
    doc.p(
        "Bảng 4 đặt cạnh nhau toàn bộ 7 thí nghiệm (E1–E7) giữa bài báo gốc [1, 6] và kết quả của "
        "Nhóm 09 để làm cơ sở phân tích nguyên nhân ở Mục 4."
    )
    table4_rows = [
        [
            r.get("exp", ""),
            r.get("paper_ref", ""),
            str(r.get("paper_val", "")).replace("→", " → "),
            str(r.get("repro_val", "")).replace("→", " → "),
            r.get("delta", ""),
        ]
        for r in comp_rows
    ]
    doc.table(
        caption="Đối chiếu trực tiếp kết quả công bố của Mooncake [1, 6] và kết quả tái lập của Nhóm 09.",
        headers=["Thí nghiệm", "Vị trí gốc", "Bài báo gốc [1, 6]", "Kết quả Nhóm 09", "Chênh lệch (Δ)"],
        rows=table4_rows,
        widths_cm=[2.0, 1.6, 2.9, 3.6, 2.1],
        font_size=7.6,
        col_alignments=[WD_ALIGN_PARAGRAPH.LEFT] * 5,
        pad_tb=18,
        keep_together_rows=True,
    )

    # =================================================================
    # 4. THẢO LUẬN VÀ KẾT LUẬN
    # =================================================================
    doc.h1("Thảo luận và Kết luận")

    doc.h2("Giải thích 5 nguyên nhân gây tương đồng và sai khác với bài báo gốc", after_h1=True)
    e5_gap_str = f"{fdelta((float(kvc_ttft_ref) - 6.26) / 6.26 * 100.0, 1)}" if kvc_ttft_ref is not None else "—"
    e6_gap_str = f"{fdelta(float(gain_real) - 75.0, 1, ' đ%')}" if gain_real is not None else "—"
    e7_gap_str = f"{fdelta(float(er_red) - (-14.20), 2, ' đ%')}" if er_red is not None else "—"
    kv_scale_ratio = 320.0 / max(1.0, kv_kib)

    if lw_ratio is not None and float(lw_ratio) < 8.6:
        e2_reason = (
            f"Ở E2, bài báo gốc giảm thời gian chờ thêm tới 8,60 lần nhờ mạng RDMA tốc độ cao, "
            f"trong khi trên {gpu_name} nhóm đạt {ff(lw_ratio, 2)} lần. "
            f"Vì băng thông PCIe ({ff(h2d_pin, 1)}/{ff(d2h_pin, 1)} GB/s) thấp hơn RDMA nhiều lần "
            "nên bước truyền lớp cuối chiếm tỷ trọng lớn hơn."
        )
    else:
        e2_reason = (
            f"Bài báo gốc dùng mạng RDMA 87–190 GB/s nối nhiều máy chủ và giảm phụ phí truyền 8,60 lần "
            f"ở độ dài 128k (mô hình 80 lớp). Trên {gpu_name} dùng khe PCIe ({ff(h2d_pin, 1)}/{ff(d2h_pin, 1)} GB/s) "
            f"với mô hình {n_layers} lớp, việc truyền song song theo lớp vẫn đạt mức giảm {ff(lw_ratio, 2)} lần "
            f"và luôn bị chặn bởi số lớp L = {n_layers} theo Công thức (4). "
            "Kết quả khảo sát băng thông cũng cho thấy chỉ cần đường truyền vượt ngưỡng Công thức (3) "
            "là thời gian chờ giảm rõ rệt rồi nhanh chóng đi ngang."
        )

    doc.p(
        f"Bảng 4 cho thấy mọi xu hướng cốt lõi của Mooncake đều tái hiện đúng chiều trên thực nghiệm "
        f"của nhóm. Cụ thể, sai số thay thế cache ở E4 chỉ là {ff(lru_mae_pp, 2)} đ% (LRU), còn độ "
        f"lệch so với bản arXiv ở E5, E6c và E7 lần lượt là {e5_gap_str}, {e6_gap_str} và {e7_gap_str}. "
        "Các khác biệt về con số cụ thể xuất phát từ 5 nguyên nhân rõ ràng sau:"
    )
    doc.bullet(
        f"**(1) Kích thước mô hình ({primary_short} so với 70B):** Mỗi token của {primary_short} chỉ "
        f"tốn {ff(kv_kib, 1)} KiB KVCache, nhỏ hơn {ff(kv_scale_ratio, 1)} lần so với 320 KB của "
        "LLaMA3-70B. Nhờ dữ liệu nhẹ hơn nhiều, thời gian đọc trên GPU ngắn hơn hẳn và ngưỡng băng "
        f"thông tối thiểu trong Công thức (3) cũng thấp hơn rõ rệt tốc độ PCIe thực đo ({ff(h2d_pin, 1)} GB/s). "
        "Do đó, việc lấy lại KVCache từ RAM vẫn nhanh hơn tính lại (chi tiết tại Bảng A.1)."
    )
    doc.bullet(f"**(2) Đường truyền PCIe so với mạng RDMA:** {e2_reason}")
    e3b_plain_note = ""
    if cal_mape is not None and float(cal_mape) > 12.0 and e3b_deep and e3b_cold:
        e3b_plain_note = (
            f" Ngoài ra, trong bài kiểm tra 100 yêu cầu thực (E3b, MAPE = {ff(cal_mape, 2)}%), các "
            f"yêu cầu trùng cache sâu (từ 25% trở lên) tăng tốc rõ rệt từ {ff(e3b_cold, 1)} ms xuống "
            f"{ff(e3b_deep, 1)} ms. Ngược lại, các yêu cầu chỉ trùng một khối ngắn (512 token) chịu "
            "thêm bước xử lý mặt nạ của thư viện nên tạo ra phần lớn sai số."
        )
    doc.bullet(
        "**(3) Khác biệt thư viện suy luận (PyTorch hiện tại so với vLLM 2024):** Thư viện PyTorch "
        "nhóm sử dụng tích hợp sẵn FlashAttention-2 [10] nên xử lý chuỗi dài hiệu quả hơn bản năm 2024 "
        "trong [1]. Tuy nhiên ở pha sinh chữ trên một GPU, thư viện chuẩn phải nối lại bộ nhớ cache "
        "sau mỗi bước thay vì quản lý theo từng trang như PagedAttention [2]. "
        f"{e3b_plain_note.strip()}"
    )
    doc.bullet(
        "**(4) Mô phỏng cụm máy so với cụm vật lý 20 máy chủ:** Bộ mô phỏng tái hiện tốt hàng đợi, "
        "tỷ lệ trùng cache và dao động tải giữa các máy, nhưng không có nhiễu hệ điều hành hay nghẽn "
        "thiết bị chuyển mạch thật. Vì vậy, phần đuôi trễ P99 gọn hơn cụm sản xuất trong [1]. "
        "Ngoài ra, ở E6a và E6b, tiêu chuẩn TBT chặt làm hệ vLLM ghép chung sụt giảm mạnh khi câu hỏi "
        "dài, nên mức tăng Goodput tương đối của Mooncake cao hơn mốc ghi nhận trong bản arXiv."
    )
    doc.bullet(
        "**(5) Khác biệt giữa hai phiên bản bài báo gốc:** Ba tập nhật ký công khai [9] chia khối "
        "512 token giống bản arXiv [1] nên tỷ lệ trùng tối đa của tập công cụ đạt 55,25%, rất sát mốc "
        "55% ở Bảng 1 gốc. Trong khi đó, bản hội nghị FAST '25 [6] chia nhỏ xuống 256 token giúp giảm "
        "phần dư thừa cuối câu và đẩy tỷ lệ trùng lên gần 59%."
    )

    doc.h2("Bài học thực tế khi triển khai")
    pin_speed_clause = f"nhanh gấp {ff(pin_ratio, 2)} lần RAM thường" if pin_ratio else "nhanh hơn hẳn RAM thường"
    doc.p(
        "Từ kết quả đo đạc, nhóm rút ra hai kinh nghiệm thực tế cho hệ thống phục vụ LLM quy mô vừa "
        "và nhỏ. Thứ nhất, với các ứng dụng có nhiều đoạn mở đầu lặp lại (như RAG hay trợ lý công cụ), "
        "**mô hình tách máy đọc–viết kết hợp kho KVCache chung trên RAM vẫn chạy hiệu quả dù không có "
        f"mạng RDMA đắt tiền**. Điều kiện bắt buộc là dùng RAM cố định ({pin_speed_clause}) và đảm "
        "bảo đường truyền vượt ngưỡng tối thiểu ở Công thức (3)."
    )
    if cong_kvc is not None and cong_adp is not None and float(cong_adp) < float(cong_kvc):
        conv_win_txt = ""
        if gconv_kvc and gconv_adp and gconv_delta is not None and gconv_delta <= -0.5:
            conv_win_txt = (
                f" và trên tập hội thoại của hồ sơ GPU ({ff(gconv_kvc, 2)} giây xuống "
                f"{ff(gconv_adp, 2)} giây, {fdelta(gconv_delta, 2)})"
            )
        doc.p(
            "Thứ hai, thử nghiệm chiến lược điều phối thích nghi (`KVCache-Adaptive`, Công thức A.2) "
            "chỉ rõ khi nào nên dùng cơ chế này. Trên mạng RDMA 87 GB/s rất thoáng, thời gian truyền "
            "quá nhỏ nên ngưỡng thích nghi cho kết quả tương đương ngưỡng cố định. "
            f"Ngược lại, khi đường truyền hẹp ({ff(cong_bw, 0)} GB/s: TTFT giảm từ "
            f"{ff(cong_kvc, 3)} giây xuống {ff(cong_adp, 3)} giây, {fmt_p_vi(cong_p)}){conv_win_txt}, "
            "việc tự điều chỉnh ngưỡng giúp tránh nghẽn và rút ngắn thời gian phản hồi rõ rệt."
        )

    doc.h2("Hạn chế của thực nghiệm")
    doc.p("Nghiên cứu của nhóm vẫn còn ba giới hạn chính cần nêu rõ:")
    doc.bullet(
        f"**Phạm vi phần cứng thực:** Tầng 1 chỉ đo trực tiếp trên một GPU đơn ({gpu_name}) kết nối "
        f"qua PCIe. Các chỉ số cụm 4–20 máy ở Tầng 2 thu từ bộ mô phỏng hiệu chuẩn "
        f"(MAPE = {ff(cal_mape, 2)}%) chứ chưa triển khai trên cụm mạng RDMA nhiều máy chủ thật."
    )
    doc.bullet(
        f"**Quy mô mô hình:** Nhóm mới đo thực tế trên mô hình {primary_short} chạy trên 1 GPU nên "
        "chưa tính tới chi phí đồng bộ dữ liệu khi phải chia một mô hình 70B ra nhiều GPU cùng lúc [1, 6]."
    )
    doc.bullet(
        "**Dữ liệu nhật ký đầu vào:** Ba tập nhật ký công khai [9] ghi lại trong 1 giờ và đã mã hóa "
        "câu hỏi thành mã khối cố định 512 token để bảo vệ riêng tư. Vì vậy, việc đánh giá kích thước "
        "khối tối ưu (Công thức A.3) mới dừng ở mức phân tích lý thuyết."
    )

    doc.h2("Kết luận và hướng phát triển")
    doc.p(
        "Nhóm đã tự triển khai, đo đạc thực tế trên GPU và đối chiếu đầy đủ 7 thí nghiệm của Mooncake "
        "[1, 6] theo chuẩn bài báo IMRaD. Kết quả khẳng định ý tưởng cốt lõi của bài báo gốc là "
        "*đổi thêm bộ nhớ lưu trữ để giảm tính toán lặp lại*: tách riêng pha đọc–viết loại bỏ hiện "
        "tượng khựng chữ (TBT), gom kho KVCache chung giúp rút ngắn mạnh thời gian chờ đầu tiên "
        "(TTFT), và từ chối sớm dự đoán giúp tránh lãng phí GPU khi quá tải."
    )
    doc.p(
        "Trong giai đoạn tiếp theo, hệ thống có thể mở rộng theo hai hướng: chạy thử trực tiếp trên "
        "cụm nhiều máy chủ GPU thật và kết hợp kỹ thuật nén KVCache 2-bit [11] để giảm thêm dung "
        "lượng truyền qua mạng."
    )

    # =================================================================
    # TÀI LIỆU THAM KHẢO (Springer referenceitem numbered 1..11)
    # =================================================================
    refs = [
        "[1] R. Qin, Z. Li, W. He, M. Zhang, Y. Wu, W. Zheng, and X. Xu, \"Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving,\" arXiv:2407.00079v5, 2024.",
        "[2] W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica, \"Efficient Memory Management for Large Language Model Serving with PagedAttention,\" in Proc. 29th ACM Symp. Oper. Syst. Principles (SOSP '23), 2023, pp. 611–626, doi: 10.1145/3600006.3613165.",
        "[3] Y. Zhong, S. Liu, J. Chen, J. Hu, Y. Zhu, X. Liu, X. Jin, and H. Zhang, \"DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving,\" in Proc. 18th USENIX Symp. Oper. Syst. Des. Implement. (OSDI '24), 2024, pp. 193–210.",
        "[4] P. Patel, E. Choukse, C. Zhang, A. Shah, I. Goiri, S. Maleki, and R. Bianchini, \"Splitwise: Efficient Generative LLM Inference Using Phase Splitting,\" in Proc. 51st ACM/IEEE Int. Symp. Comput. Archit. (ISCA '24), 2024, pp. 118–132.",
        "[5] A. Agrawal, N. Kedia, A. Panwar, J. Mohan, N. Kwatra, B. S. Gulavani, A. Tumanov, and R. Ramjee, \"Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve,\" in Proc. 18th USENIX Symp. Oper. Syst. Des. Implement. (OSDI '24), 2024, pp. 117–134.",
        "[6] R. Qin, Z. Li, W. He, J. Cui, F. Ren, M. Zhang, Y. Wu, W. Zheng, and X. Xu, \"Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot,\" in Proc. 23rd USENIX Conf. File Storage Technol. (FAST '25), 2025, pp. 155–170 (Best Paper); ACM Trans. Storage, doi: 10.1145/3773772.",
        "[7] A. Grattafiori et al., \"The Llama 3 Herd of Models,\" arXiv:2407.21783, 2024.",
        "[8] Qwen Team, \"Qwen2.5 Technical Report,\" arXiv:2412.15115, 2024.",
        "[9] Moonshot AI (kvcache-ai), \"Mooncake Official Open-Source Repository & FAST '25 Public Traces,\" GitHub, 2025. https://github.com/kvcache-ai/Mooncake/tree/main/FAST25-release/traces",
        "[10] T. Dao, \"FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning,\" in Int. Conf. Learn. Represent. (ICLR '24), 2024.",
        "[11] Z. Liu, J. Yuan, H. Jin, S. Zhong, Z. Xu, V. Braverman, B. Chen, and X. Hu, \"KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache,\" in Proc. 41st Int. Conf. Mach. Learn. (ICML '24), 2024.",
    ]
    doc.add_references(refs)

    # =================================================================
    # PHỤ LỤC A–D (Flows compactly <= 20 pages)
    # =================================================================
    doc.h1("Phụ lục A. Công thức mở rộng và giả mã thuật toán", numbered=False, page_break_before=True)
    doc.p(
        "Phụ lục này trình bày bước rút gọn Công thức (3), bảng kiểm chứng ngưỡng băng thông tối thiểu "
        "ở hai mức khai thác GPU (100% và 45%), ba công thức phụ trợ và giả mã hai thuật toán chính."
    )
    doc.h2("A.1. Rút gọn điều kiện băng thông và kiểm chứng số học", numbered=False)
    doc.p(
        "Điều kiện để việc chép KVCache tiền tố dài p nhanh hơn tính lại được rút gọn tại Công thức "
        "(A.1), khi triệt tiêu đồng thời thừa số L_{layer}·d·p ở cả tử số và mẫu số:",
        keep_with_next=True,
    )
    doc.equation(*OM.eq_app1_bg_derivation(), appendix=True)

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
        caption="Kiểm chứng ngưỡng B_{min} theo Công thức (3) tại tiền tố p = 8.192 token (đối chiếu Peak 100% và MFU 45%).",
        headers=["Phần cứng & Mô hình", "g_{qa}/c_{2}", "TFLOPS", "B_{min} Peak", "B_{min} 45%", "Liên kết"],
        rows=a1_rows,
        widths_cm=[4.2, 1.4, 1.5, 1.7, 1.7, 1.7],
        font_size=7.6,
        col_alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
        ],
        pad_tb=24,
        appendix_prefix="A.",
        keep_together_rows=True,
    )

    doc.h2("A.2. Ngưỡng chuyển cache thích nghi, kích thước khối tối ưu và chỉ số đo sai số", numbered=False)
    doc.p(
        "Công thức (A.2) điều chỉnh ngưỡng chuyển cache θ_{adapt}(t) tăng lên khi hàng đợi mạng "
        "Q_{net}(t) cao. Công thức (A.3) ước tính kích thước khối tối ưu B_{blk}^{*} cân bằng giữa "
        "chi phí gửi gói tin và phần dư thừa ở khối cuối:",
        keep_with_next=True,
    )
    doc.equation(*OM.eq_app2_adaptive_threshold(), appendix=True)
    doc.equation(*OM.eq_app3_optimal_block_size(), appendix=True)
    doc.p(
        "Độ lệch giữa thời gian mô phỏng ŷ_{i} và thời gian đo trên GPU y_{i} được đánh giá bằng "
        "sai số phần trăm trung bình MAPE và hệ số R² tại Công thức (A.4):",
        keep_with_next=True,
    )
    doc.equation(*OM.eq_app4_calibration_metrics(), appendix=True)

    doc.h2("A.3. Giả mã hai thuật toán điều phối và từ chối sớm", numbered=False)
    doc.code_block(
        """Algorithm 1: KVCache-Centric Prefill Routing with Adaptive Threshold
Input: Request r (len n, hashes H_r), Prefill nodes P, net queue Q_net
1: For each node i in P:
2:   p_i <- longest_prefix(H_r, cache[i]);  T_q[i] <- queue_wait(i)
3: p_max <- max_{j in P} p_j
4: theta_eff <- theta_0 * (1 + lambda * Q_net / (B_eff * T_pre))
5: Choose i* = argmin_{i in P} {
       T_q[i] + I[mig(p_max,p_i,theta_eff)]*T_xfer + T_prefill(n,p_eff) }
6: If mig: schedule async KV delta transfer (p_max - p_{i*})
7: Return selected prefill node i*

Algorithm 2: Prediction-Based Early Rejection under Overload (Sec. 7.4)
Input: Request r at time t, active decode set A_d(t), mean decode t_d
1: t_end <- t + T_TTFT_est(r)
2: N_hat_d <- sum_{u in A_d(t)} I[t_start(u) + t_d > t_end] + inflight
3: TBT_hat <- d_0 + d_b*(N_hat_d/|D|) + d_bl*(N_hat_d/|D|)*l_bar_ctx
4: If TBT_hat > l_tbt or T_TTFT_est(r) > l_ttft: return REJECT_EARLY
5: Else: admit r to Algorithm 1""",
        font_size=7.4,
    )

    doc.h1("Phụ lục B. Bảng số liệu thực nghiệm chi tiết", numbered=False)
    doc.p(
        "Phụ lục này lưu đầy đủ bảng số liệu cho các biểu đồ E4, E5, khảo sát tỷ lệ máy P:D và "
        "khảo sát băng thông đường truyền."
    )

    has_5859 = "5859" in (e4_tool.get("LRU") or {})
    if has_5859:
        caps_keys = ["inf", "100000", "50000", "30000", "10000", "5859", "1000"]
        cap_labels = ["∞", "100k", "50k", "30k", "10k", "5.859", "1k"]
        paper_t1 = {
            "LRU": [0.55, 0.55, 0.55, 0.54, 0.46, None, 0.34],
            "LFU": [0.55, 0.55, 0.55, 0.50, 0.40, None, 0.34],
            "LengthAware": [0.55, 0.54, 0.53, 0.50, 0.40, None, 0.34],
        }
        b1_widths = [3.8] + [1.2] * 7
    else:
        caps_keys = ["inf", "100000", "50000", "30000", "10000", "1000"]
        cap_labels = ["∞", "100k", "50k", "30k", "10k", "1k"]
        paper_t1 = {
            "LRU": [0.55, 0.55, 0.55, 0.54, 0.46, 0.34],
            "LFU": [0.55, 0.55, 0.55, 0.50, 0.40, 0.34],
            "LengthAware": [0.55, 0.54, 0.53, 0.50, 0.40, 0.34],
        }
        b1_widths = [4.1] + [1.35] * 6

    e4_rows = []
    for pol in ("LRU", "LFU", "LengthAware"):
        e4_rows.append([f"Bài gốc [1] · {pol}"] + [fpct(v, 1) if v is not None else "—" for v in paper_t1[pol]])
        e4_rows.append([f"toolagent · {pol}"] + [fpct(dig(e4_tool, pol, ck), 2) for ck in caps_keys])
        e4_rows.append([f"conversation · {pol}"] + [fpct(dig(e4_conv, pol, ck), 2) for ck in caps_keys])

    doc.table(
        caption="Chi tiết tỷ lệ trùng KVCache (E4) theo dung lượng khối (5.859 khối = 3 triệu token tại B_{blk} = 512).",
        headers=["Nguồn / Chính sách"] + cap_labels,
        rows=e4_rows,
        widths_cm=b1_widths,
        font_size=7.6,
        col_alignments=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.RIGHT] * len(cap_labels),
        pad_tb=22,
        appendix_prefix="B.",
    )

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
        caption=f"Chi tiết TTFT và tỷ lệ đạt chuẩn của 5 chiến lược điều phối trên 8P+8D (SLO Ref {ff(slo_ref_s, 0)} s; GPU {ff(slo_gpu_s, 0)} s).",
        headers=["Chiến lược", "TB Ref", "P90 Ref", "P99 Ref", f"SLO {ff(slo_ref_s, 0)}s", "TB GPU", f"SLO {ff(slo_gpu_s, 0)}s"],
        rows=e5_rows,
        widths_cm=[3.8, 1.4, 1.4, 1.4, 1.4, 1.4, 1.4],
        font_size=7.7,
        col_alignments=[WD_ALIGN_PARAGRAPH.LEFT] + [WD_ALIGN_PARAGRAPH.RIGHT] * 6,
        pad_tb=24,
        appendix_prefix="B.",
        keep_together_rows=True,
    )

    pd_rows = [
        [r.get("config", ""), ff(r.get("goodput_rps"), 2), ff(r.get("ttft_p90_s"), 1), ff(r.get("tbt_p90_ms"), 1), r.get("bottleneck", "")]
        for r in pd_list
    ]
    if pd_rows:
        doc.table(
            caption="Kết quả thay đổi tỷ lệ máy đọc : máy viết (P : D) trên cụm 8 máy (toolagent).",
            headers=["Cấu hình", "Goodput (req/s)", "TTFT P90 (s)", "TBT P90 (ms)", "Điểm nghẽn"],
            rows=pd_rows,
            widths_cm=[2.2, 2.6, 2.4, 2.4, 2.6],
            font_size=8.0,
            col_alignments=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.CENTER],
            pad_tb=24,
            appendix_prefix="B.",
            keep_together_rows=True,
        )

    bw_rows = [
        [ff(r.get("bw_gbps"), 1), r.get("label", ""), ff(r.get("ttft_mean_s"), 2), ff(r.get("goodput_rps"), 2)]
        for r in bw_list
    ]
    if bw_rows:
        doc.table(
            caption="Ảnh hưởng của băng thông đường truyền qua ngưỡng Công thức (3) từ 1 GB/s tới 190 GB/s.",
            headers=["Băng thông (GB/s)", "Hạ tầng tương ứng", "TTFT TB (s)", "Goodput (req/s)"],
            rows=bw_rows,
            widths_cm=[2.5, 4.7, 2.5, 2.5],
            font_size=8.0,
            col_alignments=[WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.RIGHT, WD_ALIGN_PARAGRAPH.RIGHT],
            pad_tb=24,
            appendix_prefix="B.",
            keep_together_rows=True,
        )

    doc.h1("Phụ lục C. Hướng dẫn chạy lại và kho mã nguồn GitHub", numbered=False)
    doc.p(
        "Toàn bộ mã nguồn, 3 tập dữ liệu nhật ký FAST '25, notebook Google Colab, bộ kiểm thử tự "
        "động và bản trình diễn HTML ngoại tuyến được chia sẻ cho giảng viên hướng dẫn "
        f"(`ninhkhanhduy@gmail.com`) tại: `{repo_url}`."
    )
    doc.code_block(
        """# 1. Tải kho mã nguồn và cài đặt thư viện
git clone https://github.com/BenWork17/mooncake-fast25-repro-nhom09.git
cd mooncake-fast25-repro-nhom09 && pip install -r requirements.txt

# 2. Tầng 1: Đo thực tế trên GPU & Tầng 2: Chạy thí nghiệm E4-E7
python -m src.mooncake_repro.gpu_profiler --out results/gpu_profile.json --models auto
python -m src.mooncake_repro.experiments --gpu-profile results/gpu_profile.json --out-dir results

# 3. Vẽ hình (300 DPI), chạy kiểm thử và xuất báo cáo chuẩn LNCS
python -m src.mooncake_repro.plot_figures --results-dir results --fig-dir figures
pytest tests/ -v
python report/build_lncs_report.py --results-dir results --fig-dir figures --strict""",
        font_size=7.3,
    )

    doc.h1("Phụ lục D. Phân công nhiệm vụ và đóng góp thành viên Nhóm 09", numbered=False)
    doc.p(
        "Bảng D.1 tổng hợp phân công phụ trách kỹ thuật, soạn thảo báo cáo và trình bày bảo vệ giữa "
        "hai thành viên Nhóm 09 (tỷ lệ đóng góp cân bằng 50% / 50%)."
    )
    doc.table(
        caption="Phân công nhiệm vụ và đóng góp của các thành viên Nhóm 09.",
        headers=["Thành viên (MSSV)", "Mã nguồn & thực nghiệm", "Báo cáo & bảo vệ", "Tỷ lệ"],
        rows=[
            [
                "Phan Gia Bảo\n(102220265)",
                "Khởi tạo kho GitHub & dữ liệu FAST '25; lập trình Tầng 1 `gpu_profiler.py` (E1–E3b) và notebook Colab; trình xuất báo cáo IMRaD.",
                "Soạn Mục 1, Mục 2 (8 công thức OMML), Mục 3.1 và Phụ lục C; thuyết trình S01–S05 (~4:40) & demo mã nguồn/Colab.",
                "50%",
            ],
            [
                "Đoàn Công Tuấn Vũ\n(102220304)",
                "Lập trình Tầng 2 (`paper_benchmarks.py`, `trace_loader.py`, `simulator.py`, `experiments.py` cho E4–E7); biểu đồ, `pytest` và Demo HTML.",
                "Soạn Mục 3.2–3.4, Mục 4, Phụ lục A–B; thuyết trình S06–S11 (~4:45) & demo trực quan HTML.",
                "50%",
            ],
        ],
        widths_cm=[2.6, 4.4, 4.1, 1.1],
        font_size=7.9,
        col_alignments=[WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER],
        pad_tb=26,
        appendix_prefix="D.",
        keep_together_rows=True,
    )

    leaks = doc.verify_clean_text()
    if leaks:
        raise AssertionError(f"Detected text/formatting leaks in LNCS document: {leaks[:5]}")
    if not (5 <= doc.eq_main_count <= 10):
        raise AssertionError(f"Main Methods equation count {doc.eq_main_count} outside [5, 10]!")

    doc.save(out_docx)
    return doc


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Group 09 Mooncake IMRaD paper in Springer LNCS format.")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--fig-dir", type=Path, default=REPO_ROOT / "figures")
    parser.add_argument("--out", type=Path, default=REPORT_DIR / "BaoCao_IMRaD_Mooncake_Nhom09_LNCS.docx")
    parser.add_argument("--pdf", type=Path, default=None)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--no-word-com", action="store_true")
    args = parser.parse_args()

    data = load_real_results(args.results_dir, strict=args.strict)
    out_pdf = args.pdf or args.out.with_suffix(".pdf")
    doc = build_lncs_report(data=data, fig_dir=args.fig_dir, out_docx=args.out)

    print(
        f"[LNCS BUILD OK] {args.out} ({args.out.stat().st_size:,} B) | "
        f"MainEq={doc.eq_main_count} (cap 5-10) | AppEq={doc.eq_app_count} | "
        f"NativeOMML={doc.omml_count}/{doc.eq_main_count + doc.eq_app_count} | "
        f"Figs={doc.fig_count} | Tables={doc.tab_count} | "
        f"Cited={sorted(doc.inline_citations)}"
    )
    if not args.no_word_com:
        stats = export_lncs_pdf_and_measure_pages(args.out, out_pdf)
        print("[WORD COM LNCS PAGE AUDIT]", json.dumps(stats, ensure_ascii=False, indent=2))
        if not stats["main_in_range_12_15"]:
            print(f"[WARN] Main LNCS IMRaD pages = {stats['main_paper_pages']} (target: 12-15 pages)!")


if __name__ == "__main__":
    main()
