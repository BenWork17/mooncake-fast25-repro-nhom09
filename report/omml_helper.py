"""Native MathML -> Word OMML (m:oMath) equation helper for IMRaD report.

Ported and hardened from BaiBaoNC/mooncake_build/omml_local.py.
Uses Microsoft Office's MML2OMML.XSL when available to emit native Word Office
Math Markup Language (<m:oMath>) equations; falls back cleanly to Cambria Math
Unicode runs if run on an environment without Office installed.

Disjoint Symbol Convention (Defense Critique A-C5 & S-C6):
  - L_layer : number of Transformer layers (distinct from context length l_ctx)
  - B_blk   : KVCache block size in tokens (distinct from link bandwidth B_link)
  - B_link  : interconnect bandwidth in GB/s
  - c_1,c_2 : prefill attention & FFN FLOP coefficients (distinct from batch b)
  - b       : active decode batch size
  - A_d     : active decode request set (unified across Eq. 6 & Eq. 7)
  - l_ctx   : mean context length of active decode batch (l_bar_ctx)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor
from lxml import etree

XSL_CANDIDATES = [
    Path(r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL"),
    Path(r"C:\Program Files (x86)\Microsoft Office\root\Office16\MML2OMML.XSL"),
    Path(r"C:\Program Files\Microsoft Office\Office16\MML2OMML.XSL"),
    Path(r"C:\Program Files\Microsoft Office\Office15\MML2OMML.XSL"),
]

_TRANSFORM: Optional[etree.XSLT] = None
_XSL_PATH_USED: Optional[Path] = None
for _cand in XSL_CANDIDATES:
    if _cand.exists():
        _TRANSFORM = etree.XSLT(etree.parse(str(_cand)))
        _XSL_PATH_USED = _cand
        break

_ESC = {"&": "&amp;", "<": "&lt;", ">": "&gt;"}


def omml_available() -> bool:
    return _TRANSFORM is not None


def xsl_path_used() -> Optional[Path]:
    return _XSL_PATH_USED


def esc(text: str) -> str:
    for k, v in _ESC.items():
        text = text.replace(k, v)
    return text


def omml_from_mathml(mathml: str) -> etree._Element:
    if _TRANSFORM is None:
        raise RuntimeError("MML2OMML.XSL not found on this machine.")
    result = _TRANSFORM(etree.fromstring(mathml.encode("utf-8")))
    root = result.getroot()
    if etree.QName(root).localname == "oMathPara":
        found = root.findall(".//" + qn("m:oMath"))
        if found:
            return found[0]
    return root


# ---------------------------------------------------------------------
# MathML building primitives
# ---------------------------------------------------------------------
def mi(t: str) -> str:
    return f"<mi>{esc(t)}</mi>"


def mu(t: str) -> str:
    return f'<mi mathvariant="normal">{esc(t)}</mi>'


def mo(t: str) -> str:
    return f"<mo>{esc(t)}</mo>"


def mn(t: str) -> str:
    return f"<mn>{esc(t)}</mn>"


def mt(t: str) -> str:
    return f"<mtext>{esc(t)}</mtext>"


def mrow(*parts: str) -> str:
    return "<mrow>" + "".join(parts) + "</mrow>"


def msub(base: str, sub: str) -> str:
    return f"<msub>{base}{sub}</msub>"


def msup(base: str, sup: str) -> str:
    return f"<msup>{base}{sup}</msup>"


def msubsup(base: str, sub: str, sup: str) -> str:
    return f"<msubsup>{base}{sub}{sup}</msubsup>"


def munderover(base: str, lo: str, hi: str) -> str:
    return f"<munderover>{base}{lo}{hi}</munderover>"


def mfrac(num: str, den: str) -> str:
    return f"<mfrac>{num}{den}</mfrac>"


def msqrt(inner: str) -> str:
    return f"<msqrt>{inner}</msqrt>"


def mhat(base: str) -> str:
    return f'<mover accent="true">{base}<mo>\u02c6</mo></mover>'


def mbar(base: str) -> str:
    return f'<mover accent="true">{base}<mo>\u00af</mo></mover>'


def msum(lo: str, hi: str, body: str) -> str:
    return f"<mrow>{munderover(mo('\u2211'), lo, hi)}{body}</mrow>"


def munder_sum(lo: str, body: str) -> str:
    return f"<mrow><munder>{mo('\u2211')}{lo}</munder>{body}</mrow>"


def mfence(beg: str, body: str, end: str) -> str:
    return f"<mrow><mo>{esc(beg)}</mo>{body}<mo>{esc(end)}</mo></mrow>"


def display(*parts: str) -> str:
    return (
        '<math xmlns="http://www.w3.org/1998/Math/MathML" display="block">'
        + "".join(parts)
        + "</math>"
    )


def inline(*parts: str) -> str:
    return (
        '<math xmlns="http://www.w3.org/1998/Math/MathML">'
        + "".join(parts)
        + "</math>"
    )


# ---------------------------------------------------------------------
# Core 8 Equations for IMRaD Section 2 (Methods) — Mooncake (FAST '25)
# Strictly within professor's 5-10 equation cap in Methods.
# ---------------------------------------------------------------------
def eq1_kvcache_footprint() -> tuple[str, str]:
    """Eq (1): KVCache token and block memory footprint (disjoint L_layer, B_blk)."""
    mml = display(
        msub(mi("S"), mt("tok")),
        mo("="),
        mn("2"),
        msub(mi("L"), mt("layer")),
        mo("\u00b7"),
        mfrac(mi("d"), msub(mi("g"), mt("qa"))),
        mo("\u00b7"),
        mi("s"),
        mo(","),
        mt("\u2003"),
        msub(mi("S"), mt("blk")),
        mo("="),
        msub(mi("B"), mt("blk")),
        mo("\u00b7"),
        msub(mi("S"), mt("tok")),
    )
    fallback = "S_tok = 2 L_layer · (d / g_qa) · s,   S_blk = B_blk · S_tok"
    return mml, fallback


def eq2_prefill_compute_and_latency() -> tuple[str, str]:
    """Eq (2): Prefill FLOPs (c_1, c_2) and GPU-calibrated quadratic latency model."""
    mml = display(
        mi("F"),
        mfence("(", mi("n"), ")"),
        mo("="),
        msub(mi("L"), mt("layer")),
        mfence(
            "(",
            mrow(
                msub(mi("c"), mn("1")),
                msup(mi("n"), mn("2")),
                mi("d"),
                mo("+"),
                msub(mi("c"), mn("2")),
                mi("n"),
                msup(mi("d"), mn("2")),
            ),
            ")",
        ),
        mo(","),
        mt("\u2003"),
        msub(mi("T"), mt("prefill")),
        mfence("(", mrow(mi("n"), mo(","), mi("p")), ")"),
        mo("="),
        mi("\u03b1"),
        mfence("(", mrow(msup(mi("n"), mn("2")), mo("\u2212"), msup(mi("p"), mn("2"))), ")"),
        mo("+"),
        mi("\u03b2"),
        mfence("(", mrow(mi("n"), mo("\u2212"), mi("p")), ")"),
        mo("+"),
        mi("\u03b3"),
    )
    fallback = "F(n) = L_layer(c_1 n^2 d + c_2 n d^2),   T_prefill(n, p) = α(n^2 - p^2) + β(n - p) + γ"
    return mml, fallback


def eq3_bandwidth_compute_condition() -> tuple[str, str]:
    """Eq (3): Corrected FAST '25 Bandwidth-to-Compute reuse condition (B_link/G)."""
    mml = display(
        mfrac(msub(mi("B"), mt("link")), mi("G")),
        mo(">"),
        mfrac(
            mrow(msub(mi("S"), mt("KV")), mfence("(", mi("p"), ")")),
            mrow(mi("F"), mfence("(", mi("p"), ")")),
        ),
        mo("="),
        mfrac(
            mrow(mn("2"), mi("s")),
            mrow(
                msub(mi("g"), mt("qa")),
                mfence("(", mrow(msub(mi("c"), mn("1")), mi("p"), mo("+"), msub(mi("c"), mn("2")), mi("d")), ")"),
            ),
        ),
    )
    fallback = "B_link / G > S_KV(p) / F(p) = 2s / [g_qa (c_1 p + c_2 d)]"
    return mml, fallback


def eq4_layerwise_overlap() -> tuple[str, str]:
    """Eq (4): Serialized vs. Layer-wise overlap with Amdahl final-layer drain T_xfer/L_layer."""
    mml = display(
        msub(mi("T"), mt("serial")),
        mo("="),
        msub(mi("T"), mt("prefill")),
        mo("+"),
        msub(mi("T"), mt("xfer")),
        mo(","),
        mt("\u2002"),
        msub(mi("T"), mt("layer")),
        mo("="),
        mu("max"),
        mfence("(", mrow(msub(mi("T"), mt("prefill")), mo(","), msub(mi("T"), mt("xfer"))), ")"),
        mo("+"),
        mfrac(msub(mi("T"), mt("xfer")), msub(mi("L"), mt("layer"))),
        mo("+"),
        msub(mi("\u03b5"), mt("pipe")),
    )
    fallback = "T_serial = T_prefill + T_xfer,   T_layer = max(T_prefill, T_xfer) + T_xfer/L_layer + ε_pipe"
    return mml, fallback


def eq5_kvcache_centric_ttft_migration() -> tuple[str, str]:
    """Eq (5): KVCache-centric TTFT model and guarded migration criterion max(p_i, 1)."""
    mml = display(
        msub(mi("T"), mt("TTFT")),
        mfence("(", mi("i"), ")"),
        mo("="),
        msub(mi("T"), mt("queue")),
        mfence("(", mi("i"), ")"),
        mo("+"),
        msub(mu("\U0001d540"), mt("mig")),
        mo("\u00b7"),
        msub(mi("T"), mt("xfer")),
        mfence("(", mi("i"), ")"),
        mo("+"),
        msub(mi("T"), mt("prefill")),
        mfence("(", mrow(mi("n"), mo(","), msub(mi("p"), mt("eff"))), ")"),
        mo(","),
        mt("\u2002"),
        mfrac(
            msub(mi("p"), mt("max")),
            mrow(mu("max"), mfence("(", mrow(msub(mi("p"), mi("i")), mo(","), mn("1")), ")")),
        ),
        mo(">"),
        mi("\u03b8"),
    )
    fallback = "T_TTFT(i) = T_queue(i) + I_mig · T_xfer(i) + T_prefill(n, p_eff),   p_max / max(p_i, 1) > θ"
    return mml, fallback


def eq6_decode_tbt_vram() -> tuple[str, str]:
    """Eq (6): Decode TBT empirical model and VRAM constraint (unified A_d, l_bar_ctx)."""
    l_bar_ctx = msub(mbar(mi("l")), mt("ctx"))
    mml = display(
        msub(mi("T"), mt("TBT")),
        mfence("(", mrow(mi("b"), mo(","), l_bar_ctx), ")"),
        mo("="),
        msub(mi("d"), mn("0")),
        mo("+"),
        msub(mi("d"), mi("b")),
        mi("b"),
        mo("+"),
        msub(mi("d"), mt("bl")),
        mi("b"),
        l_bar_ctx,
        mo("\u2264"),
        msub(mi("l"), mt("tbt")),
        mo(","),
        mt("\u2002"),
        munder_sum(
            mrow(mi("r"), mo("\u2208"), msub(mi("A"), mi("d"))),
            mrow(msub(mi("S"), mt("KV")), mfence("(", mi("r"), ")")),
        ),
        mo("\u2264"),
        msub(mi("M"), mt("VRAM")),
    )
    fallback = "T_TBT(b, l_bar_ctx) = d_0 + d_b·b + d_bl·b·l_bar_ctx <= l_tbt,   sum_{r in A_d} S_KV(r) <= M_VRAM"
    return mml, fallback


def eq7_predictive_early_rejection() -> tuple[str, str]:
    """Eq (7): Prediction-based Early Rejection rule (hat cleanly over T, NOT B!)."""
    t_hat_tbt = msub(mhat(mi("T")), mt("TBT"))
    mml = display(
        msub(mhat(mi("N")), mi("d")),
        mfence("(", mrow(mi("t"), mo("+"), msub(mi("T"), mi("p"))), ")"),
        mo("="),
        munder_sum(
            mrow(mi("r"), mo("\u2208"), msub(mi("A"), mi("d"))),
            mrow(
                mu("\U0001d540"),
                mfence(
                    "[",
                    mrow(
                        msub(mi("t"), mi("r")),
                        mo("+"),
                        msub(mi("t"), mi("d")),
                        mo(">"),
                        mi("t"),
                        mo("+"),
                        msub(mi("T"), mi("p")),
                    ),
                    "]",
                ),
            ),
        ),
        mo(";"),
        mt("\u2002"),
        t_hat_tbt,
        mfence("(", msub(mhat(mi("N")), mi("d")), ")"),
        mo(">"),
        msub(mi("l"), mt("tbt")),
        mo("\u21d2"),
        mt("Reject"),
    )
    fallback = "N_hat_d(t + T_p) = sum_{r in A_d} I[t_r + t_d > t + T_p];  T_hat_TBT(N_hat_d) > l_tbt => Reject"
    return mml, fallback


def eq8_goodput_and_hit_ratio() -> tuple[str, str]:
    """Eq (8): Strict Goodput (with proper set braces {...}) and Prefix Hit Ratio."""
    set_inner = mrow(
        mi("r"),
        mo("\u2208"),
        msub(mi("R"), mt("done")),
        mo(":"),
        msub(mt("TTFT"), mi("r")),
        mo("\u2264"),
        msub(mi("l"), mt("ttft")),
        mo("\u2227"),
        msub(mt("TBT"), mi("r")),
        mo("\u2264"),
        msub(mi("l"), mt("tbt")),
    )
    mml = display(
        mt("Goodput"),
        mo("="),
        mfrac(
            mfence("|", mfence("{", set_inner, "}"), "|"),
            msub(mi("T"), mt("win")),
        ),
        mo(","),
        mt("\u2002"),
        mi("H"),
        mfence("(", mi("C"), ")"),
        mo("="),
        mfrac(
            munder_sum(mi("r"), mrow(msub(mi("p"), mi("r")), mfence("(", mi("C"), ")"))),
            munder_sum(mi("r"), msub(mi("n"), mi("r"))),
        ),
    )
    fallback = "Goodput = |{r in R_done : TTFT_r <= l_ttft and TBT_r <= l_tbt}| / T_win,   H(C) = sum_r p_r(C) / sum_r n_r"
    return mml, fallback


# ---------------------------------------------------------------------
# Appendix Overflow Equations (kept OUT of Methods to obey 5-10 cap)
# ---------------------------------------------------------------------
def eq_app1_bg_derivation() -> tuple[str, str]:
    """Eq (A.1): Full algebraic derivation of Eq. (3) reuse condition (compact single line)."""
    mml = display(
        mfrac(
            mrow(mn("2"), msub(mi("L"), mt("layer")), mi("d"), mi("s"), mi("p")),
            mrow(msub(mi("g"), mt("qa")), msub(mi("B"), mt("link"))),
        ),
        mo("<"),
        mfrac(
            mrow(
                msub(mi("L"), mt("layer")),
                mi("p"),
                mi("d"),
                mfence("(", mrow(msub(mi("c"), mn("1")), mi("p"), mo("+"), msub(mi("c"), mn("2")), mi("d")), ")"),
            ),
            mi("G"),
        ),
        mo("\u21d4"),
        mfrac(msub(mi("B"), mt("link")), mi("G")),
        mo(">"),
        mfrac(
            mrow(mn("2"), mi("s")),
            mrow(
                msub(mi("g"), mt("qa")),
                mfence("(", mrow(msub(mi("c"), mn("1")), mi("p"), mo("+"), msub(mi("c"), mn("2")), mi("d")), ")"),
            ),
        ),
    )
    fallback = "2 L_layer d s p / (g_qa B_link) < L_layer p d (c_1 p + c_2 d) / G  <=>  B_link/G > 2s / [g_qa (c_1 p + c_2 d)]"
    return mml, fallback


def eq_app2_adaptive_threshold() -> tuple[str, str]:
    """Eq (A.2): Congestion-aware adaptive migration threshold (Proposal C)."""
    mml = display(
        msub(mi("\u03b8"), mt("adapt")),
        mfence("(", mi("t"), ")"),
        mo("="),
        msub(mi("\u03b8"), mn("0")),
        mo("\u00b7"),
        mfence(
            "(",
            mrow(
                mn("1"),
                mo("+"),
                mi("\u03bb"),
                mo("\u00b7"),
                mfrac(
                    mrow(msub(mi("Q"), mt("net")), mfence("(", mi("t"), ")")),
                    mrow(msub(mi("B"), mt("eff")), mo("\u00b7"), msub(mi("T"), mt("prefill"))),
                ),
            ),
            ")",
        ),
    )
    fallback = "θ_adapt(t) = θ_0 · (1 + λ · Q_net(t) / (B_eff · T_prefill))"
    return mml, fallback


def eq_app3_optimal_block_size() -> tuple[str, str]:
    """Eq (A.3): Analytical optimal KVCache block size B_blk*."""
    mml = display(
        msubsup(mi("B"), mt("blk"), mo("*")),
        mo("="),
        msqrt(
            mfrac(
                mrow(mn("2"), msub(mi("n"), mt("req")), msub(mi("t"), mt("msg"))),
                mi("\u03c4"),
            )
        ),
    )
    fallback = "B_blk* = sqrt(2 n_req t_msg / τ)"
    return mml, fallback


def eq_app4_calibration_metrics() -> tuple[str, str]:
    """Eq (A.4): Simulator calibration MAPE and R^2 (using sample mean y_bar)."""
    mml = display(
        mt("MAPE"),
        mo("="),
        mfrac(mn("100%"), mi("N")),
        msum(
            mrow(mi("i"), mo("="), mn("1")),
            mi("N"),
            mfrac(
                mfence("|", mrow(msub(mi("y"), mi("i")), mo("\u2212"), msub(mhat(mi("y")), mi("i"))), "|"),
                msub(mi("y"), mi("i")),
            ),
        ),
        mo(","),
        mt("\u2003"),
        msup(mi("R"), mn("2")),
        mo("="),
        mn("1"),
        mo("\u2212"),
        mfrac(
            munder_sum(mi("i"), msup(mfence("(", mrow(msub(mi("y"), mi("i")), mo("\u2212"), msub(mhat(mi("y")), mi("i"))), ")"), mn("2"))),
            munder_sum(mi("i"), msup(mfence("(", mrow(msub(mi("y"), mi("i")), mo("\u2212"), mbar(mi("y"))), ")"), mn("2"))),
        ),
    )
    fallback = "MAPE = (100%/N) sum |y_i - y_hat_i|/y_i,   R^2 = 1 - sum(y_i - y_hat_i)^2 / sum(y_i - y_bar)^2"
    return mml, fallback


# ---------------------------------------------------------------------
# Word Equation Table Renderer (borderless 2-col table, right-aligned num)
# ---------------------------------------------------------------------
def _set_table_no_borders(table) -> None:
    tblPr = table._tbl.tblPr
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    xml = (
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="none"/><w:left w:val="none"/>'
        '<w:bottom w:val="none"/><w:right w:val="none"/>'
        '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(parse_xml(xml))


def _set_fixed_widths(table, widths_cm: list[float]) -> None:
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
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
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


def insert_equation_table(
    doc,
    mathml: str,
    eq_label: str,
    fallback_text: str = "",
    usable_width_cm: float = 15.5,
) -> bool:
    """Insert a centered native OMML equation with right-aligned label `(eq_label)`."""
    num_w = 1.6
    eq_w = round(usable_width_cm - num_w, 2)
    tbl = doc.add_table(rows=1, cols=2)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_no_borders(tbl)
    _set_fixed_widths(tbl, [eq_w, num_w])

    c_eq, c_num = tbl.rows[0].cells
    c_eq.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    c_num.vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    p_eq = c_eq.paragraphs[0]
    p_eq.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_eq.paragraph_format.first_line_indent = Cm(0)
    p_eq.paragraph_format.space_before = Pt(2)
    p_eq.paragraph_format.space_after = Pt(2)
    p_eq.paragraph_format.line_spacing = 1.12

    used_omml = False
    if omml_available():
        omath_el = omml_from_mathml(mathml)
        p_eq._p.append(omath_el)
        used_omml = True
    else:
        r = p_eq.add_run(fallback_text or mathml)
        r.font.name = "Cambria Math"
        r.font.size = Pt(11.5)
        r.font.color.rgb = RGBColor(0x00, 0x00, 0x00)

    p_num = c_num.paragraphs[0]
    p_num.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p_num.paragraph_format.first_line_indent = Cm(0)
    p_num.paragraph_format.space_before = Pt(2)
    p_num.paragraph_format.space_after = Pt(2)
    p_num.paragraph_format.line_spacing = 1.12
    rn = p_num.add_run(f"({eq_label})")
    rn.font.name = "Times New Roman"
    rn.font.size = Pt(12.0)
    rn.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    rPr = rn._r.get_or_add_rPr()
    rf = OxmlElement("w:rFonts")
    for attr in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(attr), "Times New Roman")
    rPr.insert(0, rf)

    return used_omml
