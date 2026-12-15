from __future__ import annotations

import base64
import html
import io
import os
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import latex2mathml.converter
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt
from lxml import etree

from stem_pipeline.models import AssetType, QuestionRetrievalResponse
from stem_pipeline.storage.object_store import LocalObjectStore, ObjectStore

OMML_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
MML_NS = "http://www.w3.org/1998/Math/MathML"
NS_MAP = {"m": OMML_NS, "w": W_NS}


def _m(tag: str) -> str:
    return f"{{{OMML_NS}}}{tag}"


def _w(tag: str) -> str:
    return f"{{{W_NS}}}{tag}"


def _omml_run(text: str) -> etree._Element:
    r = etree.Element(_m("r"), nsmap=NS_MAP)
    rpr = etree.SubElement(r, _w("rPr"))
    rfonts = etree.SubElement(rpr, _w("rFonts"))
    rfonts.set(_w("ascii"), "Cambria Math")
    rfonts.set(_w("hAnsi"), "Cambria Math")
    t = etree.SubElement(r, _m("t"))
    t.text = text
    return r


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _convert_mml_children(mml_node: etree._Element, target: etree._Element) -> None:
    for child in mml_node:
        converted = _mml_node_to_omml(child)
        for item in converted:
            target.append(item)


def _mml_node_to_omml(node: etree._Element) -> list[etree._Element]:
    name = _local_name(node.tag)
    children = list(node)

    if name in {"math", "mrow", "mstyle", "mpadded", "mphantom", "semantics"}:
        out: list[etree._Element] = []
        for child in children:
            out.extend(_mml_node_to_omml(child))
        return out

    if name in {"mi", "mn", "mo", "mtext", "ms"}:
        txt = "".join(node.itertext())
        return [_omml_run(txt)] if txt else []

    if name == "mfrac" and len(children) >= 2:
        f_el = etree.Element(_m("f"), nsmap=NS_MAP)
        num = etree.SubElement(f_el, _m("num"))
        den = etree.SubElement(f_el, _m("den"))
        for el in _mml_node_to_omml(children[0]):
            num.append(el)
        for el in _mml_node_to_omml(children[1]):
            den.append(el)
        return [f_el]

    if name == "msup" and len(children) >= 2:
        s_el = etree.Element(_m("sSup"), nsmap=NS_MAP)
        e_el = etree.SubElement(s_el, _m("e"))
        sup_el = etree.SubElement(s_el, _m("sup"))
        for el in _mml_node_to_omml(children[0]):
            e_el.append(el)
        for el in _mml_node_to_omml(children[1]):
            sup_el.append(el)
        return [s_el]

    if name == "msub" and len(children) >= 2:
        s_el = etree.Element(_m("sSub"), nsmap=NS_MAP)
        e_el = etree.SubElement(s_el, _m("e"))
        sub_el = etree.SubElement(s_el, _m("sub"))
        for el in _mml_node_to_omml(children[0]):
            e_el.append(el)
        for el in _mml_node_to_omml(children[1]):
            sub_el.append(el)
        return [s_el]

    if name == "msubsup" and len(children) >= 3:
        s_el = etree.Element(_m("sSubSup"), nsmap=NS_MAP)
        e_el = etree.SubElement(s_el, _m("e"))
        sub_el = etree.SubElement(s_el, _m("sub"))
        sup_el = etree.SubElement(s_el, _m("sup"))
        for el in _mml_node_to_omml(children[0]):
            e_el.append(el)
        for el in _mml_node_to_omml(children[1]):
            sub_el.append(el)
        for el in _mml_node_to_omml(children[2]):
            sup_el.append(el)
        return [s_el]

    if name == "msqrt":
        rad = etree.Element(_m("rad"), nsmap=NS_MAP)
        rad_pr = etree.SubElement(rad, _m("radPr"))
        deg_hide = etree.SubElement(rad_pr, _m("degHide"))
        deg_hide.set(_m("val"), "1")
        etree.SubElement(rad, _m("deg"))
        e_el = etree.SubElement(rad, _m("e"))
        _convert_mml_children(node, e_el)
        return [rad]

    if name == "mroot" and len(children) >= 2:
        rad = etree.Element(_m("rad"), nsmap=NS_MAP)
        e_el = etree.SubElement(rad, _m("e"))
        deg_el = etree.SubElement(rad, _m("deg"))
        for el in _mml_node_to_omml(children[0]):
            e_el.append(el)
        for el in _mml_node_to_omml(children[1]):
            deg_el.append(el)
        return [rad]

    if name == "mfenced":
        d_el = etree.Element(_m("d"), nsmap=NS_MAP)
        d_pr = etree.SubElement(d_el, _m("dPr"))
        beg = etree.SubElement(d_pr, _m("begChr"))
        beg.set(_m("val"), node.get("open", "("))
        end = etree.SubElement(d_pr, _m("endChr"))
        end.set(_m("val"), node.get("close", ")"))
        e_el = etree.SubElement(d_el, _m("e"))
        _convert_mml_children(node, e_el)
        return [d_el]

    out_fallback: list[etree._Element] = []
    if children:
        for child in children:
            out_fallback.extend(_mml_node_to_omml(child))
    else:
        txt = "".join(node.itertext())
        if txt:
            out_fallback.append(_omml_run(txt))
    return out_fallback


@lru_cache(maxsize=1)
def _load_mml2omml_xslt() -> etree.XSLT | None:
    """Locate Windows Office MML2OMML.XSL (or a bundled repo copy) when available."""
    candidates: list[Path] = []
    env_xsl = os.environ.get("MML2OMML_XSL_PATH")
    if env_xsl:
        candidates.append(Path(env_xsl))

    project_root = Path(__file__).resolve().parents[3]
    candidates.append(project_root / "bin" / "MML2OMML.XSL")

    for pf in (
        os.environ.get("ProgramFiles", r"C:\Program Files"),
        os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
    ):
        for rel in (
            r"Microsoft Office\root\Office16\MML2OMML.XSL",
            r"Microsoft Office\Office16\MML2OMML.XSL",
            r"Microsoft Office\Office15\MML2OMML.XSL",
        ):
            candidates.append(Path(pf) / rel)

    for path in candidates:
        if path.is_file():
            try:
                return etree.XSLT(etree.parse(str(path)))
            except Exception:
                continue
    return None


def latex_to_omml_element(expr: str, display: str = "inline") -> etree._Element | None:
    """Convert inline/display LaTeX into native Word OMML (<m:oMath>) via Office XSLT or built-in AST fallback."""
    try:
        mml_str = latex2mathml.converter.convert(expr.strip(), display=display)
        mml_root = etree.fromstring(mml_str.encode("utf-8"))
        xslt = _load_mml2omml_xslt()
        if xslt is not None:
            return xslt(mml_root).getroot()
        omath = etree.Element(_m("oMath"), nsmap=NS_MAP)
        _convert_mml_children(mml_root, omath)
        return omath
    except Exception:
        return None


INLINE_MATH_RE = re.compile(r"\$([^$\n]+?)\$")
DISPLAY_MATH_RE = re.compile(r"\$\$([\s\S]+?)\$\$")
ANY_MATH_RE = re.compile(r"\$\$([\s\S]+?)\$\$|\$([^$\n]+?)\$")
ASSET_TOKEN_RE = re.compile(r"\[\[(IMG|TBL):([^\]]+)\]\]")
OR_DIVIDER_RE = re.compile(r"^\s*OR\s*$", re.IGNORECASE)


def _safe_latex_to_mathml(expr: str, display: str) -> str:
    try:
        return latex2mathml.converter.convert(expr.strip(), display=display)
    except Exception:
        return f"<code>{html.escape(expr.strip())}</code>"


def latex_to_word_mathml_html(text: str) -> str:
    """Convert $...$ and $$...$$ LaTeX math to Word-compatible MathML while preserving UTF-8 prose."""
    parts = DISPLAY_MATH_RE.split(text)
    out: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            mml = _safe_latex_to_mathml(part, display="block")
            out.append(f'<div style="text-align:center;margin:6pt 0;">{mml}</div>')
        else:
            sub = INLINE_MATH_RE.split(part)
            for s_idx, s_part in enumerate(sub):
                if s_idx % 2 == 1:
                    out.append(_safe_latex_to_mathml(s_part, display="inline"))
                else:
                    out.append(html.escape(s_part).replace("\n", "<br/>"))
    return "".join(out)


def _asset_img_src(image_url: str, store: ObjectStore) -> str:
    if isinstance(store, LocalObjectStore):
        try:
            resolved = store._resolve_path(image_url)
            if resolved.exists():
                return resolved.as_uri()
        except Exception:
            pass
    try:
        raw = store.get_bytes(image_url)
        return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
    except Exception:
        return ""


def build_cbse_word_fragment(
    question: QuestionRetrievalResponse,
    store: ObjectStore,
    include_marks: bool = False,
    page_width_pt: float = 450.0,
) -> str:
    """Build borderless 3-column CBSE layout HTML + MathML + scaled 300 DPI images for MS Word paste."""
    assets_by_id = {str(a.asset_id): a for a in question.assets}
    rendered = latex_to_word_mathml_html(question.body_text)

    def _inject_asset(m: re.Match[str]) -> str:
        asset_id = m.group(2)
        asset = assets_by_id.get(asset_id)
        if asset is None:
            return ""
        src = _asset_img_src(asset.image_url, store)
        width_pt = round(max(72.0, min(page_width_pt, page_width_pt * float(asset.width_ratio or 0.65))), 1)
        width_px = int(round(width_pt * 96.0 / 72.0))
        align = "left" if asset.placement == "block_left" else "center"
        img_tag = (
            f'<img src="{html.escape(src)}" width="{width_px}" '
            f'style="width:{width_pt}pt;height:auto;" />'
            if src
            else ""
        )
        if asset.asset_type == AssetType.TABLE and asset.table_html and not src:
            img_tag = asset.table_html
        return f'<div style="text-align:{align};margin:6pt 0;">{img_tag}</div>'

    rendered = ASSET_TOKEN_RE.sub(_inject_asset, rendered)
    marks_html = html.escape(question.marks_text or "") if include_marks else ""
    marks_col = (
        f'<td style="width:10%;vertical-align:top;text-align:right;border:none;font-weight:bold;">{marks_html}</td>'
        if include_marks
        else ""
    )
    body_width = "82%" if include_marks else "92%"

    return (
        "<table style=\"width:100%;border-collapse:collapse;border:none;font-family:'Times New Roman',serif;font-size:11pt;\">"
        "<tr>"
        f'<td style="width:8%;vertical-align:top;border:none;font-weight:bold;">{html.escape(question.question_no)}.</td>'
        f'<td style="width:{body_width};vertical-align:top;border:none;line-height:1.35;">{rendered}</td>'
        f"{marks_col}"
        "</tr>"
        "</table>"
    )


def pack_cf_html(html_fragment: str) -> bytes:
    """Build exact UTF-8 byte-offset Windows CF_HTML header required by Microsoft Word."""
    template = (
        "Version:0.9\r\n"
        "StartHTML:{start_html:08d}\r\n"
        "EndHTML:{end_html:08d}\r\n"
        "StartFragment:{start_frag:08d}\r\n"
        "EndFragment:{end_frag:08d}\r\n"
    )
    prefix = "<html><body><!--StartFragment-->"
    suffix = "<!--EndFragment--></body></html>"
    frag_bytes = html_fragment.encode("utf-8")
    prefix_bytes = prefix.encode("utf-8")
    suffix_bytes = suffix.encode("utf-8")

    header_len = len(
        template.format(start_html=0, end_html=0, start_frag=0, end_frag=0).encode("utf-8")
    )
    start_html = header_len
    start_frag = header_len + len(prefix_bytes)
    end_frag = start_frag + len(frag_bytes)
    end_html = end_frag + len(suffix_bytes)

    header = template.format(
        start_html=start_html,
        end_html=end_html,
        start_frag=start_frag,
        end_frag=end_frag,
    ).encode("utf-8")
    return header + prefix_bytes + frag_bytes + suffix_bytes


def copy_html_to_windows_clipboard(html_fragment: str, plain_fallback: str) -> None:
    """Write CF_HTML + CF_UNICODETEXT to the Win32 clipboard with retry against Clipboard History locks."""
    import win32clipboard

    cf_html_fmt = win32clipboard.RegisterClipboardFormat("HTML Format")
    cf_html_bytes = pack_cf_html(html_fragment)

    for attempt in range(10):
        try:
            win32clipboard.OpenClipboard(0)
            try:
                win32clipboard.EmptyClipboard()
                win32clipboard.SetClipboardData(cf_html_fmt, cf_html_bytes)
                win32clipboard.SetClipboardData(win32clipboard.CF_UNICODETEXT, plain_fallback)
                return
            finally:
                win32clipboard.CloseClipboard()
        except Exception as exc:
            if attempt == 9:
                raise RuntimeError(
                    f"Windows clipboard unavailable (screen locked or held by another app): {exc}"
                ) from exc
            time.sleep(0.05 * (attempt + 1))


def _remove_table_borders(table) -> None:
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "none")
        borders.append(el)
    tbl_pr.append(borders)


def _append_text_with_omml(paragraph, text: str) -> None:
    """Append mixed English prose + native Word OMML equations into a python-docx paragraph."""
    stripped = text.strip()
    m_full_disp = DISPLAY_MATH_RE.fullmatch(stripped)
    if m_full_disp:
        omath = latex_to_omml_element(m_full_disp.group(1), display="block")
        if omath is not None:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if _local_name(omath.tag) == "oMathPara":
                paragraph._p.append(omath)
            else:
                omath_para = etree.Element(_m("oMathPara"), nsmap=NS_MAP)
                omath_para.append(omath)
                paragraph._p.append(omath_para)
            return
        paragraph.add_run(stripped)
        return

    cursor = 0
    for m in ANY_MATH_RE.finditer(text):
        if m.start() > cursor:
            paragraph.add_run(text[cursor : m.start()])
        is_display = m.group(1) is not None
        expr = m.group(1) if is_display else m.group(2)
        omath_el = latex_to_omml_element(expr, display="block" if is_display else "inline")
        if omath_el is not None:
            paragraph._p.append(omath_el)
        else:
            paragraph.add_run(f"$${expr}$$" if is_display else f"${expr}$")
        cursor = m.end()
    if cursor < len(text):
        paragraph.add_run(text[cursor:])


def _append_asset_paragraph(cell, asset, store: ObjectStore, body_width_in: float) -> None:
    try:
        img_bytes = store.get_bytes(asset.image_url)
    except Exception:
        return
    p_img = cell.add_paragraph()
    p_img.alignment = (
        WD_ALIGN_PARAGRAPH.LEFT if asset.placement == "block_left" else WD_ALIGN_PARAGRAPH.CENTER
    )
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(4)
    w_in = max(1.0, min(body_width_in, float(asset.width_ratio or 0.65) * body_width_in))
    p_img.add_run().add_picture(io.BytesIO(img_bytes), width=Inches(w_in))


def export_questions_to_docx(
    questions: Iterable[QuestionRetrievalResponse],
    store: ObjectStore,
    title: str = "STEM Question Bank Export",
    include_marks: bool = False,
) -> bytes:
    """Compile selected questions into a paper-exact borderless CBSE .docx with native OMML math and 300 DPI PNGs."""
    doc = Document()
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Times New Roman"
    normal_style.font.size = Pt(11)

    if title:
        doc.add_heading(title, level=1)

    body_width_in = 5.3 if include_marks else 5.9

    for q in questions:
        assets_by_id = {str(a.asset_id): a for a in q.assets}
        cols = 3 if include_marks else 2
        tbl = doc.add_table(rows=1, cols=cols)
        tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
        tbl.autofit = False
        _remove_table_borders(tbl)

        row = tbl.rows[0]
        row.cells[0].width = Inches(0.55)
        row.cells[1].width = Inches(body_width_in)
        if include_marks:
            row.cells[2].width = Inches(0.65)

        p_qno = row.cells[0].paragraphs[0]
        r_qno = p_qno.add_run(f"Q.{q.question_no}.")
        r_qno.bold = True

        if include_marks and q.marks_text:
            p_marks = row.cells[2].paragraphs[0]
            p_marks.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            r_marks = p_marks.add_run(q.marks_text)
            r_marks.bold = True

        body_cell = row.cells[1]
        first_para_used = False

        def _next_para():
            nonlocal first_para_used
            if not first_para_used:
                first_para_used = True
                return body_cell.paragraphs[0]
            return body_cell.add_paragraph()

        # Stream lines + inline/standalone [[IMG/TBL:id]] tokens without ever dropping inline assets
        for raw_line in q.body_text.splitlines():
            if not raw_line.strip():
                continue
            if OR_DIVIDER_RE.match(raw_line):
                p_or = _next_para()
                p_or.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r_or = p_or.add_run("OR")
                r_or.bold = True
                continue

            cursor = 0
            for m in ASSET_TOKEN_RE.finditer(raw_line):
                before_txt = raw_line[cursor : m.start()].strip()
                if before_txt:
                    _append_text_with_omml(_next_para(), before_txt)
                asset = assets_by_id.get(m.group(2))
                if asset is not None:
                    _append_asset_paragraph(body_cell, asset, store, body_width_in)
                    first_para_used = True
                cursor = m.end()

            tail_txt = raw_line[cursor:].strip()
            if tail_txt:
                _append_text_with_omml(_next_para(), tail_txt)

        spacer = doc.add_paragraph()
        spacer.paragraph_format.space_before = Pt(2)
        spacer.paragraph_format.space_after = Pt(6)

    out_buf = io.BytesIO()
    doc.save(out_buf)
    return out_buf.getvalue()
