from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass, field
from uuid import UUID, uuid4

from PIL import Image, ImageDraw

from stem_pipeline.db.repository import compute_content_sha256
from stem_pipeline.models import (
    AssetType,
    BBox,
    BlockType,
    ExtractedAsset,
    ExtractedQuestion,
    LayoutBlock,
    PageArtifact,
    QuestionStatus,
    TextLine,
)
from stem_pipeline.storage.object_store import ObjectStore

# Matches: "1. ...", "Q. 12) ...", "12a. ...", "12(i) ...", "28.(a) ...", or standalone "10."
QUESTION_ANCHOR_RE = re.compile(
    r"^(?:Q\.?\s*)?(\d+(?:\s*[a-z]|\s*\([ivx]+\))?)[.)](?:\s+(.*)|(\([a-z]\).*))?$",
    re.IGNORECASE,
)

EXPLICIT_MARK_LINE_RE = re.compile(
    r"^(?:\[\s*\d{1,2}(?:\s*\+\s*\d{1,2})*\s*(?:marks?)?\s*\]|\(\s*\d{1,2}(?:\s*\+\s*\d{1,2})*\s*marks?\s*\)|\d{1,2}(?:\s*\+\s*\d{1,2})*\s*marks?)$",
    re.IGNORECASE,
)
MARGIN_MARK_VALUE_RE = re.compile(r"^(?:[1-6]|[1-5]\s*\+\s*[1-5](?:\s*\+\s*[1-5])?(?:\s*=\s*[2-6])?)$")

SECTION_HEADER_RE = re.compile(
    r"^(?:SECTION\s*[-–:]?\s*[A-E]\b|\d+\s*[x×]\s*\d+\s*=\s*\d+|Case\s+Study\s*[-–:]?\s*\d+\b)",
    re.IGNORECASE,
)
CBSE_CHROME_LINE_RE = re.compile(
    r"^(?:.*\bPage\s+\d+\s+of\s+\d+\b.*|.*\b\d+\s*\|\s*P\s*a\s*g\s*e\b.*|.*\bQ\.?\s*P\.?\s*Code\b.*|\d+/\d+/\d+(?:\s*(?:#\s*\d+\s*\|\s*P\s*a\s*g\s*e|[\[\]{}()]*\s*P\.?\s*T\.?\s*O\.?))?|\(?P\.?\s*T\.?\s*O\.?\)?|\{\s*\})$",
    re.IGNORECASE,
)
PREAMBLE_PAGE_CUE_RE = re.compile(
    r"\b(?:General\s+Instructions|Maximum\s+Marks|Time\s+allowed|title\s+page\s+of\s+the\s+answer[- ]?book|Please\s+check\s+that\s+this\s+question\s+paper|Candidates\s+must\s+write\s+the\s+Q\.?\s*P\.?\s*Code|MATHEMATICS\s*\((?:STANDARD|BASIC)\))\b",
    re.IGNORECASE,
)
STANDALONE_OPT_LABEL_RE = re.compile(r"^\(([A-Da-d])\)$")
SECTION_INSTRUCTION_RE = re.compile(
    r"(?:This\s+section\s+(?:has|consists|comprises)|Section\s*[-–]?\s*[A-E]\s+(?:has|consists|comprises)|Questions?\s+(?:no\.?|number)\s*\d+\s+(?:to|-|and)\s+\d+|\bmarks?\s+each\.?$|\bcarrying\s+\d+\s+marks?\b|\beach\s+question\s+carries\s+\d+\s+marks?\b|\binternal\s+choice\b|\ball\s+questions\s+are\s+compulsory\b|\bassertion[\s-]+reason\s+based\b|\b(?:very\s+short|short|long)\s+answer\s+type\s+questions?\b|\bcase\s+study\s+based\s+questions?\b|\bmultiple\s+choice\s+questions?\b)",
    re.IGNORECASE,
)

# Guard: never mistake an MCQ option pair like "(D) 4" or "(b) 2" for a right-margin mark
OPTION_PAIR_TAIL_RE = re.compile(r"\([A-Da-d1-4ivxIVX]+\)\s*(?:\[\s*[1-6]\s*\]|[1-6])$")

VI_NOTE_RE = re.compile(
    r"(?:for\s+visually\s+impaired\s+candidates|only\s+for\s+visually\s+impaired|for\s+blind\s+candidates|in\s+lieu\s+of\s+q\.?\s*(?:no\.?)?\s*\d+)",
    re.IGNORECASE,
)


def _extract_mark_value(ln: TextLine, page_width: float) -> str | None:
    """Return mark label text if line is an explicit standalone mark or right-margin mark."""
    t = ln.text.strip()
    if EXPLICIT_MARK_LINE_RE.match(t):
        return t
    if MARGIN_MARK_VALUE_RE.match(t) and page_width > 0 and ln.bbox.x0 >= page_width * 0.78:
        return t
    return None


def _is_exam_mark_or_section_line(ln: TextLine, page_width: float) -> bool:
    """Detect standalone exam marks (e.g. right-margin '1', '[2]', '2 marks') or section banners."""
    t = ln.text.strip()
    if not t:
        return True
    if EXPLICIT_MARK_LINE_RE.match(t) or SECTION_HEADER_RE.match(t) or CBSE_CHROME_LINE_RE.match(t):
        return True
    if MARGIN_MARK_VALUE_RE.match(t) and page_width > 0 and ln.bbox.x0 >= page_width * 0.78:
        return True
    return False


def _strip_trailing_margin_mark(text: str, ln: TextLine, page_width: float) -> str:
    """Strip a right-margin mark integer attached to the end of a sentence (e.g. '... 7 cm. 1')."""
    if OPTION_PAIR_TAIL_RE.search(text):
        return text
    if page_width > 0 and ln.bbox.x1 >= page_width * 0.80:
        return re.sub(r"([.?)])\s+(?:\[\s*[1-6]\s*\]|[1-6])$", r"\1", text).strip()
    return text


def _extract_trailing_margin_mark(text: str, ln: TextLine, page_width: float) -> str | None:
    if OPTION_PAIR_TAIL_RE.search(text):
        return None
    if page_width > 0 and ln.bbox.x1 >= page_width * 0.80:
        m = re.search(r"[.?)]\s+(?:\[\s*([1-6])\s*\]|([1-6]))$", text)
        if m:
            return m.group(1) or m.group(2)
    return None


def _format_marks(marks: list[str], has_or: bool) -> str | None:
    cleaned = [re.sub(r"[\[\]()]", "", m).strip() for m in marks if m and m.strip()]
    if not cleaned:
        return None
    if len(cleaned) == 1:
        return cleaned[0]
    if has_or and len(set(cleaned)) == 1:
        return cleaned[0]
    return "+".join(cleaned)


@dataclass
class _StreamEntry:
    kind: str  # "line" | "asset"
    block: LayoutBlock
    text: str = ""
    line: TextLine | None = None


@dataclass
class _QuestionDraft:
    question_no: str
    question_order: int
    entries: list[_StreamEntry] = field(default_factory=list)
    blocks: list[LayoutBlock] = field(default_factory=list)
    marks: list[str] = field(default_factory=list)
    vi_lines: list[str] = field(default_factory=list)
    in_vi_block: bool = False


def _normalize_question_no(raw_no: str) -> str:
    return re.sub(r"\s+", "", raw_no).lower()


def _estimate_column_left_margins(blocks: list[LayoutBlock]) -> list[float]:
    """Identify primary column left margins (ignoring indented sub-items within a column)."""
    xs: list[float] = []
    for b in blocks:
        if b.block_type in (BlockType.QUESTION_HEADER, BlockType.BODY_TEXT):
            for ln in b.lines:
                if QUESTION_ANCHOR_RE.match(ln.text.strip()):
                    xs.append(ln.bbox.x0)
    if not xs:
        return []
    xs.sort()
    clusters: list[list[float]] = [[xs[0]]]
    for x in xs[1:]:
        if abs(x - clusters[-1][-1]) <= 24.0:
            clusters[-1].append(x)
        else:
            clusters.append([x])
    kept: list[list[float]] = []
    for cl in clusters:
        cl_mean = sum(cl) / len(cl)
        if kept and (cl_mean - (sum(kept[-1]) / len(kept[-1]))) < 110.0:
            if len(cl) > len(kept[-1]) * 2:
                kept[-1] = cl
            continue
        kept.append(cl)
    return [sum(c) / len(c) for c in kept]


def _extract_base_int(q_no: str) -> int | None:
    m = re.match(r"^(\d+)", q_no.strip())
    return int(m.group(1)) if m else None


def _is_question_anchor_line(
    line: TextLine,
    block: LayoutBlock,
    column_margins: list[float],
    is_first_in_block: bool,
    last_base_qno: int | None = None,
    allow_section_reset: bool = False,
) -> tuple[bool, str, str]:
    """Strict anchor parser combining regex + layout cues (indentation, bold/size shift) + monotonicity."""
    text = line.text.strip()
    m = QUESTION_ANCHOR_RE.match(text)
    if not m:
        return False, "", ""

    q_no = _normalize_question_no(m.group(1))
    remainder = (m.group(2) or m.group(3) or "").strip()

    if text.lower().startswith("q"):
        return True, q_no, remainder

    cand_base = _extract_base_int(q_no)
    if last_base_qno is not None and last_base_qno >= 2 and cand_base is not None:
        if cand_base <= last_base_qno and not (allow_section_reset and cand_base == 1):
            return False, "", ""
        if cand_base > last_base_qno + 15:
            return False, "", ""

    near_margin = (
        any(abs(line.bbox.x0 - m_x) <= 22.0 for m_x in column_margins)
        if column_margins
        else True
    )
    has_layout_cue = (
        block.block_type == BlockType.QUESTION_HEADER
        or line.is_bold
        or is_first_in_block
        or near_margin
    )
    if has_layout_cue and near_margin:
        return True, q_no, remainder
    return False, "", ""


def _render_stitched_question_crop(
    question_no: str,
    bboxes: list[BBox],
    page_artifacts: dict[int, PageArtifact],
    doc_id: UUID,
    store: ObjectStore,
    dpi: int = 300,
    padding_px: int = 16,
) -> tuple[str, list[int]]:
    """Crop per-page question regions from 300 DPI ground-truth renders and stitch vertically."""
    by_page: dict[int, list[BBox]] = {}
    for box in bboxes:
        by_page.setdefault(box.page, []).append(box)

    pages_sorted = sorted(by_page.keys())
    slices: list[Image.Image] = []

    for p_num in pages_sorted:
        art = page_artifacts.get(p_num)
        if art is None:
            continue
        boxes = by_page[p_num]
        union = BBox(
            page=p_num,
            x0=min(b.x0 for b in boxes),
            y0=min(b.y0 for b in boxes),
            x1=max(b.x1 for b in boxes),
            y1=max(b.y1 for b in boxes),
        )
        img = Image.open(art.render_local_path).convert("RGB")
        w_px, h_px = img.size
        x0, y0, x1, y1 = union.to_pixel_box(dpi=dpi)
        crop = img.crop(
            (
                max(0, x0 - padding_px),
                max(0, y0 - padding_px),
                min(w_px, x1 + padding_px),
                min(h_px, y1 + padding_px),
            )
        )
        slices.append(crop)
        img.close()

    if not slices:
        return "", pages_sorted

    if len(slices) == 1:
        stitched = slices[0]
    else:
        max_w = max(s.width for s in slices)
        divider_h = 6
        total_h = sum(s.height for s in slices) + divider_h * (len(slices) - 1)
        stitched = Image.new("RGB", (max_w, total_h), color=(255, 255, 255))
        y_cursor = 0
        draw = ImageDraw.Draw(stitched)
        for idx, s in enumerate(slices):
            stitched.paste(s, (0, y_cursor))
            y_cursor += s.height
            if idx < len(slices) - 1:
                draw.line(
                    [(0, y_cursor + divider_h // 2), (max_w, y_cursor + divider_h // 2)],
                    fill=(180, 180, 180),
                    width=2,
                )
                y_cursor += divider_h

    buf = io.BytesIO()
    stitched.save(buf, format="PNG")
    for s in slices:
        s.close()
    stitched.close()

    safe_qno = re.sub(r"[^a-zA-Z0-9_-]", "_", question_no)
    key = f"documents/{doc_id}/questions/q_{safe_qno}_audit.png"
    crop_url = store.put_bytes(key, buf.getvalue(), content_type="image/png")
    return crop_url, pages_sorted


def segment_questions_and_link_assets(
    ordered_blocks: list[LayoutBlock],
    page_artifacts: dict[int, PageArtifact],
    doc_id: UUID,
    store: ObjectStore,
    dpi: int = 300,
) -> list[ExtractedQuestion]:
    """Split linear reading-ordered blocks into questions and link assets with positional anchors."""
    content_blocks = [
        b for b in ordered_blocks if b.block_type != BlockType.HEADER_FOOTER
    ]
    column_margins = _estimate_column_left_margins(content_blocks)

    # Identify cover/instruction preamble pages and first genuine Q.1 page so cover assets never spawn Q.0
    preamble_pages: set[int] = {
        b.page for b in content_blocks if b.text and PREAMBLE_PAGE_CUE_RE.search(b.text)
    }
    first_q_page: int | None = None
    for b in content_blocks:
        if b.block_type not in (BlockType.QUESTION_HEADER, BlockType.BODY_TEXT):
            continue
        cand_lines = b.lines or [
            TextLine(text=ln.strip(), bbox=b.bbox, confidence=b.confidence)
            for ln in b.text.splitlines()
            if ln.strip()
        ]
        for ln in cand_lines:
            m = QUESTION_ANCHOR_RE.match(ln.text.strip())
            if m and _extract_base_int(_normalize_question_no(m.group(1))) == 1:
                first_q_page = b.page if first_q_page is None else min(first_q_page, b.page)
                break

    drafts: list[_QuestionDraft] = []
    current: _QuestionDraft | None = None
    next_order = 1
    in_section_preamble = False

    for blk in content_blocks:
        if blk.block_type in (BlockType.FIGURE, BlockType.TABLE):
            if current is not None and current.in_vi_block:
                continue
            if current is None:
                if (first_q_page is not None and blk.page < first_q_page) or blk.page in preamble_pages:
                    continue
                current = _QuestionDraft(question_no="0", question_order=0)
                drafts.append(current)
            current.entries.append(_StreamEntry(kind="asset", block=blk))
            current.blocks.append(blk)
            continue

        if blk.block_type == BlockType.MATH_BLOCK:
            math_text = (blk.latex or blk.text).strip()
            if current is not None and current.in_vi_block:
                if math_text:
                    current.vi_lines.append(math_text)
                continue
            if current is None:
                if (first_q_page is not None and blk.page < first_q_page) or blk.page in preamble_pages:
                    continue
                current = _QuestionDraft(question_no="0", question_order=0)
                drafts.append(current)
            if math_text:
                current.entries.append(_StreamEntry(kind="line", block=blk, text=math_text))
                current.blocks.append(blk)
            continue

        lines = blk.lines or (
            [
                TextLine(text=ln.strip(), bbox=blk.bbox, confidence=blk.confidence)
                for ln in blk.text.splitlines()
                if ln.strip()
            ]
        )
        merged_lines: list[TextLine] = []
        li = 0
        while li < len(lines):
            cur = lines[li]
            if STANDALONE_OPT_LABEL_RE.match(cur.text.strip()) and li + 1 < len(lines):
                nxt = lines[li + 1]
                cur_cy = (cur.bbox.y0 + cur.bbox.y1) * 0.5
                nxt_cy = (nxt.bbox.y0 + nxt.bbox.y1) * 0.5
                if (
                    cur.bbox.page == nxt.bbox.page
                    and abs(cur_cy - nxt_cy) <= 14.0
                    and nxt.bbox.x0 > cur.bbox.x0
                    and not re.match(r"^\([A-Da-d]\)", nxt.text.strip())
                ):
                    merged_lines.append(
                        TextLine(
                            text=f"{cur.text.strip()} {nxt.text.strip()}",
                            bbox=BBox(
                                page=cur.bbox.page,
                                x0=cur.bbox.x0,
                                y0=min(cur.bbox.y0, nxt.bbox.y0),
                                x1=max(cur.bbox.x1, nxt.bbox.x1),
                                y1=max(cur.bbox.y1, nxt.bbox.y1),
                            ),
                            is_math=cur.is_math or nxt.is_math,
                            is_bold=cur.is_bold,
                            font_size=cur.font_size,
                            confidence=min(cur.confidence, nxt.confidence),
                        )
                    )
                    li += 2
                    continue
            merged_lines.append(cur)
            li += 1
        lines = merged_lines

        page_art = page_artifacts.get(blk.page)
        page_width = page_art.width_pt if page_art is not None else 0.0
        for idx, ln in enumerate(lines):
            raw_stripped = ln.text.strip()
            if SECTION_HEADER_RE.match(raw_stripped):
                in_section_preamble = True
                continue
            if _is_exam_mark_or_section_line(ln, page_width):
                mv = _extract_mark_value(ln, page_width)
                if mv and current is not None and not current.in_vi_block and not in_section_preamble:
                    current.marks.append(mv)
                continue
            if in_section_preamble and SECTION_INSTRUCTION_RE.search(raw_stripped):
                continue

            last_base = _extract_base_int(current.question_no) if current is not None else None
            is_anchor, q_no, remainder = _is_question_anchor_line(
                ln,
                blk,
                column_margins,
                is_first_in_block=(idx == 0),
                last_base_qno=last_base,
                allow_section_reset=in_section_preamble,
            )
            if is_anchor and current is not None and current.in_vi_block and q_no == current.question_no:
                current.vi_lines.append(raw_stripped)
                continue
            if is_anchor:
                in_section_preamble = False
                prev_draft = current
                current = _QuestionDraft(question_no=q_no, question_order=next_order)
                next_order += 1
                drafts.append(current)
                if remainder:
                    if VI_NOTE_RE.search(remainder):
                        current.in_vi_block = True
                        current.vi_lines.append(remainder)
                    else:
                        tm = _extract_trailing_margin_mark(remainder, ln, page_width)
                        if tm:
                            current.marks.append(tm)
                        cleaned_rem = _strip_trailing_margin_mark(remainder, ln, page_width)
                        current.entries.append(
                            _StreamEntry(kind="line", block=blk, text=cleaned_rem, line=ln)
                        )
                elif prev_draft is not None and prev_draft.entries:
                    last_entry = prev_draft.entries[-1]
                    if last_entry.kind == "line" and last_entry.line is not None:
                        p_ln = last_entry.line
                        y_overlap = min(p_ln.bbox.y1, ln.bbox.y1) - max(p_ln.bbox.y0, ln.bbox.y0)
                        if (
                            p_ln.bbox.page == ln.bbox.page
                            and p_ln.bbox.x0 > ln.bbox.x0
                            and y_overlap >= 6.0
                        ):
                            prev_draft.entries.pop()
                            current.entries.append(last_entry)
                current.blocks.append(blk)
            else:
                if current is None or in_section_preamble:
                    continue
                if current.in_vi_block or VI_NOTE_RE.search(raw_stripped):
                    current.in_vi_block = True
                    if raw_stripped:
                        current.vi_lines.append(raw_stripped)
                    if blk not in current.blocks:
                        current.blocks.append(blk)
                    continue
                tm = _extract_trailing_margin_mark(raw_stripped, ln, page_width)
                if tm:
                    current.marks.append(tm)
                cleaned_line = _strip_trailing_margin_mark(raw_stripped, ln, page_width)
                if cleaned_line:
                    current.entries.append(
                        _StreamEntry(kind="line", block=blk, text=cleaned_line, line=ln)
                    )
                    if blk not in current.blocks:
                        current.blocks.append(blk)

    questions: list[ExtractedQuestion] = []
    seen_qnos: set[str] = set()
    inline_math_re = re.compile(r"(\$\$[\s\S]*?\$\$|\$[^$\n]+\$)")

    for draft in drafts:
        if not draft.entries:
            continue

        stored_qno = draft.question_no
        if stored_qno in seen_qnos:
            stored_qno = f"{draft.question_no}#dup{draft.question_order}"
        seen_qnos.add(stored_qno)

        question_id = uuid4()
        body_lines: list[str] = []
        assets: list[ExtractedAsset] = []
        asset_pos = 0

        n = len(draft.entries)
        for i, entry in enumerate(draft.entries):
            if entry.kind == "line":
                body_lines.append(entry.text)
            else:
                blk = entry.block
                asset_id = uuid4()
                is_table = blk.block_type == BlockType.TABLE
                token = f"[[TBL:{asset_id}]]" if is_table else f"[[IMG:{asset_id}]]"
                body_lines.append(token)

                line_before: str | None = None
                for j in range(i - 1, -1, -1):
                    if draft.entries[j].kind == "line":
                        prev_lines = [
                            s.strip()
                            for s in draft.entries[j].text.splitlines()
                            if s.strip() and s.strip() != "$$"
                        ]
                        if prev_lines:
                            line_before = prev_lines[-1]
                            break

                line_after: str | None = None
                for j in range(i + 1, n):
                    if draft.entries[j].kind == "line":
                        next_lines = [
                            s.strip()
                            for s in draft.entries[j].text.splitlines()
                            if s.strip() and s.strip() != "$$"
                        ]
                        if next_lines:
                            line_after = next_lines[0]
                            break

                img_sha = ""
                px_w = 0
                px_h = 0
                if blk.crop_url:
                    try:
                        img_bytes = store.get_bytes(blk.crop_url)
                        img_sha = hashlib.sha256(img_bytes).hexdigest()
                        with Image.open(io.BytesIO(img_bytes)) as aim:
                            px_w, px_h = aim.size
                    except Exception:
                        pass
                p_art = page_artifacts.get(blk.page)
                page_w = p_art.width_pt if p_art is not None else 595.0
                col_w = page_w * 0.80
                w_ratio = round(min(1.0, max(0.15, blk.bbox.width() / max(1.0, col_w))), 3)
                box_cx = (blk.bbox.x0 + blk.bbox.x1) * 0.5
                placement = (
                    "block_left" if (w_ratio < 0.55 and box_cx < page_w * 0.42) else "block_center"
                )

                assets.append(
                    ExtractedAsset(
                        asset_id=asset_id,
                        asset_type=AssetType.TABLE if is_table else AssetType.IMAGE,
                        position_index=asset_pos,
                        image_url=blk.crop_url or "",
                        table_html=blk.table_html if is_table else None,
                        table_json=blk.table_json if is_table else None,
                        anchor_line_before=line_before,
                        anchor_line_after=line_after,
                        bbox=blk.bbox,
                        confidence=blk.confidence,
                        image_sha256=img_sha,
                        pixel_width=px_w,
                        pixel_height=px_h,
                        width_ratio=w_ratio,
                        placement=placement,
                    )
                )
                asset_pos += 1

        body_text = "\n".join(body_lines)
        has_or = any(bl.strip().upper() == "OR" for bl in body_lines)
        marks_str = _format_marks(draft.marks, has_or=has_or)
        vi_str = "\n".join(draft.vi_lines) if draft.vi_lines else None

        entry_bboxes = [
            e.line.bbox if (e.kind == "line" and e.line is not None) else e.block.bbox
            for e in draft.entries
        ]
        crop_url, source_pages = _render_stitched_question_crop(
            question_no=stored_qno,
            bboxes=entry_bboxes,
            page_artifacts=page_artifacts,
            doc_id=doc_id,
            store=store,
            dpi=dpi,
        )

        entry_confs = [
            e.line.confidence if (e.kind == "line" and e.line is not None) else e.block.confidence
            for e in draft.entries
        ]
        min_conf = min(entry_confs, default=1.0)
        latex_blocks = [m.group(0) for m in inline_math_re.finditer(body_text)]
        assets_meta = [
            {
                "asset_id": str(a.asset_id),
                "position_index": a.position_index,
                "image_sha256": a.image_sha256,
                "anchor_line_before": a.anchor_line_before,
                "anchor_line_after": a.anchor_line_after,
            }
            for a in assets
        ]
        content_hash = compute_content_sha256(
            body_text,
            assets_meta,
            marks_text=marks_str,
            vi_alternative_text=vi_str,
        )

        questions.append(
            ExtractedQuestion(
                question_id=question_id,
                doc_id=doc_id,
                question_no=stored_qno,
                question_order=draft.question_order,
                body_text=body_text,
                source_pages=source_pages,
                source_crop_url=crop_url,
                content_sha256=content_hash,
                status=QuestionStatus.PENDING_REVIEW,
                assets=assets,
                min_confidence=min_conf,
                latex_blocks=latex_blocks,
                marks_text=marks_str,
                has_internal_or=has_or,
                vi_alternative_text=vi_str,
            )
        )

    return questions