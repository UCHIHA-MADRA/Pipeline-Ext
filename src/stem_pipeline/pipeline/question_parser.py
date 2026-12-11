from __future__ import annotations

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
    # Filter out indented sub-clusters within ~110pt of a stronger leftmost column margin
    kept: list[list[float]] = []
    for cl in clusters:
        cl_mean = sum(cl) / len(cl)
        if kept and (cl_mean - (sum(kept[-1]) / len(kept[-1]))) < 110.0:
            if len(cl) > len(kept[-1]) * 2:
                kept[-1] = cl
            continue
        kept.append(cl)
    return [sum(c) / len(c) for c in kept]


def _is_question_anchor_line(
    line: TextLine,
    block: LayoutBlock,
    column_margins: list[float],
    is_first_in_block: bool,
) -> tuple[bool, str, str]:
    """Strict anchor parser combining regex + layout cues (indentation, bold/size shift)."""
    text = line.text.strip()
    m = QUESTION_ANCHOR_RE.match(text)
    if not m:
        return False, "", ""

    q_no = _normalize_question_no(m.group(1))
    remainder = (m.group(2) or m.group(3) or "").strip()

    # Explicit "Q." prefix is always a strong anchor
    if text.lower().startswith("q"):
        return True, q_no, remainder

    # Layout cues: header block, bold text, larger font, or aligned with primary column margin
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
    blocks: list[LayoutBlock],
    page_artifacts: dict[int, PageArtifact],
    doc_id: UUID,
    store: ObjectStore,
    dpi: int = 300,
    padding_px: int = 16,
) -> tuple[str, list[int]]:
    """Crop per-page question regions from 300 DPI ground-truth renders and stitch vertically."""
    by_page: dict[int, list[BBox]] = {}
    for blk in blocks:
        by_page.setdefault(blk.page, []).append(blk.bbox)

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

    drafts: list[_QuestionDraft] = []
    current: _QuestionDraft | None = None
    next_order = 1

    for blk in content_blocks:
        if blk.block_type in (BlockType.FIGURE, BlockType.TABLE):
            if current is None:
                # Asset appeared before any explicit question header; open fallback Q0
                current = _QuestionDraft(question_no="0", question_order=0)
                drafts.append(current)
            current.entries.append(_StreamEntry(kind="asset", block=blk))
            current.blocks.append(blk)
            continue

        if blk.block_type == BlockType.MATH_BLOCK:
            math_text = (blk.latex or blk.text).strip()
            if current is None:
                current = _QuestionDraft(question_no="0", question_order=0)
                drafts.append(current)
            if math_text:
                current.entries.append(_StreamEntry(kind="line", block=blk, text=math_text))
                current.blocks.append(blk)
            continue

        lines = blk.lines or (
            [TextLine(text=ln.strip(), bbox=blk.bbox, confidence=blk.confidence) for ln in blk.text.splitlines() if ln.strip()]
        )
        for idx, ln in enumerate(lines):
            is_anchor, q_no, remainder = _is_question_anchor_line(
                ln, blk, column_margins, is_first_in_block=(idx == 0)
            )
            if is_anchor:
                prev_draft = current
                current = _QuestionDraft(question_no=q_no, question_order=next_order)
                next_order += 1
                drafts.append(current)
                if remainder:
                    current.entries.append(
                        _StreamEntry(kind="line", block=blk, text=remainder, line=ln)
                    )
                elif prev_draft is not None and prev_draft.entries:
                    # Rescue a same-row line (e.g. "If cos A = 4" above "10.") that sorted just above the standalone number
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
                if current is None:
                    # Preamble text before Q1; skip unless it contains substantive lines
                    continue
                if ln.text.strip():
                    current.entries.append(
                        _StreamEntry(kind="line", block=blk, text=ln.text.strip(), line=ln)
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

        # Precompute nearest preceding and following text lines for every entry index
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

                # Nearest exact text line immediately before this asset inside the question
                line_before: str | None = None
                for j in range(i - 1, -1, -1):
                    if draft.entries[j].kind == "line":
                        line_before = draft.entries[j].text
                        break

                # Nearest exact text line immediately after this asset inside the question
                line_after: str | None = None
                for j in range(i + 1, n):
                    if draft.entries[j].kind == "line":
                        line_after = draft.entries[j].text
                        break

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
                    )
                )
                asset_pos += 1

        body_text = "\n".join(body_lines)
        crop_url, source_pages = _render_stitched_question_crop(
            question_no=stored_qno,
            blocks=draft.blocks,
            page_artifacts=page_artifacts,
            doc_id=doc_id,
            store=store,
            dpi=dpi,
        )

        min_conf = min((b.confidence for b in draft.blocks), default=1.0)
        latex_blocks = [m.group(0) for m in inline_math_re.finditer(body_text)]
        assets_meta = [
            {
                "asset_id": str(a.asset_id),
                "position_index": a.position_index,
                "anchor_line_before": a.anchor_line_before,
                "anchor_line_after": a.anchor_line_after,
            }
            for a in assets
        ]
        content_hash = compute_content_sha256(body_text, assets_meta)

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
            )
        )

    return questions
