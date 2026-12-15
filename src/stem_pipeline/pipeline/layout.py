from __future__ import annotations

import html
import io
import re
from abc import ABC, abstractmethod
from typing import Any
from uuid import UUID

import numpy as np
import pymupdf as fitz
from PIL import Image

from stem_pipeline.config import Settings
from stem_pipeline.models import (
    BBox,
    BlockType,
    LayoutBlock,
    PageArtifact,
    PageType,
    TextLine,
)
from stem_pipeline.storage.object_store import ObjectStore

QUESTION_START_RE = re.compile(
    r"^(?:Q\.?\s*)?(\d+(?:\s*[a-z]|\s*\([ivx]+\))?)[.)]\s+",
    re.IGNORECASE,
)
DISPLAY_MATH_HINT_RE = re.compile(
    r"(?:\\frac|\\int|\\sum|\\sqrt|\\lim|\\theta|\\alpha|\\beta|\\Omega|[=<>≤≥∑∫√±×÷πθΩ])"
)
OMITTED_MATH_RE = re.compile(
    r"(?:[+\-=]\s*\n\s*=|\([a-zA-Z]\s{2,}0\)|Prove\s+that\s+\d+(?:\s*[+\-]\s*\d+)*\s+is\s+an?\s+irrational|(?<!\S)[0-9]+\s*\+\s*(?:\n|$|\s+is\b))",
    re.IGNORECASE,
)


def _boxes_overlap(a: BBox, b: BBox, margin: float = 2.0) -> bool:
    return not (
        a.x1 + margin < b.x0
        or b.x1 + margin < a.x0
        or a.y1 + margin < b.y0
        or b.y1 + margin < a.y0
    )


def _merge_nearby_boxes(boxes: list[BBox], gap: float = 12.0) -> list[BBox]:
    if not boxes:
        return []
    merged = [b.model_copy() for b in boxes]
    changed = True
    while changed:
        changed = False
        out: list[BBox] = []
        while merged:
            cur = merged.pop(0)
            i = 0
            while i < len(merged):
                other = merged[i]
                if cur.page == other.page and _boxes_overlap(cur, other, margin=gap):
                    cur = BBox(
                        page=cur.page,
                        x0=min(cur.x0, other.x0),
                        y0=min(cur.y0, other.y0),
                        x1=max(cur.x1, other.x1),
                        y1=max(cur.y1, other.y1),
                    )
                    merged.pop(i)
                    changed = True
                else:
                    i += 1
            out.append(cur)
        merged = out
    return merged


def _cluster_vector_drawings(page: fitz.Page, page_num: int, excluded: list[BBox]) -> list[BBox]:
    """Group non-table vector drawing primitives into figure/diagram bounding boxes."""
    raw_boxes: list[BBox] = []
    for d in page.get_drawings():
        rect = d.get("rect")
        if rect is None:
            continue
        b = BBox(
            page=page_num,
            x0=float(rect.x0),
            y0=float(rect.y0),
            x1=float(rect.x1),
            y1=float(rect.y1),
        )
        if b.width() < 6 and b.height() < 6:
            continue
        if b.width() > page.rect.width * 0.92 and b.height() > page.rect.height * 0.92:
            continue
        if any(_boxes_overlap(b, ex, margin=1.0) for ex in excluded):
            continue
        if (
            (b.height() <= 4.0 and b.width() >= page.rect.width * 0.45)
            or (b.height() <= 2.5 and b.width() < 120)
            or (b.width() <= 2.5 and b.height() < 40)
        ):
            continue
        raw_boxes.append(b)

    clustered = _merge_nearby_boxes(raw_boxes, gap=14.0)
    return [
        b
        for b in clustered
        if b.width() >= 28.0
        and b.height() >= 24.0
        and not any(_boxes_overlap(b, ex, margin=2.0) for ex in excluded)
    ]


def _is_qr_code_bbox(page_img: Image.Image | None, bbox: BBox, dpi: int) -> bool:
    """Detect square QR codes inside 300 DPI page renders so they are excluded from question assets."""
    if page_img is None:
        return False
    w_pt, h_pt = bbox.width(), bbox.height()
    if w_pt < 16.0 or h_pt < 16.0 or w_pt > 180.0 or h_pt > 180.0:
        return False
    aspect = w_pt / max(1.0, h_pt)
    if aspect < 0.72 or aspect > 1.38:
        return False
    try:
        import cv2  # type: ignore

        x0, y0, x1, y1 = bbox.to_pixel_box(dpi=dpi)
        pad = max(6, int(round(8.0 * dpi / 300.0)))
        crop = page_img.crop(
            (
                max(0, x0 - pad),
                max(0, y0 - pad),
                min(page_img.width, x1 + pad),
                min(page_img.height, y1 + pad),
            )
        )
        arr = np.array(crop.convert("L"))
        crop.close()
        ok, _ = cv2.QRCodeDetector().detect(arr)
        return bool(ok)
    except Exception:
        return False


def find_horizontal_separator_row_bands(
    ink: np.ndarray,
    dpi: int,
    min_width_ratio: float = 0.42,
    min_fill: float = 0.45,
) -> list[tuple[int, int]]:
    """Detect wide, thin dashed or solid horizontal divider rules isolated by whitespace."""
    if ink.size == 0:
        return []
    h_px, w_px = ink.shape
    row_has = ink.sum(axis=1) > 0
    bands: list[tuple[int, int]] = []
    in_band = False
    start_y = 0
    for y in range(h_px):
        if row_has[y] and not in_band:
            start_y = y
            in_band = True
        elif not row_has[y] and in_band:
            bands.append((start_y, y - 1))
            in_band = False
    if in_band:
        bands.append((start_y, h_px - 1))

    max_h = max(6, int(round(16.0 * float(dpi) / 300.0)))
    dividers: list[tuple[int, int]] = []
    for y0, y1 in bands:
        if (y1 - y0 + 1) > max_h:
            continue
        proj = ink[y0 : y1 + 1].any(axis=0)
        xs = np.where(proj)[0]
        if len(xs) == 0:
            continue
        span = int(xs[-1] - xs[0] + 1)
        fill = float(proj[xs[0] : xs[-1] + 1].mean())
        if span >= w_px * min_width_ratio and fill >= min_fill:
            dividers.append((y0, y1))
    return dividers


def _find_vertical_gutter(blocks: list[LayoutBlock], page_width: float) -> float | None:
    """Detect a clear multi-column split (e.g. 2-column exam layout) using X-intervals."""
    if len(blocks) < 2:
        return None
    narrow = [b for b in blocks if b.bbox.width() < page_width * 0.58]
    if len(narrow) < 2:
        return None
    left_candidates = [b for b in narrow if b.bbox.x1 <= page_width * 0.56]
    right_candidates = [b for b in narrow if b.bbox.x0 >= page_width * 0.44]
    if not left_candidates or not right_candidates:
        return None

    best_x: float | None = None
    best_balance = float("inf")
    for frac in np.linspace(0.35, 0.65, 31):
        split_x = float(page_width * frac)
        crossing = [b for b in narrow if b.bbox.x0 < split_x - 2.0 and b.bbox.x1 > split_x + 2.0]
        if crossing:
            continue
        left_count = sum(1 for b in narrow if b.bbox.x1 <= split_x + 2.0)
        right_count = sum(1 for b in narrow if b.bbox.x0 >= split_x - 2.0)
        if left_count > 0 and right_count > 0:
            balance = abs(left_count - right_count)
            if balance < best_balance:
                best_balance = balance
                best_x = split_x
    return best_x


def resolve_reading_order(
    blocks: list[LayoutBlock], page_width: float, page_height: float
) -> list[LayoutBlock]:
    """Resolve multi-column layouts into strict linear reading order via recursive XY-cut."""
    if not blocks:
        return []

    content_blocks = [b for b in blocks if b.block_type != BlockType.HEADER_FOOTER]
    header_blocks = [b for b in blocks if b.block_type == BlockType.HEADER_FOOTER]

    def _order_region(region: list[LayoutBlock]) -> list[LayoutBlock]:
        if len(region) <= 1:
            return region

        spanning = sorted(
            [b for b in region if b.bbox.width() >= page_width * 0.62],
            key=lambda b: (b.bbox.y0, b.bbox.x0),
        )
        non_spanning = [b for b in region if b.bbox.width() < page_width * 0.62]

        if spanning and non_spanning:
            ordered: list[LayoutBlock] = []
            prev_y = -1.0
            for span_blk in spanning:
                band = [
                    b
                    for b in non_spanning
                    if prev_y <= ((b.bbox.y0 + b.bbox.y1) * 0.5) < span_blk.bbox.y0
                ]
                if band:
                    ordered.extend(_order_region(band))
                ordered.append(span_blk)
                prev_y = span_blk.bbox.y1
            tail = [
                b for b in non_spanning if ((b.bbox.y0 + b.bbox.y1) * 0.5) >= prev_y
            ]
            if tail:
                ordered.extend(_order_region(tail))
            return ordered

        gutter = _find_vertical_gutter(region, page_width)
        if gutter is not None:
            left = [b for b in region if b.bbox.x1 <= gutter + 2.0]
            right = [b for b in region if b.bbox.x0 >= gutter - 2.0]
            return _order_region(left) + _order_region(right)

        return sorted(region, key=lambda b: (round(b.bbox.y0, 1), round(b.bbox.x0, 1)))

    ordered_content = _order_region(content_blocks)
    ordered_headers = sorted(header_blocks, key=lambda b: (b.bbox.y0, b.bbox.x0))
    return ordered_content + ordered_headers


class LayoutDetector(ABC):
    """Abstract page layout segmenter."""

    @abstractmethod
    def segment_page(
        self,
        doc: fitz.Document,
        page_artifact: PageArtifact,
    ) -> list[LayoutBlock]:
        """Segment a single page into typed LayoutBlocks (before reading-order assignment)."""


class PyMuPDFLayoutDetector(LayoutDetector):
    """Deterministic layout detector using PyMuPDF native spans/tables/drawings + CV fallback for scans."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def segment_page(
        self,
        doc: fitz.Document,
        page_artifact: PageArtifact,
    ) -> list[LayoutBlock]:
        page_num = page_artifact.page_number
        page = doc[page_num - 1]
        if page_artifact.page_type == PageType.SCANNED or (
            page_artifact.page_type == PageType.MIXED
            and page_artifact.image_coverage_ratio > self.settings.max_scanned_image_coverage
            and page_artifact.native_char_count < self.settings.min_native_chars_per_page
        ):
            return self._segment_scanned_page(page, page_artifact)
        return self._segment_born_digital_page(page, page_artifact)

    def _segment_born_digital_page(
        self, page: fitz.Page, artifact: PageArtifact
    ) -> list[LayoutBlock]:
        page_num = artifact.page_number
        blocks: list[LayoutBlock] = []
        occupied_bboxes: list[BBox] = []
        page_area = max(1.0, artifact.width_pt * artifact.height_pt)

        drawing_boxes = [
            BBox(
                page=page_num,
                x0=float(d["rect"].x0),
                y0=float(d["rect"].y0),
                x1=float(d["rect"].x1),
                y1=float(d["rect"].y1),
            )
            for d in page.get_drawings()
            if d.get("rect") is not None
        ]

        # 1. Tables
        try:
            tables = page.find_tables()
            for t_idx, tab in enumerate(tables.tables):
                x0, y0, x1, y1 = [float(v) for v in tab.bbox]
                t_bbox = BBox(
                    page=page_num,
                    x0=max(0.0, x0 - 4.0),
                    y0=max(0.0, y0 - 4.0),
                    x1=min(artifact.width_pt, x1 + 4.0),
                    y1=min(artifact.height_pt, y1 + 4.0),
                )
                for db in drawing_boxes:
                    if db.width() > artifact.width_pt * 0.92 and db.height() > artifact.height_pt * 0.92:
                        continue
                    if _boxes_overlap(t_bbox, db, margin=16.0):
                        t_bbox = BBox(
                            page=page_num,
                            x0=min(t_bbox.x0, db.x0),
                            y0=min(t_bbox.y0, db.y0),
                            x1=max(t_bbox.x1, db.x1),
                            y1=max(t_bbox.y1, db.y1),
                        )
                rows = tab.extract() or []
                clean_rows = [[(cell or "").strip() for cell in row] for row in rows]
                table_html = self._rows_to_html(clean_rows)
                blocks.append(
                    LayoutBlock(
                        block_id=f"p{page_num}_tbl_{t_idx}",
                        page=page_num,
                        block_type=BlockType.TABLE,
                        bbox=t_bbox,
                        table_html=table_html,
                        table_json={"rows": clean_rows, "row_count": len(clean_rows)},
                        confidence=0.98 if clean_rows else 0.5,
                    )
                )
                occupied_bboxes.append(t_bbox)
        except Exception:
            pass

        # 2. Embedded raster images: filter header/footer icons, footer rules, QR codes; merge tiled strips
        page_img_for_qr: Image.Image | None = None
        img_infos = list(page.get_image_info(xrefs=False))
        if img_infos and artifact.render_local_path:
            try:
                page_img_for_qr = Image.open(artifact.render_local_path).convert("RGB")
            except Exception:
                page_img_for_qr = None

        raw_raster_boxes: list[BBox] = []
        hf_img_boxes: list[BBox] = []
        for info in img_infos:
            raw = info.get("bbox")
            if not raw:
                continue
            f_bbox = BBox(
                page=page_num,
                x0=float(raw[0]),
                y0=float(raw[1]),
                x1=float(raw[2]),
                y1=float(raw[3]),
            )
            if f_bbox.width() < 6.0 or f_bbox.height() < 0.5:
                continue
            # Ignore full-page background scan/watermark images in mixed PDFs
            if (f_bbox.area() / page_area) > 0.75:
                continue
            if any(_boxes_overlap(f_bbox, ob, margin=-2.0) for ob in occupied_bboxes):
                continue

            # Thin horizontal footer/header rule image (e.g. CBSE 2118x5 rule at y=688)
            is_rule_img = f_bbox.height() <= 6.0 and f_bbox.width() >= artifact.width_pt * 0.35
            # Tiny CBSE header/footer badge icons (e.g. 21x21 pt logo at y=56..78 or y=777..800)
            is_margin_icon = (
                f_bbox.width() <= 36.0
                and f_bbox.height() <= 36.0
                and (
                    f_bbox.y1 <= artifact.height_pt * 0.115
                    or f_bbox.y0 >= artifact.height_pt * 0.885
                )
            )
            if is_rule_img or is_margin_icon or _is_qr_code_bbox(page_img_for_qr, f_bbox, artifact.render_dpi):
                hf_img_boxes.append(f_bbox)
            else:
                raw_raster_boxes.append(f_bbox)

        if page_img_for_qr is not None:
            page_img_for_qr.close()

        for h_idx, h_bbox in enumerate(hf_img_boxes):
            blocks.append(
                LayoutBlock(
                    block_id=f"p{page_num}_img_hf_{h_idx}",
                    page=page_num,
                    block_type=BlockType.HEADER_FOOTER,
                    bbox=h_bbox,
                    confidence=0.99,
                )
            )
            occupied_bboxes.append(h_bbox)

        # Merge contiguous sliced raster strips (e.g. 430-1-1 Q.8, Q.37, Q.38) while keeping side-by-side figures distinct
        merged_rasters = _merge_nearby_boxes(raw_raster_boxes, gap=6.0)
        for i_idx, f_bbox in enumerate(merged_rasters):
            if f_bbox.width() < 16.0 or f_bbox.height() < 16.0:
                continue
            if any(_boxes_overlap(f_bbox, ob, margin=-2.0) for ob in occupied_bboxes):
                continue
            blocks.append(
                LayoutBlock(
                    block_id=f"p{page_num}_img_{i_idx}",
                    page=page_num,
                    block_type=BlockType.FIGURE,
                    bbox=f_bbox,
                    confidence=0.99,
                )
            )
            occupied_bboxes.append(f_bbox)

        # 3. Vector diagrams/circuits/plots outside tables & raster images
        vector_boxes = _cluster_vector_drawings(page, page_num, occupied_bboxes)
        for v_idx, v_bbox in enumerate(vector_boxes):
            blocks.append(
                LayoutBlock(
                    block_id=f"p{page_num}_vec_{v_idx}",
                    page=page_num,
                    block_type=BlockType.FIGURE,
                    bbox=v_bbox,
                    confidence=0.95,
                )
            )
            occupied_bboxes.append(v_bbox)

        # Remaining small non-figure drawings (fraction bars, vector √, −, ≠, ∠, °)
        inline_math_drawings = [
            db
            for db in drawing_boxes
            if not any(_boxes_overlap(db, ob, margin=1.0) for ob in occupied_bboxes)
            and not (db.height() <= 4.0 and db.width() >= artifact.width_pt * 0.35)
            and 3.0 <= db.width() <= 75.0
            and db.height() <= 28.0
            and (db.width() >= 4.0 or db.height() >= 6.0)
        ]

        # 4. Extract text blocks with LINE-level figure/table exclusion (never drop whole blocks grazing an image)
        text_dict = page.get_text("dict")
        margin_top = artifact.height_pt * self.settings.header_footer_margin_ratio
        margin_bot = artifact.height_pt * (1.0 - self.settings.header_footer_margin_ratio)

        parsed_text_entries: list[tuple[int, BBox, list[TextLine], str, BlockType]] = []
        for b_idx, blk in enumerate(text_dict.get("blocks", [])):
            if blk.get("type") != 0:
                continue

            parsed_lines: list[TextLine] = []
            for line in blk.get("lines", []):
                spans = line.get("spans", [])
                if not spans:
                    continue
                line_text = self._render_spans_with_math(spans)
                if not line_text.strip():
                    continue
                lx0, ly0, lx1, ly1 = [float(v) for v in line["bbox"]]
                lcx, lcy = (lx0 + lx1) * 0.5, (ly0 + ly1) * 0.5
                # Skip only lines whose center lies inside a detected table/figure (e.g. cell text or diagram labels)
                if any(
                    ob.x0 - 1.0 <= lcx <= ob.x1 + 1.0 and ob.y0 - 1.0 <= lcy <= ob.y1 + 1.0
                    for ob in occupied_bboxes
                ):
                    continue
                max_size = max(float(s.get("size", 11.0)) for s in spans)
                any_bold = any(bool(int(s.get("flags", 0)) & 16) for s in spans)
                parsed_lines.append(
                    TextLine(
                        text=line_text.strip(),
                        bbox=BBox(page=page_num, x0=lx0, y0=ly0, x1=lx1, y1=ly1),
                        font_size=max_size,
                        is_bold=any_bold,
                        confidence=1.0,
                    )
                )

            if not parsed_lines:
                continue

            bx0 = min(ln.bbox.x0 for ln in parsed_lines)
            by0 = min(ln.bbox.y0 for ln in parsed_lines)
            bx1 = max(ln.bbox.x1 for ln in parsed_lines)
            by1 = max(ln.bbox.y1 for ln in parsed_lines)
            blk_bbox = BBox(page=page_num, x0=bx0, y0=by0, x1=bx1, y1=by1)
            full_text = "\n".join(ln.text for ln in parsed_lines)

            if (by1 <= margin_top or by0 >= margin_bot) and len(full_text) < 80:
                blocks.append(
                    LayoutBlock(
                        block_id=f"p{page_num}_hf_{b_idx}",
                        page=page_num,
                        block_type=BlockType.HEADER_FOOTER,
                        bbox=blk_bbox,
                        lines=parsed_lines,
                        text=full_text,
                        confidence=1.0,
                    )
                )
                continue

            # Also treat CBSE footer band ("430/4/1 { } Page 9 of 24 P.T.O." at y=86..92%) as HEADER_FOOTER
            if by0 >= artifact.height_pt * 0.85 and len(full_text) < 95 and re.search(
                r"\b(?:Page\s+\d+\s+of\s+\d+|\d+\s*\|\s*P\s*a\s*g\s*e|P\.?\s*T\.?\s*O\.?)\b",
                full_text,
                re.IGNORECASE,
            ):
                blocks.append(
                    LayoutBlock(
                        block_id=f"p{page_num}_hf_{b_idx}",
                        page=page_num,
                        block_type=BlockType.HEADER_FOOTER,
                        bbox=blk_bbox,
                        lines=parsed_lines,
                        text=full_text,
                        confidence=1.0,
                    )
                )
                continue

            first_line = parsed_lines[0].text
            if QUESTION_START_RE.match(first_line):
                btype = BlockType.QUESTION_HEADER
            elif self._looks_like_math_block(parsed_lines, full_text, artifact.width_pt):
                btype = BlockType.MATH_BLOCK
            else:
                btype = BlockType.BODY_TEXT

            parsed_text_entries.append((b_idx, blk_bbox, parsed_lines, full_text, btype))

        # Detect fractured sibling equation blocks (e.g. stacked fractions split across 2-6 overlapping text boxes)
        reocr_candidates: list[tuple[int, BBox, BlockType]] = []
        allow_vector_reocr = self.settings.ocr_backend != "none"

        for idx_a, (b_idx, blk_bbox, parsed_lines, full_text, btype) in enumerate(parsed_text_entries):
            has_unmapped_pua = bool(re.search(r"[\ue000-\uf8ff\ufffd]", full_text))
            has_omitted_math = bool(OMITTED_MATH_RE.search(full_text))

            has_vector_math = False
            overlaps_sibling_text = False
            if allow_vector_reocr:
                has_vector_math = any(
                    db.x0 <= ln.bbox.x1 + 10.0
                    and db.x1 >= ln.bbox.x0 - 10.0
                    and db.y0 <= ln.bbox.y1 + 3.0
                    and db.y1 >= ln.bbox.y0 - 3.0
                    for ln in parsed_lines
                    for db in inline_math_drawings
                )
                overlaps_sibling_text = any(
                    idx_b != idx_a and _boxes_overlap(blk_bbox, other_bbox, margin=1.0)
                    for idx_b, (_, other_bbox, _, _, _) in enumerate(parsed_text_entries)
                )

            if (has_unmapped_pua or has_omitted_math) or (
                allow_vector_reocr and (has_vector_math or overlaps_sibling_text)
            ):
                # Expand slightly to enclose touching inline math vectors (√, fraction bars, −)
                rx0, ry0, rx1, ry1 = blk_bbox.x0, blk_bbox.y0, blk_bbox.x1, blk_bbox.y1
                for db in inline_math_drawings:
                    if (
                        db.x0 <= rx1 + 10.0
                        and db.x1 >= rx0 - 10.0
                        and db.y0 <= ry1 + 3.0
                        and db.y1 >= ry0 - 3.0
                    ):
                        rx0 = min(rx0, db.x0)
                        ry0 = min(ry0, db.y0)
                        rx1 = max(rx1, db.x1)
                        ry1 = max(ry1, db.y1)
                reocr_box = BBox(
                    page=page_num,
                    x0=max(0.0, rx0 - 2.0),
                    y0=max(0.0, ry0 - 2.0),
                    x1=min(artifact.width_pt, rx1 + 2.0),
                    y1=min(artifact.height_pt, ry1 + 2.0),
                )
                # Never emit empty MATH_BLOCK for _reocr_ (avoids [MATH_OCR_REQUIRED] without Texify)
                reocr_type = (
                    BlockType.QUESTION_HEADER
                    if btype == BlockType.QUESTION_HEADER
                    else BlockType.BODY_TEXT
                )
                reocr_candidates.append((b_idx, reocr_box, reocr_type))
                continue

            blocks.append(
                LayoutBlock(
                    block_id=f"p{page_num}_txt_{b_idx}",
                    page=page_num,
                    block_type=btype,
                    bbox=blk_bbox,
                    lines=parsed_lines,
                    text=full_text,
                    confidence=1.0,
                )
            )

        # Merge horizontally fractured _reocr_ boxes sharing the same vertical equation/option band
        merged_reocr: list[tuple[int, BBox, BlockType]] = []
        for item in sorted(reocr_candidates, key=lambda x: (x[1].y0, x[1].x0)):
            b_idx, box, btype = item
            merged_into = False
            for m_i, (m_idx, m_box, m_type) in enumerate(merged_reocr):
                y_ov = min(m_box.y1, box.y1) - max(m_box.y0, box.y0)
                min_h = min(m_box.height(), box.height())
                x_gap = max(0.0, max(box.x0 - m_box.x1, m_box.x0 - box.x1))
                if y_ov >= max(2.0, min_h * 0.25) and x_gap <= 80.0:
                    new_box = BBox(
                        page=page_num,
                        x0=min(m_box.x0, box.x0),
                        y0=min(m_box.y0, box.y0),
                        x1=max(m_box.x1, box.x1),
                        y1=max(m_box.y1, box.y1),
                    )
                    new_type = (
                        BlockType.QUESTION_HEADER
                        if BlockType.QUESTION_HEADER in (m_type, btype)
                        else BlockType.BODY_TEXT
                    )
                    merged_reocr[m_i] = (m_idx, new_box, new_type)
                    merged_into = True
                    break
            if not merged_into:
                merged_reocr.append((b_idx, box, btype))

        for b_idx, reocr_box, reocr_type in merged_reocr:
            blocks.append(
                LayoutBlock(
                    block_id=f"p{page_num}_reocr_{b_idx}",
                    page=page_num,
                    block_type=reocr_type,
                    bbox=reocr_box,
                    lines=[],
                    text="",
                    confidence=0.85,
                )
            )

        return blocks

    def _segment_scanned_page(
        self, page: fitz.Page, artifact: PageArtifact
    ) -> list[LayoutBlock]:
        """Segment scanned/vector-outlined pages: detect embedded figures, headers/footers, and ink bands."""
        page_num = artifact.page_number
        blocks: list[LayoutBlock] = []
        occupied_bboxes: list[BBox] = []
        margin_top = artifact.height_pt * self.settings.header_footer_margin_ratio
        margin_bot = artifact.height_pt * (1.0 - self.settings.header_footer_margin_ratio)

        img_infos = list(page.get_image_info(xrefs=False))
        scan_img_for_qr: Image.Image | None = None
        if img_infos and artifact.render_local_path:
            try:
                scan_img_for_qr = Image.open(artifact.render_local_path).convert("RGB")
            except Exception:
                scan_img_for_qr = None

        raw_scan_imgs: list[BBox] = []
        for info in img_infos:
            raw = info.get("bbox")
            if not raw:
                continue
            f_bbox = BBox(
                page=page_num,
                x0=float(raw[0]),
                y0=float(raw[1]),
                x1=float(raw[2]),
                y1=float(raw[3]),
            )
            if (f_bbox.area() / max(1.0, artifact.width_pt * artifact.height_pt)) > 0.75:
                continue
            if f_bbox.y1 <= margin_top or f_bbox.y0 >= margin_bot:
                continue
            if f_bbox.width() < 28 or f_bbox.height() < 28:
                continue
            if _is_qr_code_bbox(scan_img_for_qr, f_bbox, artifact.render_dpi):
                blocks.append(
                    LayoutBlock(
                        block_id=f"p{page_num}_scan_qr_{len(blocks)}",
                        page=page_num,
                        block_type=BlockType.HEADER_FOOTER,
                        bbox=f_bbox,
                        confidence=0.98,
                    )
                )
                occupied_bboxes.append(f_bbox)
            else:
                raw_scan_imgs.append(f_bbox)

        if scan_img_for_qr is not None:
            scan_img_for_qr.close()

        # Ignore tiled full-page scans (e.g. 128 tiled strips covering the entire page like 30-1-1P)
        merged_scan_imgs = _merge_nearby_boxes(raw_scan_imgs, gap=4.0)
        page_area = max(1.0, artifact.width_pt * artifact.height_pt)
        for i_idx, f_bbox in enumerate(merged_scan_imgs):
            if (f_bbox.area() / page_area) > 0.65:
                continue
            blocks.append(
                LayoutBlock(
                    block_id=f"p{page_num}_scan_img_{i_idx}",
                    page=page_num,
                    block_type=BlockType.FIGURE,
                    bbox=f_bbox,
                    confidence=0.98,
                )
            )
            occupied_bboxes.append(f_bbox)

        img = Image.open(artifact.render_local_path).convert("L")
        arr = np.array(img)
        img.close()
        h_px, w_px = arr.shape
        scale = 72.0 / float(artifact.render_dpi)

        ink = arr < 210
        for sy0, sy1 in find_horizontal_separator_row_bands(arr < 190, dpi=artifact.render_dpi):
            ink[max(0, sy0 - 1) : min(h_px, sy1 + 2), :] = False
        for ob in occupied_bboxes:
            ox0, oy0, ox1, oy1 = ob.to_pixel_box(dpi=artifact.render_dpi)
            ink[max(0, oy0) : min(h_px, oy1), max(0, ox0) : min(w_px, ox1)] = False

        row_counts = ink.sum(axis=1)
        min_row_ink = max(3, int(w_px * 0.002))

        bands: list[tuple[int, int]] = []
        in_band = False
        start_y = 0
        gap_tolerance = int(artifact.render_dpi * 0.06)
        last_ink_y = 0

        for y in range(h_px):
            if row_counts[y] >= min_row_ink:
                if not in_band:
                    start_y = y
                    in_band = True
                last_ink_y = y
            elif in_band and (y - last_ink_y) > gap_tolerance:
                bands.append((start_y, last_ink_y))
                in_band = False
        if in_band:
            bands.append((start_y, last_ink_y))

        def _tight_subbox(
            sub_ink: np.ndarray, base_x0: int, base_y0: int
        ) -> tuple[int, int, int, int] | None:
            ys = np.where(sub_ink.any(axis=1))[0]
            xs = np.where(sub_ink.any(axis=0))[0]
            if len(ys) == 0 or len(xs) == 0:
                return None
            return (
                base_x0 + int(xs[0]),
                base_y0 + int(ys[0]),
                base_x0 + int(xs[-1]),
                base_y0 + int(ys[-1]),
            )

        def _longest_vertical_run(sub_ink: np.ndarray) -> tuple[int, int, int]:
            row_has = sub_ink.sum(axis=1) >= max(2, int(sub_ink.shape[1] * 0.005))
            best_len = 0
            best_s = 0
            best_e = 0
            cur_s = 0
            cur_len = 0
            for r_i, flag in enumerate(row_has):
                if flag:
                    if cur_len == 0:
                        cur_s = r_i
                    cur_len += 1
                    if cur_len > best_len:
                        best_len = cur_len
                        best_s = cur_s
                        best_e = r_i
                else:
                    cur_len = 0
            return best_len, best_s, best_e

        def _emit_region(
            rx0: int, ry0: int, rx1: int, ry1: int, tag: str, allow_h_split: bool = True
        ) -> None:
            sub_ink = ink[ry0 : ry1 + 1, rx0 : rx1 + 1]
            sub_h_pt = (ry1 - ry0 + 1) * scale
            sub_w_pt = (rx1 - rx0 + 1) * scale

            bbox = BBox(
                page=page_num,
                x0=round(rx0 * scale, 2),
                y0=round(ry0 * scale, 2),
                x1=round((rx1 + 1) * scale, 2),
                y1=round((ry1 + 1) * scale, 2),
            )
            if bbox.y1 <= margin_top or bbox.y0 >= margin_bot:
                blocks.append(
                    LayoutBlock(
                        block_id=f"p{page_num}_scan_hf_{tag}",
                        page=page_num,
                        block_type=BlockType.HEADER_FOOTER,
                        bbox=bbox,
                        confidence=0.95,
                    )
                )
                return

            # Only suppress ultra-thin hairline divider rules (never 8-12 pt single-line text!)
            if sub_w_pt >= artifact.width_pt * 0.42 and sub_h_pt <= 4.5:
                blocks.append(
                    LayoutBlock(
                        block_id=f"p{page_num}_scan_hf_{tag}",
                        page=page_num,
                        block_type=BlockType.HEADER_FOOTER,
                        bbox=bbox,
                        confidence=0.95,
                    )
                )
                return

            # Split side-by-side text + diagram bands (e.g. Case Study paragraph left, figure right)
            if allow_h_split and sub_h_pt > 55.0 and sub_w_pt >= 160.0:
                col_has = sub_ink.any(axis=0)
                min_gutter_px = max(12, int(round(10.0 / scale)))
                min_side_px = max(40, int(round(45.0 / scale)))
                best_gap = 0
                best_mid = -1
                g_start = -1
                for c_i in range(min_side_px, len(col_has) - min_side_px):
                    if not col_has[c_i]:
                        if g_start < 0:
                            g_start = c_i
                    else:
                        if g_start >= 0:
                            g_len = c_i - g_start
                            if g_len >= min_gutter_px and g_len > best_gap:
                                best_gap = g_len
                                best_mid = (g_start + c_i) // 2
                            g_start = -1
                if best_mid > 0:
                    left_box = _tight_subbox(sub_ink[:, :best_mid], rx0, ry0)
                    right_box = _tight_subbox(sub_ink[:, best_mid:], rx0 + best_mid, ry0)
                    if left_box is not None and right_box is not None:
                        _emit_region(*left_box, f"{tag}L", allow_h_split=False)
                        _emit_region(*right_box, f"{tag}R", allow_h_split=False)
                        return

            ink_density = float(sub_ink.mean())
            max_run_px, run_s, _run_e = _longest_vertical_run(sub_ink)
            max_run_pt = max_run_px * scale

            if sub_h_pt > 60.0 and ink_density < 0.25 and max_run_pt >= 30.0:
                # If prose sits directly above a diagram/table run (e.g. Q.35 stem above frequency table), split it
                if run_s * scale >= 12.0:
                    top_box = _tight_subbox(sub_ink[:run_s, :], rx0, ry0)
                    bot_box = _tight_subbox(sub_ink[run_s:, :], rx0, ry0 + run_s)
                    if top_box is not None and bot_box is not None:
                        _emit_region(*top_box, f"{tag}T", allow_h_split=False)
                        _emit_region(*bot_box, f"{tag}B", allow_h_split=False)
                        return
                btype = BlockType.FIGURE
            else:
                btype = BlockType.BODY_TEXT

            blocks.append(
                LayoutBlock(
                    block_id=f"p{page_num}_scan_{tag}",
                    page=page_num,
                    block_type=btype,
                    bbox=bbox,
                    confidence=0.88 if btype == BlockType.BODY_TEXT else 0.95,
                )
            )

        for idx, (y0_px, y1_px) in enumerate(bands):
            band_ink = ink[y0_px : y1_px + 1, :]
            xs = np.where(band_ink.any(axis=0))[0]
            if len(xs) == 0:
                continue
            _emit_region(int(xs[0]), y0_px, int(xs[-1]), y1_px, str(idx), allow_h_split=True)

        return blocks
    
    @staticmethod
    def _render_spans_with_math(spans: list[dict[str, Any]]) -> str:
        """Preserve inline span text and normalize Adobe Symbol PUA (0xF0xx), Rupee Foradian (`), and º."""
        symbol_pua = {
            "\uf020": " ",
            "\uf027": "′",
            "\uf02a": "*",
            "\uf02b": "+",
            "\uf02d": "-",
            "\uf03c": "<",
            "\uf03d": "=",
            "\uf03e": ">",
            "\uf040": "≅",
            "\uf044": "Δ",
            "\uf05e": "⊥",
            "\uf061": "α",
            "\uf062": "β",
            "\uf064": "δ",
            "\uf066": "φ",
            "\uf067": "γ",
            "\uf06c": "λ",
            "\uf06d": "μ",
            "\uf070": "π",
            "\uf071": "θ",
            "\uf073": "σ",
            "\uf077": "ω",
            "\uf07c": "|",
            "\uf0a3": "≤",
            "\uf0a5": "∞",
            "\uf0ae": "→",
            "\uf0b0": "°",
            "\uf0b1": "±",
            "\uf0b3": "≥",
            "\uf0b4": "×",
            "\uf0b8": "÷",
            "\uf0b9": "≠",
            "\uf0ba": "≡",
            "\uf0bb": "≈",
            "\uf0d0": "∠",
            "\uf0d6": "√",
            "\uf0d7": "·",
            "\uf0db": "⇔",
            "\uf0de": "⇒",
        }
        parts: list[str] = []
        for s in spans:
            t = s.get("text", "")
            if not t:
                continue
            font_low = str(s.get("font", "")).lower()
            if "rupee" in font_low and "`" in t:
                t = t.replace("`", "₹")
            if any("\uf020" <= ch <= "\uf0ff" for ch in t):
                for k, v in symbol_pua.items():
                    if k in t:
                        t = t.replace(k, v)
            parts.append(t)
        rendered = "".join(parts)
        rendered = re.sub(r"(^|\s)`\s*(?=\d)", r"\1₹ ", rendered)
        rendered = re.sub(r"(\d)\s*\u00ba", r"\1°", rendered)
        return rendered

    @staticmethod
    def _looks_like_math_block(
        lines: list[TextLine], full_text: str, page_width: float
    ) -> bool:
        if len(lines) > 3:
            return False
        stripped = full_text.strip()
        if stripped.startswith("$$") and stripped.endswith("$$"):
            return True
        if re.match(r"^\([a-z0-9ivx]+\)", stripped, re.IGNORECASE):
            return False
        words = re.findall(r"[A-Za-z]{4,}", stripped)
        if len(words) >= 4:
            return False
        avg_x = sum((ln.bbox.x0 + ln.bbox.x1) * 0.5 for ln in lines) / max(1, len(lines))
        is_centered = abs(avg_x - page_width * 0.5) < page_width * 0.14
        return bool(is_centered and DISPLAY_MATH_HINT_RE.search(stripped) and len(stripped) < 120)

    @staticmethod
    def _rows_to_html(rows: list[list[str]]) -> str:
        if not rows:
            return "<table></table>"
        html_rows = []
        for r_idx, row in enumerate(rows):
            tag = "th" if r_idx == 0 else "td"
            cells = "".join(f"<{tag}>{html.escape(str(c))}</{tag}>" for c in row)
            html_rows.append(f"<tr>{cells}</tr>")
        return "<table>" + "".join(html_rows) + "</table>"


class DoclingLayoutDetector(LayoutDetector):
    """Optional Docling-backed layout detector (used when `docling` is installed offline)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._fallback = PyMuPDFLayoutDetector(settings)
        try:
            from docling.document_converter import DocumentConverter  # type: ignore

            self._converter = DocumentConverter()
        except Exception:
            self._converter = None

    def available(self) -> bool:
        return self._converter is not None

    def segment_page(
        self,
        doc: fitz.Document,
        page_artifact: PageArtifact,
    ) -> list[LayoutBlock]:
        if self._converter is None:
            return self._fallback.segment_page(doc, page_artifact)
        try:
            result = self._converter.convert(page_artifact.render_local_path)
            dl_doc = result.document
            scale = 72.0 / float(page_artifact.render_dpi)
            blocks: list[LayoutBlock] = []
            for idx, (item, _level) in enumerate(dl_doc.iterate_items()):
                prov = getattr(item, "prov", None)
                if not prov:
                    continue
                raw_bbox = prov[0].bbox
                l, t, r, b = float(raw_bbox.l), float(raw_bbox.t), float(raw_bbox.r), float(raw_bbox.b)
                origin = str(getattr(raw_bbox, "coord_origin", "TOPLEFT")).upper()
                if "BOTTOM" in origin:
                    img_h_px = page_artifact.height_pt / scale
                    y0_px, y1_px = img_h_px - t, img_h_px - b
                else:
                    y0_px, y1_px = t, b
                bbox = BBox(
                    page=page_artifact.page_number,
                    x0=min(l, r) * scale,
                    y0=min(y0_px, y1_px) * scale,
                    x1=max(l, r) * scale,
                    y1=max(y0_px, y1_px) * scale,
                )
                label = str(getattr(item, "label", "text")).lower()
                text = getattr(item, "text", "") or ""
                if "picture" in label or "figure" in label:
                    btype = BlockType.FIGURE
                elif "table" in label:
                    btype = BlockType.TABLE
                elif "formula" in label:
                    btype = BlockType.MATH_BLOCK
                elif "header" in label or "footer" in label:
                    btype = BlockType.HEADER_FOOTER
                elif QUESTION_START_RE.match(text.strip()):
                    btype = BlockType.QUESTION_HEADER
                else:
                    btype = BlockType.BODY_TEXT

                lines = (
                    [TextLine(text=ln.strip(), bbox=bbox) for ln in text.splitlines() if ln.strip()]
                    if text
                    else []
                )
                blocks.append(
                    LayoutBlock(
                        block_id=f"p{page_artifact.page_number}_dl_{idx}",
                        page=page_artifact.page_number,
                        block_type=btype,
                        bbox=bbox,
                        lines=lines,
                        text=text,
                        confidence=0.92,
                    )
                )
            return blocks if blocks else self._fallback.segment_page(doc, page_artifact)
        except Exception:
            return self._fallback.segment_page(doc, page_artifact)


def _has_docling_local_weights() -> bool:
    import os
    from pathlib import Path

    if os.environ.get("DOCLING_ARTIFACTS_PATH"):
        return True
    hf_hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    if not hf_hub.exists():
        return False
    for model_dir in hf_hub.glob("models--docling-project--*"):
        blobs = model_dir / "blobs"
        if blobs.exists() and any(
            not p.name.endswith(".incomplete") and p.stat().st_size > 1_000_000
            for p in blobs.iterdir()
        ):
            return True
    return False


def create_layout_detector(settings: Settings) -> LayoutDetector:
    if settings.layout_backend == "docling":
        det = DoclingLayoutDetector(settings)
        if det.available():
            return det
    if settings.layout_backend == "auto" and _has_docling_local_weights():
        det = DoclingLayoutDetector(settings)
        if det.available():
            return det
    return PyMuPDFLayoutDetector(settings)


def _smart_crop_visual_box(
    gray: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    max_expand: int = 28,
    white_margin: int = 8,
) -> tuple[int, int, int, int]:
    """
    Start from the exact PDF bbox (no blind jump into adjacent text):
    1. If dark ink protrudes across a tight edge (vertex labels / thin borders), step outward to clear it.
    2. Expand up to white_margin px into clean whitespace, stopping strictly before unrelated text ink.
    """
    h_px, w_px = gray.shape
    cx0 = max(0, min(w_px - 1, x0))
    cy0 = max(0, min(h_px - 1, y0))
    cx1 = max(cx0 + 1, min(w_px, x1))
    cy1 = max(cy0 + 1, min(h_px, y1))

    def _row_has_ink(y: int, lx: int, rx: int) -> bool:
        return int((gray[y, lx:rx] < 145).sum()) >= 2

    def _col_has_ink(x: int, ty: int, by: int) -> bool:
        return int((gray[ty:by, x] < 145).sum()) >= 2

    for _ in range(max_expand):
        moved = False
        if cy0 > 0 and _row_has_ink(cy0, cx0, cx1) and _row_has_ink(cy0 - 1, cx0, cx1):
            cy0 -= 1
            moved = True
        if cy1 < h_px and _row_has_ink(cy1 - 1, cx0, cx1) and _row_has_ink(cy1, cx0, cx1):
            cy1 += 1
            moved = True
        if cx0 > 0 and _col_has_ink(cx0, cy0, cy1) and _col_has_ink(cx0 - 1, cy0, cy1):
            cx0 -= 1
            moved = True
        if cx1 < w_px and _col_has_ink(cx1 - 1, cy0, cy1) and _col_has_ink(cx1, cy0, cy1):
            cx1 += 1
            moved = True
        if not moved:
            break

    for _ in range(white_margin):
        if cy0 > 0 and not _row_has_ink(cy0 - 1, cx0, cx1):
            cy0 -= 1
        else:
            break
    for _ in range(white_margin):
        if cy1 < h_px and not _row_has_ink(cy1, cx0, cx1):
            cy1 += 1
        else:
            break
    for _ in range(white_margin):
        if cx0 > 0 and not _col_has_ink(cx0 - 1, cy0, cy1):
            cx0 -= 1
        else:
            break
    for _ in range(white_margin):
        if cx1 < w_px and not _col_has_ink(cx1, cy0, cy1):
            cx1 += 1
        else:
            break

    return cx0, cy0, max(cx0 + 1, cx1), max(cy0 + 1, cy1)


def crop_visual_assets(
    blocks: list[LayoutBlock],
    page_artifacts: dict[int, PageArtifact],
    doc_id: UUID,
    store: ObjectStore,
    dpi: int = 300,
    padding_px: int = 28,
) -> list[LayoutBlock]:
    """Immediately crop every detected figure and table from the 300 DPI page render."""
    page_images: dict[int, Image.Image] = {}
    page_grays: dict[int, np.ndarray] = {}
    asset_counter = 0

    for blk in blocks:
        if blk.block_type not in (BlockType.FIGURE, BlockType.TABLE):
            continue
        artifact = page_artifacts.get(blk.page)
        if artifact is None:
            continue

        if blk.page not in page_images:
            im = Image.open(artifact.render_local_path).convert("RGB")
            page_images[blk.page] = im
            page_grays[blk.page] = np.asarray(im.convert("L"))

        img = page_images[blk.page]
        gray = page_grays[blk.page]
        x0, y0, x1, y1 = blk.bbox.to_pixel_box(dpi=dpi)
        if x1 <= x0 or y1 <= y0:
            continue

        crop_box = _smart_crop_visual_box(
            gray, x0, y0, x1, y1, max_expand=padding_px, white_margin=6
        )
        cropped = img.crop(crop_box)
        buf = io.BytesIO()
        cropped.save(buf, format="PNG")
        cropped.close()
        png_bytes = buf.getvalue()

        asset_counter += 1
        prefix = "tbl" if blk.block_type == BlockType.TABLE else "img"
        key = f"documents/{doc_id}/assets/p{blk.page}_{prefix}_{asset_counter:04d}.png"
        blk.crop_url = store.put_bytes(key, png_bytes, content_type="image/png")

    for img in page_images.values():
        img.close()

    return blocks