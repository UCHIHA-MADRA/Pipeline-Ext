from __future__ import annotations

import html
import re
from functools import lru_cache
from typing import Any, Protocol

import numpy as np
from PIL import Image

from stem_pipeline.config import Settings
from stem_pipeline.models import BBox, BlockType, LayoutBlock, PageArtifact, PageType, TextLine

UNICODE_TO_LATEX: dict[str, str] = {
    "Ω": r"\Omega",
    "θ": r"\theta",
    "π": r"\pi",
    "α": r"\alpha",
    "β": r"\beta",
    "γ": r"\gamma",
    "δ": r"\delta",
    "λ": r"\lambda",
    "μ": r"\mu",
    "σ": r"\sigma",
    "φ": r"\phi",
    "ω": r"\omega",
    "Δ": r"\Delta",
    "Σ": r"\Sigma",
    "≤": r"\le",
    "≥": r"\ge",
    "≠": r"\ne",
    "≈": r"\approx",
    "±": r"\pm",
    "×": r"\times",
    "÷": r"\div",
    "·": r"\cdot",
    "∞": r"\infty",
    "°": r"^\circ",
}

INLINE_DOLLAR_RE = re.compile(r"(\$\$[\s\S]*?\$\$|\$[^$\n]+\$)")
OPTION_LABEL_RE = re.compile(r"^\([A-Da-d1-4]\)$")
SUBSCRIPT_VAR_RE = re.compile(r"\b([abcxyzpqrABCXYZ])([0-9])\b")


class OCRCallable(Protocol):
    def __call__(self, image: Image.Image) -> tuple[list[str], float]:
        """Return (lines, mean_confidence)."""


class BoxedOCRCallable(Protocol):
    def __call__(
        self,
        image: Image.Image,
        origin_bbox: BBox,
        dpi: int,
        h_bars: list[tuple[float, float, float, float]] | None = None,
    ) -> tuple[list[TextLine], float]:
        """Return (text_lines_with_page_bboxes, min_confidence)."""


class MathOCRCallable(Protocol):
    def __call__(self, image: Image.Image) -> tuple[str, float]:
        """Return (latex_string, confidence)."""


def _extract_horizontal_bars_from_page(
    page: Any | None,
    page_img: Image.Image | None,
    dpi: int,
) -> list[tuple[float, float, float, float]]:
    """Extract short horizontal rule bars (fraction bars, minus signs) in 72 DPI coords."""
    bars: list[tuple[float, float, float, float]] = []
    if page is not None:
        page_w = float(page.rect.width)
        page_h = float(page.rect.height)
        for d in page.get_drawings():
            rect = d.get("rect")
            if rect is None:
                continue
            w = float(rect.width)
            h = float(rect.height)
            # Exclude page borders/dividers and tiny dots
            if h <= 2.5 and 4.0 <= w <= 65.0:
                if float(rect.y0) > page_h * 0.05 and float(rect.y1) < page_h * 0.94:
                    if w < page_w * 0.25:
                        bars.append((float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)))
        if bars:
            return bars

    # CV fallback for pure raster scans without vector drawings
    if page_img is not None:
        gray = np.array(page_img.convert("L"))
        ink = gray < 180
        h_px, w_px = ink.shape
        scale = 72.0 / float(dpi)
        min_w_px = max(12, int(round(6.0 / scale)))
        max_w_px = int(round(60.0 / scale))
        max_h_px = max(4, int(round(2.5 / scale)))
        # Scan horizontal runs per row quickly on body area
        top_cut = int(h_px * 0.06)
        bot_cut = int(h_px * 0.94)
        for y in range(top_cut, bot_cut):
            row = ink[y]
            if row.sum() < min_w_px:
                continue
            padded = np.concatenate(([False], row, [False]))
            diffs = np.diff(padded.astype(np.int8))
            starts = np.where(diffs == 1)[0]
            ends = np.where(diffs == -1)[0]
            for s, e in zip(starts, ends):
                run_w = e - s
                if min_w_px <= run_w <= max_w_px:
                    # Verify thin vertically (no text/letter connected directly across bar)
                    above_ink = ink[max(0, y - 2), s:e].mean() if y >= 2 else 0.0
                    below_ink = ink[min(h_px - 1, y + max_h_px), s:e].mean()
                    if above_ink < 0.25 and below_ink < 0.25:
                        bars.append((s * scale, y * scale, e * scale, (y + 1) * scale))
    return bars


def _clean_math_token(text: str) -> str:
    t = text.strip()
    t = SUBSCRIPT_VAR_RE.sub(r"\1_\2", t)
    for sym, cmd in UNICODE_TO_LATEX.items():
        if sym in t:
            t = t.replace(sym, f"{cmd} ")
    t = re.sub(r"√\s*([a-zA-Z0-9]+)", r"\\sqrt{\1}", t)
    t = t.replace("√", r"\sqrt")
    return re.sub(r"\s{2,}", " ", t).strip()


def _detect_equals_in_gap(
    page_img: Image.Image | None,
    x0_pt: float,
    y0_pt: float,
    x1_pt: float,
    y1_pt: float,
    dpi: int,
) -> bool:
    """Check a small gap between two fractions on the 300 DPI render for two parallel '=' strokes."""
    if page_img is None or x1_pt - x0_pt < 5.0:
        return False
    scale = float(dpi) / 72.0
    px0 = max(0, int(round(x0_pt * scale)))
    py0 = max(0, int(round(y0_pt * scale)))
    px1 = min(page_img.width, int(round(x1_pt * scale)))
    py1 = min(page_img.height, int(round(y1_pt * scale)))
    if px1 - px0 < 6 or py1 - py0 < 6:
        return False

    crop = np.array(page_img.crop((px0, py0, px1, py1)).convert("L"))
    ink = crop < 190
    row_frac = ink.mean(axis=1)
    # Count distinct horizontal stroke peaks with >= 35% row ink
    peaks: list[int] = []
    in_peak = False
    for idx, val in enumerate(row_frac):
        if val >= 0.30 and not in_peak:
            peaks.append(idx)
            in_peak = True
        elif val < 0.15:
            in_peak = False
    return len(peaks) == 2


def _reconstruct_fractions_and_operators(
    items: list[list[Any]],
    h_bars: list[tuple[float, float, float, float]],
    page_img: Image.Image | None,
    dpi: int,
    ocr_engine: Any | None = None,
) -> list[list[Any]]:
    """Combine stacked (numerator, bar, denominator) OCR items into $\\frac{num}{den}$."""
    if not items or not h_bars:
        return items

    consumed_item_idxs: set[int] = set()
    consumed_bars: set[int] = set()
    synthetic_items: list[list[Any]] = []
    scale = float(dpi) / 72.0

    def _recover_missing_half(x0_pt: float, y0_pt: float, x1_pt: float, y1_pt: float) -> tuple[str, float] | None:
        if page_img is None or ocr_engine is None:
            return None
        px0 = max(0, int(round(x0_pt * scale)))
        py0 = max(0, int(round(y0_pt * scale)))
        px1 = min(page_img.width, int(round(x1_pt * scale)))
        py1 = min(page_img.height, int(round(y1_pt * scale)))
        if px1 - px0 < 8 or py1 - py0 < 8:
            return None
        crop = page_img.crop((px0, py0, px1, py1))
        # Pad with 16px white border so single-digit DBNet detection succeeds
        padded = Image.new("RGB", (crop.width + 32, crop.height + 32), (255, 255, 255))
        padded.paste(crop, (16, 16))
        crop.close()
        res, _ = ocr_engine(np.array(padded))
        padded.close()
        if not res:
            return None
        texts = [str(item[1]).strip() for item in res if str(item[1]).strip()]
        confs = [float(item[2]) for item in res if str(item[1]).strip()]
        if not texts:
            return None
        return " ".join(texts), min(confs)

    # First pass: pair wide fraction bars (>= 5.5pt) with numerator above & denominator below
    for b_idx, (bx0, by0, bx1, by1) in enumerate(h_bars):
        bw = bx1 - bx0
        if bw < 5.5:
            continue

        num_idxs: list[int] = []
        den_idxs: list[int] = []
        for idx, it in enumerate(items):
            if idx in consumed_item_idxs:
                continue
            ix0, iy0, ix1, iy1, text, _conf = it
            if OPTION_LABEL_RE.match(text):
                continue
            # Must be compact vertically (single token/expression, not a multi-line sentence)
            if (iy1 - iy0) > 26.0 or len(text) > 16:
                continue
            icx = (ix0 + ix1) * 0.5
            # Horizontal overlap or center within bar span (+6pt tolerance)
            if not (bx0 - 6.0 <= icx <= bx1 + 6.0 or (ix0 <= bx1 + 2.0 and ix1 >= bx0 - 2.0)):
                continue
            # Numerator sits directly above bar; denominator sits directly below bar
            if iy1 <= by0 + 6.0 and (by0 - iy1) <= 11.0 and iy0 < by0:
                num_idxs.append(idx)
            elif iy0 >= by1 - 6.0 and (iy0 - by1) <= 11.0 and iy1 > by1:
                den_idxs.append(idx)

        recovered_num: tuple[str, float] | None = None
        recovered_den: tuple[str, float] | None = None
        if den_idxs and not num_idxs:
            recovered_num = _recover_missing_half(bx0 - 4.0, by0 - 18.0, bx1 + 4.0, by0 - 0.5)
        elif num_idxs and not den_idxs:
            recovered_den = _recover_missing_half(bx0 - 4.0, by1 + 0.5, bx1 + 4.0, by1 + 18.0)

        if (not num_idxs and not recovered_num) or (not den_idxs and not recovered_den):
            continue

        num_idxs.sort(key=lambda i: items[i][0])
        den_idxs.sort(key=lambda i: items[i][0])
        num_str = (
            " ".join(_clean_math_token(items[i][4]) for i in num_idxs)
            if num_idxs
            else _clean_math_token(recovered_num[0])  # type: ignore[index]
        )
        den_str = (
            " ".join(_clean_math_token(items[i][4]) for i in den_idxs)
            if den_idxs
            else _clean_math_token(recovered_den[0])  # type: ignore[index]
        )

        # Check for a leading minus bar immediately to the left of this fraction bar
        minus_prefix = ""
        all_paired = num_idxs + den_idxs
        fx0 = min([bx0] + [items[i][0] for i in all_paired])
        bar_cy = (by0 + by1) * 0.5
        for m_idx, (mx0, my0, mx1, my1) in enumerate(h_bars):
            if m_idx == b_idx or m_idx in consumed_bars:
                continue
            mw = mx1 - mx0
            m_cy = (my0 + my1) * 0.5
            if 3.5 <= mw <= 13.0 and 0.0 <= (bx0 - mx1) <= 12.0 and abs(m_cy - bar_cy) <= 4.0:
                minus_prefix = "-"
                fx0 = min(fx0, mx0)
                consumed_bars.add(m_idx)
                break

        fx1 = max([bx1] + [items[i][2] for i in all_paired])
        fy0 = bar_cy - 7.5
        fy1 = bar_cy + 7.5
        confs_used = [items[i][5] for i in all_paired]
        if recovered_num:
            confs_used.append(recovered_num[1])
        if recovered_den:
            confs_used.append(recovered_den[1])
        min_c = min(confs_used)

        consumed_item_idxs.update(num_idxs)
        consumed_item_idxs.update(den_idxs)
        consumed_bars.add(b_idx)

        latex_tok = f"${minus_prefix}\\frac{{{num_str}}}{{{den_str}}}$"
        synthetic_items.append([fx0, fy0, fx1, fy1, latex_tok, min_c])

    remaining = [it for i, it in enumerate(items) if i not in consumed_item_idxs]
    combined = remaining + synthetic_items

    # Normalize RapidOCR '二' / '一' misread of '=' between fractions
    for it in combined:
        if it[4] == "二":
            it[4] = "="

    return combined


def _repair_suspicious_option_values(
    rows: list[list[list[Any]]],
    page_img: Image.Image | None,
    dpi: int,
    ocr_engine: Any | None,
) -> None:
    """Re-OCR option pairs like '(D) .06' with label context so rotated 90° isn't read upside down."""
    if page_img is None or ocr_engine is None:
        return
    scale = float(dpi) / 72.0
    for row in rows:
        row.sort(key=lambda it: it[0])
        for idx in range(len(row) - 1):
            lbl_it = row[idx]
            val_it = row[idx + 1]
            if not OPTION_LABEL_RE.match(lbl_it[4]):
                continue
            gap = val_it[0] - lbl_it[2]
            if gap > 55.0:
                continue
            val_txt = val_it[4].strip()
            is_suspicious = (
                val_it[5] < 0.90
                or bool(re.match(r"^\.\d+$", val_txt))
                or bool(re.match(r"^[oO]\d+$", val_txt))
            )
            if not is_suspicious or len(val_txt) > 8:
                continue

            px0 = max(0, int(round((lbl_it[0] - 16.0) * scale)))
            py0 = max(0, int(round((min(lbl_it[1], val_it[1]) - 12.0) * scale)))
            px1 = min(page_img.width, int(round((val_it[2] + 36.0) * scale)))
            py1 = min(page_img.height, int(round((max(lbl_it[3], val_it[3]) + 12.0) * scale)))
            if px1 - px0 < 20 or py1 - py0 < 12:
                continue

            crop = page_img.crop((px0, py0, px1, py1))
            res, _ = ocr_engine(np.array(crop))
            crop.close()
            if not res:
                continue
            # Filter out the leading "(D)" label box, keep value tokens sorted left-to-right
            toks = []
            for box, txt, conf in res:
                t = str(txt).strip()
                if not t or OPTION_LABEL_RE.match(t):
                    continue
                bx0 = min(pt[0] for pt in box)
                by0 = min(pt[1] for pt in box)
                by1 = max(pt[1] for pt in box)
                toks.append((bx0, by0, by1, t, float(conf)))
            if not toks:
                continue
            toks.sort(key=lambda x: x[0])
            # Convert trailing superscript 'O'/'o'/'0' (small box near top of digit) into '°'
            if (
                len(toks) == 2
                and toks[0][3].isdigit()
                and toks[1][3] in ("O", "o", "0", "°")
                and (toks[1][2] - toks[1][1]) < (toks[0][2] - toks[0][1]) * 0.65
            ):
                val_it[4] = f"{toks[0][3]}°"
                val_it[5] = toks[0][4]
            elif len(toks) == 1 and toks[0][4] > val_it[5]:
                val_it[4] = toks[0][3]
                val_it[5] = toks[0][4]


def _merge_ocr_detections_to_lines(
    detections: list[tuple[list[list[float]], str, float]],
    origin_bbox: BBox,
    dpi_x: float,
    dpi_y: float | None = None,
    h_bars: list[tuple[float, float, float, float]] | None = None,
    page_img: Image.Image | None = None,
    render_dpi: int = 300,
    ocr_engine: Any | None = None,
) -> tuple[list[TextLine], float]:
    """Convert raw OCR polygon detections into reading-ordered TextLines with fraction reconstruction."""
    if not detections:
        return [], 0.0

    scale_x = 72.0 / float(dpi_x)
    scale_y = 72.0 / float(dpi_y if dpi_y is not None else dpi_x)
    raw_items: list[list[Any]] = []

    for box, text, conf in detections:
        clean = str(text).strip()
        if not clean:
            continue
        xs = [float(pt[0]) for pt in box]
        ys = [float(pt[1]) for pt in box]
        x0 = origin_bbox.x0 + min(xs) * scale_x
        y0 = origin_bbox.y0 + min(ys) * scale_y
        x1 = origin_bbox.x0 + max(xs) * scale_x
        y1 = origin_bbox.y0 + max(ys) * scale_y
        raw_items.append([x0, y0, x1, y1, clean, float(conf)])

    if not raw_items:
        return [], 0.0

    items = _reconstruct_fractions_and_operators(
        raw_items, h_bars or [], page_img=page_img, dpi=render_dpi, ocr_engine=ocr_engine
    )

    items.sort(key=lambda it: (it[1], it[0]))
    rows: list[list[list[Any]]] = []
    for it in items:
        cy = (it[1] + it[3]) * 0.5
        h = max(6.0, it[3] - it[1])
        placed = False
        for row in rows:
            ref = row[0]
            ref_cy = (ref[1] + ref[3]) * 0.5
            ref_h = max(6.0, ref[3] - ref[1])
            if abs(cy - ref_cy) <= max(h, ref_h) * 0.55:
                row.append(it)
                placed = True
                break
        if not placed:
            rows.append([it])

    if rows and page_img is not None and ocr_engine is not None:
        _repair_suspicious_option_values(rows, page_img, render_dpi, ocr_engine)

    lines: list[TextLine] = []
    all_confs: list[float] = []
    for row in rows:
        row.sort(key=lambda it: it[0])
        groups: list[list[list[Any]]] = [[row[0]]]
        for seg in row[1:]:
            prev = groups[-1][-1]
            gap = seg[0] - prev[2]
            if gap <= 55.0:
                # If two fractions are separated by an unrecognized '=' double-bar, inject '='
                if (
                    r"\frac" in prev[4]
                    and r"\frac" in seg[4]
                    and 5.0 <= gap <= 35.0
                    and _detect_equals_in_gap(
                        page_img,
                        prev[2] + 1.0,
                        min(prev[1], seg[1]),
                        seg[0] - 1.0,
                        max(prev[3], seg[3]),
                        render_dpi,
                    )
                ):
                    groups[-1].append([prev[2] + 1.0, prev[1], seg[0] - 1.0, prev[3], "=", 0.90])
                groups[-1].append(seg)
            else:
                groups.append([seg])

        for grp in groups:
            merged_text = " ".join(g[4] for g in grp)
            merged_text = (
                merged_text.replace("\uff0e", ".")
                .replace("\uff08", "(")
                .replace("\uff09", ")")
                .replace("\uff1a", ":")
            )
            # Collapse adjacent inline math delimiters like "$\frac{a_1}{a_2}$ ≠ $\frac{b_1}{b_2}$" cleanly
            merged_text = normalize_inline_math_unicode(merged_text)
            gx0 = min(g[0] for g in grp)
            gy0 = min(g[1] for g in grp)
            gx1 = max(g[2] for g in grp)
            gy1 = max(g[3] for g in grp)
            min_c = min(g[5] for g in grp)
            all_confs.append(min_c)
            lines.append(
                TextLine(
                    text=merged_text,
                    bbox=BBox(page=origin_bbox.page, x0=gx0, y0=gy0, x1=gx1, y1=gy1),
                    confidence=min_c,
                )
            )

    min_conf = min(all_confs) if all_confs else 0.0
    return lines, min_conf


@lru_cache(maxsize=1)
def _get_rapid_ocr_engine():
    from rapidocr_onnxruntime import RapidOCR  # type: ignore

    return RapidOCR(use_angle_cls=False, limit_side_len=2400)


def _try_build_rapid_ocr() -> BoxedOCRCallable | None:
    try:
        engine = _get_rapid_ocr_engine()

        def _run(
            image: Image.Image,
            origin_bbox: BBox,
            dpi: int,
            h_bars: list[tuple[float, float, float, float]] | None = None,
        ) -> tuple[list[TextLine], float]:
            # Crop out bottom footer margin (~4.5% bottom) while preserving full top area
            full_w, full_h = image.size
            crop_top = 0
            crop_bot = int(round(full_h * 0.955))
            body_img = image.crop((0, crop_top, full_w, max(10, crop_bot)))
            body_origin = BBox(
                page=origin_bbox.page,
                x0=origin_bbox.x0,
                y0=origin_bbox.y0 + (crop_top * 72.0 / float(dpi)),
                x1=origin_bbox.x1,
                y1=origin_bbox.y0 + (crop_bot * 72.0 / float(dpi)),
            )

            w, h = body_img.size
            max_dim = 2600
            if max(w, h) > max_dim:
                ratio = max_dim / float(max(w, h))
                new_w = max(1, int(round(w * ratio)))
                new_h = max(1, int(round(h * ratio)))
                ocr_img = body_img.resize((new_w, new_h), Image.Resampling.BILINEAR)
                eff_dpi_x = dpi * (new_w / float(w))
                eff_dpi_y = dpi * (new_h / float(h))
            else:
                ocr_img = body_img
                eff_dpi_x = float(dpi)
                eff_dpi_y = float(dpi)

            result, _ = engine(np.array(ocr_img))
            if ocr_img is not body_img:
                ocr_img.close()
            body_img.close()
            if not result:
                return [], 0.0
            detections = [(item[0], item[1], float(item[2])) for item in result]
            return _merge_ocr_detections_to_lines(
                detections,
                body_origin,
                eff_dpi_x,
                eff_dpi_y,
                h_bars=h_bars,
                page_img=image,
                render_dpi=dpi,
                ocr_engine=engine,
            )

        return _run
    except Exception:
        return None


def _try_build_paddle_ocr() -> OCRCallable | None:
    try:
        from paddleocr import PaddleOCR  # type: ignore

        engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)

        def _run(image: Image.Image) -> tuple[list[str], float]:
            result = engine.ocr(np.array(image), cls=True)
            lines: list[str] = []
            confs: list[float] = []
            for page_res in result or []:
                for item in page_res or []:
                    if len(item) >= 2 and isinstance(item[1], (list, tuple)):
                        lines.append(str(item[1][0]))
                        confs.append(float(item[1][1]))
            min_conf = min(confs) if confs else 0.0
            return lines, min_conf

        return _run
    except Exception:
        return None


def _has_texify_local_weights() -> bool:
    import os
    from pathlib import Path

    hf_hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    if not hf_hub.exists():
        return False
    for model_dir in hf_hub.glob("models--*texify*"):
        blobs = model_dir / "blobs"
        if blobs.exists() and any(
            not p.name.endswith(".incomplete") and p.stat().st_size > 1_000_000
            for p in blobs.iterdir()
        ):
            return True
    return False


def _try_build_texify_ocr() -> MathOCRCallable | None:
    try:
        from texify.inference import batch_inference  # type: ignore
        from texify.model.model import load_model  # type: ignore
        from texify.model.processor import load_processor  # type: ignore

        model = load_model()
        processor = load_processor()

        def _run(image: Image.Image) -> tuple[str, float]:
            preds = batch_inference([image], model, processor)
            latex = preds[0] if preds else ""
            return latex.strip(), 0.90 if latex.strip() else 0.0

        return _run
    except Exception:
        return None


def normalize_inline_math_unicode(text: str) -> str:
    """Replace stray Unicode math glyphs inside existing $...$ blocks with canonical LaTeX."""
    if "$" not in text:
        return text

    def _replace_math(match: re.Match[str]) -> str:
        segment = match.group(0)
        for sym, cmd in UNICODE_TO_LATEX.items():
            if sym in segment:
                segment = segment.replace(sym, cmd + " ")
        return segment

    return INLINE_DOLLAR_RE.sub(_replace_math, text)


def normalize_display_math(text: str) -> str:
    """Wrap display math blocks in canonical $$...$$ and normalize math symbols."""
    stripped = text.strip()
    if not stripped:
        return ""
    inner = stripped
    if inner.startswith("$$") and inner.endswith("$$"):
        inner = inner[2:-2].strip()
    elif inner.startswith("$") and inner.endswith("$"):
        inner = inner[1:-1].strip()

    for sym, cmd in UNICODE_TO_LATEX.items():
        if sym in inner:
            inner = inner.replace(sym, f"{cmd} ")
    inner = re.sub(r"\s{2,}", " ", inner).strip()
    return f"$$\n{inner}\n$$"


class SpecializedExtractorSuite:
    """Runs specialized English text, LaTeX math, and table extractors per block."""

    def __init__(
        self,
        settings: Settings,
        ocr_fn: OCRCallable | None = None,
        math_ocr_fn: MathOCRCallable | None = None,
        boxed_ocr_fn: BoxedOCRCallable | None = None,
    ) -> None:
        self.settings = settings
        self.ocr_fn = ocr_fn
        self.boxed_ocr_fn = boxed_ocr_fn
        self.math_ocr_fn = math_ocr_fn

        if self.ocr_fn is None and self.boxed_ocr_fn is None and settings.ocr_backend in (
            "auto",
            "paddleocr",
            "rapidocr",
        ):
            if settings.ocr_backend == "paddleocr":
                self.ocr_fn = _try_build_paddle_ocr()
            else:
                self.ocr_fn = _try_build_paddle_ocr()
                if self.ocr_fn is None:
                    self.boxed_ocr_fn = _try_build_rapid_ocr()

        if self.math_ocr_fn is None and (
            settings.math_backend in ("texify", "unimernet")
            or (settings.math_backend == "auto" and _has_texify_local_weights())
        ):
            self.math_ocr_fn = _try_build_texify_ocr()

    def enrich_blocks(
        self,
        blocks: list[LayoutBlock],
        page_artifacts: dict[int, PageArtifact],
        pdf_doc: Any | None = None,
    ) -> list[LayoutBlock]:
        page_imgs: dict[int, Image.Image] = {}
        page_ocr_cache: dict[int, tuple[list[TextLine], float]] = {}

        def _get_page_img(page_num: int) -> Image.Image:
            if page_num not in page_imgs:
                art = page_artifacts[page_num]
                page_imgs[page_num] = Image.open(art.render_local_path).convert("RGB")
            return page_imgs[page_num]

        def _crop_block(blk: LayoutBlock) -> Image.Image:
            art = page_artifacts[blk.page]
            img = _get_page_img(blk.page)
            x0, y0, x1, y1 = blk.bbox.to_pixel_box(dpi=art.render_dpi)
            return img.crop((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)))

        def _run_page_boxed_ocr(page_num: int) -> tuple[list[TextLine], float]:
            if page_num not in page_ocr_cache:
                assert self.boxed_ocr_fn is not None
                art = page_artifacts[page_num]
                img = _get_page_img(page_num)
                page_obj = pdf_doc[page_num - 1] if pdf_doc is not None else None
                h_bars = _extract_horizontal_bars_from_page(page_obj, img, art.render_dpi)
                origin = BBox(
                    page=page_num, x0=0.0, y0=0.0, x1=art.width_pt, y1=art.height_pt
                )
                page_ocr_cache[page_num] = self.boxed_ocr_fn(
                    img, origin, art.render_dpi, h_bars=h_bars
                )
            return page_ocr_cache[page_num]

        for blk in blocks:
            art = page_artifacts.get(blk.page)
            if art is None:
                continue

            if blk.block_type in (BlockType.QUESTION_HEADER, BlockType.BODY_TEXT):
                if blk.lines:
                    for ln in blk.lines:
                        ln.text = normalize_inline_math_unicode(ln.text)
                    blk.text = "\n".join(ln.text for ln in blk.lines)
                elif art.page_type in (PageType.SCANNED, PageType.MIXED):
                    if self.boxed_ocr_fn is not None:
                        all_lines, page_conf = _run_page_boxed_ocr(blk.page)
                        matched = [
                            ln
                            for ln in all_lines
                            if blk.bbox.x0 - 6.0 <= ((ln.bbox.x0 + ln.bbox.x1) * 0.5) <= blk.bbox.x1 + 6.0
                            and blk.bbox.y0 - 6.0 <= ((ln.bbox.y0 + ln.bbox.y1) * 0.5) <= blk.bbox.y1 + 6.0
                        ]
                        blk.lines = matched
                        blk.text = "\n".join(ln.text for ln in matched)
                        blk.confidence = (
                            min(ln.confidence for ln in matched)
                            if matched
                            else page_conf
                        )
                    elif self.ocr_fn is not None:
                        lines, conf = self.ocr_fn(_crop_block(blk))
                        blk.lines = [
                            TextLine(
                                text=normalize_inline_math_unicode(t.strip()),
                                bbox=blk.bbox,
                                confidence=conf,
                            )
                            for t in lines
                            if t.strip()
                        ]
                        blk.text = "\n".join(ln.text for ln in blk.lines)
                        blk.confidence = conf
                    else:
                        blk.text = "[OCR_REQUIRED]"
                        blk.lines = [
                            TextLine(text="[OCR_REQUIRED]", bbox=blk.bbox, confidence=0.0)
                        ]
                        blk.confidence = 0.0

            elif blk.block_type == BlockType.MATH_BLOCK:
                if blk.text.strip():
                    blk.latex = normalize_display_math(blk.text)
                    blk.text = blk.latex
                    blk.lines = [
                        TextLine(
                            text=blk.latex,
                            bbox=blk.bbox,
                            is_math=True,
                            confidence=blk.confidence,
                        )
                    ]
                elif self.math_ocr_fn is not None:
                    latex, conf = self.math_ocr_fn(_crop_block(blk))
                    blk.latex = normalize_display_math(latex) if latex else ""
                    blk.text = blk.latex or "[MATH_OCR_REQUIRED]"
                    blk.confidence = conf
                    blk.lines = [
                        TextLine(
                            text=blk.text,
                            bbox=blk.bbox,
                            is_math=True,
                            confidence=conf,
                        )
                    ]
                else:
                    blk.text = "[MATH_OCR_REQUIRED]"
                    blk.confidence = 0.0

            elif blk.block_type == BlockType.TABLE:
                if not blk.table_json and blk.table_html:
                    blk.table_json = self._html_to_json(blk.table_html)
                elif blk.table_json and not blk.table_html:
                    rows = blk.table_json.get("rows", []) if isinstance(blk.table_json, dict) else []
                    blk.table_html = self._rows_to_html(rows)
                elif not blk.table_html and not blk.table_json:
                    blk.table_html = "<table></table>"
                    blk.table_json = {"rows": [], "row_count": 0}
                    blk.confidence = min(blk.confidence, 0.5)

        for img in page_imgs.values():
            img.close()

        return blocks

    @staticmethod
    def _rows_to_html(rows: list[list[str]]) -> str:
        if not rows:
            return "<table></table>"
        parts = ["<table>"]
        for r_idx, row in enumerate(rows):
            tag = "th" if r_idx == 0 else "td"
            cells = "".join(f"<{tag}>{html.escape(str(c))}</{tag}>" for c in row)
            parts.append(f"<tr>{cells}</tr>")
        parts.append("</table>")
        return "".join(parts)

    @staticmethod
    def _html_to_json(table_html: str) -> dict:
        row_matches = re.findall(r"<tr[^>]*>(.*?)</tr>", table_html, flags=re.IGNORECASE | re.DOTALL)
        rows: list[list[str]] = []
        for rm in row_matches:
            cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", rm, flags=re.IGNORECASE | re.DOTALL)
            rows.append([re.sub(r"<[^>]+>", "", c).strip() for c in cells])
        return {"rows": rows, "row_count": len(rows)}
