from __future__ import annotations

import html
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image

from stem_pipeline.config import PROJECT_ROOT, Settings
from stem_pipeline.models import BBox, BlockType, LayoutBlock, PageArtifact, PageType, TextLine

PPOCR_V6_MEDIUM_DIR = PROJECT_ROOT / "models" / "ppocr_v6_medium"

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
    "∫": r"\int",
    "∬": r"\iint",
    "∮": r"\oint",
    "∂": r"\partial",
    "∇": r"\nabla",
    "∏": r"\prod",
    "→": r"\to",
    "⇒": r"\Rightarrow",
    "⇔": r"\Leftrightarrow",
    "∀": r"\forall",
    "∃": r"\exists",
    "∈": r"\in",
    "∉": r"\notin",
    "⊂": r"\subset",
    "⊆": r"\subseteq",
    "∪": r"\cup",
    "∩": r"\cap",
    "∅": r"\emptyset",
    "⊥": r"\perp",
    "∥": r"\parallel",
    "≅": r"\cong",
    "∼": r"\sim",
    "∝": r"\propto",
    "≡": r"\equiv",
    "∠": r"\angle",
}

INLINE_DOLLAR_RE = re.compile(r"(\$\$[\s\S]*?\$\$|\$[^$\n]+\$)")
OPTION_LABEL_RE = re.compile(r"^\([A-Da-d1-4]\)$")
SUBSCRIPT_VAR_RE = re.compile(r"\b([abcxyzpqrABCXYZ])([0-9])\b")
BENIGN_MARKER_RE = re.compile(
    r"^\s*(?:\([a-zA-Z0-9ivxIVX]+\)|[a-zA-Z0-9]+\.|[,.:;!?()\[\]])\s*$"
)
HIGH_RISK_MATH_RE = re.compile(r"[0-9+\-*/=<>^_±×÷≤≥≠°√θ∠₹]")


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


class _RapidOCRTupleAdapter:
    """Wrap rapidocr v3 OCRResult into legacy ([(box, txt, score), ...], None) tuple contract."""

    def __init__(self, engine: Any) -> None:
        self._engine = engine

    def raw_call(self, img: Any, **kwargs: Any) -> Any:
        return self._engine(img, **kwargs)

    def __call__(self, img: Any, **kwargs: Any) -> tuple[list[tuple[Any, ...]], None]:
        res = self._engine(img, **kwargs)
        if res is None:
            return [], None
        if isinstance(res, tuple):
            return res[0] or [], None
        txts = getattr(res, "txts", None)
        scores = getattr(res, "scores", None)
        if txts is None or scores is None:
            return [], None
        boxes = getattr(res, "boxes", None)
        if boxes is None:
            return [(str(txt), float(score)) for txt, score in zip(txts, scores)], None
        out: list[tuple[Any, str, float]] = []
        for box, txt, score in zip(boxes, txts, scores):
            box_list = box.tolist() if hasattr(box, "tolist") else box
            out.append((box_list, str(txt), float(score)))
        return out, None


def _extract_text_and_conf(res: Any, joiner: str = " ") -> tuple[str, float]:
    """Normalize outputs from rapidocr v3 OCRResult, 3-tuple det+rec, or 2-tuple rec-only results."""
    if res is None:
        return "", 0.0
    if hasattr(res, "txts") and getattr(res, "txts", None):
        txts = [str(t).strip() for t in res.txts if str(t).strip()]
        scores = getattr(res, "scores", None) or []
        return joiner.join(txts), (min(float(s) for s in scores) if scores else 0.0)
    if isinstance(res, tuple) and res[0]:
        txts_out: list[str] = []
        confs_out: list[float] = []
        for item in res[0]:
            if not isinstance(item, (list, tuple)):
                continue
            if len(item) >= 3:
                t = str(item[1]).strip()
                c = float(item[2])
            elif len(item) == 2:
                t = str(item[0]).strip()
                c = float(item[1])
            else:
                continue
            if t:
                txts_out.append(t)
                confs_out.append(c)
        if txts_out:
            return joiner.join(txts_out), min(confs_out)
    return "", 0.0


def _run_rec_only(engine: Any, img_arr: np.ndarray, joiner: str = " ") -> tuple[str, float]:
    """Run recognition directly on a pre-cropped single line or symbol strip (skips DBNet detection)."""
    try:
        if isinstance(engine, _RapidOCRTupleAdapter):
            res = engine.raw_call(img_arr, use_det=False, use_cls=False, use_rec=True)
        else:
            res = engine(img_arr, use_det=False, use_cls=False, use_rec=True)
    except TypeError:
        res = engine(img_arr)
    return _extract_text_and_conf(res, joiner=joiner)


@lru_cache(maxsize=1)
def _get_rapid_ocr_v4_engine():
    """Independent PP-OCRv4 engine (secondary consensus voter and fallback)."""
    from rapidocr_onnxruntime import RapidOCR  # type: ignore

    return RapidOCR(use_angle_cls=False, limit_side_len=3600)


@lru_cache(maxsize=1)
def _get_rapid_ocr_v6_medium_engine():
    """Primary offline PP-OCRv6_medium engine when local ONNX weights are installed."""
    det_path = PPOCR_V6_MEDIUM_DIR / "PP-OCRv6_det_medium.onnx"
    rec_path = PPOCR_V6_MEDIUM_DIR / "PP-OCRv6_rec_medium.onnx"
    if not (det_path.is_file() and rec_path.is_file()):
        return None
    try:
        from rapidocr import RapidOCR  # type: ignore

        eng = RapidOCR(
            params={
                "Det.model_path": str(det_path),
                "Rec.model_path": str(rec_path),
                "Global.use_cls": False,
                "Det.limit_side_len": 3600,
                "Det.limit_type": "max",
            }
        )
        return _RapidOCRTupleAdapter(eng)
    except Exception:
        return None


@lru_cache(maxsize=1)
def _get_rapid_ocr_v6_engine():
    """Offline PP-OCRv6 engine (prefers local medium weights, else bundled v6_small)."""
    med = _get_rapid_ocr_v6_medium_engine()
    if med is not None:
        return med
    try:
        from rapidocr import RapidOCR  # type: ignore

        return _RapidOCRTupleAdapter(RapidOCR(params={"Global.use_cls": False}))
    except Exception:
        return None


@lru_cache(maxsize=1)
def _get_rapid_ocr_engine():
    """Primary OCR engine: prefers local PP-OCRv6_medium, falls back to PP-OCRv4."""
    return _get_rapid_ocr_v6_medium_engine() or _get_rapid_ocr_v4_engine()


def _get_secondary_consensus_engine():
    """Return an architecturally independent engine for dual-engine math consensus."""
    if _get_rapid_ocr_v6_medium_engine() is not None:
        try:
            return _get_rapid_ocr_v4_engine()
        except Exception:
            return None
    return _get_rapid_ocr_v6_engine()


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
            if h <= 2.5 and 4.0 <= w <= 65.0:
                if float(rect.y0) > page_h * 0.05 and float(rect.y1) < page_h * 0.94:
                    if w < page_w * 0.25:
                        bars.append((float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)))
        if bars:
            return bars

    if page_img is not None:
        gray = np.array(page_img.convert("L"))
        ink = gray < 180
        h_px, w_px = ink.shape
        scale = 72.0 / float(dpi)
        min_w_px = max(12, int(round(6.0 / scale)))
        max_w_px = int(round(60.0 / scale))
        max_h_px = max(4, int(round(2.5 / scale)))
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
                    above_ink = ink[max(0, y - 2), s:e].mean() if y >= 2 else 0.0
                    below_ink = ink[min(h_px - 1, y + max_h_px), s:e].mean()
                    if above_ink < 0.25 and below_ink < 0.25:
                        bars.append((s * scale, y * scale, e * scale, (y + 1) * scale))
    return bars


def _clean_math_token(text: str) -> str:
    t = text.strip()
    t = re.sub(r"(?:(?<=\d)|(?<!\w))T\s*r\s*\^?\s*([23])\b", r"\\pi r^\1", t)
    t = re.sub(r"(?:(?<=\d)|(?<!\w))T\s*r\b", r"\\pi r", t)
    t = re.sub(r"(π|\\pi)\s*r\s*\^?\s*([23])\b", r"\\pi r^\2", t)
    t = re.sub(r"\br\s*([23])\b", r"r^\1", t)
    t = SUBSCRIPT_VAR_RE.sub(r"\1_\2", t)
    for sym, cmd in UNICODE_TO_LATEX.items():
        if sym in t:
            t = t.replace(sym, f"{cmd} ")
    t = re.sub(r"√\s*([a-zA-Z0-9]+)", r"\\sqrt{\1}", t)
    t = t.replace("√", r"\sqrt")
    t = re.sub(r"(?<!\\)\b(sin|cos|tan|cot|sec|csc)\^([0-9a-zA-Z]+)", r"\\\1^\2", t)
    t = re.sub(r"(?<!\\)\bcosec\^([0-9a-zA-Z]+)", r"\\text{cosec}^\1", t)
    t = re.sub(r"\^([0-9a-zA-Z])\s+\1(?=\s|$|[^0-9])", r"^\1", t)
    if r"\theta" in t or "θ" in t:
        t = re.sub(
            r"(\\?(?:sin|cos|tan|cot|sec|cosec|csc)(?:\^[0-9a-zA-Z]+)?\s+)0(?=\s|$|[+\-=)])",
            r"\1\\theta",
            t,
        )
    t = re.sub(r"(\\?(?:sec|cosec|csc)\^[0-9a-zA-Z]+\s*)0(?=\s*[-+]\s*1\b)", r"\1\\theta", t)
    return re.sub(r"\s{2,}", " ", t).strip()


def _refine_cjk_and_low_conf_items(
    raw_items: list[list[Any]],
    page_img: Image.Image | None,
    dpi: int,
    fallback_engine: Any | None = None,
) -> list[list[Any]]:
    """Re-recognize CJK hallucinations (e.g. '去' for '≠') or low-conf tokens using the secondary engine."""
    if page_img is None or not raw_items:
        return raw_items
    eng = fallback_engine if fallback_engine is not None else _get_secondary_consensus_engine()
    if eng is None:
        return raw_items

    scale = float(dpi) / 72.0
    refined_count = 0
    for it in raw_items:
        if refined_count >= 24:
            break
        txt = it[4]
        conf = float(it[5])
        has_cjk = bool(re.search(r"[\u4e00-\u9fff]", txt))
        is_low_conf_prose = len(txt.strip()) > 3 and conf < 0.78
        is_tiny_low_conf = len(txt.strip()) <= 3 and conf < 0.75
        if not has_cjk and not is_low_conf_prose and not is_tiny_low_conf:
            continue
        if not has_cjk and (
            txt.strip() == "π" or bool(re.search(r"[A-Za-z0-9αβγθΑ-Ω]\?", txt))
        ):
            continue
        w_pt = it[2] - it[0]
        h_pt = it[3] - it[1]
        if w_pt < 3.0 or h_pt < 3.0:
            continue

        px0 = max(0, int(round((it[0] - 4.0) * scale)))
        py0 = max(0, int(round((it[1] - 4.0) * scale)))
        px1 = min(page_img.width, int(round((it[2] + 4.0) * scale)))
        py1 = min(page_img.height, int(round((it[3] + 4.0) * scale)))
        if px1 - px0 < 6 or py1 - py0 < 6:
            continue

        crop = page_img.crop((px0, py0, px1, py1))
        if min(crop.width, crop.height) < 42:
            up = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.BICUBIC)
            crop.close()
            crop = up
        padded = Image.new("RGB", (crop.width + 48, crop.height + 48), (255, 255, 255))
        padded.paste(crop, (24, 24))
        crop.close()

        refined_count += 1
        try:
            res = eng(np.array(padded))
        finally:
            padded.close()

        cand_txt, cand_conf = _extract_text_and_conf(res, joiner=" ")
        if not cand_txt:
            continue
        cand_has_cjk = bool(re.search(r"[\u4e00-\u9fff]", cand_txt))
        if (has_cjk and not cand_has_cjk and cand_conf >= 0.70) or (
            not cand_has_cjk and cand_conf > conf + 0.03
        ):
            it[4] = cand_txt
            it[5] = cand_conf

    return raw_items


def _recover_superscripts_on_raw_items(
    raw_items: list[list[Any]],
    page_img: Image.Image | None,
    dpi: int,
    ocr_engine: Any | None,
    origin_bbox: BBox,
) -> list[list[Any]]:
    """Detect raised superscript glyphs at 300 DPI and restore base^{exp} tokens."""
    if page_img is None or ocr_engine is None or not raw_items:
        return raw_items

    scale = float(dpi) / 72.0
    pad_top = max(8, int(round(14.0 * dpi / 300.0)))
    min_tall_h = max(10, int(round(18.0 * dpi / 300.0)))
    min_tall_w = max(4, int(round(6.0 * dpi / 300.0)))
    min_sup_w = max(6, int(round(10.0 * dpi / 300.0)))
    min_sup_h = max(8, int(round(14.0 * dpi / 300.0)))
    min_hi_w = max(8, int(round(14.0 * dpi / 300.0)))
    min_hi_h = max(10, int(round(18.0 * dpi / 300.0)))

    def _ocr_isolated_glyph(
        crop_gray: Image.Image, sx0: int, sy0: int, sx1: int, sy1: int
    ) -> tuple[str, float] | None:
        sub = crop_gray.crop(
            (max(0, sx0 - 4), max(0, sy0 - 4), min(crop_gray.width, sx1 + 5), min(crop_gray.height, sy1 + 5))
        )
        up = sub.resize((max(2, sub.width * 2), max(2, sub.height * 2)), Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (up.width + 60, up.height + 60), (255, 255, 255))
        canvas.paste(up.convert("RGB"), (30, 30))
        res, _ = ocr_engine(np.array(canvas))
        sub.close()
        up.close()
        canvas.close()
        if not res:
            return None
        return str(res[0][1]).strip(), float(res[0][2])

    for it in raw_items:
        txt = it[4]
        if not txt or len(txt) < 2 or OPTION_LABEL_RE.match(txt) or "^" in txt or r"\frac" in txt:
            continue
        if not re.search(r'[\d"?²³αβγθΑ-Ωπ]|Tr\b', txt):
            continue

        px0 = max(0, int(round(it[0] * scale)) - 4)
        py0 = max(0, int(round(it[1] * scale)) - pad_top)
        px1 = min(page_img.width, int(round(it[2] * scale)) + 6)
        py1 = min(page_img.height, int(round(it[3] * scale)) + 4)
        if px1 - px0 < 12 or py1 - py0 < 12:
            continue

        crop = page_img.crop((px0, py0, px1, py1)).convert("L")
        arr = np.array(crop) < 180
        cols = np.where(arr.sum(axis=0) > 0)[0]
        if len(cols) == 0:
            crop.close()
            continue

        segs: list[tuple[int, int]] = []
        s = p = int(cols[0])
        for c in cols[1:]:
            ci = int(c)
            if ci - p > 1:
                segs.append((s, p))
                s = ci
            p = ci
        segs.append((s, p))

        segs_info: list[tuple[int, int, int, int, int, int]] = []
        tall_bots: list[int] = []
        tall_tops: list[int] = []
        for sx0, sx1 in segs:
            ys = np.where(arr[:, sx0 : sx1 + 1].sum(axis=1) > 0)[0]
            if len(ys) == 0:
                continue
            sy0, sy1 = int(ys[0]), int(ys[-1])
            sw, sh = sx1 - sx0 + 1, sy1 - sy0 + 1
            segs_info.append((sx0, sy0, sx1, sy1, sw, sh))
            if sh >= min_tall_h and sw >= min_tall_w:
                tall_bots.append(sy1)
                tall_tops.append(sy0)

        if not tall_bots:
            crop.close()
            continue

        base_y = float(np.median(tall_bots))
        top_y = float(np.median(tall_tops))
        body_h = max(10.0, base_y - top_y)

        sup_candidates: list[tuple[float, str, tuple[int, int, int, int, int, int]]] = []
        for idx, (sx0, sy0, sx1, sy1, sw, sh) in enumerate(segs_info):
            if idx == 0:
                continue
            lifted = base_y - sy1
            if lifted < body_h * 0.35 or sy0 > top_y - 2 or sw < min_sup_w or sh < min_sup_h:
                continue
            if sh < min_hi_h and sw < min_hi_w:
                continue
            prev_seg = segs_info[idx - 1]
            if (prev_seg[3] - sy1) < max(4, int(round(6.0 * dpi / 300.0))):
                continue

            pred = _ocr_isolated_glyph(crop, sx0, sy0, sx1, sy1)
            if not pred:
                continue
            exp_txt, exp_conf = pred
            if not re.match(r"^[0-9a-zA-Z]$", exp_txt) or exp_conf < 0.70:
                continue

            cx_frac = ((sx0 + sx1) * 0.5) / float(max(1, crop.width))
            sup_candidates.append((cx_frac, exp_txt, prev_seg))

        if not sup_candidates:
            crop.close()
            continue

        out = txt
        orig_len = max(1, len(txt))
        for cx_frac, exp_txt, prev_seg in reversed(sup_candidates):
            approx = min(len(out), int(round(cx_frac * orig_len)))
            lo = max(0, approx - 8)
            hi = min(len(out), approx + 8)
            window = out[lo:hi]

            m1 = list(re.finditer(r'([A-Za-z0-9αβγθΑ-Ω])(["?²³])(?![\^])', window))
            if m1:
                best = min(m1, key=lambda m: abs((lo + m.start(2)) - approx))
                if abs((lo + best.start(2)) - approx) <= 6:
                    s_pos, e_pos = lo + best.start(), lo + best.end()
                    out = out[:s_pos] + f"{best.group(1)}^{exp_txt}" + out[e_pos:]
                    continue

            # Never raise the trailing digit before a degree sign (e.g. 90° -> $9^0$°)
            m2 = list(
                re.finditer(
                    rf"(?<!\^)([A-Za-z0-9αβγθΑ-Ω])([ \t]?){re.escape(exp_txt)}(?=$|[^A-Za-z0-9^²³°\u00ba])",
                    window,
                )
            )
            if m2:
                best = min(m2, key=lambda m: abs((lo + m.end()) - approx))
                if abs((lo + best.end()) - approx) <= 6:
                    s_pos, e_pos = lo + best.start(), lo + best.end()
                    out = out[:s_pos] + f"{best.group(1)}^{exp_txt}" + out[e_pos:]
                    continue

            base_hint: str | None = None
            base_pred = _ocr_isolated_glyph(crop, prev_seg[0], prev_seg[1], prev_seg[2], prev_seg[3])
            if base_pred and base_pred[0]:
                last_ch = base_pred[0][-1]
                if re.match(r"[A-Za-z0-9αβγθΑ-Ω]", last_ch):
                    base_hint = last_ch
            if base_hint:
                m3 = list(
                    re.finditer(
                        rf"(?<!\^){re.escape(base_hint)}(?=$|[^A-Za-z0-9^²³°\u00ba])",
                        window,
                    )
                )
                if m3:
                    best = min(m3, key=lambda m: abs((lo + m.end()) - approx))
                    if abs((lo + best.end()) - approx) <= 5:
                        ins_pos = lo + best.end()
                        out = out[:ins_pos] + f"^{exp_txt}" + out[ins_pos:]
                        continue

        crop.close()
        if out != txt and float(it[5]) < 0.85:
            it[5] = min(float(it[5]), 0.84)
        it[4] = out

    return raw_items


def _format_inline_powers(text: str) -> str:
    """Format unit powers as cm²/cm³ and algebraic powers outside $...$ as canonical LaTeX."""
    text = re.sub(r"\b(cm|mm|km|dm)\^2\b", r"\1²", text)
    text = re.sub(r"\b(cm|mm|km|dm)\^3\b", r"\1³", text)
    text = re.sub(r"(\d\s+m|\bin\s+m)\^2\b", r"\1²", text)
    text = re.sub(r"(\d\s+m|\bin\s+m)\^3\b", r"\1³", text)

    parts = INLINE_DOLLAR_RE.split(text)
    out_parts: list[str] = []
    for part in parts:
        if not part:
            continue
        if (part.startswith("$") and part.endswith("$")) or "^" not in part:
            out_parts.append(part)
            continue

        def _wrap_power(m: re.Match[str]) -> str:
            tok = m.group(0)
            tok = re.sub(r"(?<!\\)\b(sin|cos|tan|cot|sec|csc)\^", r"\\\1^", tok)
            tok = re.sub(r"(?<!\\)\bcosec\^", r"\\text{cosec}^", tok)
            for sym, cmd in UNICODE_TO_LATEX.items():
                if sym in tok:
                    tok = tok.replace(sym, f"{cmd} ")
            return f"${tok.strip()}$"

        out_parts.append(
            re.sub(r"\\?[A-Za-z0-9αβγθΑ-Ω]+\^[0-9a-zA-Z]+(?:[A-Za-zαβγθΑ-Ω]*)", _wrap_power, part)
        )
    return "".join(out_parts)


def _detect_equals_in_gap(
    page_img: Image.Image | None,
    x0_pt: float,
    y0_pt: float,
    x1_pt: float,
    y1_pt: float,
    dpi: int,
) -> bool:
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
    peaks: list[int] = []
    in_peak = False
    for idx, val in enumerate(row_frac):
        if val >= 0.30 and not in_peak:
            peaks.append(idx)
            in_peak = True
        elif val < 0.15:
            in_peak = False
    return len(peaks) == 2


def _detect_comma_in_gap(
    page_img: Image.Image | None,
    x0_pt: float,
    y0_pt: float,
    x1_pt: float,
    y1_pt: float,
    dpi: int,
) -> bool:
    if page_img is None or x1_pt - x0_pt < 2.0:
        return False
    scale = float(dpi) / 72.0
    px0 = max(0, int(round(x0_pt * scale)))
    py0 = max(0, int(round(y0_pt * scale)))
    px1 = min(page_img.width, int(round(x1_pt * scale)))
    py1 = min(page_img.height, int(round((y1_pt + 3.0) * scale)))
    if px1 - px0 < 4 or py1 - py0 < 10:
        return False

    crop = np.array(page_img.crop((px0, py0, px1, py1)).convert("L"))
    ink = crop < 190
    h_px, _w_px = ink.shape
    top_ink = int(ink[: max(1, int(h_px * 0.45)), :].sum())
    if top_ink > 6:
        return False
    bot_ink = ink[int(h_px * 0.50) :, :]
    xs = np.where(bot_ink.sum(axis=0) > 0)[0]
    ys = np.where(bot_ink.sum(axis=1) > 0)[0]
    if len(xs) == 0 or len(ys) == 0:
        return False
    w_span = int(xs[-1] - xs[0] + 1)
    h_span = int(ys[-1] - ys[0] + 1)
    return 2 <= w_span <= max(16, int(round(5.0 * scale))) and 3 <= h_span <= max(24, int(round(7.0 * scale)))


def _iter_ink_glyph_components(
    page_img: Image.Image | None,
    x0_pt: float,
    y0_pt: float,
    x1_pt: float,
    y1_pt: float,
    dpi: int,
    min_gap_px: int = 4,
) -> list[np.ndarray]:
    if page_img is None or x1_pt <= x0_pt or y1_pt <= y0_pt:
        return []
    scale = float(dpi) / 72.0
    px0 = max(0, int(round(x0_pt * scale)))
    py0 = max(0, int(round(y0_pt * scale)))
    px1 = min(page_img.width, int(round(x1_pt * scale)))
    py1 = min(page_img.height, int(round(y1_pt * scale)))
    if px1 - px0 < 8 or py1 - py0 < 12:
        return []

    crop = np.array(page_img.crop((px0, py0, px1, py1)).convert("L"))
    ink = crop < 180
    col_has = ink.any(axis=0)
    out: list[np.ndarray] = []
    in_c = False
    gap = 0
    st = 0
    en = 0
    for x in range(len(col_has)):
        if col_has[x]:
            if not in_c:
                st = x
                in_c = True
            gap = 0
            en = x
        elif in_c:
            gap += 1
            if gap >= min_gap_px:
                sub = ink[:, st : en + 1]
                ys = np.where(sub.any(axis=1))[0]
                if len(ys):
                    out.append(sub[int(ys[0]) : int(ys[-1]) + 1, :])
                in_c = False
    if in_c:
        sub = ink[:, st : en + 1]
        ys = np.where(sub.any(axis=1))[0]
        if len(ys):
            out.append(sub[int(ys[0]) : int(ys[-1]) + 1, :])
    return out


def _is_rupee_glyph(glyph: np.ndarray, scale: float) -> bool:
    """Detect Indian Rupee sign '₹' (U+20B9): double top bars + no bottom bar + no lower-left stem."""
    gh, gw = glyph.shape
    if gw < max(8, int(round(2.5 * scale))) or gw > max(48, int(round(13.0 * scale))):
        return False
    if gh < max(16, int(round(5.0 * scale))) or gh > max(70, int(round(20.0 * scale))):
        return False
    row_cov = glyph.mean(axis=1)
    top_half = row_cov[: max(3, int(gh * 0.48))]
    high = top_half >= 0.62
    runs = int(np.sum(np.diff(np.concatenate(([False], high, [False])).astype(np.int8)) == 1))
    if not (runs >= 2 and float(top_half.min()) <= 0.42):
        return False
    if float(row_cov[int(gh * 0.82) :].max()) >= 0.55:
        return False
    lower_left_stem = glyph[int(gh * 0.52) :, : max(2, int(gw * 0.22))]
    if float((lower_left_stem.sum(axis=1) > 0).mean()) > 0.50:
        return False
    lower = glyph[int(gh * 0.52) :, :]
    mid_x = max(1, gw // 2)
    return float(lower[:, mid_x:].mean()) >= 0.12


def _has_rupee_glyph_in_window(
    page_img: Image.Image | None,
    x0_pt: float,
    y0_pt: float,
    x1_pt: float,
    y1_pt: float,
    dpi: int,
) -> bool:
    scale = float(dpi) / 72.0
    return any(
        _is_rupee_glyph(g, scale)
        for g in _iter_ink_glyph_components(page_img, x0_pt, y0_pt, x1_pt, y1_pt, dpi)
    )


def _is_angle_glyph(glyph: np.ndarray, scale: float) -> bool:
    """Detect angle symbol '∠' (U+2220): flat base bar + right-leaning ray + low left vertical stem."""
    gh, gw = glyph.shape
    if gw < max(8, int(round(2.8 * scale))) or gw > max(64, int(round(18.0 * scale))):
        return False
    if gh < max(12, int(round(4.0 * scale))) or gh > max(64, int(round(18.0 * scale))):
        return False
    row_cov = glyph.mean(axis=1)
    top_slice = glyph[: max(2, int(gh * 0.25)), :]
    bot_slice = glyph[int(gh * 0.75) :, :]
    if float(row_cov[int(gh * 0.75) :].max()) < 0.68:
        return False
    if float(row_cov[: max(2, int(gh * 0.25))].max()) > 0.42:
        return False
    left_strip = glyph[: max(2, int(gh * 0.80)), : max(2, int(gw * 0.22))]
    if float((left_strip.sum(axis=1) > 0).mean()) > 0.45:
        return False
    _ty, tx = np.where(top_slice)
    _by, bx = np.where(bot_slice)
    if len(tx) == 0 or len(bx) == 0:
        return False
    return float(tx.mean()) > float(bx.mean()) + (gw * 0.12)


def _has_angle_glyph_in_window(
    page_img: Image.Image | None,
    x0_pt: float,
    y0_pt: float,
    x1_pt: float,
    y1_pt: float,
    dpi: int,
) -> bool:
    scale = float(dpi) / 72.0
    return any(
        _is_angle_glyph(g, scale)
        for g in _iter_ink_glyph_components(page_img, x0_pt, y0_pt, x1_pt, y1_pt, dpi)
    )


def _recover_rupee_and_angle_in_line(
    text: str,
    gx0: float,
    gy0: float,
    gx1: float,
    gy1: float,
    page_img: Image.Image | None,
    dpi: int,
) -> str:
    """Recover dropped/corrupted UTF-8 '₹' and '∠' symbols using exact 300 DPI crop geometry."""
    if page_img is None or not text:
        return text

    line_w = max(20.0, gx1 - gx0)
    win_pad = max(38.0, line_w * 0.22)

    rupee_pat = re.compile(
        r"(?:\s{2,}|(?:\s+|^)(?:\?|F|天|于|¥)\s+|(?:(?<=\bof)|(?<=\bfor)|(?<=\bby)|(?<=\bhas))\s+(?=\d{1,2},\d{2},\d{3}\b))(?=\d[\d,oO]*)"
    )
    if rupee_pat.search(text):
        n_len = max(1, len(text))

        def _rep_rupee(m: re.Match[str]) -> str:
            est_x = gx0 + (m.start() / n_len) * line_w
            if _has_rupee_glyph_in_window(
                page_img, est_x - win_pad, gy0 - 4.0, est_x + win_pad, gy1 + 4.0, dpi
            ):
                return "₹ " if m.start() == 0 else " ₹ "
            return m.group(0)

        text = rupee_pat.sub(_rep_rupee, text)

    angle_pat = re.compile(
        r"(?:\s{2,}|(?:\s+|^)Z\s*(?=[A-Z]{2,3}\b)|(?:\s+|^)Z\s+(?=[A-Z]\b)|(?:(?<=\bIf)|(?<=\bthen)|(?<=\bthat)|(?<=\band)|(?<==))\s+(?=(?:[A-Z]{2,3}\b|[A-Z]\s*=)(?!\s*:)))"
    )
    if angle_pat.search(text):
        n_len = max(1, len(text))
        ang_pad = 24.0

        def _rep_angle(m: re.Match[str]) -> str:
            est_x = gx0 + (m.start() / n_len) * line_w
            if _has_angle_glyph_in_window(
                page_img, est_x - ang_pad, gy0 - 4.0, est_x + ang_pad, gy1 + 4.0, dpi
            ):
                return "∠ " if m.start() == 0 else " ∠ "
            return m.group(0)

        text = angle_pat.sub(_rep_angle, text)

    if re.match(r"^\s*[A-Z]{2,3}\s*(?:=|equals\b|is\b)", text):
        if _has_angle_glyph_in_window(page_img, gx0 - 26.0, gy0 - 4.0, gx0 + 20.0, gy1 + 4.0, dpi):
            text = f"∠ {text.lstrip()}"

    return text


def _reconstruct_fractions_and_operators(
    items: list[list[Any]],
    h_bars: list[tuple[float, float, float, float]],
    page_img: Image.Image | None,
    dpi: int,
    ocr_engine: Any | None = None,
) -> list[list[Any]]:
    """Combine stacked (numerator, bar, denominator) OCR items into $\\frac{num}{den}$."""
    if not items or not h_bars:
        for it in items:
            t_s = str(it[4]).strip()
            if t_s == "二":
                it[4] = "="
            elif t_s == "十":
                it[4] = "+"
            elif t_s == "一":
                it[4] = "-"
        return items

    consumed_item_idxs: set[int] = set()
    consumed_bars: set[int] = set()
    synthetic_items: list[list[Any]] = []
    built_regions: list[tuple[float, float, float, float]] = []
    scale = float(dpi) / 72.0

    def _recover_missing_half(
        x0_pt: float, y0_pt: float, x1_pt: float, y1_pt: float
    ) -> tuple[str, float] | None:
        if page_img is None or ocr_engine is None:
            return None
        px0 = max(0, int(round(x0_pt * scale)))
        py0 = max(0, int(round(y0_pt * scale)))
        px1 = min(page_img.width, int(round(x1_pt * scale)))
        py1 = min(page_img.height, int(round(y1_pt * scale)))
        if px1 - px0 < 8 or py1 - py0 < 8:
            return None
        crop = page_img.crop((px0, py0, px1, py1))
        up_factor = 2 if min(crop.width, crop.height) < 50 else 1
        if up_factor == 2:
            up_crop = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.BICUBIC)
            crop.close()
            crop = up_crop
        eff_sc = scale * up_factor
        padded = Image.new("RGB", (crop.width + 32, crop.height + 32), (255, 255, 255))
        padded.paste(crop, (16, 16))
        crop.close()
        res, _ = ocr_engine(np.array(padded))
        if not res:
            padded.close()
            return None
        pad_items: list[list[Any]] = []
        p_origin = BBox(page=1, x0=0.0, y0=0.0, x1=padded.width / eff_sc, y1=padded.height / eff_sc)
        for box, t, c in res:
            clean_t = str(t).strip()
            if not clean_t:
                continue
            xs_p = [float(pt[0]) / eff_sc for pt in box]
            ys_p = [float(pt[1]) / eff_sc for pt in box]
            pad_items.append([min(xs_p), min(ys_p), max(xs_p), max(ys_p), clean_t, float(c)])
        if pad_items:
            pad_items = _recover_superscripts_on_raw_items(
                pad_items, page_img=padded, dpi=dpi * up_factor, ocr_engine=ocr_engine, origin_bbox=p_origin
            )
            pad_items = _refine_cjk_and_low_conf_items(pad_items, page_img=padded, dpi=dpi * up_factor)
            pad_items.sort(key=lambda x: x[0])

        joined_half = " ".join(x[4] for x in pad_items).strip()
        min_half_conf = min((float(x[5]) for x in pad_items), default=0.0)
        if not pad_items or re.match(r"^\.\d", joined_half) or "T" in joined_half or min_half_conf < 0.85:
            sec = _get_secondary_consensus_engine()
            if sec is not None:
                res_sec = sec(np.array(padded))
                j_sec, s_sec = _extract_text_and_conf(res_sec, joiner=" ")
                if j_sec and not re.search(r"[\u4e00-\u9fff]", j_sec) and (
                    not pad_items
                    or re.match(r"^\.\d", joined_half)
                    or ("π" in j_sec and "π" not in joined_half)
                    or s_sec > min_half_conf + 0.05
                ):
                    padded.close()
                    return j_sec, s_sec

        padded.close()
        if not pad_items:
            return None
        return joined_half, min_half_conf

    wide_bars = [b for b in h_bars if (b[2] - b[0]) >= 8.0]
    bars_force_recover: set[tuple[float, float, float, float]] = set()
    for idx, it in enumerate(list(items)):
        ix0, iy0, ix1, iy1, text, conf = it
        if OPTION_LABEL_RE.match(text):
            continue
        overlapping_bars = [
            b
            for b in wide_bars
            if ix0 < b[2]
            and ix1 > b[0]
            and iy0 <= ((b[1] + b[3]) * 0.5) + 12.0
            and iy1 >= ((b[1] + b[3]) * 0.5) - 12.0
            and not ((b[2] - b[0]) < 16.0 and iy0 < ((b[1] + b[3]) * 0.5) - 4.0 and iy1 > ((b[1] + b[3]) * 0.5) + 4.0)
        ]
        disjoint_bars: list[tuple[float, float, float, float]] = []
        for b in sorted(overlapping_bars, key=lambda x: x[0]):
            if not disjoint_bars or b[0] >= disjoint_bars[-1][2] + 2.0:
                disjoint_bars.append(b)
        if len(disjoint_bars) >= 2 and len(text.strip()) <= 12 and "√" not in text:
            for db in disjoint_bars:
                bars_force_recover.add(db)
            consumed_item_idxs.add(idx)
            continue
        if overlapping_bars:
            ob = max(overlapping_bars, key=lambda b: b[2] - b[0])
            ob_w = ob[2] - ob[0]
            has_denom_below = any(
                other_idx != idx
                and items[other_idx][1] >= ob[3] - 4.0
                and (items[other_idx][1] - ob[3]) <= 11.0
                and (ob[0] - 3.0) <= ((items[other_idx][0] + items[other_idx][2]) * 0.5) <= (ob[2] + 3.0)
                for other_idx in range(len(items))
            )
            if ob_w >= 16.0 and has_denom_below and ix0 < ob[0] - 12.0 and (ob[0] - ix0) >= 8.0 and (iy1 - iy0) <= 30.0:
                prefix = _recover_missing_half(ix0 - 1.0, iy0 - 1.0, ob[0] - 2.0, iy1 + 1.0)
                if prefix and prefix[0]:
                    items.append([ix0, iy0, ob[0] - 2.0, iy1, prefix[0], prefix[1]])
                    consumed_item_idxs.add(idx)

    sorted_bars = sorted(enumerate(h_bars), key=lambda kv: kv[1][2] - kv[1][0], reverse=True)
    for b_idx, (bx0, by0, bx1, by1) in sorted_bars:
        bw = bx1 - bx0
        if bw < 5.5:
            continue
        bar_cy_cur = (by0 + by1) * 0.5
        if any(
            bx0 <= r[2] and bx1 >= r[0] and r[1] - 6.0 <= bar_cy_cur <= r[3] + 6.0
            for r in built_regions
        ):
            continue

        num_idxs: list[int] = []
        den_idxs: list[int] = []
        for idx, it in enumerate(items):
            if idx in consumed_item_idxs:
                continue
            ix0, iy0, ix1, iy1, text, _conf = it
            if OPTION_LABEL_RE.match(text):
                continue
            if (iy1 - iy0) > 26.0 or len(text) > 16:
                continue
            icx = (ix0 + ix1) * 0.5
            icy = (iy0 + iy1) * 0.5
            if abs(icy - bar_cy_cur) <= 3.0 and iy0 < bar_cy_cur < iy1:
                continue
            if not (bx0 - 2.5 <= icx <= bx1 + 2.5):
                continue
            if icy < by0 - 1.5 and iy1 <= by0 + 4.0 and (by0 - iy1) <= 11.0:
                num_idxs.append(idx)
            elif icy > by1 + 1.5 and iy0 >= by1 - 4.0 and (iy0 - by1) <= 11.0:
                den_idxs.append(idx)

        def _has_x_overlap(idxs: list[int]) -> bool:
            if len(idxs) < 2:
                return False
            s = sorted(idxs, key=lambda k: items[k][0])
            for a, b in zip(s, s[1:]):
                ov = min(items[a][2], items[b][2]) - max(items[a][0], items[b][0])
                if ov > min(items[a][2] - items[a][0], items[b][2] - items[b][0]) * 0.40:
                    return True
            return False

        recovered_num: tuple[str, float] | None = None
        recovered_den: tuple[str, float] | None = None
        force_both = (bx0, by0, bx1, by1) in bars_force_recover
        if force_both or (den_idxs and not num_idxs) or _has_x_overlap(num_idxs):
            cand_n = _recover_missing_half(bx0 - 3.0, by0 - 18.0, bx1 + 3.0, by0 - 0.5)
            if cand_n:
                recovered_num = cand_n
                consumed_item_idxs.update(num_idxs)
                num_idxs = []
        if force_both or ((num_idxs or recovered_num) and (not den_idxs or _has_x_overlap(den_idxs))):
            cand_d = _recover_missing_half(bx0 - 3.0, by1 + 0.5, bx1 + 3.0, by1 + 18.0)
            if cand_d:
                recovered_den = cand_d
                consumed_item_idxs.update(den_idxs)
                den_idxs = []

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
        min_c = min(confs_used) if confs_used else 0.85

        consumed_item_idxs.update(num_idxs)
        consumed_item_idxs.update(den_idxs)
        consumed_bars.add(b_idx)
        built_regions.append((fx0, by0 - 14.0, fx1, by1 + 14.0))

        latex_tok = f"${minus_prefix}\\frac{{{num_str}}}{{{den_str}}}$"
        synthetic_items.append([fx0, fy0, fx1, fy1, latex_tok, min_c])

    remaining = [it for i, it in enumerate(items) if i not in consumed_item_idxs]
    combined = remaining + synthetic_items

    for it in combined:
        t_s = str(it[4]).strip()
        if t_s == "二":
            it[4] = "="
        elif t_s == "十":
            it[4] = "+"
        elif t_s == "一":
            it[4] = "-"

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
            is_inverted_deg = bool(re.match(r"^(?:\.\d+|[oO]\d+)$", val_txt))
            is_suspicious = val_it[5] < 0.90 or is_inverted_deg
            if not is_suspicious or len(val_txt) > 8:
                continue

            vx0 = max(0, int(round((val_it[0] - 8.0) * scale)))
            vy0 = max(0, int(round((val_it[1] - 6.0) * scale)))
            vx1 = min(page_img.width, int(round((val_it[2] + 10.0) * scale)))
            vy1 = min(page_img.height, int(round((val_it[3] + 6.0) * scale)))
            best_txt: str | None = None
            best_conf: float = 0.0
            if vx1 - vx0 >= 12 and vy1 - vy0 >= 12:
                vcrop = page_img.crop((vx0, vy0, vx1, vy1))
                vup = vcrop.resize((vcrop.width * 2, vcrop.height * 2), Image.Resampling.BICUBIC)
                vcrop.close()
                vpad = Image.new("RGB", (vup.width + 28, vup.height + 28), (255, 255, 255))
                vpad.paste(vup, (14, 14))
                vup.close()
                vres, _ = ocr_engine(np.array(vpad))
                vpad.close()
                vtoks = [
                    (str(txt).strip(), float(conf))
                    for _b, txt, conf in (vres or [])
                    if str(txt).strip()
                ]
                if vtoks:
                    joined_v = "".join(t for t, _c in vtoks)
                    min_vc = min(c for _t, c in vtoks)
                    if not re.match(r"^(?:\.\d+|[oO]\d+)$", joined_v):
                        best_txt, best_conf = joined_v, min_vc

            if best_txt is not None and (is_inverted_deg or best_conf > val_it[5]):
                if re.match(r"^\d+[oO]$", best_txt):
                    best_txt = f"{best_txt[:-1]}°"
                val_it[4] = best_txt
                val_it[5] = best_conf
                continue

            px0 = max(0, int(round((lbl_it[0] - 6.0) * scale)))
            py0 = max(0, int(round((min(lbl_it[1], val_it[1]) - 6.0) * scale)))
            px1 = min(page_img.width, int(round((val_it[2] + 10.0) * scale)))
            py1 = min(page_img.height, int(round((max(lbl_it[3], val_it[3]) + 6.0) * scale)))
            if px1 - px0 < 20 or py1 - py0 < 12:
                continue

            crop = page_img.crop((px0, py0, px1, py1))
            res, _ = ocr_engine(np.array(crop))
            crop.close()
            if not res:
                continue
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
            if (
                len(toks) == 2
                and toks[0][3].isdigit()
                and toks[1][3] in ("O", "o", "0", "°")
                and (toks[1][2] - toks[1][1]) < (toks[0][2] - toks[0][1]) * 0.65
            ):
                val_it[4] = f"{toks[0][3]}°"
                val_it[5] = toks[0][4]
            elif len(toks) == 1 and (not re.match(r"^(?:\.\d+|[oO]\d+)$", toks[0][3])) and (
                is_inverted_deg or toks[0][4] > val_it[5]
            ):
                val_it[4] = toks[0][3]
                val_it[5] = toks[0][4]


def _reverify_short_math_items(
    raw_items: list[list[Any]],
    page_img: Image.Image | None,
    dpi: int,
    ocr_engine: Any | None,
) -> None:
    """Re-verify short low-conf math tokens at 2x bicubic resolution with dual-engine consensus."""
    if page_img is None or ocr_engine is None or not raw_items:
        return
    scale = float(dpi) / 72.0
    sec_engine = _get_secondary_consensus_engine()
    checked = 0
    for it in raw_items:
        if checked >= 20:
            break
        tok = str(it[4]).strip()
        conf = float(it[5])
        if conf >= 0.88 or not tok or len(tok) > 4 or BENIGN_MARKER_RE.match(tok):
            continue
        if not (HIGH_RISK_MATH_RE.search(tok) or SUBSCRIPT_VAR_RE.search(tok)):
            continue
        if (it[2] - it[0]) < 2.0 or (it[3] - it[1]) < 2.0:
            continue
        checked += 1
        sx0 = max(0, int(round((it[0] - 5.0) * scale)))
        sy0 = max(0, int(round((it[1] - 5.0) * scale)))
        sx1 = min(page_img.width, int(round((it[2] + 5.0) * scale)))
        sy1 = min(page_img.height, int(round((it[3] + 5.0) * scale)))
        if sx1 - sx0 < 6 or sy1 - sy0 < 6:
            continue
        tc = page_img.crop((sx0, sy0, sx1, sy1))
        tu = tc.resize((tc.width * 2, tc.height * 2), Image.Resampling.BICUBIC)
        tc.close()

        tp_det = Image.new("RGB", (tu.width + 24, tu.height + 24), (255, 255, 255))
        tp_det.paste(tu, (12, 12))
        arr_det = np.array(tp_det)
        tp_det.close()

        tp_rec = Image.new("RGB", (tu.width + 16, tu.height + 8), (255, 255, 255))
        tp_rec.paste(tu, (8, 4))
        arr_rec = np.array(tp_rec)
        tp_rec.close()
        tu.close()

        res, _ = ocr_engine(arr_det)
        joined = "".join(str(x[1]).strip() for x in (res or []) if str(x[1]).strip())
        min_rc = min(float(x[2]) for x in (res or []) if str(x[1]).strip()) if joined else 0.0
        norm_tok = re.sub(r"[\s，．,]+", "", tok).lower()
        norm_join = re.sub(r"[\s，．,]+", "", joined).lower()

        j_sec, s_sec = "", 0.0
        if sec_engine is not None:
            j_sec, s_sec = _run_rec_only(sec_engine, arr_rec, joiner="")
        nj_sec = re.sub(r"[\s，．,]+", "", j_sec).lower()

        if (
            "√" not in tok
            and joined
            and j_sec
            and norm_join != nj_sec
            and re.search(r"[0-9A-Za-z+\-*/=<>≠≤≥]", norm_join)
            and re.search(r"[0-9A-Za-z+\-*/=<>≠≤≥]", nj_sec)
        ):
            it[5] = min(conf, 0.70)
        elif joined and norm_join == norm_tok and j_sec and nj_sec == norm_tok and min(s_sec, min_rc) >= 0.72:
            it[5] = max(0.90, s_sec, min_rc)
        elif j_sec and nj_sec == norm_tok and max(s_sec, min_rc) >= 0.85:
            it[5] = max(s_sec, min_rc)
        elif joined and min_rc > conf and norm_join == norm_tok:
            it[5] = min_rc
        elif j_sec and nj_sec != norm_tok:
            it[5] = min(conf, 0.70)


def _extract_math_skeleton(text: str) -> str:
    """Extract digits and core arithmetic/comparison operators for cross-engine consensus."""
    s = text.replace("−", "-").replace("–", "-").replace("—", "-")
    for mac, sym in (
        (r"\neq", "≠"),
        (r"\ne", "≠"),
        (r"\leq", "≤"),
        (r"\le", "≤"),
        (r"\geq", "≥"),
        (r"\ge", "≥"),
        (r"\pm", "±"),
        (r"\div", "÷"),
    ):
        s = s.replace(mac, sym)
    s = re.sub(r"\\[A-Za-z]+", "", s)
    return "".join(re.findall(r"[0-9+\-*/=<>≠≤≥±÷]", s))


def _consensus_verify_math_line(
    line_text: str,
    gx0: float,
    gy0: float,
    gx1: float,
    gy1: float,
    line_conf: float,
    page_img: Image.Image | None,
    dpi: int,
) -> float:
    """Cross-check numeric/math lines against an independent secondary offline OCR engine (rec-only)."""
    if page_img is None or not HIGH_RISK_MATH_RE.search(line_text):
        return line_conf
    if r"\frac" in line_text:
        return line_conf
    sk_primary = _extract_math_skeleton(line_text)
    if not sk_primary:
        return line_conf
    sec_engine = _get_secondary_consensus_engine()
    if sec_engine is None:
        return line_conf

    scale = float(dpi) / 72.0
    px0 = max(0, int(round((gx0 - 2.0) * scale)))
    py0 = max(0, int(round((gy0 - 2.0) * scale)))
    px1 = min(page_img.width, int(round((gx1 + 2.0) * scale)))
    py1 = min(page_img.height, int(round((gy1 + 2.0) * scale)))
    if px1 - px0 < 12 or py1 - py0 < 10:
        return line_conf

    crop = page_img.crop((px0, py0, px1, py1))
    if crop.height < 40:
        up = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.LANCZOS)
        crop.close()
        crop = up
    # Tight vertical padding (4px) preserves crisp character height for direct rec-only inference
    padded = Image.new("RGB", (crop.width + 16, crop.height + 8), (255, 255, 255))
    padded.paste(crop, (8, 4))
    crop.close()

    try:
        arr = np.array(padded)
        if int(arr.min()) > 230:
            return line_conf
        sec_text, _ = _run_rec_only(sec_engine, arr, joiner=" ")
        if not sec_text:
            # Rare fallback to full det+rec on a wider border before penalizing confidence
            det_pad = Image.new("RGB", (padded.width + 24, padded.height + 24), (255, 255, 255))
            det_pad.paste(padded, (12, 12))
            sec_text, _ = _extract_text_and_conf(sec_engine(np.array(det_pad)), joiner=" ")
            det_pad.close()
    except Exception:
        return line_conf
    finally:
        padded.close()

    if not sec_text:
        return min(line_conf, 0.78)

    sk_sec = _extract_math_skeleton(sec_text)
    if sk_primary != sk_sec:
        return min(line_conf, 0.78)
    return line_conf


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
        if not clean or re.match(r"^[-_=.~·•\s]{4,}$", clean):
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

    raw_items = _refine_cjk_and_low_conf_items(raw_items, page_img=page_img, dpi=render_dpi)
    _reverify_short_math_items(raw_items, page_img=page_img, dpi=render_dpi, ocr_engine=ocr_engine)
    raw_items = _recover_superscripts_on_raw_items(
        raw_items, page_img=page_img, dpi=render_dpi, ocr_engine=ocr_engine, origin_bbox=origin_bbox
    )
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

    use_consensus = ocr_engine is None or (
        _get_rapid_ocr_engine.cache_info().currsize > 0 and ocr_engine is _get_rapid_ocr_engine()
    )

    lines: list[TextLine] = []
    all_confs: list[float] = []
    for row in rows:
        row.sort(key=lambda it: it[0])
        groups: list[list[list[Any]]] = [[row[0]]]
        for seg in row[1:]:
            prev = groups[-1][-1]
            gap = seg[0] - prev[2]
            if gap <= 55.0:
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
                elif (
                    r"\frac" in prev[4]
                    and not prev[4].rstrip().endswith(",")
                    and not seg[4].lstrip().startswith(",")
                    and 2.0 <= gap <= 20.0
                    and _detect_comma_in_gap(
                        page_img,
                        prev[2] + 0.5,
                        min(prev[1], seg[1]),
                        seg[0] - 0.5,
                        max(prev[3], seg[3]),
                        render_dpi,
                    )
                ):
                    prev[4] = f"{prev[4]},"
                elif (
                    gap >= 7.0
                    and re.match(r"^\d", seg[4].lstrip())
                    and not prev[4].rstrip().endswith("₹")
                    and _has_rupee_glyph_in_window(
                        page_img,
                        prev[2] - 2.0,
                        min(prev[1], seg[1]) - 3.0,
                        seg[0] + 2.0,
                        max(prev[3], seg[3]) + 3.0,
                        render_dpi,
                    )
                ):
                    groups[-1].append([prev[2] + 1.0, prev[1], seg[0] - 1.0, prev[3], "₹", 0.92])
                groups[-1].append(seg)
            else:
                groups.append([seg])

        for grp in groups:
            gx0 = min(g[0] for g in grp)
            gy0 = min(g[1] for g in grp)
            gx1 = max(g[2] for g in grp)
            gy1 = max(g[3] for g in grp)
            merged_text = " ".join(g[4] for g in grp)
            merged_text = re.sub(
                r"(?<=[\s$}0-9A-Za-zαβγθ])十(?=[\s${0-9A-Za-zαβγθ])", "+", merged_text
            )
            merged_text = re.sub(
                r"(?<=[\s$}0-9A-Za-zαβγθ])一(?=[\s${0-9A-Za-zαβγθ])", "-", merged_text
            )
            merged_text = (
                merged_text.replace("\uff0e", ".")
                .replace("\uff0c", ",")
                .replace("\uff1b", ";")
                .replace("\uff08", "(")
                .replace("\uff09", ")")
                .replace("\uff1a", ":")
                .replace("\uff1f", "?")
                .replace("\uff01", "!")
                .replace("\u00a0", " ")
                .replace("\u200b", "")
            )
            merged_text = re.sub(
                r"^(\([A-Da-d1-4]\))[.,:;·•]*\s*([^()\s].*)$",
                r"\1 \2",
                merged_text,
            )
            merged_text = _recover_rupee_and_angle_in_line(
                merged_text, gx0, gy0, gx1, gy1, page_img, render_dpi
            )
            merged_text = re.sub(
                r"\b(sin|cos|tan|cot|sec|cosec|csc)\s*(\d+)[oO]\b",
                r"\1 \2°",
                merged_text,
                flags=re.IGNORECASE,
            )
            merged_text = re.sub(
                r"(?<![A-Za-z])(\d[\d,]*)([oO]+)(?=(?:st|nd|rd|th)?(?![A-Za-z0-9]))",
                lambda m: m.group(1) + ("0" * len(m.group(2))),
                merged_text,
            )
            merged_text = re.sub(
                r"(?<![A-Za-z])(\d[\d,]*)([oO]+)(?=\d[\d,]*(?![A-Za-z]))",
                lambda m: m.group(1) + ("0" * len(m.group(2))),
                merged_text,
            )
            merged_text = re.sub(
                r"\b(has|had|of|for|by|with|worth|costs?|paid|pay|price|amount|loan|instalment|installment|income|salary|rent|at)\s+\?\s+(?=\d[\d,]*)",
                r"\1 ₹ ",
                merged_text,
                flags=re.IGNORECASE,
            )
            if re.search(r"\b[abc][12][xyz]?\b", merged_text):
                merged_text = re.sub(r"\b([abc])[iIl]([xyz])\b", r"\g<1>1\2", merged_text)
            merged_text = re.sub(r" {2,}", " ", merged_text).strip()

            has_trig_ctx = bool(re.search(r"\b(?:sin|cos|tan|cot|sec|cosec|csc)\b", merged_text))
            if "θ" in merged_text or r"\theta" in merged_text or has_trig_ctx:
                merged_text = re.sub(
                    r"(?<!\\)\b(sin|cos|tan|cot|sec|csc)([23])\s*(θ|\\theta|α|\\alpha|β|\\beta|A|B|x)\b",
                    r"\\\1^\2 \3",
                    merged_text,
                )
                merged_text = re.sub(
                    r"(?<!\\)\b(cosec)([23])\s*(θ|\\theta|α|\\alpha|β|\\beta|A|B|x)\b",
                    r"\\operatorname{cosec}^\2 \3",
                    merged_text,
                )
                if "θ" in merged_text or r"\theta" in merged_text:
                    merged_text = re.sub(
                        r"(?<!=)(\\?(?:sin|cos|tan|cot|sec|cosec|csc)(?:\^[0-9a-zA-Z]+)?)\s*0(?![0-9°^]|\.\d)(?=\s|$|[+\-=.,()*}])",
                        r"\1 \\theta",
                        merged_text,
                    )
                merged_text = re.sub(r"\{V([^}]+)\}", r"{\\sqrt{\1}}", merged_text)

            merged_text = re.sub(
                r"\b([rxyabpq])([23])\s+(sin|cos|tan|cot|sec|cosec|csc)\b", r"\1^\2 \3", merged_text
            )
            merged_text = re.sub(r"\b(\d+):(\d+)\s*(cm|m|km|mm|kg|g)\b", r"\1.\2 \3", merged_text)
            merged_text = re.sub(r",\s*\.\.?$", ", ...", merged_text)
            merged_text = re.sub(r"\^([0-9a-zA-Z])\s+\1(?=\s|$|[^0-9])", r"^\1", merged_text)
            merged_text = _format_inline_powers(merged_text)
            merged_text = normalize_inline_math_unicode(merged_text)

            total_w = sum(max(1, len(g[4].strip())) for g in grp)
            weighted_c = sum(float(g[5]) * max(1, len(g[4].strip())) for g in grp) / max(1, total_w)
            strict_cands: list[float] = []
            for g in grp:
                tok_s = g[4].strip()
                tok_c = float(g[5])
                if not tok_s or BENIGN_MARKER_RE.match(tok_s):
                    continue
                alnum_n = len(re.sub(r"\W+", "", re.sub(r"\\[A-Za-z]+", "", tok_s)))
                if alnum_n >= 4 or HIGH_RISK_MATH_RE.search(tok_s):
                    strict_cands.append(tok_c)
            line_conf = round(min([weighted_c] + strict_cands) if strict_cands else weighted_c, 4)
            if use_consensus:
                line_conf = _consensus_verify_math_line(
                    merged_text, gx0, gy0, gx1, gy1, line_conf, page_img, render_dpi
                )
            all_confs.append(line_conf)
            lines.append(
                TextLine(
                    text=merged_text,
                    bbox=BBox(page=origin_bbox.page, x0=gx0, y0=gy0, x1=gx1, y1=gy1),
                    confidence=line_conf,
                )
            )

    min_conf = min(all_confs) if all_confs else 0.0
    return lines, min_conf


def _try_build_rapid_ocr() -> BoxedOCRCallable | None:
    try:
        engine = _get_rapid_ocr_engine()

        def _run(
            image: Image.Image,
            origin_bbox: BBox,
            dpi: int,
            h_bars: list[tuple[float, float, float, float]] | None = None,
        ) -> tuple[list[TextLine], float]:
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
            max_dim = 3600
            if max(w, h) > max_dim:
                ratio = max_dim / float(max(w, h))
                new_w = max(1, int(round(w * ratio)))
                new_h = max(1, int(round(h * ratio)))
                ocr_img = body_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
                eff_dpi_x = dpi * (new_w / float(w))
                eff_dpi_y = dpi * (new_h / float(h))
            else:
                ocr_img = body_img
                eff_dpi_x = float(dpi)
                eff_dpi_y = float(dpi)

            from stem_pipeline.pipeline.layout import find_horizontal_separator_row_bands

            ocr_arr = np.array(ocr_img).copy()
            gray_ocr = ocr_arr.mean(axis=2) if ocr_arr.ndim == 3 else ocr_arr
            for sy0, sy1 in find_horizontal_separator_row_bands(
                gray_ocr < 190, dpi=int(round(eff_dpi_y))
            ):
                ocr_arr[max(0, sy0 - 2) : min(ocr_arr.shape[0], sy1 + 3), :] = 255

            result, _ = engine(ocr_arr)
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
            elif settings.ocr_backend == "rapidocr":
                self.boxed_ocr_fn = _try_build_rapid_ocr()
            else:
                # Prefer boxed RapidOCR (supports fraction bars, superscripts, ₹/∠ geometry, and dual-engine consensus)
                self.boxed_ocr_fn = _try_build_rapid_ocr()
                if self.boxed_ocr_fn is None:
                    self.ocr_fn = _try_build_paddle_ocr()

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
        page_bars_cache: dict[int, list[tuple[float, float, float, float]]] = {}
        rules_path = getattr(self.settings, "learned_rules_path", None)
        has_rules = bool(rules_path and Path(rules_path).exists())

        def _get_page_img(page_num: int) -> Image.Image:
            if page_num not in page_imgs:
                art = page_artifacts[page_num]
                page_imgs[page_num] = Image.open(art.render_local_path).convert("RGB")
            return page_imgs[page_num]

        def _get_page_bars(page_num: int) -> list[tuple[float, float, float, float]]:
            if page_num not in page_bars_cache:
                art = page_artifacts[page_num]
                img = _get_page_img(page_num)
                page_obj = pdf_doc[page_num - 1] if pdf_doc is not None else None
                page_bars_cache[page_num] = _extract_horizontal_bars_from_page(
                    page_obj, img, art.render_dpi
                )
            return page_bars_cache[page_num]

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
                h_bars = _get_page_bars(page_num)
                origin = BBox(page=page_num, x0=0.0, y0=0.0, x1=art.width_pt, y1=art.height_pt)
                page_ocr_cache[page_num] = self.boxed_ocr_fn(
                    img, origin, art.render_dpi, h_bars=h_bars
                )
            return page_ocr_cache[page_num]

        asset_bboxes_by_page: dict[int, list[BBox]] = {}
        native_text_bboxes_by_page: dict[int, list[BBox]] = {}
        for b in blocks:
            if b.block_type in (BlockType.FIGURE, BlockType.TABLE):
                asset_bboxes_by_page.setdefault(b.page, []).append(b.bbox)
            elif (
                b.block_type in (BlockType.QUESTION_HEADER, BlockType.BODY_TEXT, BlockType.MATH_BLOCK)
                and b.lines
                and "_reocr_" not in b.block_id
            ):
                native_text_bboxes_by_page.setdefault(b.page, []).append(b.bbox)
        consumed_ocr_by_page: dict[int, set[int]] = {}

        for blk in blocks:
            art = page_artifacts.get(blk.page)
            if art is None:
                continue

            if blk.block_type in (BlockType.QUESTION_HEADER, BlockType.BODY_TEXT):
                if blk.lines:
                    for ln in blk.lines:
                        ln.text = normalize_inline_math_unicode(ln.text)
                    blk.text = "\n".join(ln.text for ln in blk.lines)
                elif art.page_type in (PageType.SCANNED, PageType.MIXED) or "_reocr_" in blk.block_id:
                    if self.boxed_ocr_fn is not None:
                        all_lines, page_conf = _run_page_boxed_ocr(blk.page)
                        asset_boxes = asset_bboxes_by_page.get(blk.page, [])
                        is_reocr = "_reocr_" in blk.block_id
                        tol = 2.5 if is_reocr else 6.0
                        native_boxes = native_text_bboxes_by_page.get(blk.page, []) if is_reocr else []
                        used_idxs = consumed_ocr_by_page.setdefault(blk.page, set())
                        matched = []
                        for ln_idx, ln in enumerate(all_lines):
                            if ln_idx in used_idxs:
                                continue
                            cx = (ln.bbox.x0 + ln.bbox.x1) * 0.5
                            cy = (ln.bbox.y0 + ln.bbox.y1) * 0.5
                            if not (
                                blk.bbox.x0 - tol <= cx <= blk.bbox.x1 + tol
                                and blk.bbox.y0 - tol <= cy <= blk.bbox.y1 + tol
                            ):
                                continue
                            if any(
                                ab.x0 + 2.0 <= cx <= ab.x1 - 2.0 and ab.y0 + 2.0 <= cy <= ab.y1 - 2.0
                                for ab in asset_boxes
                            ):
                                continue
                            if native_boxes and any(
                                nb.x0 - 1.0 <= cx <= nb.x1 + 1.0 and nb.y0 - 1.0 <= cy <= nb.y1 + 1.0
                                for nb in native_boxes
                            ):
                                continue
                            used_idxs.add(ln_idx)
                            matched.append(ln)

                        if matched and blk.bbox.width() >= 180.0:
                            cur_x1 = max(ln.bbox.x1 for ln in matched)
                            right_limit = min(blk.bbox.x1, art.width_pt * 0.78)
                            if (right_limit - cur_x1) >= 100.0:
                                img_full = _get_page_img(blk.page)
                                scale_b = float(art.render_dpi) / 72.0
                                mx0_px = max(0, int(round((cur_x1 + 2.0) * scale_b)))
                                mx1_px = min(img_full.width, int(round((blk.bbox.x1 + 6.0) * scale_b)))
                                my0_px = max(0, int(round((blk.bbox.y0 - 6.0) * scale_b)))
                                my1_px = min(img_full.height, int(round((blk.bbox.y1 + 6.0) * scale_b)))
                                if (mx1_px - mx0_px) > 40 and (my1_px - my0_px) > 12:
                                    miss_crop = img_full.crop((mx0_px, my0_px, mx1_px, my1_px))
                                    miss_ink = int((np.array(miss_crop.convert("L")) < 190).sum())
                                    if miss_ink >= 120:
                                        pad_px = 16
                                        pad_blk = Image.new(
                                            "RGB",
                                            (miss_crop.width + 2 * pad_px, miss_crop.height + 2 * pad_px),
                                            (255, 255, 255),
                                        )
                                        pad_blk.paste(miss_crop, (pad_px, pad_px))
                                        pad_origin = BBox(
                                            page=blk.page,
                                            x0=mx0_px / scale_b - pad_px / scale_b,
                                            y0=my0_px / scale_b - pad_px / scale_b,
                                            x1=(mx0_px + pad_blk.width - pad_px) / scale_b,
                                            y1=(my0_px + pad_blk.height - pad_px) / scale_b,
                                        )
                                        slice_bars = [
                                            hb
                                            for hb in _get_page_bars(blk.page)
                                            if (cur_x1 - 4.0) <= hb[0]
                                            and hb[2] <= blk.bbox.x1 + 8.0
                                            and blk.bbox.y0 - 12.0 <= hb[1] <= blk.bbox.y1 + 12.0
                                        ]
                                        re_lines, _ = self.boxed_ocr_fn(
                                            pad_blk, pad_origin, art.render_dpi, h_bars=slice_bars
                                        )
                                        pad_blk.close()
                                        for rl in re_lines:
                                            rcx = (rl.bbox.x0 + rl.bbox.x1) * 0.5
                                            rcy = (rl.bbox.y0 + rl.bbox.y1) * 0.5
                                            if any(
                                                ab.x0 + 2.0 <= rcx <= ab.x1 - 2.0
                                                and ab.y0 + 2.0 <= rcy <= ab.y1 - 2.0
                                                for ab in asset_boxes
                                            ):
                                                continue
                                            joined = False
                                            for prev_ln in matched:
                                                if (
                                                    abs(((prev_ln.bbox.y0 + prev_ln.bbox.y1) * 0.5) - rcy) <= 10.0
                                                    and rl.bbox.x0 > prev_ln.bbox.x1 - 4.0
                                                ):
                                                    prev_ln.text = f"{prev_ln.text} {rl.text}".strip()
                                                    prev_ln.bbox = BBox(
                                                        page=prev_ln.bbox.page,
                                                        x0=prev_ln.bbox.x0,
                                                        y0=min(prev_ln.bbox.y0, rl.bbox.y0),
                                                        x1=max(prev_ln.bbox.x1, rl.bbox.x1),
                                                        y1=max(prev_ln.bbox.y1, rl.bbox.y1),
                                                    )
                                                    prev_ln.confidence = min(prev_ln.confidence, rl.confidence)
                                                    joined = True
                                                    break
                                            if not joined:
                                                matched.append(rl)
                                    miss_crop.close()

                        blk.lines = matched
                        if has_rules:
                            from stem_pipeline.pipeline.gemini_remediator import apply_learned_rules

                            for ln in blk.lines:
                                ln.text = apply_learned_rules(ln.text, Path(rules_path))
                        blk.text = "\n".join(ln.text for ln in matched)
                        if matched:
                            strict_ln_confs = [
                                ln.confidence
                                for ln in matched
                                if (
                                    len(re.sub(r"\W+", "", re.sub(r"\\[A-Za-z]+", "", ln.text))) >= 4
                                    or "$" in ln.text
                                    or bool(HIGH_RISK_MATH_RE.search(ln.text))
                                    or bool(re.match(r"^\([A-Da-d1-4]\)", ln.text.strip()))
                                )
                            ]
                            total_ln_w = sum(max(1, len(ln.text.strip())) for ln in matched)
                            weighted_blk = (
                                sum(ln.confidence * max(1, len(ln.text.strip())) for ln in matched)
                                / max(1, total_ln_w)
                            )
                            blk.confidence = round(
                                min([weighted_blk] + strict_ln_confs) if strict_ln_confs else weighted_blk,
                                4,
                            )
                        else:
                            blk.confidence = 1.0 if is_reocr else page_conf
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
                        if has_rules:
                            from stem_pipeline.pipeline.gemini_remediator import apply_learned_rules

                            for ln in blk.lines:
                                ln.text = apply_learned_rules(ln.text, Path(rules_path))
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
                elif self.boxed_ocr_fn is not None:
                    all_lines, page_conf = _run_page_boxed_ocr(blk.page)
                    used_idxs = consumed_ocr_by_page.setdefault(blk.page, set())
                    matched = []
                    for ln_idx, ln in enumerate(all_lines):
                        if ln_idx in used_idxs:
                            continue
                        cx = (ln.bbox.x0 + ln.bbox.x1) * 0.5
                        cy = (ln.bbox.y0 + ln.bbox.y1) * 0.5
                        if (
                            blk.bbox.x0 - 4.0 <= cx <= blk.bbox.x1 + 4.0
                            and blk.bbox.y0 - 4.0 <= cy <= blk.bbox.y1 + 4.0
                        ):
                            used_idxs.add(ln_idx)
                            matched.append(ln)
                    blk.lines = matched
                    blk.text = "\n".join(ln.text for ln in matched) if matched else "[MATH_OCR_REQUIRED]"
                    blk.confidence = min((ln.confidence for ln in matched), default=0.0 if not matched else page_conf)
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
                    blk.table_html = None
                    blk.table_json = None
                    blk.confidence = max(blk.confidence, 0.95)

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
            rows.append([html.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in cells])
        return {"rows": rows, "row_count": len(rows)}