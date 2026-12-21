from __future__ import annotations

import os
from pathlib import Path
import re
from typing import Any

import numpy as np
from PIL import Image

from stem_pipeline.models import BlockType, LayoutBlock, PageArtifact

DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
PUA_RE = re.compile(r"[\ue000-\uf8ff]")
QNO_START_RE = re.compile(r"^\s*(\d{1,2})\s*[\.\)]\s+")
OPT_START_RE = re.compile(r"^\s*\([a-dA-D]\)")
SUBPART_START_RE = re.compile(r"^\s*\((?:i|ii|iii|iv|v|vi|a|b)\)\s*", re.IGNORECASE)
OR_LINE_RE = re.compile(r"^\s*OR\s*$", re.IGNORECASE)
CHROME_TEXT_RE = re.compile(
    r"(?:P\s*\.\s*T\s*\.\s*O|P\s*a\s*g\s*e|Q\.P\.\s*Code|Roll\s+No|Series\s+[A-Z]|"
    r"^\s*(?:30|430)/\d/\d|^\s*SECTION\s*[-–:]?\s*[A-E]\b|Question\s+numbers?\s+\d+\s+to\s+\d+|"
    r"General\s+Instructions|Read\s+the\s+following\s+instructions)",
    re.IGNORECASE,
)
SAFE_ENGLISH_WORDS = {
    "the", "is", "of", "and", "in", "to", "for", "are", "if", "find",
    "prove", "show", "solve", "value", "equation", "figure", "area",
    "angle", "triangle", "circle", "radius", "length", "sum", "ratio",
    "mean", "median", "mode", "probability", "polynomial", "tangent",
    "equal", "drawn", "given", "then", "height", "volume", "terms",
}


class NeuralLayoutPruner:
    """
    Recall-safe production inference wrapper around Masked Page-Graph LeJEPA LayoutGraphPruner.
    - Lazy-imports PyTorch so environments without torch degrade cleanly to a no-op.
    - Downscales each page once to 144 DPI and parses PyMuPDF spans once per page (~25-40 ms/page on CPU).
    - Protects English question stems, MCQ options, sub-parts, and body figures against false pruning.
    """

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        keep_threshold: float = 0.12,
        edge_split_threshold: float = 0.25,
    ) -> None:
        raw_path = checkpoint_path or os.environ.get("STEM_NEURAL_PRUNER_CKPT")
        self.checkpoint_path = Path(raw_path) if raw_path else None
        self.keep_threshold = float(keep_threshold)
        self.edge_split_threshold = float(edge_split_threshold)
        self._model: Any = None
        self._torch: Any = None
        self._load_attempted = False

    @property
    def enabled(self) -> bool:
        return self._ensure_loaded()

    def _ensure_loaded(self) -> bool:
        if self._model is not None:
            return True
        if self._load_attempted:
            return False
        self._load_attempted = True

        if not self.checkpoint_path or not self.checkpoint_path.exists():
            return False
        try:
            import torch
            from stem_pipeline.neural.layout_pruner import LayoutGraphPruner

            model = LayoutGraphPruner(geom_dim=28, vision_only=False)
            state = torch.load(str(self.checkpoint_path), map_location="cpu")
            model.load_state_dict(state, strict=True)
            model.eval()
            self._torch = torch
            self._model = model
            return True
        except Exception:
            return False

    @staticmethod
    def _collect_page_spans(pdf_page: Any) -> list[tuple[float, float, float, float, float, int, int]]:
        """Parse PyMuPDF text spans ONCE per page instead of once per block."""
        spans_out: list[tuple[float, float, float, float, float, int, int]] = []
        if pdf_page is None:
            return spans_out
        try:
            d = pdf_page.get_text("dict")
            for b in d.get("blocks", []):
                if int(b.get("type", 0)) != 0:
                    continue
                for ln in b.get("lines", []):
                    for sp in ln.get("spans", []):
                        t = sp.get("text", "")
                        if not t.strip():
                            continue
                        sx0, sy0, sx1, sy1 = [float(v) for v in sp["bbox"]]
                        size = float(sp.get("size", 10.0))
                        nc = len(t)
                        is_bold = nc if (int(sp.get("flags", 0)) & 16) else 0
                        spans_out.append((sx0, sy0, sx1, sy1, size, nc, is_bold))
        except Exception:
            pass
        return spans_out

    @staticmethod
    def _span_stats_for_block(
        page_spans: list[tuple[float, float, float, float, float, int, int]],
        blk: LayoutBlock,
    ) -> tuple[float, float]:
        if blk.block_type in (BlockType.FIGURE, BlockType.TABLE):
            return 0.0, 0.0
        bx0, by0, bx1, by1 = float(blk.bbox.x0), float(blk.bbox.y0), float(blk.bbox.x1), float(blk.bbox.y1)
        sizes: list[float] = []
        bold_c = 0
        tot_c = 0
        for sx0, sy0, sx1, sy1, size, nc, is_bold in page_spans:
            if sx1 >= bx0 and sx0 <= bx1 and sy1 >= by0 and sy0 <= by1:
                sizes.append(size)
                tot_c += nc
                bold_c += is_bold
        if sizes:
            return float(np.mean(sizes)) / 20.0, float(bold_c / max(1, tot_c))
        if blk.lines:
            avg_h = float(np.mean([max(6.0, ln.bbox.height()) for ln in blk.lines]))
            return min(1.5, avg_h / 20.0), 0.0
        return 0.55, 0.0

    @staticmethod
    def _is_protected_content(
        blk: LayoutBlock,
        raw_text: str,
        y0_n: float,
        y1_n: float,
        dy_prev: float,
        dev_ratio: float,
        pua_ratio: float,
        is_chrome: float,
    ) -> bool:
        """Hard recall guardrails so real English questions, equations, tail wraps, or body diagrams are never silently dropped."""
        in_body = y0_n > 0.065 and y1_n < 0.925
        if blk.block_type in (BlockType.FIGURE, BlockType.TABLE):
            return y0_n > 0.075 and y1_n < 0.915
        if is_chrome > 0.0 or dev_ratio >= 0.15 or pua_ratio >= 0.10:
            return False
        if blk.block_type in (BlockType.QUESTION_HEADER, BlockType.MATH_BLOCK):
            return in_body or blk.block_type == BlockType.QUESTION_HEADER
        if QNO_START_RE.match(raw_text) or OPT_START_RE.match(raw_text) or SUBPART_START_RE.match(raw_text) or OR_LINE_RE.match(raw_text):
            return True
        # Protect standalone equation / numeric lines inside page body (e.g., "c = 7 ? 13 + 6")
        if in_body and re.search(r"[=+?????????]", raw_text) and re.search(r"[0-9A-Za-z]", raw_text):
            return True
        # Protect short wrapped continuation words sitting directly beneath a previous body line (e.g., "fraction.", "bead.")
        if in_body and blk.page > 1 and 0.0 <= dy_prev <= 0.025 and re.match(r"^[A-Za-z0-9(),.%/-]+(?:\s+[A-Za-z0-9(),.%/-]+){0,3}[.?:]?$", raw_text):
            return True
        words = re.findall(r"[a-z]{2,}", raw_text.lower())
        eng_hits = sum(1 for w in words if w in SAFE_ENGLISH_WORDS)
        return eng_hits >= 2 and in_body

    def prune_and_score_blocks(
        self,
        ordered_blocks: list[LayoutBlock],
        page_artifacts: dict[int, PageArtifact],
        pdf_doc: Any = None,
    ) -> dict[str, int]:
        stats = {"pages_scored": 0, "blocks_scored": 0, "blocks_pruned": 0, "neural_splits": 0}
        if not ordered_blocks or not self._ensure_loaded():
            return stats

        torch = self._torch
        by_page: dict[int, list[LayoutBlock]] = {}
        for blk in ordered_blocks:
            by_page.setdefault(blk.page, []).append(blk)

        for page_num, page_blocks in sorted(by_page.items()):
            art = page_artifacts.get(page_num)
            if art is None or not page_blocks or not Path(art.render_local_path).exists():
                continue

            pw, ph = max(1.0, float(art.width_pt)), max(1.0, float(art.height_pt))
            pdf_page = pdf_doc[page_num - 1] if (pdf_doc is not None and 1 <= page_num <= len(pdf_doc)) else None
            page_spans = self._collect_page_spans(pdf_page)

            sorted_blks = sorted(
                page_blocks,
                key=lambda b: (round(float(b.bbox.y0) / ph, 3), float(b.bbox.x0) / pw),
            )

            # Downscale page render once to 144 DPI (matching training) for fast cropping
            target_w = max(64, int(round(pw * (144.0 / 72.0))))
            target_h = max(64, int(round(ph * (144.0 / 72.0))))
            with Image.open(art.render_local_path) as im_raw:
                page_img = im_raw.convert("L").resize((target_w, target_h), Image.Resampling.BILINEAR)
            sx, sy = target_w / pw, target_h / ph

            geom_rows: list[list[float]] = []
            crop_tensors: list[Any] = []
            protected_flags: list[bool] = []

            for i, blk in enumerate(sorted_blks):
                x0, y0 = float(blk.bbox.x0), float(blk.bbox.y0)
                x1, y1 = float(blk.bbox.x1), float(blk.bbox.y1)
                bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
                y0_n, y1_n = y0 / ph, y1 / ph
                is_visual = 1.0 if blk.block_type in (BlockType.FIGURE, BlockType.TABLE) else 0.0
                raw_text = (blk.text or "").strip()

                crop_box = (
                    max(0, int(x0 * sx) - 4),
                    max(0, int(y0 * sy) - 4),
                    min(target_w, int(x1 * sx) + 4),
                    min(target_h, int(y1 * sy) + 4),
                )
                if crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
                    crop_arr = np.ones((96, 96), dtype=np.float32)
                else:
                    crop = page_img.crop(crop_box).resize((96, 96), Image.Resampling.BILINEAR)
                    crop_arr = np.asarray(crop, dtype=np.float32) / 255.0
                ink_density = float((crop_arr < 0.85).mean())
                crop_tensors.append(torch.from_numpy(crop_arr).unsqueeze(0))

                font_norm, bold_ratio = self._span_stats_for_block(page_spans, blk)
                dev_ratio = len(DEVANAGARI_RE.findall(raw_text)) / max(1, len(raw_text))
                pua_ratio = len(PUA_RE.findall(raw_text)) / max(1, len(raw_text))
                digit_ratio = sum(c.isdigit() for c in raw_text) / max(1, len(raw_text))
                ascii_ratio = sum(c.isascii() for c in raw_text) / max(1, len(raw_text))

                starts_qno = 1.0 if QNO_START_RE.match(raw_text) else 0.0
                starts_opt = 1.0 if OPT_START_RE.match(raw_text) else 0.0
                starts_subpart = 1.0 if SUBPART_START_RE.match(raw_text) else 0.0
                is_or = 1.0 if OR_LINE_RE.match(raw_text) else 0.0
                is_chrome = 1.0 if CHROME_TEXT_RE.search(raw_text) else 0.0
                n_lines = len(blk.lines) if blk.lines else (len(raw_text.splitlines()) if raw_text else 0)
                lines_norm = min(1.0, n_lines / 10.0)

                prev_b = sorted_blks[i - 1] if i > 0 else blk
                next_b = sorted_blks[i + 1] if i + 1 < len(sorted_blks) else blk
                dy_prev = y0_n - (float(prev_b.bbox.y1) / ph) if i > 0 else 0.0
                dy_next = (float(next_b.bbox.y0) / ph) - y1_n if i + 1 < len(sorted_blks) else 0.0
                dx_prev = (x0 / pw) - (float(prev_b.bbox.x0) / pw) if i > 0 else 0.0
                dx_next = (float(next_b.bbox.x0) / pw) - (x0 / pw) if i + 1 < len(sorted_blks) else 0.0

                protected_flags.append(
                    self._is_protected_content(blk, raw_text, y0_n, y1_n, dy_prev, dev_ratio, pua_ratio, is_chrome)
                )
                geom_rows.append(
                    [
                        x0 / pw,
                        y0_n,
                        x1 / pw,
                        y1_n,
                        bw / pw,
                        bh / ph,
                        (x0 + x1) / (2.0 * pw),
                        (y0 + y1) / (2.0 * ph),
                        min(5.0, bw / bh),
                        is_visual,
                        font_norm,
                        bold_ratio,
                        ink_density,
                        dev_ratio,
                        pua_ratio,
                        digit_ratio,
                        ascii_ratio,
                        min(1.0, len(raw_text) / 300.0),
                        starts_qno,
                        starts_opt,
                        starts_subpart,
                        is_or,
                        is_chrome,
                        lines_norm,
                        dy_prev,
                        dy_next,
                        dx_prev,
                        dx_next,
                    ]
                )

            geom_t = torch.tensor(geom_rows, dtype=torch.float32).unsqueeze(0)
            crops_t = torch.stack(crop_tensors, dim=0).unsqueeze(0)
            pad_mask = torch.zeros((1, len(sorted_blks)), dtype=torch.bool)

            with torch.no_grad():
                keep_logits, edge_logits = self._model(geom_t, crops_t, pad_mask)
                keep_probs = torch.sigmoid(keep_logits[0]).cpu().numpy()
                edge_probs = (
                    torch.sigmoid(edge_logits[0]).cpu().numpy()
                    if len(sorted_blks) > 1
                    else np.array([], dtype=np.float32)
                )

            stats["pages_scored"] += 1
            stats["blocks_scored"] += len(sorted_blks)

            for blk, prob, is_prot in zip(sorted_blks, keep_probs, protected_flags):
                if blk.block_type == BlockType.HEADER_FOOTER or is_prot:
                    continue
                if float(prob) < self.keep_threshold:
                    blk.block_type = BlockType.HEADER_FOOTER
                    stats["blocks_pruned"] += 1

            for i in range(len(sorted_blks) - 1):
                if float(keep_probs[i]) < self.keep_threshold or float(keep_probs[i + 1]) < self.keep_threshold:
                    continue
                if float(edge_probs[i]) < self.edge_split_threshold:
                    nxt = sorted_blks[i + 1]
                    if (
                        nxt.block_type == BlockType.BODY_TEXT
                        and nxt.text
                        and QNO_START_RE.match(nxt.text.strip())
                    ):
                        nxt.block_type = BlockType.QUESTION_HEADER
                        stats["neural_splits"] += 1

        return stats
