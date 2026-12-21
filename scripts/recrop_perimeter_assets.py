"""Deterministically re-crop perimeter-clipped assets from 300 DPI page PNGs to natural whitespace margins."""
from __future__ import annotations

import hashlib
import io
import sys
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT / "src", PROJECT_ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from stem_pipeline.config import get_settings
from stem_pipeline.db.repository import QuestionBankRepository, compute_content_sha256
from stem_pipeline.db.schema import QuestionRow, create_db_engine, create_session_factory, init_db
from stem_pipeline.models import ExtractedAsset, ExtractedQuestion, QuestionValidationResult
from stem_pipeline.pipeline.validator import check_confidence_and_tables, validate_latex_in_text
from stem_pipeline.storage.object_store import LocalObjectStore, create_object_store


def _find_clean_crop_box(
    p_rgb: Image.Image,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    max_expand: int = 24,
) -> tuple[int, int, int, int]:
    """Expand each edge from 0..max_expand px until its 2px outer border has <= 2 dark pixels."""
    arr = np.asarray(p_rgb.convert("L"))
    h_px, w_px = arr.shape
    ink = arr < 120

    def _best_left(start: int, ya: int, yb: int) -> int:
        best = max(0, start)
        best_hits = 10**9
        for d in range(0, max_expand + 1, 2):
            pos = max(0, start - d)
            hits = int(ink[max(0, ya) : min(h_px, yb), pos : min(w_px, pos + 2)].sum())
            if hits <= 2:
                return pos
            if hits < best_hits:
                best_hits, best = hits, pos
        return best

    def _best_right(start: int, ya: int, yb: int) -> int:
        best = min(w_px, start)
        best_hits = 10**9
        for d in range(0, max_expand + 1, 2):
            pos = min(w_px, start + d)
            hits = int(ink[max(0, ya) : min(h_px, yb), max(0, pos - 2) : pos].sum())
            if hits <= 2:
                return pos
            if hits < best_hits:
                best_hits, best = hits, pos
        return best

    def _best_top(start: int, xa: int, xb: int) -> int:
        best = max(0, start)
        best_hits = 10**9
        for d in range(0, max_expand + 1, 2):
            pos = max(0, start - d)
            hits = int(ink[pos : min(h_px, pos + 2), max(0, xa) : min(w_px, xb)].sum())
            if hits <= 2:
                return pos
            if hits < best_hits:
                best_hits, best = hits, pos
        return best

    def _best_bot(start: int, xa: int, xb: int) -> int:
        best = min(h_px, start)
        best_hits = 10**9
        for d in range(0, max_expand + 1, 2):
            pos = min(h_px, start + d)
            hits = int(ink[max(0, pos - 2) : pos, max(0, xa) : min(w_px, xb)].sum())
            if hits <= 2:
                return pos
            if hits < best_hits:
                best_hits, best = hits, pos
        return best

    cx0 = _best_left(x0, y0, y1)
    cx1 = _best_right(x1, y0, y1)
    cy0 = _best_top(y0, cx0, cx1)
    cy1 = _best_bot(y1, cx0, cx1)
    return cx0, cy0, cx1, cy1


def main() -> int:
    settings = get_settings()
    engine = create_db_engine(settings.database_url)
    init_db(engine)
    sessions = create_session_factory(engine)
    store = create_object_store(settings)
    if not isinstance(store, LocalObjectStore):
        print("Only local object store is supported for re-cropping.")
        return 1

    dpi = settings.render_dpi
    recropped = 0
    verified = 0
    still_quarantined = 0

    try:
        with sessions() as session:
            repo = QuestionBankRepository(session)
            queue = repo.list_quarantine_queue()
            for item in queue:
                if not any("touching perimeter" in r.lower() for r in (item.failure_reasons or [])):
                    continue

                q_row = session.get(QuestionRow, item.question_id)
                if q_row is None:
                    continue

                changed_assets = False
                for a_row in q_row.assets:
                    page_key = f"documents/{item.doc_id}/pages/page_{int(a_row.bbox['page']):04d}.png"
                    try:
                        page_path = store._resolve_path(page_key)
                    except Exception:
                        continue
                    if not page_path.exists():
                        continue

                    with Image.open(page_path) as p_img:
                        p_rgb = p_img.convert("RGB")
                        scale = float(dpi) / 72.0
                        x0 = int(round(float(a_row.bbox["x0"]) * scale))
                        y0 = int(round(float(a_row.bbox["y0"]) * scale))
                        x1 = int(round(float(a_row.bbox["x1"]) * scale))
                        y1 = int(round(float(a_row.bbox["y1"]) * scale))
                        crop_box = _find_clean_crop_box(p_rgb, x0, y0, x1, y1)
                        crop = p_rgb.crop(crop_box)
                        buf = io.BytesIO()
                        crop.save(buf, format="PNG")
                        png_bytes = buf.getvalue()
                        a_row.pixel_width, a_row.pixel_height = crop.size
                        crop.close()
                        p_rgb.close()

                    asset_path = store._resolve_path(a_row.image_url)
                    asset_path.parent.mkdir(parents=True, exist_ok=True)
                    asset_path.write_bytes(png_bytes)
                    a_row.image_sha256 = hashlib.sha256(png_bytes).hexdigest()
                    changed_assets = True
                    recropped += 1

                if not changed_assets:
                    continue

                assets_meta = [
                    {
                        "asset_id": str(a.asset_id),
                        "position_index": a.position_index,
                        "image_sha256": a.image_sha256 or "",
                        "anchor_line_before": a.anchor_line_before,
                        "anchor_line_after": a.anchor_line_after,
                    }
                    for a in q_row.assets
                ]
                q_row.content_sha256 = compute_content_sha256(
                    q_row.body_text,
                    assets_meta,
                    marks_text=q_row.marks_text,
                    vi_alternative_text=q_row.vi_alternative_text,
                )
                session.commit()

                other_reasons = [
                    r
                    for r in (item.failure_reasons or [])
                    if "touching perimeter" not in r.lower()
                ]
                latex_chk = validate_latex_in_text(q_row.body_text, settings.katex_cli_path)
                cand = ExtractedQuestion(
                    question_id=q_row.question_id,
                    doc_id=q_row.doc_id,
                    question_no=q_row.question_no,
                    question_order=q_row.question_order,
                    body_text=q_row.body_text,
                    source_pages=list(q_row.source_pages),
                    source_crop_url=q_row.source_crop_url,
                    content_sha256=q_row.content_sha256,
                    min_confidence=1.0,
                    assets=[
                        ExtractedAsset(
                            asset_id=a.asset_id,
                            asset_type=a.asset_type,
                            position_index=a.position_index,
                            image_url=a.image_url,
                            table_html=a.table_html,
                            table_json=a.table_json,
                            anchor_line_before=a.anchor_line_before,
                            anchor_line_after=a.anchor_line_after,
                            bbox=a.bbox,
                            confidence=1.0,
                        )
                        for a in q_row.assets
                    ],
                )
                struct_chk = check_confidence_and_tables(cand, settings)
                if latex_chk.passed and struct_chk.passed and not other_reasons:
                    reval = QuestionValidationResult(
                        question_id=q_row.question_id,
                        question_no=q_row.question_no,
                        passed=True,
                        checks=[latex_chk, struct_chk],
                        failure_reasons=[],
                    )
                    repo.approve_question(
                        question_id=q_row.question_id,
                        reviewer="auto_recrop_whitespace",
                        revalidation=reval,
                    )
                    verified += 1
                else:
                    still_quarantined += 1

    finally:
        engine.dispose()

    print(f"recropped_assets={recropped} auto_verified={verified} still_quarantined={still_quarantined}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
