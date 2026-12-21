# STEM PDF Extraction & Verification Pipeline — Detailed Engineering & Architecture Report

## 1. Executive Summary

The **STEM PDF Extraction & Verification Pipeline** is a deterministic, English-scoped document ingestion and verification system designed for high-stakes STEM question banks (specifically validated against CBSE Class 10 Mathematics Standard `041` and Basic `241` papers, including bilingual Hindi/English booklets and Visually Impaired `(B)` variants).

Rather than passing raw exam text through generative LLMs—which can silently alter coefficients, signs, or phrasing—the system pairs **deterministic PDF/layout parsing and offline dual-engine OCR** with **pixel-exact 300 DPI ground-truth PNG renders**, a **4-stage automated Sanctity Verification Gate**, **tamper-evident SHA-256 content hashing**, and a **Human-in-the-Loop (HITL) Quarantine Workbench** (`/` and `/review`).

---

## 2. End-to-End Pipeline Architecture

```mermaid
flowchart LR
    A["PDF Upload (/documents/ingest)"] --> B["SHA-256 Dedupe & 300 DPI PNG Render"]
    B --> C["Page Classifier (born_digital vs scanned/mixed)"]
    C --> D["Fast Bilingual Probe (_quick_probe_is_english_page)"]
    D --> E["Layout Segmentation & XY-Cut Reading Order"]
    E --> F["300 DPI Asset Cropping (16px pad, no QR/rules)"]
    E --> G["Extractors (Native + RapidOCR v4 + PP-OCRv6 Consensus)"]
    G --> H["Pixel-Verified Symbol Recovery + Learned Rules"]
    H --> I["Question Anchor Parser & [[IMG/TBL:id]] Linking"]
    I --> J["100% Sanctity Verification Gate"]
    J -- "Passed" --> K["SQLite WAL / PostgreSQL (verified)"]
    J -- "Flagged" --> L["HITL Quarantine Queue (pending_review)"]
    L -- "Browser Review or Gemini / OpenAI-Compatible Vision" --> K
```

### Stage 1: Ingestion & Page Classification (`src/stem_pipeline/pipeline/ingestion.py`)
1. Computes file-level `SHA-256` for exact deduplication (`force_reingest=true` performs an atomic replacement of `replace_doc_id` in SQLite and runs post-commit `LocalObjectStore.delete_prefix()` cleanup; any mid-run exception rolls back partial PNG writes under the new `doc_id`).
2. Renders every PDF page at **300 DPI** as a lossless PNG (`page_XXXX.png`) stored as immutable ground truth.
3. Classifies each page as `born_digital`, `scanned`, or `mixed` using native character counts, broken glyph / PUA ratios, and raster image coverage.

### Stage 2: Bilingual Filtering & Layout Segmentation (`orchestrator.py`, `layout.py`)
1. **Bilingual Filtering**: `_quick_probe_is_english_page()` and `_is_english_page()` skip Devanagari (`\u0900–\u097f`) and vector-Hindi pages while explicitly tolerating CJK OCR glitches (`天`, `于`, `去`) on English scans so valid English math pages are never dropped before refinement.
2. **XY-Cut Reading Order**: `resolve_reading_order()` separates spanning headers/banners from multi-column blocks via vertical gutter detection (`_find_vertical_gutter()`).
3. **Asset Isolation & Noise Filtering**:
   - Excludes full-width horizontal divider rules (`height <= 4.0 pt`, `width >= 45%` page width) from vector figure clustering and masks separator row bands (`find_horizontal_separator_row_bands`).
   - Detects and excludes square QR codes via `cv2.QRCodeDetector().detect()` (`_is_qr_code_bbox()`), classifying them as `BlockType.HEADER_FOOTER`.
   - Crops all genuine figures and tables at 300 DPI with `padding_px=16` (`crop_visual_assets()`).

### Stage 3: Specialized English, Math & Symbol Extraction (`extractors.py`)
1. **High-Resolution Offline OCR & Dual-Engine Consensus**:
   - Primary `RapidOCR` (`ch_PP-OCRv4`, `use_angle_cls=False`, `limit_side_len=3600`, `LANCZOS` resampling up to `3600 px`).
   - `_consensus_verify_math_line()` + `_extract_math_skeleton()` cross-check numeric/math lines against offline `PP-OCRv6` (`_get_rapid_ocr_v6_engine()`), forcing any digit/sign disagreement below `0.85` into Quarantine.
   - `_refine_cjk_and_low_conf_items()` re-runs `PP-OCRv6` (2× upscale + 24 px border) on CJK hallucinations, tiny low-confidence fragments, and garbled multi-character English prose scoring `< 0.78`.
2. **Confidence Scoring Without Math Dilution**:
   - Combines character-length-weighted prose confidence with a strict minimum across multi-character spans (`>= 4` alnum chars), inline math (`$...$` / `HIGH_RISK_MATH_RE`), and MCQ options (`(A)`–`(D)`).
   - Uncertain `< 0.85` heuristic superscript edits (`_recover_superscripts_on_raw_items()`) stay `<= 0.84` so they cannot bypass HITL verification.
3. **Pixel-Verified Geometry & Symbol Recovery**:
   - **Rupee (`₹`) & Angle (`∠`)**: `_is_rupee_glyph()` (two upper crossbar peaks + lower-right diagonal check rejecting `F`, `E`, `=`) and `_is_angle_glyph()` (bottom baseline + right-leaning upper centroid + low left-edge vertical ink rejecting `L`).
   - **Adobe Symbol PUA (`0xF0xx`)**: `_render_spans_with_math()` in `layout.py` decodes Symbol PUA codepoints (`Δ`, `∠`, `≅`, `≠`, `≤`, `°`, `×`, `π`, `θ`).
   - **`π` (`Tr`), Powers, Trig & Calculus**: `_clean_math_token()` converts `Tr 2` / `πr2` -> `\pi r^2` and `r2` -> `r^2`; `_recover_missing_half()` falls back to `PP-OCRv6` on `.2` or `T` numerator/denominator glitches; `UNICODE_TO_LATEX` and `_merge_ocr_detections_to_lines()` normalize trig powers (`\sec^3`, `\operatorname{cosec}^2`), guarded `0` -> `\theta` (`sec 0.cosec 0` while preserving `= 0` and `0.5`), and calculus symbols (`∫`, `∬`, `∮`, `∂`, `∇`, `∏`, `→`, `∞`).
   - **Image-First Tables**: `BlockType.TABLE` blocks without structured HTML/JSON stay preserved as lossless 300 DPI PNGs at `confidence >= 0.95`.
   - **Learned Deterministic Rules**: Applies verified token replacements from `data/learned_rules.json` via `apply_learned_rules()`.

### Stage 4: Question Segmentation & Positional Asset Linking (`question_parser.py`)
- Monotonic anchor parser (`_is_question_anchor_line()`) with CBSE section-banner/instruction state (`in_section_preamble`), footer chrome stripping (`CBSE_CHROME_LINE_RE`), and split MCQ label merging (`(A)` + same-row value).
- Protects right-side MCQ options (`(B) 4`) via `OPTION_PAIR_TAIL_RE` while capturing right-margin `marks_text`, `OR` dividers (`has_internal_or`), and Visually Impaired blocks (`vi_alternative_text`).
- Inserts `[[IMG:<asset_id>]]` / `[[TBL:<asset_id>]]` inline and computes exact single-line `anchor_line_before` / `anchor_line_after`, `image_sha256`, `width_ratio`, `placement` (`block_left` vs `block_center`), and stitched per-entry 300 DPI audit crops.

---

## 3. 100% Sanctity Verification Gate (`validator.py` & `app.py`)

Every extracted question is evaluated by `run_sanctity_gate()`:
1. **`sequence_integrity`**: Verifies monotonic question numbering (`1, 2, 3...`) with zero skipped, duplicate, or `0` unanchored questions.
2. **`latex_compile`**: Checks `$` / `$$` parity, balanced `{}` / `\left..\right` / `\begin..\end`, `KNOWN_LATEX_MACROS` (including `\overrightarrow`, `\therefore`, `\because`, `\measuredangle`, `\implies`, `\iff`), braced 2-argument `\frac`/`\dfrac`/`\tfrac` arity, double-superscript rejection (`x^2^3`), and optional `katex` CLI validation.
3. **`pixel_coverage`**: Audits page body ink not covered by layout blocks.
4. **`confidence_threshold`**: Enforces `min_ocr_confidence = 0.85` / `min_math_confidence = 0.80`, rejects Hindi/Devanagari (`\u0900–\u097f`), CJK (`\u4e00–\u9fff`), PUA (`\ue000–\uf8ff`), `\ufffd`, leaked `P.T.O.` / `Q.P. Code` chrome, empty or degree-inconsistent MCQ options, missing `[[IMG/TBL:...]]` tokens, anchor mismatches, outer 2 px perimeter ink clipping (`_check_crop_edge_clipping()`), and table HTML/JSON row mismatches when structured markup is present.
5. **Protected HITL Approval & Read-Time Tamper Check**:
   - `POST /quarantine/{question_id}/approve` runs LaTeX + structural validation unconditionally (even when `body_text` is unchanged) unless `force_override=True` is explicitly passed after visual review, synchronizes `anchor_line_before`/`anchor_line_after`, and recomputes `content_sha256`.
   - `GET /questions/{question_id}/verify-integrity` (and `copy-word` / `export-docx`) recomputes `content_sha256` and verifies on-disk PNG hashes against `question_assets.image_sha256`.

---

## 4. Quarantine Remediation Backends & Hardware Sizing (`gemini_remediator.py`)

`remediate_quarantined_questions()` supports two Vision backends via `Settings.remediator_backend`:
- **`gemini`**: Uses `GEMINI_API_KEY` and `gemini_model` (default `gemini-3.5-flash-lite`) via Google's Interactions / `generateContent` API.
- **`openai_compatible`**: Calls any OpenAI-compatible `/v1/chat/completions` vision endpoint (`vision_api_base_url`, `vision_api_key`, `vision_model`), supporting local/remote **DeepSeek-OCR**, **Ollama** (`http://127.0.0.1:11434/v1`), **llama.cpp**, or **vLLM** servers.

### Sizing Note for 128 GB DDR5 RAM + 16-Core CPU (No CUDA GPU)
- **Ingestion (`RapidOCR` v4 + v6)**: Runs natively on the 16-core CPU across all pages.
- **Quarantine Vision Checking**: On a CPU-only 128 GB DDR5 host, memory capacity easily holds 2B–3B vision models (~2–6 GB), while CPU token decoding (~5–15s/crop quantized via `Ollama`/`llama.cpp`, slower in unquantized PyTorch) is best reserved for the **Quarantine subset** rather than every page of every PDF.
- **Rule Learning**: Validated fixes synthesize safe, localized artifact replacement rules (`RULE_ARTIFACT_CUE_RE`) into `data/learned_rules.json` for deterministic reuse on future ingestions.

---

## 5. Database Schema & MS Word Export

| Table | Key Columns | Integrity & Indexing |
| :--- | :--- | :--- |
| `documents` | `doc_id`, `filename`, `file_sha256`, `total_pages`, `exam_year`, `standard`, `subject_code`, `exam_type`, `qp_code`, `set_no` | Unique `file_sha256` |
| `questions` | `question_id`, `doc_id`, `question_no`, `question_order`, `body_text`, `marks_text`, `has_internal_or`, `vi_alternative_text`, `content_sha256`, `status` | Unique `(doc_id, question_no)`, `status IN ('pending_review', 'verified')` |
| `question_assets` | `asset_id`, `question_id`, `asset_type`, `position_index`, `image_url`, `image_sha256`, `width_ratio`, `placement`, `table_html`, `table_json`, `anchor_line_before`, `anchor_line_after`, `bbox` | FK `question_id` ON DELETE CASCADE |
| `validation_reports` | `report_id`, `doc_id`, `question_id`, `passed`, `checks_json`, `failure_reasons`, `reviewed_by`, `reviewed_at` | FK `doc_id` / `question_id` CASCADE |

- **SQLite Durability**: `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=FULL`, `PRAGMA foreign_keys=ON`, `PRAGMA busy_timeout=10000`, plus immediate `wal_checkpoint(TRUNCATE)`. Reset only via `POST /database/reset` (`confirm == "RESET"`).
- **Word Export (`word_export.py`)**:
  - `POST /questions/{question_id}/copy-word`: Borderless CBSE HTML table + `latex2mathml` MathML + pixel/pt-scaled 300 DPI PNGs copied as `CF_HTML` + `CF_UNICODETEXT`.
  - `POST /questions/export-docx`: Borderless CBSE table `.docx` via `python-docx` with native Word `<m:oMath>` / `<m:oMathPara>` equations (Office `MML2OMML.XSL` when present, or built-in `lxml` MathML-to-OMML AST converter offline).
