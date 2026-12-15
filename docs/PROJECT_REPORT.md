# STEM PDF Extraction & Verification Pipeline — Design & Architecture Report

## 1. Architecture Overview

The pipeline performs **deterministic English STEM PDF extraction** without passing exam prose through generative LLMs. Every extracted record stays tethered to its lossless **300 DPI PNG** source render and passes a **100% Sanctity Verification Gate** before receiving `status = 'verified'`.

```mermaid
flowchart LR
    A["PDF Upload (/documents/ingest)"] --> B["SHA-256 Dedupe & 300 DPI PNG Render"]
    B --> C["Page Classification (born_digital vs scanned/mixed)"]
    C --> D["Fast Bilingual Probe (_is_english_page)"]
    D --> E["Layout Segmentation & XY-Cut Reading Order"]
    E --> F["300 DPI Figure & Table Cropping -> Object Store"]
    E --> G["Extractors (Native + RapidOCR v4 + PP-OCRv6 Consensus)"]
    G --> H["Pixel-Verified Symbol Recovery (₹, ∠, 0/o/O, Powers, Fractions)"]
    H --> I["Question Anchor Parser & Positional [[IMG/TBL:id]] Linking"]
    I --> J["100% Sanctity Verification Gate"]
    J -- "Passed" --> K["SQLite WAL / PostgreSQL (verified)"]
    J -- "Flagged" --> L["HITL Quarantine Queue (pending_review)"]
    L -- "Human Audit & Structural Re-Check" --> K
    L -- "Optional Batch Remediation" --> M["Gemini Vision (Interactions API)"]
    M -- "Sanctity Re-Check Passed" --> K
    M -- "Rejected / API Failure" --> L
    M --> N["Learned OCR Rules (learned_rules.json)"]
    N --> G
```

---

## 2. Core Accuracy & Extraction Architecture

### A. Confidence Scoring, Dual-Engine Consensus & High-Res OCR (`extractors.py`, `layout.py`)
1. **300 DPI Scanned Figure Confidence (`layout.py`)**: Clean ink-band `BlockType.FIGURE` crops score `0.95` (above `min_math_confidence = 0.80`), avoiding false quarantines on clean tables and geometry diagrams rendered as images.
2. **No Blind Math Dilution (`extractors.py`)**: `_merge_ocr_detections_to_lines()` and `enrich_blocks()` combine character-length-weighted prose confidence with a **strict minimum across**:
   - Multi-character alphanumeric spans (`>= 4` alnum chars), AND
   - **All numeric, operator, exponent, degree, currency, angle, or inline math spans** (`HIGH_RISK_MATH_RE`, `$...$`), plus MCQ option lines (`(A)`–`(D)`).
   Uncertain heuristic exponent edits (`_recover_superscripts_on_raw_items()`) do **not** inflate low confidence above threshold (`< 0.85` stays `<= 0.84` for HITL verification).
3. **Full-Resolution `LANCZOS` Resampling & Dual-Engine Math Consensus (`extractors.py`)**:
   - `_get_rapid_ocr_engine()` uses `use_angle_cls=False` and `limit_side_len=3600`, and `_try_build_rapid_ocr()` keeps up to `3600 px` with `Image.Resampling.LANCZOS` so thin digits, subscripts, and degree dots on 300 DPI A4 pages are preserved sharply.
   - `_consensus_verify_math_line()` + `_extract_math_skeleton()` cross-check numeric/math lines (comparing normalized digits and core arithmetic/relation operators) against offline `PP-OCRv6` (`_get_rapid_ocr_v6_engine()`), forcing any single-digit or sign disagreement (e.g., `90°` vs `o06`, `+` vs `-`, `3` vs `8`) below `0.85` into HITL Quarantine.
   - `_reverify_short_math_items()` enforces dual-engine consensus cleanly without unconditional `≠` confidence bypasses.
4. **Image-First Tables**: `BlockType.TABLE` blocks stored intentionally as lossless 300 DPI PNG crops keep `table_html=None` / `table_json=None` at `confidence >= 0.95` without penalty; HTML/JSON row-count checks run when structured table markup is present.

### B. UTF-8 Characters, Adobe Symbol PUA, Rupee (`₹`), Angle (`∠`), & Option Repair
1. **Why Offline OCR Dropped `₹` (`U+20B9`) and `∠` (`U+2220`)**: The bundled offline recognizers (`ch_PP-OCRv4` / `ppocr_keys_v1.txt`) lack `₹` and `∠`, often dropping them or emitting `?` / CJK glyphs.
2. **Pixel-Verified Geometry Recovery (`extractors.py`)**:
   - **`_is_rupee_glyph`**: Detects `₹` via two upper parallel horizontal crossbar peaks separated by a stem valley plus lower-right stroke geometry while rejecting `F`, `E`, and `=`.
   - **`_is_angle_glyph`**: Detects `∠` before geometry vertices via bottom baseline (`>= 0.68`), no top bar (`<= 0.42`), low left-edge vertical stem coverage (`<= 0.45`, rejecting `L`), and right-leaning upper centroid.
   - **Adobe Symbol PUA Decoding (`layout.py`)**: `_render_spans_with_math()` decodes `0xF0xx` Adobe Symbol PUA codepoints (`Δ`, `∠`, `≅`, `≠`, `≤`, `°`, `×`, `π`, `θ`) directly and routes remaining PUA or vector-omitted math blocks to 300 DPI crop OCR.
   - **`0` vs `o` / `O` vs `°` & Option `(D) 90°`**: Repairs trig shorthand (`sin 60o` -> `sin 60°`), unambiguous numeric `o`/`O` (`7o.` -> `70.`, `1oo` -> `100`, `1,ooo` -> `1,000`) while preserving tokens like `H2O`, guards `sin 0` -> `sin \theta` (never rewriting `= 0` or `0°`), and re-crops short MCQ options tightly with white padding.

---

## 3. 100% Sanctity Verification Gate (`validator.py` & `app.py`)

Every ingested question passes through `run_sanctity_gate()`:
1. **Sequence Integrity (`check_sequence_integrity`)**: Verifies monotonic numbering (`1, 2, 3...`) with zero skipped, duplicate, or unanchored (`0`) questions.
2. **LaTeX Syntax & Arity Check (`validate_latex_in_text`)**: Verifies delimiter parity (`$`/`$$`), balanced `{}` / `\left..\right` / `\begin..\end`, approved math macros (`KNOWN_LATEX_MACROS`, including `\overrightarrow`, `\overleftarrow`, `\therefore`, `\because`, `\measuredangle`, `\implies`, `\iff`), two-argument braced `\frac`/`\dfrac`/`\tfrac` arity, no double superscripts (`x^2^3`), and optional `katex` CLI verification when installed on `PATH`.
3. **Page Pixel Coverage Audit (`audit_page_pixel_coverage`)**: Ensures non-whitespace ink inside page margins is covered by detected layout blocks.
4. **Confidence, Language, Chrome, Anchors & Crop Audit (`check_confidence_and_tables`)**:
   - Rejects Hindi/Devanagari (`\u0900-\u097f`), CJK (`\u4e00-\u9fff`), PUA (`\ue000-\uf8ff`), and `\ufffd`, as well as unstripped CBSE page chrome (`P.T.O.`, `Q.P. Code`) and common digit/symbol OCR artifacts (`5"`, `cm2` unformatted powers, `o` inside digits).
   - Verifies inline `[[IMG:id]]` / `[[TBL:id]]` tokens AND positional `anchor_line_before` / `anchor_line_after` consistency against `body_text`.
   - Audits outer perimeters of local 300 DPI crops (`_check_crop_edge_clipping`) to catch clipped geometry vertex labels or borders.
   - Enforces matching HTML/JSON row counts whenever table markup is extracted.
- **Protected HITL Approval (`POST /quarantine/{question_id}/approve`)**: Both edited and unedited approvals validate the final `body_text`—using the stored text when no edit is supplied—against LaTeX syntax, required `[[IMG/TBL:id]]` tokens, Hindi/CJK/PUA characters, and `[OCR_REQUIRED]` / `[MATH_OCR_REQUIRED]` placeholders; invalid content receives HTTP `422`. Edited text synchronizes `anchor_line_before`/`anchor_line_after`; approval recomputes `content_sha256` (covering `body_text`, `marks_text`, `vi_alternative_text`, and `image_sha256`) and refuses failed `QuestionValidationResult` payloads unless `force_override=True`.
- **Read-Time Tamper Verification (`GET /questions/{question_id}/verify-integrity`)**: Recomputes `content_sha256` and verifies on-disk 300 DPI asset PNG hashes against `question_assets.image_sha256`.

---

## 4. Gemini-Assisted Quarantine Remediation

- **Optional Batch Command**: `scripts/remediate_quarantine.py` processes all currently quarantined questions by default. `--doc-id`, `--limit`, and `--dry-run` scope or preview a run.
- **Vision Correction**: The remediator sends the question's original 300 DPI crop and extracted text to Gemini through the Interactions API. The default model is `gemini-3.5-flash-lite`; `GEMINI_API_KEY` is read from local settings/environment, and `GEMINI_MODEL` can select another supported model. The retired `gemini-2.5-flash` setting is mapped to the current default.
- **Re-Validation Before Approval**: A response is checked for valid LaTeX and structural/table constraints before it can be approved. A valid correction updates the question body, recomputes its content hash, records a validation report, and sets the row to `verified`. Invalid responses or API failures leave the question in `pending_review`.
- **Learned Rules**: Safe, localized OCR-token corrections are written to `data/learned_rules.json` only after a correction passes validation. Future extraction applies those rules; they reduce repeat mistakes but do not replace the Sanctity Gate.
- **Persistence**: All ingested questions, including quarantined ones, are stored in the configured SQLite or PostgreSQL database and persist across service restarts. Explicit database resets, document deletion, or document replacement can remove records; back up the database and `data/object_store` together.

---

## 5. Database Schema, Durability & Word Export

### A. Persistence & Atomic Re-Ingestion (`config.py`, `db/schema.py`, `db/repository.py`)
- **Anchored Storage Paths**: `config.py` anchors the default SQLite database (`data/stem_qbank.db`) and `LocalObjectStore` (`data/object_store`) to `PROJECT_ROOT`.
- **Crash-Safe SQLite WAL**: `db/schema.py` sets `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=FULL`, `PRAGMA foreign_keys=ON`, and `PRAGMA busy_timeout=10000`, with immediate `wal_checkpoint(TRUNCATE)` on commits.
- **Persistent Storage & Query Ordering**: Questions persist across restarts. Clearing requires `POST /database/reset` with `confirm == "RESET"`; deleting or replacing a document also removes its old records. `replace_doc_id` swaps atomically in SQLite before running post-commit `LocalObjectStore.delete_prefix(f"documents/{replace_doc_id}/")`. `question_no` lookups are case-insensitive (`func.lower`), `PATCH /documents/{doc_id}` edits all CBSE metadata fields (`subject_code`, `qp_code`, `set_no`, `exam_type`), and `/questions/search` orders by `(exam_year DESC, qp_code ASC, question_order ASC)`.

| Table | Purpose | Primary Key / Constraints |
| :--- | :--- | :--- |
| `documents` | PDF provenance, SHA-256, `exam_year`, `standard`, `subject_code`, `exam_type`, `qp_code`, `set_no` | `doc_id` (UUID), unique `file_sha256` |
| `questions` | Ordered questions, `body_text`, `marks_text`, `vi_alternative_text`, `has_internal_or`, `content_sha256`, `status` | `question_id` (UUID), unique `(doc_id, question_no)`, `status IN ('pending_review', 'verified')` |
| `question_assets` | 300 DPI crops, `image_sha256`, `width_ratio`, `placement`, optional table HTML/JSON, `anchor_line_before/after` | `asset_id` (UUID), FK `question_id` CASCADE |
| `validation_reports` | Per-check audit trail + HITL reviewer sign-off | `report_id` (UUID), FK `doc_id` / `question_id` CASCADE |

### B. CBSE Batch Guardrails & Word Copy/Export (`orchestrator.py`, `question_parser.py`, `exporter/word_export.py`)
- **CBSE Filename & Variant Metadata**: `parse_cbse_maths_filename()` parses `30/x/y` (`subject_code='041'`, Maths Standard), `430/x/y` (`subject_code='241'`, Maths Basic), and `30(B)` / `430(B)` Visually Impaired (`exam_type='VI'`) papers, while `segment_questions_and_link_assets()` isolates Visually Impaired alternative blocks into `vi_alternative_text`.
- **Copy for MS Word (`POST /questions/{question_id}/copy-word`)**: Requires `status = 'verified'` and runs `verify_question_integrity()` before building a borderless CBSE HTML table containing MathML equations (`latex2mathml`) and pixel+pt scaled 300 DPI PNGs for `CF_HTML` + `CF_UNICODETEXT` clipboard output.
- **Export `.docx` (`POST /questions/export-docx`)**: Requires every selected question to be verified and pass `verify_question_integrity()` before building a borderless CBSE table layout via `python-docx`, streaming inline and standalone `[[IMG/TBL:id]]` tokens without dropping text-adjacent assets, centering bold `OR` dividers, and converting `$...$` / `$$...$$` into native Word OMML (`<m:oMath>` / `<m:oMathPara>`) via Office `MML2OMML.XSL` when present or built-in `lxml` MathML AST translation offline.

### C. Server Launch Commands
```powershell
cd "C:\Users\admin\Desktop\Pipeline Ext"
# Development (watches src/ only):
.\.venv\Scripts\python.exe -m uvicorn stem_pipeline.api.app:app --reload --reload-dir src
# Production / Batch ingestion (no reloader):
.\start_prod.ps1
```
