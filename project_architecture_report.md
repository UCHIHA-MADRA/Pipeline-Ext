# STEM PDF Extraction & Verification Pipeline — Design & Architecture Report

> [!NOTE]
> A permanent copy of this report is also saved inside the repository at `docs/PROJECT_REPORT.md`.

## 1. Architecture Overview

The pipeline performs **deterministic English STEM PDF extraction** without passing exam prose through generative LLMs. Every extracted record stays tethered to its lossless **300 DPI PNG** source render and passes a **100% Sanctity Verification Gate** before receiving `status = 'verified'`.

```mermaid
flowchart LR
    A["PDF Upload (/documents/ingest)"] --> B["SHA-256 Dedupe & 300 DPI PNG Render"]
    B --> C["Page Classification (born_digital vs scanned/mixed)"]
    C --> D["Fast Bilingual Probe (skip non-English pages)"]
    D --> E["Layout Segmentation & XY-Cut Reading Order"]
    E --> F["300 DPI Figure & Table Cropping -> Object Store"]
    E --> G["Extractors (Native + RapidOCR v4/v6 + Math + Tables)"]
    G --> H["Pixel-Verified Symbol Recovery (₹, ∠, 0/o/O, Powers, Fractions)"]
    H --> I["Question Anchor Parser & Positional [[IMG/TBL:id]] Linking"]
    I --> J["100% Sanctity Verification Gate"]
    J -- "Passed" --> K["SQLite WAL / PostgreSQL (verified)"]
    J -- "Flagged" --> L["HITL Quarantine Queue (pending_review)"]
    L -- "Human Audit & Edit" --> K
```

---

## 2. Why Previous Issues Happened & How Each Was Fixed

### A. Why Accurate Questions Had Low Confidence (e.g. `Q.35` at `0.75`, `Q.16` at `0.78`)
1. **Hardcoded Scanned Figure Confidence (`0.75`)**: In `src/stem_pipeline/pipeline/layout.py` (`PyMuPDFLayoutDetector._segment_scanned_page`), ink-band `BlockType.FIGURE` crops (such as the table diagram in `Q.35`) had a hardcoded `confidence = 0.75`. Because `Settings.min_math_confidence = 0.80` and `min_ocr_confidence = 0.85`, a pixel-exact 300 DPI figure crop always failed both thresholds and dragged down the whole question's confidence. Clean 300 DPI figure crops now score `0.95`.
2. **Single-Token Minimum Penalty**: Previously, taking `min(conf)` across every individual character box allowed a single 1-char glyph (`π`, `≠`, `(i)`) at `0.71–0.84` to fail a cleanly extracted 150-character question. `_merge_ocr_detections_to_lines()` and `enrich_blocks()` in `src/stem_pipeline/pipeline/extractors.py` now compute **character-length-weighted confidence**, while still taking the **strict minimum across multi-character spans (`>= 4` / `>= 6` alphanumeric chars)** so genuinely corrupted OCR lines (like `0.52` garbled text) remain quarantined.

### B. UTF-8 Characters, Rupee Sign (`₹`), Angle (`∠`), `0` vs `o`/`O`, & `(D) 90°`
1. **Why Offline OCR Dropped/Substituted `₹` (`U+20B9`) and `∠` (`U+2220`)**:
   - The bundled offline ONNX recognizers (`rapidocr_onnxruntime` `ch_PP-OCRv4` and `rapidocr` `PP-OCRv6`) use a Chinese+English character dictionary (`ppocr_keys_v1.txt`) that **lacks `₹` and `∠`**.
   - As a result, `₹` was either omitted (leaving `"for  11"`, `"by  7o."`, `"of  1,000"`) or substituted with `?`, `天`, `于`, or `F`; similarly `∠` became whitespace or `Z`.
2. **300 DPI Pixel-Verified Recovery (`extractors.py`)**:
   - **`_is_rupee_glyph`**: Inspects isolated ink components in the 300 DPI crop around double-space/placeholder gaps before numbers; detects **`₹`** deterministically via its **two upper parallel horizontal crossbar peaks (`>= 0.62` ink coverage) separated by a stem valley (`<= 0.42`)**. Legitimate prose like `"for 3 days"` or `"value? 5"` never triggers.
   - **`_is_angle_glyph`**: Verifies a strong bottom baseline stroke (`>= 0.68`) with no top bar (`<= 0.42`) and a right-leaning upper centroid before uppercase geometry vertex names (`∠ AOB`, `∠ APB`, `∠ PTQ`).
   - **`0` vs `o` / `O` vs `°`**: Converts trig shorthand `sin 60o` -> `sin 60°` first, then repairs unambiguous numeric `o`/`O` misreads (`7o.` -> `70.`, `1oo` -> `100`, `1,ooo` -> `1,000`, `3oth` -> `30th`) while keeping chemical/variable names like `H2O` untouched. Also repairs `tan^2 0` / `sin 0` / `sec 0` -> `\theta` and `{V1 + ...}` -> `{\sqrt{1 + ...}}` when `\theta`/`θ` is on the line.
   - **Option `(D) 90°` Orientation**: `_repair_suspicious_option_values()` crops tightly around the option value box with white padding so `.06`/`o06` recovers cleanly as `90°`.

### C. Why the Database Cleared When Stopping Uvicorn (and How It Is Fixed)
1. **Relative Working-Directory Paths**: `Settings` previously used `"sqlite:///./data/stem_qbank.db"` and `Path("./data/object_store")`. Starting `uvicorn` from another directory (e.g. `Desktop` instead of `Pipeline Ext`) silently created a fresh empty SQLite file there. `config.py` now anchors defaults to **`PROJECT_ROOT`** (`Path(__file__).resolve().parents[2]`), so the same DB & object store are always loaded.
2. **Non-Atomic `force_reingest`**: Previously, `PipelineOrchestrator.ingest_pdf()` deleted the old document *before* extraction ran. Stopping the server mid-run wiped the document before the new commit finished. `QuestionBankRepository.save_ingestion()` now swaps `replace_doc_id` inside **one atomic commit** after extraction succeeds.
3. **SQLite WAL Durability**: `src/stem_pipeline/db/schema.py` enables `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, `PRAGMA foreign_keys=ON`, and `PRAGMA busy_timeout=10000` for crash-safe persistence across restarts.

---

## 3. Data Schema, Components & Usage

| Table | Purpose | Primary Key / Constraints |
| :--- | :--- | :--- |
| `documents` | PDF provenance, SHA-256, year, standard | `doc_id` (UUID), unique `file_sha256` |
| `questions` | Ordered questions, UTF-8 + LaTeX + `[[IMG/TBL:id]]` | `question_id` (UUID), unique `(doc_id, question_no)`, `status IN ('pending_review', 'verified')` |
| `question_assets` | 300 DPI crops, table HTML/JSON, `anchor_line_before/after` | `asset_id` (UUID), FK `question_id` CASCADE |
| `validation_reports` | Per-check audit trail + HITL reviewer sign-off | `report_id` (UUID), FK `doc_id` / `question_id` CASCADE |

### Safe Server Launch Command
```powershell
cd "C:\Users\admin\Desktop\Pipeline Ext"
# Development (watches src/ only):
.\.venv\Scripts\python.exe -m uvicorn stem_pipeline.api.app:app --reload --reload-dir src
# Production / Batch ingestion (no reloader):
.\start_prod.ps1
```

## 4. Word Export, CBSE Metadata & Batch Guardrails
- **Adobe Symbol PUA (`0xF0xx`) & `430-*` Bilingual Routing**: `PyMuPDFLayoutDetector` decodes Symbol PUA codepoints (`Δ`, `∠`, `≅`, `≠`, `≤`, `°`, `×`, `π`, `θ`) directly and routes remaining PUA/vector-omitted math blocks to 300 DPI crop OCR; `_is_english_page()` filters sparse vector-Hindi pages (`430-1-1` `p4`).
- **Visually Impaired Isolation & Asset GC**: `segment_questions_and_link_assets()` isolates `For Visually Impaired Candidates only` notes into `questions.vi_alternative_text` cleanly, captures `marks_text`, records `image_sha256` + `width_ratio`, and runs post-commit `LocalObjectStore.delete_prefix()` cleanup on `replace_doc_id`.
- **MS Word Copy-Paste & `.docx` Export**: `src/stem_pipeline/exporter/word_export.py` exposes `POST /questions/{question_id}/copy-word` (`CF_HTML` + `latex2mathml` via `win32clipboard`) and `POST /questions/export-docx` (`python-docx`), wired into the Workbench UI.
