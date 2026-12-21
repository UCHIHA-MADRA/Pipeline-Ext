# STEM PDF Extraction & Verification Pipeline

Deterministic **English-scoped STEM PDF ingestion, LaTeX math extraction, positional asset linking, and 100% Sanctity Verification Gate** with a Human-in-the-Loop (HITL) Quarantine Workbench, Word OMML/MathML export, and pluggable Vision OCR remediation (`Gemini` or local/remote `DeepSeek-OCR` / `Ollama` / `vLLM`).

---

## Key Capabilities

- **Ingestion & Page Routing (`ingestion.py`, `orchestrator.py`)**:
  - SHA-256 file deduplication + lossless **300 DPI PNG** ground-truth page renders.
  - Born-digital vs. scanned/mixed routing via `PyMuPDF` (`fitz`) character-encoding and image-coverage checks.
  - Bilingual CBSE filtering (`_quick_probe_is_english_page` + `_is_english_page`) that skips Devanagari/vector-Hindi pages without dropping English pages containing OCR symbol glitches.
- **Layout Segmentation & Visual Assets (`layout.py`)**:
  - Recursive XY-Cut multi-column reading order.
  - Crops tables and figures at 300 DPI (`padding_px=16`), excludes full-width horizontal divider rules (`height <= 4 pt`, `width >= 45%`), and filters out square QR codes via `cv2.QRCodeDetector`.
- **Deterministic Extraction (`extractors.py`)**:
  - Native PDF text + offline `RapidOCR` (`ch_PP-OCRv4` at up to `3600 px` `LANCZOS` + `PP-OCRv6` dual-engine digit/operator skeleton consensus).
  - Pixel-verified recovery for `₹`, `∠`, `0`/`o`/`O`, `π` (`Tr`), degrees, superscripts, geometric horizontal-bar fractions, trig powers, and calculus Unicode (`∫`, `∂`, `∞`, `→`, `∇`, `∏`).
  - Automatic application of deterministic rules learned from prior remediations (`data/learned_rules.json`).
- **Question Segmentation & Positional Anchoring (`question_parser.py`)**:
  - Monotonic question anchor parser with CBSE section-instruction filtering, split MCQ label merging, right-margin `marks_text` extraction, `OR` divider tracking, and Visually Impaired (`vi_alternative_text`) isolation.
  - Links every image/table with both inline `[[IMG:<id>]]` / `[[TBL:<id>]]` tokens and `anchor_line_before` / `anchor_line_after`.
- **100% Sanctity Verification Gate (`validator.py`)**:
  - `sequence_integrity`, `latex_compile` (delimiter parity, balanced braces/envs, CBSE macro allowlist, `\frac` 2-arg arity, double-superscript check, optional `katex` CLI), `pixel_coverage`, and `confidence_threshold` (language/CJK/PUA/Devanagari checks, chrome leak detection, anchor consistency, and 2 px perimeter-clipping audit).
- **Permanent Persistence & MS Word Export (`db/`, `exporter/word_export.py`)**:
  - SQLite WAL (`PRAGMA synchronous=FULL`, immediate `wal_checkpoint(TRUNCATE)`) anchored to `PROJECT_ROOT` — survives restarts and only wipes on `POST /database/reset` with `confirm == "RESET"`.
  - **Copy for MS Word** (`CF_HTML` + `latex2mathml` via `win32clipboard`) and **Export `.docx`** (borderless CBSE table layout with native Word `<m:oMath>` equations and scaled 300 DPI PNGs).

---

## 1. Starting the Server

From `C:\Users\admin\Desktop\Pipeline Ext`:

```powershell
cd "C:\Users\admin\Desktop\Pipeline Ext"

# Development (auto-reloads on src/ edits):
.\.venv\Scripts\python.exe -m uvicorn stem_pipeline.api.app:app --reload --reload-dir src

# Production / Unattended batch ingestion (no reloader):
.\start_prod.ps1
```

Once running:
- **Workbench UI** (Browse/Search, Upload PDF, Quarantine Review, Database Explorer): `http://127.0.0.1:8000/` (or `/review`)
- **OpenAPI / Swagger UI**: `http://127.0.0.1:8000/docs`
- **Health Check**: `http://127.0.0.1:8000/health`

---

## 2. Ingesting & Querying PDFs

### Upload via UI or `curl.exe`
```powershell
# Default english_only=true filters Hindi pages in bilingual CBSE booklets
curl.exe -F "file=@C:\path\to\30_2_1_Mathematics Std._cl.10.pdf" "http://127.0.0.1:8000/documents/ingest?english_only=true"

# Re-ingest an existing PDF atomically with updated pipeline rules
curl.exe -F "file=@C:\path\to\30_2_1_Mathematics Std._cl.10.pdf" "http://127.0.0.1:8000/documents/ingest?force_reingest=true"
```

### Search, Retrieve, and Export to MS Word
```powershell
# Search across years, subjects (041=Maths Standard, 241=Maths Basic), and question ranges
curl.exe "http://127.0.0.1:8000/questions/search?year=2024&subject_code=041&question_nos=1-10,14"

# Verify DB + on-disk PNG SHA-256 integrity
curl.exe "http://127.0.0.1:8000/questions/<question_id>/verify-integrity"

# Copy verified question to Windows clipboard (CF_HTML + MathML + 300 DPI PNGs)
curl.exe -X POST "http://127.0.0.1:8000/questions/<question_id>/copy-word"

# Export selected questions to .docx with native Word OMML equations
curl.exe -X POST "http://127.0.0.1:8000/questions/export-docx" `
  -H "Content-Type: application/json" `
  -d '{"question_ids": ["<question_id>"], "title": "CBSE Maths Export"}' `
  --output export.docx
```

---

## 3. Quarantine Remediation (`Gemini` or Local `DeepSeek-OCR` / `Ollama` / `vLLM`)

The Quarantine checker (`scripts/remediate_quarantine.py` and `POST /quarantine/remediate`) inspects each flagged question's **300 DPI ground-truth crop**, validates any proposed fix through the Sanctity Gate, updates the database, and synthesizes safe deterministic rules into `data/learned_rules.json`.

### Option A: Local / Self-Hosted OpenAI-Compatible Vision Server (`128 GB DDR5` + `16-Core CPU` or GPU)
Keep fast `RapidOCR` for bulk ingestion, and point the Quarantine checker at a local OpenAI-compatible `/v1/chat/completions` endpoint (e.g., `Ollama`, `llama.cpp`, or `vLLM` serving `deepseek-ocr` or `qwen2.5vl:3b`):

1. Configure `.env` (or pass CLI flags):
   ```ini
   REMEDIATOR_BACKEND=openai_compatible
   VISION_API_BASE_URL=http://127.0.0.1:11434/v1
   VISION_API_KEY=ollama
   VISION_MODEL=deepseek-ocr
   ```
2. Run from CLI or API:
   ```powershell
   # Preview changes without modifying DB
   .\.venv\Scripts\python.exe scripts\remediate_quarantine.py --backend openai_compatible --base-url http://127.0.0.1:11434/v1 --model deepseek-ocr --dry-run

   # Apply verified fixes and learn deterministic rules
   .\.venv\Scripts\python.exe scripts\remediate_quarantine.py --backend openai_compatible --base-url http://127.0.0.1:11434/v1 --model deepseek-ocr
   ```

### Option B: Gemini Vision API
```ini
REMEDIATOR_BACKEND=gemini
GEMINI_API_KEY=your_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```
```powershell
.\.venv\Scripts\python.exe scripts\remediate_quarantine.py --dry-run
.\.venv\Scripts\python.exe scripts\remediate_quarantine.py
```

---

## 4. Utility Scripts & Testing

- **Run full unit & integration test suite**:
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -v
  ```
- **Run isolated CBSE batch pilot** (uses temporary SQLite + object store; does not touch `data/stem_qbank.db`):
  ```powershell
  .\.venv\Scripts\python.exe scripts\run_cbse_pilot.py "C:\path\to\Mathematics_Standard.zip" --ocr-backend rapidocr --only 30-1-1P 430-1-1 30-4-1 --year 2024 --diagnostics --export-docx-check .\pilot_export_test.docx
  ```
- **Re-crop perimeter-flagged assets** to natural whitespace margins from saved 300 DPI page PNGs:
  ```powershell
  .\.venv\Scripts\python.exe scripts\recrop_perimeter_assets.py
  ```

---

## 5. Production Stack (PostgreSQL + MinIO)

Set these in `.env` when moving off local SQLite/filesystem storage:
```ini
DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/stem_qbank
STORAGE_BACKEND=minio
S3_ENDPOINT_URL=http://localhost:9000
S3_ACCESS_KEY=minioadmin
S3_SECRET_KEY=minioadmin
S3_BUCKET=qbank
```

See [docs/PROJECT_REPORT.md](docs/PROJECT_REPORT.md) for the complete system architecture, database schema, Sanctity Gate rules, and hardware sizing analysis.
