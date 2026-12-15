# STEM PDF Extraction & Verification Pipeline

Deterministic English-scoped STEM PDF ingestion, 300 DPI ground-truth PNG rendering, multi-column reading-order resolution, canonical LaTeX math extraction, positional asset linking (`[[IMG:<id>]]` / `[[TBL:<id>]]` + `anchor_line_before` / `anchor_line_after`), automated 100% Sanctity Verification Gate, and Human-in-the-Loop (HITL) Quarantine Review UI.

---

## 1. Starting the Server

From `C:\Users\admin\Desktop\Pipeline Ext`:

```powershell
cd "C:\Users\admin\Desktop\Pipeline Ext"
.\.venv\Scripts\python.exe -m uvicorn stem_pipeline.api.app:app --reload --reload-dir src
```

Once started:
- **Question Bank, Search & Database Workbench UI**: `http://127.0.0.1:8000/` (or `/review`)
  - **Browse & Ask Questions**: Filter PDFs by **Year** and searchable dropdown, ask by question number(s) (`4, 13, 22`), keyword, status, or figure/table presence, and edit inline side-by-side with 300 DPI audit crops.
  - **Upload PDF**: Drag & drop or pick a PDF, optionally tag `Exam Year`, and toggle `english_only`.
  - **Quarantine**: HITL review & approval queue for flagged questions.
  - **Database**: Built-in live SQLite/PostgreSQL table explorer (`documents`, `questions`, `question_assets`, `validation_reports`) — no separate SQLite install needed.
- **Swagger / OpenAPI Interactive Docs**: `http://127.0.0.1:8000/docs`
- **Health Check**: `http://127.0.0.1:8000/health`

By default (without a `.env` file), the server runs 100% locally using SQLite (`./data/stem_qbank.db`) and local object storage (`./data/object_store`).

---

## 2. Ingesting a PDF

### Option A: Web UI (`/review` or `/docs`)
1. Open `http://127.0.0.1:8000/review` and click **Upload PDF** in the top bar (or use `POST /documents/ingest` in `http://127.0.0.1:8000/docs`).
2. Wait for ingestion to complete; the header displays verified vs. quarantined counts, and any quarantined questions appear immediately in the left queue.

### Option B: `curl.exe` (PowerShell)
```powershell
# Default: english_only=true (filters out Hindi/Devanagari pages in bilingual CBSE papers)
curl.exe -F "file=@C:\path\to\exam.pdf" "http://127.0.0.1:8000/documents/ingest?english_only=true"
```
Set `english_only=false` if your PDF is strictly single-language English and you want every page processed without language filtering.

### Option C: Python (`PipelineOrchestrator`)
```python
from stem_pipeline.config import Settings
from stem_pipeline.db.repository import QuestionBankRepository
from stem_pipeline.db.schema import create_db_engine, create_session_factory, init_db
from stem_pipeline.pipeline.orchestrator import PipelineOrchestrator
from stem_pipeline.storage.object_store import create_object_store

settings = Settings()
engine = create_db_engine(settings.database_url)
init_db(engine)
SessionLocal = create_session_factory(engine)
store = create_object_store(settings)

with SessionLocal() as db:
    orch = PipelineOrchestrator(settings, store, QuestionBankRepository(db))
    pdf_bytes = open(r"C:\path\to\exam.pdf", "rb").read()
    result = orch.ingest_pdf("exam.pdf", pdf_bytes, english_only=True)
    print(result.doc_id, result.verified_count, result.quarantined_count)
```

Uploading the exact same PDF again returns `"duplicate": true` and the existing `doc_id` (deduplicated via SHA-256).

---

## 3. Retrieving Questions & Linked Assets

### List or filter questions in a document (reading order)
```powershell
# All questions
curl.exe "http://127.0.0.1:8000/documents/<doc_id>/questions"

# Multiple specific questions (comma-separated or repeated query params) + status filter
curl.exe "http://127.0.0.1:8000/documents/<doc_id>/questions?question_nos=4,12,22&status=verified"
```

### Batch fetch multiple questions (JSON)
Useful when requesting large lists of question numbers; also reports any `missing_question_nos`:
```powershell
curl.exe -X POST "http://127.0.0.1:8000/documents/<doc_id>/questions/batch" `
  -H "Content-Type: application/json" `
  -d '{"question_nos": ["4", "12", "22"], "verified_only": true}'
```

### Lookup a specific question by number
```powershell
curl.exe "http://127.0.0.1:8000/documents/<doc_id>/questions/4"
```
Returns `status` (`"verified"` or `"pending_review"`), `body_text` with inline `[[IMG:<asset_id>]]` / `[[TBL:<asset_id>]]` tokens, `assets` (each with `image_url`, `table_html`, `table_json`, `anchor_line_before`, `anchor_line_after`, and `bbox`), and `source_crop_url` (stitched 300 DPI audit PNG).

### Fetch cropped asset or audit PNGs
Strip the `local://qbank/` or `s3://qbank/` scheme prefix from `image_url` or `source_crop_url` and request `/assets/<key>`:
```powershell
curl.exe "http://127.0.0.1:8000/assets/documents/<doc_id>/assets/p5_img_0006.png" --output figure.png
```

---

## 4. HITL Quarantine Queue & Approval Workflow

Any question failing the **100% Sanctity Verification Gate** (`sequence_integrity`, `latex_compile`, `pixel_coverage`, or `confidence_threshold` / table HTML-JSON parity) enters `status = "pending_review"`.

1. Open `http://127.0.0.1:8000/review` (or query `GET /quarantine` / `GET /quarantine?doc_id=<doc_id>`).
2. Inspect the original 300 DPI stitched question crop on the left side-by-side with the failure reasons, positional anchors, editable text/LaTeX, and live KaTeX preview on the right.
3. Fix any OCR/LaTeX issues in the editor and click **Clear & Mark Verified** (or `POST /quarantine/{question_id}/approve`):
   ```powershell
   curl.exe -X POST "http://127.0.0.1:8000/quarantine/<question_id>/approve" `
     -H "Content-Type: application/json" `
     -d '{"body_text": "Corrected question with $\\frac{2}{3}$.", "reviewer": "alice"}'
   ```
   - Invalid LaTeX edits are rejected with HTTP `422`.
   - Valid approvals recompute `content_sha256`, record an audit row in `validation_reports`, and set `status = "verified"`.

### Gemini-assisted quarantine remediation
All extracted questions, including quarantined questions, are stored in the configured database. The default local setup uses `data/stem_qbank.db`, which persists across server restarts; questions remain there unless you explicitly reset/delete the database or replace a document. Back up the database and `data/object_store` together to preserve question records and their source crops.

To let Gemini correct quarantined questions, add your key to the local `.env` file (never commit or paste the key into chat):
```ini
GEMINI_API_KEY=your-key
GEMINI_MODEL=gemini-3.5-flash-lite
```

Run the batch command from the project root in PowerShell:
```powershell
.\.venv\Scripts\python.exe .\scripts\remediate_quarantine.py
```
By default it processes all questions currently in quarantine. Use `--dry-run` to preview without saving corrections or rules, `--doc-id <uuid>` to limit it to one document, or `--limit <count>` to cap a run. The remediator uses Gemini's Interactions API with `gemini-3.5-flash-lite`. Each Gemini correction is rechecked by the Sanctity Gate; failed/invalid results stay quarantined. Verified corrections and their audit reports are saved to the database. Safe reusable OCR-token rules are stored in `data/learned_rules.json` and applied during future extraction. The endpoint `POST /quarantine/remediate` provides the same operation.

---

## 5. Production Stack (PostgreSQL + MinIO)

1. Copy `.env.example` to `.env` and set your PostgreSQL + MinIO credentials:
   ```ini
   DATABASE_URL=postgresql+psycopg://stem_user:stem_pass@localhost:5432/stem_qbank
   STORAGE_BACKEND=minio
   S3_ENDPOINT_URL=http://localhost:9000
   S3_ACCESS_KEY=minioadmin
   S3_SECRET_KEY=minioadmin
   S3_BUCKET=qbank
   ```
2. Start PostgreSQL 16 and MinIO via Docker Compose (auto-applies `migrations/001_init.sql` and creates the `qbank` bucket):
   ```powershell
   docker compose up -d
   ```
3. Start the FastAPI server; it reads `.env` automatically via `Settings`.

---

## 6. Offline Model Configuration

### Currently Active Offline Backends
- **Born-digital PDFs**: `PyMuPDF` extracts the native text layer, `find_tables()` extracts ruled tables, and vector/raster figures are cropped at 300 DPI.
- **Scanned / vector-outlined PDFs**: `PyMuPDF` + `RapidOCR` (`rapidocr-onnxruntime`, bundled ONNX PP-OCRv4 weights) run completely offline on CPU.

### Using Docling & Texify Offline
`docling` and `texify` are installed in `.venv`. In `auto` mode, the pipeline checks for local HuggingFace model weights before loading them (falling back immediately to `PyMuPDF` + `RapidOCR` if weights aren't cached yet):
1. Pre-populate HuggingFace weights on a machine with access to `huggingface.co` into `HF_HOME` (default `%USERPROFILE%\.cache\huggingface`), or copy an existing cache directory / set `DOCLING_ARTIFACTS_PATH`.
2. Run fully air-gapped with:
   ```powershell
   $env:HF_HUB_OFFLINE = "1"
   $env:TRANSFORMERS_OFFLINE = "1"
   $env:LAYOUT_BACKEND = "docling"   # or "auto"
   $env:MATH_BACKEND = "texify"      # or "auto"
   .\.venv\Scripts\python.exe -m uvicorn stem_pipeline.api.app:app
   ```

---

## 7. Running Automated Tests

```powershell
cd "C:\Users\admin\Desktop\Pipeline Ext"
.\.venv\Scripts\python.exe -m pytest -v
```
