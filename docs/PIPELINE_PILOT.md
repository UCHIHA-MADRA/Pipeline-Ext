# Pipeline fixes and pilot result

## Changes made

- Made the scanned-page English probe conservative: it skips a page only when the probe finds clear CJK or Devanagari characters. Sparse English/math headers are sent to the normal extraction path instead. If all pages are filtered, the orchestrator now respects that result rather than restoring every page.
- Added staged-object cleanup when rendering, extraction, or database persistence fails. Forced re-ingestion still leaves the previous database record and its stored files intact unless the replacement commits.
- Offloaded the blocking ingestion call from the async upload route with Starlette's worker-thread helper. Approval and export handlers remain synchronous FastAPI handlers, which FastAPI dispatches through its worker thread pool.
- Restricted Word copy and DOCX export to verified questions. Approval continues to support revalidating and correcting a previously verified record for compatibility with the review workflow.
- Expanded question anchors to recognize fullwidth/ideographic stops, used individual text-line bounds for question audit crops, and added coverage for extracted marks and narrow crops.
- Added `scripts/run_cbse_pilot.py`, which accepts PDF files or ZIP archives and ingests them using a temporary SQLite database and temporary local object store. The default OCR backend is `none`, so it does not download OCR models or write to the configured question bank.

## Running a pilot

From the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\run_cbse_pilot.py "C:\path\to\paper.pdf" "C:\path\to\batch.zip"
```

For scanned batches, select an installed OCR backend, for example:

```powershell
.\.venv\Scripts\python.exe scripts\run_cbse_pilot.py --ocr-backend rapidocr "C:\path\to\batch.zip"
```

The script prints JSON totals and per-file page, question, verified, and quarantined counts. Its temporary database and object store are removed when the command exits.

## Verification result

- Full regression suite: **37 passed**.
- Python compilation and `git diff --check`: passed.
- Pilot smoke run: **1 generated born-digital PDF, 1 page, 2 questions, 2 verified, 0 quarantined** (`ocr_backend=none`).
- No real CBSE PDF/ZIP batch was present in the workspace, so the pilot smoke result validates the runner and born-digital path, not scanned-page OCR accuracy on production papers.
- Pytest emitted one environment deprecation warning from the installed Starlette/httpx TestClient integration; it did not affect test results.
