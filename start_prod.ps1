# Production / Batch Ingestion Launcher (runs WITHOUT --reload so long PDF ingests never restart mid-run)
Set-Location $PSScriptRoot
& ".\.venv\Scripts\python.exe" -m uvicorn stem_pipeline.api.app:app --host 127.0.0.1 --port 8000
