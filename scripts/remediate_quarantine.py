"""Correct quarantined questions using Vision OCR (Gemini or OpenAI-compatible DeepSeek-OCR/Ollama/vLLM) and learn future rules."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from uuid import UUID

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT / "src", PROJECT_ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from stem_pipeline.config import get_settings
from stem_pipeline.db.repository import QuestionBankRepository
from stem_pipeline.db.schema import create_db_engine, create_session_factory, init_db
from stem_pipeline.pipeline.gemini_remediator import remediate_quarantined_questions
from stem_pipeline.storage.object_store import create_object_store


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=("gemini", "openai_compatible"),
        default=None,
        help="Vision backend (defaults to settings.remediator_backend)",
    )
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible /v1 base URL (e.g. http://127.0.0.1:11434/v1)")
    parser.add_argument("--model", default=None, help="Model name override (e.g. deepseek-ocr or qwen2.5vl:3b)")
    parser.add_argument("--api-key", default=None, help="API key (GEMINI_API_KEY or VISION_API_KEY)")
    parser.add_argument("--doc-id", default=None, help="Optional UUID of a specific document")
    parser.add_argument("--limit", type=int, default=None, help="Max quarantined questions to process")
    parser.add_argument("--dry-run", action="store_true", help="Preview corrections without writing DB/rules")
    args = parser.parse_args()

    settings = get_settings()
    active_backend = (args.backend or getattr(settings, "remediator_backend", "gemini")).strip().lower()
    if active_backend == "gemini":
        api_key = (args.api_key or settings.gemini_api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
        if not api_key:
            print("Error: Gemini API key is required (--api-key or GEMINI_API_KEY).", file=sys.stderr)
            return 1
    else:
        api_key = (args.api_key or settings.vision_api_key or os.environ.get("VISION_API_KEY") or "").strip()

    engine = create_db_engine(settings.database_url)
    init_db(engine)
    sessions = create_session_factory(engine)
    store = create_object_store(settings)
    doc_uuid = UUID(args.doc_id) if args.doc_id else None

    try:
        with sessions() as session:
            repo = QuestionBankRepository(session)
            report = remediate_quarantined_questions(
                repo=repo,
                store=store,
                settings=settings,
                api_key=api_key,
                doc_id=doc_uuid,
                limit=args.limit,
                dry_run=args.dry_run,
                backend=active_backend,
                base_url=args.base_url,
                model=args.model,
            )
    finally:
        engine.dispose()

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
