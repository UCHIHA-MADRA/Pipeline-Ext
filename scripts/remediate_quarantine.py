"""Correct quarantined questions using Gemini Vision on 300 DPI ground-truth crops and learn future rules."""
from __future__ import annotations

import argparse
import inspect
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


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def main() -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-key", default=None, help="Gemini API key (or set GEMINI_API_KEY)")
    parser.add_argument("--model", default=None, help="Optional Gemini model override (or set GEMINI_MODEL)")
    parser.add_argument("--doc-id", default=None, help="Optional UUID of a specific document")
    parser.add_argument("--limit", type=int, default=None, help="Max quarantined questions to process (>= 1)")
    parser.add_argument("--dry-run", action="store_true", help="Preview corrections without writing DB/rules")
    parser.add_argument(
        "--suggest-only",
        action="store_true",
        help="Stage suggestions without auto-promoting questions to verified (requires human HITL sign-off)",
    )
    parser.add_argument(
        "--no-learn-rules",
        action="store_true",
        help="Do not append new OCR rules to data/learned_rules.json during this run",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON file path to save the full report")
    args = parser.parse_args()

    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")

    doc_uuid: UUID | None = None
    if args.doc_id:
        try:
            doc_uuid = UUID(args.doc_id.strip())
        except ValueError:
            parser.error(f"Invalid UUID for --doc-id: {args.doc_id}")

    settings = get_settings()
    if args.model:
        os.environ["GEMINI_MODEL"] = args.model.strip()
        if hasattr(settings, "gemini_model"):
            settings = settings.model_copy(update={"gemini_model": args.model.strip()})

    api_key = (
        args.api_key
        or getattr(settings, "gemini_api_key", None)
        or os.environ.get("GEMINI_API_KEY")
        or ""
    ).strip()
    if not api_key:
        print("Error: Gemini API key is required (--api-key or GEMINI_API_KEY).", file=sys.stderr)
        return 1

    # Inspect target signature so optional safety flags stay backward-compatible before gemini_remediator.py is updated
    sig = inspect.signature(remediate_quarantined_questions)
    extra_kwargs: dict[str, object] = {}
    if args.suggest_only:
        if "auto_approve" in sig.parameters:
            extra_kwargs["auto_approve"] = False
        else:
            print(
                "Error: --suggest-only requires updated gemini_remediator.py (auto_approve parameter missing).",
                file=sys.stderr,
            )
            return 2
    if args.no_learn_rules:
        if "learn_rules" in sig.parameters:
            extra_kwargs["learn_rules"] = False
        else:
            print(
                "Error: --no-learn-rules requires updated gemini_remediator.py (learn_rules parameter missing).",
                file=sys.stderr,
            )
            return 2

    engine = create_db_engine(settings.database_url)
    init_db(engine)
    sessions = create_session_factory(engine)
    store = create_object_store(settings)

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
                **extra_kwargs,
            )
    finally:
        engine.dispose()

    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        out_path = args.output.resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())