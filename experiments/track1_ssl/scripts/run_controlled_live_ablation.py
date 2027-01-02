from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmark_unseen_ab import ALL_6_UNSEEN, find_pdf_bytes
from stem_pipeline.config import Settings
from stem_pipeline.db.repository import QuestionBankRepository
from stem_pipeline.db.schema import create_db_engine, create_session_factory, init_db
from stem_pipeline.neural.inference import NeuralLayoutPruner
import stem_pipeline.pipeline.extractors as ext_mod
from stem_pipeline.pipeline.orchestrator import PipelineOrchestrator
from stem_pipeline.storage.object_store import create_object_store

OUT_JSON = REPO_ROOT / "data" / "neural_layout" / "controlled_4way_ablation.json"


class _CountingOCRProxy:
    def __init__(self, engine: Any, stats: dict[str, Any]) -> None:
        self._engine = engine
        self._stats = stats

    def __call__(self, img: Any, *args: Any, **kwargs: Any):
        t0 = time.perf_counter()
        res = self._engine(img, *args, **kwargs)
        self._stats["ocr_time_s"] += time.perf_counter() - t0
        self._stats["ocr_calls"] += 1
        try:
            sh = getattr(img, "shape", None)
            if sh is not None and len(sh) >= 2:
                self._stats["ocr_megapixels"] += (int(sh[0]) * int(sh[1])) / 1_000_000.0
        except Exception:
            pass
        return res

    def __getattr__(self, item: str):
        return getattr(self._engine, item)


class _UnwrapperOnlyPruner(NeuralLayoutPruner):
    """Runs ONLY deterministic born-digital container unwrapping; zero neural vision/hybrid scoring."""

    def __init__(self) -> None:
        super().__init__(checkpoint_path=None, vision_checkpoint_path=None)

    @property
    def enabled(self) -> bool:
        return False

    @property
    def vision_enabled(self) -> bool:
        # True only so orchestrator enters pre_ocr_process_blocks
        return True

    def pre_ocr_process_blocks(self, *args, **kwargs):
        ordered_blocks = kwargs.get("ordered_blocks", kwargs.get("blocks", args[0] if args else []))
        page_artifacts = kwargs.get("page_artifacts", args[1] if len(args) > 1 else {})
        pdf_doc = kwargs.get("pdf_doc", args[2] if len(args) > 2 else None)
        u_stats = self.unwrap_misclassified_containers(ordered_blocks, page_artifacts, pdf_doc=pdf_doc)
        self.runtime_stats["blocks_rescued"] += u_stats.get("blocks_rescued", 0)
        return {
            **u_stats,
            "scan_pages_scored": 0,
            "scan_blocks_scored": 0,
            "scan_blocks_pruned": 0,
        }

    def prune_and_score_blocks(self, *args, **kwargs):
        return {"pages_scored": 0, "blocks_scored": 0, "blocks_pruned": 0, "neural_splits": 0}


def build_arm_pruner(arm: str) -> tuple[pathlib.Path | None, pathlib.Path | None, NeuralLayoutPruner | None]:
    if arm == "1_baseline":
        return None, None, None
    if arm == "2_unwrapper_only":
        return None, None, _UnwrapperOnlyPruner()
    if arm == "3_unwrapper_scratch":
        full_ckpt = REPO_ROOT / "data" / "neural_layout" / "full100_scratch.pt"
        vis_ckpt = REPO_ROOT / "data" / "neural_layout" / "paper_experiments" / "ckpts" / "abl_ft100_untrained_random.pt"
        assert full_ckpt.exists(), f"Missing {full_ckpt}"
        assert vis_ckpt.exists(), f"Missing {vis_ckpt}"
        return full_ckpt, vis_ckpt, None
    if arm == "4_unwrapper_page_lejepa":
        full_ckpt = REPO_ROOT / "data" / "models" / "full100_page_lejepa_ft.pt"
        vis_ckpt = REPO_ROOT / "data" / "models" / "vis100_page_lejepa_ft.pt"
        assert full_ckpt.exists(), f"Missing {full_ckpt}"
        assert vis_ckpt.exists(), f"Missing {vis_ckpt}"
        return full_ckpt, vis_ckpt, None
    raise ValueError(f"Unknown arm: {arm}")


def run_arm_on_paper(fname: str, pdf_bytes: bytes, arm: str) -> dict[str, Any]:
    full_ckpt, vis_ckpt, custom_pruner = build_arm_pruner(arm)
    ocr_stats: dict[str, Any] = {"ocr_calls": 0, "ocr_time_s": 0.0, "ocr_megapixels": 0.0}
    orig_getter = ext_mod._get_rapid_ocr_engine

    def _wrapped_getter():
        return _CountingOCRProxy(orig_getter(), ocr_stats)

    if hasattr(orig_getter, "cache_info"):
        _wrapped_getter.cache_info = orig_getter.cache_info
    if hasattr(orig_getter, "cache_clear"):
        _wrapped_getter.cache_clear = orig_getter.cache_clear

    ext_mod._get_rapid_ocr_engine = _wrapped_getter
    try:
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            cfg = Settings(
                database_url=f"sqlite:///{(tdp / 'ablation.db').as_posix()}",
                local_storage_dir=tdp / "obj",
                neural_pruner_ckpt=full_ckpt,
                neural_pruner_threshold=0.12,
                neural_vision_pruner_ckpt=vis_ckpt,
                neural_vision_pruner_threshold=0.08,
            )
            engine = create_db_engine(cfg.database_url)
            init_db(engine)
            db = create_session_factory(engine)()
            try:
                orch = PipelineOrchestrator(
                    settings=cfg,
                    store=create_object_store(cfg),
                    repo=QuestionBankRepository(db),
                    neural_pruner=custom_pruner,
                )
                if arm in ("3_unwrapper_scratch", "4_unwrapper_page_lejepa"):
                    assert orch.neural_pruner.enabled and orch.neural_pruner.vision_enabled, f"Checkpoints inactive for {arm}"

                t0 = time.perf_counter()
                res = orch.ingest_pdf(filename=fname, pdf_bytes=pdf_bytes, english_only=True)
                total_s = round(time.perf_counter() - t0, 2)

                qnos = sorted(int(q.question_no) for q in res.questions if str(q.question_no).isdigit())
                expected_max = max(38, max(qnos)) if qnos else 38  # Fixed denominator (no hidden Q.38 on 30-1-2P)
                missing = sorted(set(range(1, expected_max + 1)) - set(qnos))
                return {
                    "filename": fname,
                    "arm": arm,
                    "qs": len(res.questions),
                    "expected_max": expected_max,
                    "verified": res.verified_count,
                    "quarantined": res.quarantined_count,
                    "missing": missing,
                    "missing_count": len(missing),
                    "total_s": total_s,
                    "ocr_calls": int(ocr_stats["ocr_calls"]),
                    "ocr_time_s": round(float(ocr_stats["ocr_time_s"]), 2),
                    "ocr_megapixels": round(float(ocr_stats["ocr_megapixels"]), 2),
                    "neural_stats": dict(orch.neural_pruner.runtime_stats),
                }
            finally:
                db.close()
                engine.dispose()
    finally:
        ext_mod._get_rapid_ocr_engine = orig_getter


def main() -> None:
    parser = argparse.ArgumentParser(description="4-way controlled live ablation isolating Unwrapper vs Scratch vs Page-LeJEPA.")
    parser.add_argument("--papers", nargs="*", default=ALL_6_UNSEEN)
    parser.add_argument(
        "--arms",
        nargs="*",
        default=["1_baseline", "2_unwrapper_only", "3_unwrapper_scratch", "4_unwrapper_page_lejepa"],
    )
    args = parser.parse_args()

    pdfs = find_pdf_bytes(args.papers)
    # Warm up RapidOCR once before timing
    _ = ext_mod._get_rapid_ocr_engine()

    rows: list[dict[str, Any]] = []
    if OUT_JSON.exists():
        rows = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    done_keys = {(r["filename"], r["arm"]) for r in rows}

    for idx, fn in enumerate(args.papers):
        if fn not in pdfs:
            print(f"SKIP missing {fn}")
            continue
        # Rotate arm order per paper to average out CPU thermal drift
        arm_order = args.arms[idx % len(args.arms) :] + args.arms[: idx % len(args.arms)]
        print(f"\n=== [{idx+1}/{len(args.papers)}] {fn} ===", flush=True)
        for arm in arm_order:
            if (fn, arm) in done_keys:
                prev = next(r for r in rows if r["filename"] == fn and r["arm"] == arm)
                print(f"  [CACHED] {arm:<24} | Qs={prev['qs']:2d}/38 Ver={prev['verified']:2d} Miss={prev['missing']} | {prev['total_s']:6.1f}s | OCR={prev['ocr_calls']:3d} ({prev['ocr_megapixels']:5.1f} MP)", flush=True)
                continue
            r = run_arm_on_paper(fn, pdfs[fn], arm)
            rows.append(r)
            done_keys.add((fn, arm))
            OUT_JSON.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            print(
                f"  [RUN   ] {arm:<24} | Qs={r['qs']:2d}/{r['expected_max']} Ver={r['verified']:2d} Miss={r['missing']} | "
                f"total={r['total_s']:6.1f}s | ocr={r['ocr_time_s']:5.1f}s ({r['ocr_calls']:3d} calls, {r['ocr_megapixels']:5.1f} MP)",
                flush=True,
            )

    # Aggregate summary across all completed papers per arm
    print("\n=== 4-WAY CONTROLLED ABLATION AGGREGATE SUMMARY ===")
    print(f"{'Arm':<25} | {'Papers':>6} | {'Qs':>5} | {'Ver':>4} | {'Miss(/38)':>9} | {'OCR Calls':>9} | {'OCR MP':>7} | {'OCR s':>7} | {'Total s':>8}")
    print("-" * 102)
    for arm in args.arms:
        sub = [r for r in rows if r["arm"] == arm and r["filename"] in args.papers]
        if not sub:
            continue
        print(
            f"{arm:<25} | {len(sub):6d} | {sum(r['qs'] for r in sub):5d} | {sum(r['verified'] for r in sub):4d} | "
            f"{sum(r['missing_count'] for r in sub):9d} | {sum(r['ocr_calls'] for r in sub):9d} | "
            f"{sum(r['ocr_megapixels'] for r in sub):7.1f} | {sum(r['ocr_time_s'] for r in sub):7.1f} | {sum(r['total_s'] for r in sub):8.1f}"
        )
    print(f"\nSaved -> {OUT_JSON}")


if __name__ == "__main__":
    main()
