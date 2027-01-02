from __future__ import annotations

import contextlib
import io
import itertools
import json
import pathlib
import sqlite3
import sys
from typing import Any

import numpy as np
import pymupdf

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.autopropose_30_1_1_boxes as box_proposer
import scripts.benchmark_diagram_verifier as verifier_mod
import scripts.benchmark_unseen_ab as unseen_ab_mod

OUT_JSON = REPO_ROOT / "data" / "diagram_eval" / "blind_multibooklet_results.json"


def discover_unseen_bilingual_sources(max_candidates: int = 24) -> list[tuple[str, bytes]]:
    """
    Resolve unseen born-digital bilingual CBSE PDFs (excluding 30-1-1 dev paper) by collecting
    all known filenames from ALL_6_UNSEEN and data/stem_qbank.db, then fetching bytes via
    benchmark_unseen_ab.find_pdf_bytes().
    """
    candidate_filenames: list[str] = list(unseen_ab_mod.ALL_6_UNSEEN)

    db_path = REPO_ROOT / "data" / "stem_qbank.db"
    if db_path.exists():
        try:
            connection = sqlite3.connect(str(db_path))
            cursor = connection.cursor()
            for (filename,) in cursor.execute("SELECT DISTINCT filename FROM documents ORDER BY filename"):
                if filename and filename not in candidate_filenames:
                    candidate_filenames.append(str(filename))
            connection.close()
        except Exception:
            pass

    filtered_filenames = [
        name for name in candidate_filenames
        if ("30-1-1" not in name.lower()) and ("30_1_1" not in name.lower())
    ]

    resolved_bytes_map: dict[str, bytes] = {}
    try:
        resolved_bytes_map = unseen_ab_mod.find_pdf_bytes(filtered_filenames)
    except Exception:
        # Fallback: resolve individually if batch call rejects any missing filename
        for filename in filtered_filenames:
            try:
                single_map = unseen_ab_mod.find_pdf_bytes([filename])
                resolved_bytes_map.update(single_map)
            except Exception:
                continue

    discovered_sources: list[tuple[str, bytes]] = []
    for filename, pdf_bytes in sorted(resolved_bytes_map.items()):
        if len(discovered_sources) >= max_candidates or len(pdf_bytes) < 50_000:
            continue
        try:
            pdf_document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
            page_count = len(pdf_document)
            sample_page = pdf_document[min(5, page_count - 1)]
            has_native_objects = bool(sample_page.get_text("text").strip()) or len(sample_page.get_drawings()) > 10
            pdf_document.close()
        except Exception:
            continue
        if page_count >= 16 and has_native_objects:
            discovered_sources.append((filename, pdf_bytes))

    return discovered_sources


def extract_paired_booklet_diagrams(
    pdf_bytes: bytes,
    max_pairs_per_booklet: int = 8,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    Auto-extract paired bilingual diagrams from adjacent pages (handles both even=Hindi/odd=English
    and odd=Hindi/even=English offsets) when candidate counts match and clean alignment >= 0.45.
    """
    pdf_document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    english_assets: dict[str, np.ndarray] = {}
    hindi_assets: dict[str, np.ndarray] = {}
    total_pages = len(pdf_document)
    used_pages: set[int] = set()

    for first_page_num in range(2, total_pages):
        second_page_num = first_page_num + 1
        if first_page_num in used_pages or second_page_num in used_pages:
            continue
        first_candidates = box_proposer.detect_clean_diagram_candidates(pdf_document, first_page_num)
        second_candidates = box_proposer.detect_clean_diagram_candidates(pdf_document, second_page_num)
        if not first_candidates or len(first_candidates) != len(second_candidates):
            continue

        first_ascii_count = sum(
            char.isascii() and char.isalpha()
            for char in pdf_document[first_page_num - 1].get_text("text")
        )
        second_ascii_count = sum(
            char.isascii() and char.isalpha()
            for char in pdf_document[second_page_num - 1].get_text("text")
        )
        if second_ascii_count >= first_ascii_count:
            hindi_page_num, english_page_num = first_page_num, second_page_num
            hindi_sorted = sorted(first_candidates, key=lambda item: item["y_center"])
            english_sorted = sorted(second_candidates, key=lambda item: item["y_center"])
        else:
            english_page_num, hindi_page_num = first_page_num, second_page_num
            english_sorted = sorted(first_candidates, key=lambda item: item["y_center"])
            hindi_sorted = sorted(second_candidates, key=lambda item: item["y_center"])

        matched_any_on_pair = False
        for slot_index, (english_candidate, hindi_candidate) in enumerate(zip(english_sorted, hindi_sorted)):
            english_crop = verifier_mod.render_crop_grayscale(pdf_document, english_page_num, english_candidate["bbox_norm"])
            hindi_crop = verifier_mod.render_crop_grayscale(pdf_document, hindi_page_num, hindi_candidate["bbox_norm"])
            english_edge = verifier_mod.normalize_edge_map(english_crop)
            hindi_edge = verifier_mod.normalize_edge_map(hindi_crop)
            if float((english_edge > 0.20).mean()) < 0.015 or float((hindi_edge > 0.20).mean()) < 0.015:
                continue
            _aligned_hindi, align_score = verifier_mod.register_english_hindi(english_edge, hindi_edge)
            if align_score >= 0.45:
                asset_key = f"P{english_page_num}_S{slot_index}::diagram_p{english_page_num}_s{slot_index}"
                english_assets[asset_key] = english_crop
                hindi_assets[asset_key] = hindi_crop
                matched_any_on_pair = True
                if len(english_assets) >= max_pairs_per_booklet:
                    pdf_document.close()
                    return english_assets, hindi_assets

        if matched_any_on_pair:
            used_pages.add(first_page_num)
            used_pages.add(second_page_num)

    pdf_document.close()
    return english_assets, hindi_assets


def build_synthetic_case_table(asset_keys: list[str]) -> list[dict[str, str]]:
    case_rows: list[dict[str, str]] = []
    case_counter = 1

    for key_first, key_second in itertools.combinations(asset_keys, 2):
        owner_first, desc_first = key_first.split("::", 1)
        owner_second, desc_second = key_second.split("::", 1)
        case_rows.append({
            "case_id": f"M{case_counter:03d}", "case_type": "owner_swap",
            "owner_1": owner_first, "asset_1": desc_first, "owner_2": owner_second, "asset_2": desc_second,
        })
        case_counter += 1

    for key_single in asset_keys:
        owner_single, desc_single = key_single.split("::", 1)
        for case_type in ("clean", "deletion", "crop", "companion_only"):
            case_rows.append({
                "case_id": f"M{case_counter:03d}", "case_type": case_type,
                "owner_1": owner_single, "asset_1": desc_single, "owner_2": "", "asset_2": "",
            })
            case_counter += 1

    for asset_index in range(min(2, len(asset_keys) - 1)):
        owner_first, desc_first = asset_keys[asset_index].split("::", 1)
        owner_second, desc_second = asset_keys[asset_index + 1].split("::", 1)
        case_rows.append({
            "case_id": f"M{case_counter:03d}", "case_type": "source_conflict",
            "owner_1": owner_first, "asset_1": desc_first, "owner_2": owner_second, "asset_2": desc_second,
        })
        case_counter += 1
        case_rows.append({
            "case_id": f"M{case_counter:03d}", "case_type": "no_pair",
            "owner_1": owner_first, "asset_1": desc_first, "owner_2": "", "asset_2": "",
        })
        case_counter += 1

    return case_rows


def main() -> None:
    candidate_sources = discover_unseen_bilingual_sources(max_candidates=24)
    print(f"Found {len(candidate_sources)} unseen born-digital bilingual PDFs (excluding 30-1-1).")

    evaluated_booklets: list[dict[str, Any]] = []
    eval_modes = ("clean", "scan_noise", "stroke_redraw", "source_bleed_reflow")
    system_names = ("A_counts_hash", "B_phash_ncc", "C_english_only", "D_bilingual_paired")
    aggregate_records: dict[str, dict[str, list[dict[str, Any]]]] = {
        mode_name: {sys_name: [] for sys_name in system_names}
        for mode_name in eval_modes
    }

    for filename, pdf_bytes in candidate_sources:
        english_assets, hindi_assets = extract_paired_booklet_diagrams(pdf_bytes, max_pairs_per_booklet=8)
        if len(english_assets) < 3:
            print(f"  [SKIP ] {filename:<40} | paired_diagrams={len(english_assets)} (<3)")
            continue
        case_rows = build_synthetic_case_table(list(english_assets.keys()))
        print(
            f"  [BLIND] {filename:<40} | paired_diagrams={len(english_assets):2d} | test_cases={len(case_rows):3d}",
            flush=True,
        )
        booklet_entry: dict[str, Any] = {
            "filename": filename,
            "paired_diagrams": len(english_assets),
            "test_cases": len(case_rows),
            "modes": {},
        }
        for mode_name in eval_modes:
            with contextlib.redirect_stdout(io.StringIO()):
                mode_summary = verifier_mod.run_verifier_suite(case_rows, english_assets, hindi_assets, perturbation_mode=mode_name)
            booklet_entry["modes"][mode_name] = {
                sys_name: {metric_key: metric_val for metric_key, metric_val in sys_result.items() if metric_key != "records"}
                for sys_name, sys_result in mode_summary["systems"].items()
            }
            for sys_name, sys_result in mode_summary["systems"].items():
                aggregate_records[mode_name][sys_name].extend(sys_result["records"])
        evaluated_booklets.append(booklet_entry)
        if len(evaluated_booklets) >= 8:
            break

    total_paired_diagrams = sum(entry["paired_diagrams"] for entry in evaluated_booklets)
    total_cases = sum(entry["test_cases"] for entry in evaluated_booklets)
    print(
        f"\n=== BLIND MULTI-BOOKLET AGGREGATE ({len(evaluated_booklets)} UNSEEN BOOKLETS | "
        f"{total_paired_diagrams} PAIRED DIAGRAMS | {total_cases} CASES/MODE | FROZEN THRESHOLDS) ==="
    )
    aggregate_summary: dict[str, Any] = {}
    for mode_name in eval_modes:
        print(f"\n--- Mode: {mode_name} ---")
        print(f"{'System':<20} | {'AllFaultR':>9} | {'SwapR':>8} | {'CropR':>8} | {'SrcDefR':>8} | {'AllFA':>8} | {'PairedFA':>8} | {'ms/case':>7}")
        print("-" * 92)
        aggregate_summary[mode_name] = {}
        for sys_name in system_names:
            records = aggregate_records[mode_name][sys_name]
            fault_records = [rec for rec in records if rec["expected"]]
            swap_records = [rec for rec in records if rec["case_type"] == "owner_swap"]
            crop_records = [rec for rec in records if rec["case_type"] == "crop"]
            source_defect_records = [rec for rec in records if rec["case_type"] in ("source_conflict", "companion_only")]
            all_clean_records = [rec for rec in records if not rec["expected"]]
            paired_clean_records = [rec for rec in records if rec["case_type"] == "clean"]

            def _flag_pct(items: list[dict[str, Any]]) -> float:
                return (100.0 * sum(1 for item in items if item["flagged"]) / len(items)) if items else 0.0

            mean_ms_per_case = float(np.mean([rec["ms"] for rec in records])) if records else 0.0
            aggregate_summary[mode_name][sys_name] = {
                "n_cases": len(records),
                "all_fault_recall_pct": round(_flag_pct(fault_records), 1),
                "swap_recall_pct": round(_flag_pct(swap_records), 1),
                "crop_recall_pct": round(_flag_pct(crop_records), 1),
                "source_defect_recall_pct": round(_flag_pct(source_defect_records), 1),
                "all_false_alert_pct": round(_flag_pct(all_clean_records), 1),
                "paired_false_alert_pct": round(_flag_pct(paired_clean_records), 1),
                "ms_per_case": round(mean_ms_per_case, 2),
            }
            print(
                f"{sys_name:<20} | {_flag_pct(fault_records):8.1f}% | {_flag_pct(swap_records):7.1f}% | "
                f"{_flag_pct(crop_records):7.1f}% | {_flag_pct(source_defect_records):7.1f}% | "
                f"{_flag_pct(all_clean_records):7.1f}% | {_flag_pct(paired_clean_records):7.1f}% | {mean_ms_per_case:7.2f}"
            )

    OUT_JSON.write_text(
        json.dumps({"booklets": evaluated_booklets, "aggregate": aggregate_summary}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved blind multi-booklet results -> {OUT_JSON}")


if __name__ == "__main__":
    main()
