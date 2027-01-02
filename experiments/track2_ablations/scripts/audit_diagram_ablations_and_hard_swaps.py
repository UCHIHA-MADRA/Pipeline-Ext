from __future__ import annotations

import contextlib
import io
import json
import pathlib
import sys
from typing import Any

import cv2
import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.benchmark_blind_bilingual_diagrams as blind_mod
import scripts.benchmark_diagram_verifier as verifier_mod

ABLATION_OUT_JSON = REPO_ROOT / "data" / "diagram_eval" / "diagram_ablation_and_misses.json"


def select_agreement_only_patches(
    edge_english: np.ndarray,
    edge_hindi_aligned: np.ndarray,
    budget_patches: int = 6,
    stability_threshold: float = 0.45,
) -> list[dict[str, Any]]:
    """Select top-budget patches ranked strictly by E-H agreement A(p), ignoring rival separation R(p, r)."""
    candidates = verifier_mod.extract_candidate_patches(edge_english)
    scored_items: list[dict[str, Any]] = []
    for top_y, left_x, patch_edge in candidates:
        agreement_score = verifier_mod.local_patch_correlation(
            patch_edge, edge_hindi_aligned, top_y, left_x, search_radius=14
        )
        if agreement_score >= stability_threshold:
            scored_items.append({
                "top_y": top_y,
                "left_x": left_x,
                "patch": patch_edge,
                "agreement": agreement_score,
            })
    scored_items.sort(key=lambda item: item["agreement"], reverse=True)
    return scored_items[:budget_patches]


def evaluate_ablation_variant(
    variant_name: str,
    case_rows: list[dict[str, str]],
    english_assets: dict[str, np.ndarray],
    hindi_assets: dict[str, np.ndarray],
    perturbation_mode: str,
    budget_patches: int = 6,
) -> list[dict[str, Any]]:
    effective_english_assets = (
        {
            asset_key: verifier_mod.apply_english_source_bleed(image, seed=500 + asset_idx)
            for asset_idx, (asset_key, image) in enumerate(english_assets.items())
        }
        if perturbation_mode == "source_bleed_reflow"
        else english_assets
    )
    output_mode = "rescale_compress" if perturbation_mode == "source_bleed_reflow" else perturbation_mode
    english_edges = {
        asset_key: verifier_mod.normalize_edge_map(image)
        for asset_key, image in effective_english_assets.items()
    }
    hindi_edges = {
        asset_key: verifier_mod.normalize_edge_map(image)
        for asset_key, image in hindi_assets.items()
    }

    # Build deliberately permuted Hindi key mapping for the wrong-companion control
    ordered_keys = list(english_assets.keys())
    permuted_hindi_map = {
        ordered_keys[idx]: ordered_keys[(idx + 1) % len(ordered_keys)]
        for idx in range(len(ordered_keys))
    }

    # Precompute patches once per booklet
    selected_patches_map: dict[str, list[dict[str, Any]]] = {}
    fallback_english_map: dict[str, list[dict[str, Any]]] = {}
    for asset_key, edge_english in english_edges.items():
        rival_edges = {
            other_key: other_edge
            for other_key, other_edge in english_edges.items()
            if other_key != asset_key
        }
        fallback_patches, _ = verifier_mod.select_greedy_discriminative_patches(
            edge_english, None, rival_edges, budget_patches=budget_patches
        )
        fallback_english_map[asset_key] = fallback_patches
        companion_key = permuted_hindi_map[asset_key] if variant_name == "D_permuted_hindi" else asset_key
        aligned_hindi, _ = verifier_mod.register_english_hindi(edge_english, hindi_edges[companion_key])

        if variant_name == "D_no_rival_filter":
            chosen = select_agreement_only_patches(edge_english, aligned_hindi, budget_patches=budget_patches)
        else:
            chosen, _ = verifier_mod.select_greedy_discriminative_patches(
                edge_english, aligned_hindi, rival_edges, budget_patches=budget_patches
            )
        selected_patches_map[asset_key] = chosen if chosen else fallback_patches

    output_records: list[dict[str, Any]] = []
    for row_index, case_row in enumerate(case_rows):
        case_type = case_row["case_type"]
        asset_key_one = f"{case_row['owner_1']}::{case_row['asset_1']}"
        asset_key_two = f"{case_row['owner_2']}::{case_row['asset_2']}" if case_row.get("owner_2") else None
        expected_flag = case_type not in ("clean", "rescale", "no_pair")

        source_english = effective_english_assets[asset_key_one]
        clean_english = english_assets[asset_key_one]
        companion_key = permuted_hindi_map[asset_key_one] if variant_name == "D_permuted_hindi" else asset_key_one
        source_hindi = hindi_assets[companion_key]

        if case_type == "owner_swap" and asset_key_two is not None:
            output_image = verifier_mod.apply_perturbation(english_assets[asset_key_two], output_mode, seed=row_index + 100)
        elif case_type == "deletion":
            output_image = None
        elif case_type == "crop":
            output_image = verifier_mod.apply_clip_fault(
                verifier_mod.apply_perturbation(clean_english, output_mode, seed=row_index + 300)
            )
        elif case_type == "source_conflict" and asset_key_two is not None:
            output_image = verifier_mod.apply_perturbation(clean_english, output_mode, seed=row_index + 500)
            source_hindi = hindi_assets[asset_key_two]
        elif case_type == "no_pair":
            output_image = verifier_mod.apply_perturbation(clean_english, output_mode, seed=row_index + 600)
            source_hindi = None
        elif case_type == "companion_only":
            source_english = np.full_like(source_english, 255)
            output_image = np.full_like(source_english, 255)
        else:
            output_image = verifier_mod.apply_perturbation(clean_english, output_mode, seed=row_index + 700)

        if output_image is None:
            is_flagged = True
        else:
            edge_english_cur = verifier_mod.normalize_edge_map(source_english)
            edge_output_cur = verifier_mod.normalize_edge_map(output_image)
            early_stop = False
            aligned_hindi_cur = None
            if source_hindi is None:
                active_patches = fallback_english_map[asset_key_one]
            else:
                edge_hindi_cur = verifier_mod.normalize_edge_map(source_hindi)
                aligned_hindi_cur, align_score = verifier_mod.register_english_hindi(edge_english_cur, edge_hindi_cur)
                if float((edge_english_cur > 0.20).mean()) < 0.01 and float((edge_hindi_cur > 0.20).mean()) > 0.04:
                    is_flagged = True
                    early_stop = True
                elif align_score < 0.35:
                    is_flagged = True
                    early_stop = True
                else:
                    active_patches = selected_patches_map[asset_key_one]

            if not early_stop:
                patch_scores = [
                    verifier_mod.local_patch_correlation(
                        entry["patch"], edge_output_cur, entry["top_y"], entry["left_x"], search_radius=16
                    )
                    for entry in active_patches
                ]
                mean_patch_score = float(np.mean(patch_scores)) if patch_scores else 1.0
                if aligned_hindi_cur is not None and variant_name != "D_no_eh_agreed_mask":
                    hindi_support = cv2.dilate((aligned_hindi_cur > 0.16).astype(np.uint8), np.ones((5, 5), np.uint8))
                    reference_edge = edge_english_cur * hindi_support.astype(np.float32)
                else:
                    reference_edge = edge_english_cur
                global_cov = verifier_mod.compute_stroke_coverage(reference_edge, edge_output_cur)
                cell_cov = (
                    1.0
                    if variant_name == "D_no_3x3_cell"
                    else verifier_mod.compute_min_cell_stroke_recall(reference_edge, edge_output_cur)
                )
                is_flagged = (mean_patch_score < 0.48) or (global_cov < 0.78) or (cell_cov < 0.40)

        output_records.append({
            "case_id": case_row["case_id"],
            "case_type": case_type,
            "expected": expected_flag,
            "flagged": is_flagged,
            "owner_1": case_row["owner_1"],
            "asset_1": case_row["asset_1"],
            "owner_2": case_row["owner_2"],
            "asset_2": case_row["asset_2"],
        })
    return output_records


def main() -> None:
    candidate_sources = blind_mod.discover_unseen_bilingual_sources(max_candidates=40)
    variant_names = ("D_full", "D_no_rival_filter", "D_no_eh_agreed_mask", "D_no_3x3_cell", "D_permuted_hindi")
    eval_modes = ("clean", "source_bleed_reflow")

    records_by_mode_variant: dict[str, dict[str, list[dict[str, Any]]]] = {
        mode_name: {variant_name: [] for variant_name in variant_names}
        for mode_name in eval_modes
    }
    missed_swaps_clean: list[dict[str, Any]] = []
    missed_src_clean: list[str] = []
    missed_crop_clean: list[str] = []
    hard_lookalike_total = 0
    hard_lookalike_caught: dict[str, int] = {variant_name: 0 for variant_name in variant_names}

    qualified_count = 0
    for filename, pdf_bytes in candidate_sources:
        english_assets, hindi_assets = blind_mod.extract_paired_booklet_diagrams(pdf_bytes, max_pairs_per_booklet=8)
        if len(english_assets) < 3:
            continue
        qualified_count += 1
        case_rows = blind_mod.build_synthetic_case_table(list(english_assets.keys()))

        # Identify hard lookalike swap pairs (global edge NCC >= 0.35 between distinct diagrams)
        clean_edges = {
            asset_key: verifier_mod.normalize_edge_map(image)
            for asset_key, image in english_assets.items()
        }
        hard_swap_ids: set[str] = set()
        pair_ncc_by_case: dict[str, float] = {}
        for case_row in case_rows:
            if case_row["case_type"] != "owner_swap":
                continue
            key_one = f"{case_row['owner_1']}::{case_row['asset_1']}"
            key_two = f"{case_row['owner_2']}::{case_row['asset_2']}"
            edge_one, edge_two = clean_edges[key_one], clean_edges[key_two]
            denom = (float(np.linalg.norm(edge_one)) * float(np.linalg.norm(edge_two))) + 1e-8
            pair_ncc = float(np.dot(edge_one.flatten(), edge_two.flatten()) / denom)
            pair_ncc_by_case[case_row["case_id"]] = pair_ncc
            if pair_ncc >= 0.35:
                hard_swap_ids.add(case_row["case_id"])
        hard_lookalike_total += len(hard_swap_ids)

        for mode_name in eval_modes:
            for variant_name in variant_names:
                recs = evaluate_ablation_variant(variant_name, case_rows, english_assets, hindi_assets, mode_name)
                records_by_mode_variant[mode_name][variant_name].extend(recs)

                if mode_name == "clean":
                    hard_lookalike_caught[variant_name] += sum(
                        1 for rec in recs if (rec["case_id"] in hard_swap_ids) and rec["flagged"]
                    )
                    if variant_name == "D_full":
                        for rec in recs:
                            if rec["case_type"] == "owner_swap" and not rec["flagged"]:
                                missed_swaps_clean.append({
                                    "filename": filename,
                                    "pair": f"{rec['owner_1']} <-> {rec['owner_2']}",
                                    "edge_ncc": round(pair_ncc_by_case[rec["case_id"]], 3),
                                })
                            elif rec["case_type"] in ("source_conflict", "companion_only") and not rec["flagged"]:
                                missed_src_clean.append(f"{filename} | {rec['case_type']} | {rec['owner_1']} vs {rec['owner_2']}")
                            elif rec["case_type"] == "crop" and not rec["flagged"]:
                                missed_crop_clean.append(f"{filename} | {rec['owner_1']}")

    print(f"=== SYSTEM D ABLATION MATRIX ({qualified_count} BLIND BOOKLETS | HARD LOOKALIKES ncc>=0.35: {hard_lookalike_total}) ===")
    ablation_summary: dict[str, Any] = {
        "n_booklets": qualified_count,
        "hard_lookalike_total": hard_lookalike_total,
        "modes": {},
        "missed_swaps_clean": missed_swaps_clean,
        "missed_src_clean": missed_src_clean,
        "missed_crop_clean": missed_crop_clean,
    }
    for mode_name in eval_modes:
        print(f"\n--- Mode: {mode_name} ---")
        print(f"{'Variant':<22} | {'AllFaultR':>9} | {'SwapR':>7} | {'CropR':>7} | {'SrcDefR':>8} | {'PairedFA':>8} | {'HardSwap@clean':>14}")
        print("-" * 92)
        ablation_summary["modes"][mode_name] = {}
        for variant_name in variant_names:
            recs = records_by_mode_variant[mode_name][variant_name]
            faults = [rec for rec in recs if rec["expected"]]
            swaps = [rec for rec in recs if rec["case_type"] == "owner_swap"]
            crops = [rec for rec in recs if rec["case_type"] == "crop"]
            src_defs = [rec for rec in recs if rec["case_type"] in ("source_conflict", "companion_only")]
            paired_cleans = [rec for rec in recs if rec["case_type"] == "clean"]

            def _pct(items: list[dict[str, Any]]) -> float:
                return (100.0 * sum(1 for item in items if item["flagged"]) / len(items)) if items else 0.0

            hard_str = (
                f"{hard_lookalike_caught[variant_name]}/{hard_lookalike_total}"
                if (mode_name == "clean" and hard_lookalike_total > 0)
                else "-"
            )
            ablation_summary["modes"][mode_name][variant_name] = {
                "all_fault_recall_pct": round(_pct(faults), 1),
                "swap_recall_pct": round(_pct(swaps), 1),
                "crop_recall_pct": round(_pct(crops), 1),
                "source_defect_recall_pct": round(_pct(src_defs), 1),
                "paired_false_alert_pct": round(_pct(paired_cleans), 1),
                "hard_swap_caught_clean": hard_lookalike_caught[variant_name] if mode_name == "clean" else None,
            }
            print(
                f"{variant_name:<22} | {_pct(faults):8.1f}% | {_pct(swaps):6.1f}% | {_pct(crops):6.1f}% | "
                f"{_pct(src_defs):7.1f}% | {_pct(paired_cleans):7.1f}% | {hard_str:>14}"
            )

    print(f"\n=== D_full MISS AUDIT @ clean ===")
    print(f"Missed swaps ({len(missed_swaps_clean)}):")
    for entry in missed_swaps_clean[:10]:
        print("  ", entry)
    print(f"Missed source defects ({len(missed_src_clean)}):")
    for entry in missed_src_clean[:10]:
        print("  ", entry)
    print(f"Missed crops ({len(missed_crop_clean)}):", missed_crop_clean)

    ABLATION_OUT_JSON.write_text(json.dumps(ablation_summary, indent=2), encoding="utf-8")
    print(f"\nSaved ablation + miss audit -> {ABLATION_OUT_JSON}")


if __name__ == "__main__":
    main()
