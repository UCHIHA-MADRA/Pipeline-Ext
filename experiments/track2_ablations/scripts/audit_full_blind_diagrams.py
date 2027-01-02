from __future__ import annotations

import contextlib
import io
import json
import pathlib
import re
import sys
from collections import defaultdict
from typing import Any

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.benchmark_blind_bilingual_diagrams as blind_mod
import scripts.benchmark_diagram_verifier as verifier_mod

SERIES_PATTERN = re.compile(r"(430[-_/]\d|30[-_/]\d|430\(B\)|30\(B\))", re.IGNORECASE)
FULL_BLIND_JSON = REPO_ROOT / "data" / "diagram_eval" / "blind_all_booklets_series_ci.json"


def infer_series_family(filename: str) -> str:
    match = SERIES_PATTERN.search(filename)
    return match.group(1).replace("_", "-") if match else filename.split("_")[0]


def clip_ink_bottom_band(gray_image: np.ndarray, remove_fraction: float = 0.28) -> np.ndarray:
    """Clip bottom `remove_fraction` of the active ink bounding box (ensures real strokes/labels are removed)."""
    clipped = gray_image.copy()
    ink_rows = np.where((gray_image < 210).any(axis=1))[0]
    if len(ink_rows) < 10:
        clipped[int(clipped.shape[0] * (1.0 - remove_fraction)) :, :] = 255
        return clipped
    top_ink_y, bottom_ink_y = int(ink_rows[0]), int(ink_rows[-1])
    ink_height = max(1, bottom_ink_y - top_ink_y + 1)
    cut_y = max(top_ink_y + 1, int(round(bottom_ink_y - remove_fraction * ink_height)))
    clipped[cut_y:, :] = 255
    return clipped


def series_bootstrap_ci(
    records_by_series: dict[str, list[dict[str, Any]]],
    predicate_fn: Any,
    n_resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired cluster-bootstrap 95% CI resampling whole CBSE paper series."""
    series_keys = sorted(records_by_series.keys())
    all_items = [item for key in series_keys for item in records_by_series[key]]
    if not all_items:
        return 0.0, 0.0, 0.0
    point_est = 100.0 * sum(1 for item in all_items if predicate_fn(item)) / len(all_items)
    if len(series_keys) < 2:
        return round(point_est, 1), round(point_est, 1), round(point_est, 1)

    rng = np.random.default_rng(seed)
    boot_vals = []
    for _ in range(n_resamples):
        sampled_keys = rng.choice(series_keys, size=len(series_keys), replace=True)
        hits = 0
        total = 0
        for key in sampled_keys:
            items = records_by_series[key]
            total += len(items)
            hits += sum(1 for item in items if predicate_fn(item))
        if total > 0:
            boot_vals.append(100.0 * hits / total)
    low, high = np.percentile(boot_vals, [2.5, 97.5])
    return round(point_est, 1), round(float(low), 1), round(float(high), 1)


def main() -> None:
    candidate_sources = blind_mod.discover_unseen_bilingual_sources(max_candidates=40)
    print(f"Discovered {len(candidate_sources)} candidate unseen born-digital PDFs (excluding 30-1-1).")

    eval_modes = ("clean", "scan_noise", "stroke_redraw", "source_bleed_reflow")
    system_names = ("A_counts_hash", "B_phash_ncc", "C_english_only", "D_bilingual_paired")

    # Series-grouped record storage for cluster-bootstrap CIs
    by_mode_sys_series: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {
        mode: {sys_name: defaultdict(list) for sys_name in system_names}
        for mode in eval_modes
    }

    # Audit crop ink loss (raw bottom-28% vs ink-box bottom-28%)
    raw_crop_missed_ink_fracs: list[float] = []
    raw_crop_caught_ink_fracs: list[float] = []
    ink_crop_caught_c = 0
    ink_crop_caught_d = 0
    total_ink_crop_assets = 0

    booklets_meta: list[dict[str, Any]] = []
    for filename, pdf_bytes in candidate_sources:
        english_assets, hindi_assets = blind_mod.extract_paired_booklet_diagrams(pdf_bytes, max_pairs_per_booklet=8)
        if len(english_assets) < 3:
            continue
        series_name = infer_series_family(filename)
        case_rows = blind_mod.build_synthetic_case_table(list(english_assets.keys()))
        booklets_meta.append({
            "filename": filename,
            "series": series_name,
            "paired_diagrams": len(english_assets),
            "test_cases": len(case_rows),
        })

        for mode_name in eval_modes:
            with contextlib.redirect_stdout(io.StringIO()):
                mode_summary = verifier_mod.run_verifier_suite(case_rows, english_assets, hindi_assets, perturbation_mode=mode_name)
            for sys_name in system_names:
                by_mode_sys_series[mode_name][sys_name][series_name].extend(mode_summary["systems"][sys_name]["records"])

            if mode_name == "clean":
                case_lookup = {row["case_id"]: row for row in case_rows}
                for rec in mode_summary["systems"]["D_bilingual_paired"]["records"]:
                    if rec["case_type"] != "crop":
                        continue
                    row = case_lookup[rec["case_id"]]
                    asset_key = f"{row['owner_1']}::{row['asset_1']}"
                    eng_img = english_assets[asset_key]
                    eng_edge = verifier_mod.normalize_edge_map(eng_img)
                    stroke_mask = (eng_edge > 0.22).astype(np.uint8)
                    bot28_frac = float(stroke_mask[int(stroke_mask.shape[0] * 0.72) :, :].sum()) / max(1, int(stroke_mask.sum()))
                    if rec["flagged"]:
                        raw_crop_caught_ink_fracs.append(bot28_frac)
                    else:
                        raw_crop_missed_ink_fracs.append(bot28_frac)

                    # Compare against ink-box bottom-28% clip (removes real lower strokes/measurements)
                    ink_clipped = clip_ink_bottom_band(eng_img, remove_fraction=0.28)
                    ink_clip_edge = verifier_mod.normalize_edge_map(ink_clipped)
                    cov_c = verifier_mod.compute_stroke_coverage(eng_edge, ink_clip_edge)
                    hin_edge = verifier_mod.normalize_edge_map(hindi_assets[asset_key])
                    aligned_hin, _ = verifier_mod.register_english_hindi(eng_edge, hin_edge)
                    import cv2
                    agreed_support = cv2.dilate((aligned_hin > 0.16).astype(np.uint8), np.ones((5, 5), np.uint8))
                    agreed_ref = eng_edge * agreed_support.astype(np.float32)
                    cov_d = verifier_mod.compute_stroke_coverage(agreed_ref, ink_clip_edge)
                    total_ink_crop_assets += 1
                    cell_c = verifier_mod.compute_min_cell_stroke_recall(eng_edge, ink_clip_edge)
                    cell_d = verifier_mod.compute_min_cell_stroke_recall(agreed_ref, ink_clip_edge)
                    if (cov_c < 0.78) or (cell_c < 0.40):
                        ink_crop_caught_c += 1
                    if (cov_d < 0.78) or (cell_d < 0.40):
                        ink_crop_caught_d += 1

    distinct_series = sorted({item["series"] for item in booklets_meta})
    total_diagrams = sum(item["paired_diagrams"] for item in booklets_meta)
    total_cases = sum(item["test_cases"] for item in booklets_meta)
    print(
        f"\n=== FULL BLIND MULTI-BOOKLET AUDIT ({len(booklets_meta)} BOOKLETS | {len(distinct_series)} SERIES: {distinct_series} | "
        f"{total_diagrams} DIAGRAMS | {total_cases} CASES/MODE) ==="
    )

    print(
        f"\n[Crop Audit @ clean] Raw box-bottom 28% clip: "
        f"missed mean bot28 ink={np.mean(raw_crop_missed_ink_fracs):.3f} (n={len(raw_crop_missed_ink_fracs)}) vs "
        f"caught mean bot28 ink={np.mean(raw_crop_caught_ink_fracs):.3f} (n={len(raw_crop_caught_ink_fracs)})"
    )
    print(
        f"[Crop Audit @ clean] Ink-box bottom 28% clip (real stroke removal, n={total_ink_crop_assets}): "
        f"C_english_only={ink_crop_caught_c}/{total_ink_crop_assets} ({ink_crop_caught_c/max(1,total_ink_crop_assets)*100:.1f}%) | "
        f"D_bilingual_paired={ink_crop_caught_d}/{total_ink_crop_assets} ({ink_crop_caught_d/max(1,total_ink_crop_assets)*100:.1f}%)"
    )

    summary_out: dict[str, Any] = {
        "n_booklets": len(booklets_meta),
        "series": distinct_series,
        "total_diagrams": total_diagrams,
        "total_cases_per_mode": total_cases,
        "booklets": booklets_meta,
        "crop_audit": {
            "raw_missed_n": len(raw_crop_missed_ink_fracs),
            "raw_missed_mean_bot28_ink": round(float(np.mean(raw_crop_missed_ink_fracs)), 4) if raw_crop_missed_ink_fracs else 0.0,
            "raw_caught_n": len(raw_crop_caught_ink_fracs),
            "raw_caught_mean_bot28_ink": round(float(np.mean(raw_crop_caught_ink_fracs)), 4) if raw_crop_caught_ink_fracs else 0.0,
            "ink_box_crop_c_pct": round(100.0 * ink_crop_caught_c / max(1, total_ink_crop_assets), 1),
            "ink_box_crop_d_pct": round(100.0 * ink_crop_caught_d / max(1, total_ink_crop_assets), 1),
        },
        "modes": {},
    }

    for mode_name in eval_modes:
        print(f"\n--- Mode: {mode_name} (with series-clustered 95% CI) ---")
        print(f"{'System':<20} | {'AllFaultR [95% CI]':<22} | {'SwapR':>7} | {'SrcDefR':>8} | {'PairedFA [95% CI]':<22} | {'ms/c':>5}")
        print("-" * 98)
        summary_out["modes"][mode_name] = {}
        for sys_name in system_names:
            series_map = by_mode_sys_series[mode_name][sys_name]
            fault_by_ser = {s: [r for r in recs if r["expected"]] for s, recs in series_map.items()}
            swap_by_ser = {s: [r for r in recs if r["case_type"] == "owner_swap"] for s, recs in series_map.items()}
            src_by_ser = {s: [r for r in recs if r["case_type"] in ("source_conflict", "companion_only")] for s, recs in series_map.items()}
            pclean_by_ser = {s: [r for r in recs if r["case_type"] == "clean"] for s, recs in series_map.items()}
            all_recs = [r for recs in series_map.values() for r in recs]

            fr, fr_lo, fr_hi = series_bootstrap_ci(fault_by_ser, lambda r: r["flagged"])
            sw, _, _ = series_bootstrap_ci(swap_by_ser, lambda r: r["flagged"])
            sd, _, _ = series_bootstrap_ci(src_by_ser, lambda r: r["flagged"])
            pfa, pfa_lo, pfa_hi = series_bootstrap_ci(pclean_by_ser, lambda r: r["flagged"])
            mean_ms = round(float(np.mean([r["ms"] for r in all_recs])), 2) if all_recs else 0.0

            summary_out["modes"][mode_name][sys_name] = {
                "all_fault_recall": [fr, fr_lo, fr_hi],
                "swap_recall": sw,
                "source_defect_recall": sd,
                "paired_false_alert": [pfa, pfa_lo, pfa_hi],
                "ms_per_case": mean_ms,
            }
            fr_str = f"{fr:5.1f}% [{fr_lo:4.1f}, {fr_hi:5.1f}]"
            pfa_str = f"{pfa:5.1f}% [{pfa_lo:4.1f}, {pfa_hi:5.1f}]"
            print(f"{sys_name:<20} | {fr_str:<22} | {sw:6.1f}% | {sd:7.1f}% | {pfa_str:<22} | {mean_ms:5.2f}")

    FULL_BLIND_JSON.write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    print(f"\nSaved full-corpus blind audit -> {FULL_BLIND_JSON}")


if __name__ == "__main__":
    main()
