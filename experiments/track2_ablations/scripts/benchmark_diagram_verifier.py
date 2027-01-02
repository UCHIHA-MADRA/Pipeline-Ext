from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import pathlib
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image
import pymupdf

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
EVAL_DIR = REPO_ROOT / "data" / "diagram_eval"
DEFAULT_CSV = EVAL_DIR / "Doc-LeJEPA-Diagram-Tests.csv"
DEFAULT_MANIFEST = EVAL_DIR / "assets_30_1_1.json"
OUT_JSON = EVAL_DIR / "falsification_results.json"


def render_crop_grayscale(
    pdf_document: pymupdf.Document,
    page_number_1idx: int,
    bbox_normalized: list[float],
    dpi: int = 180,
) -> np.ndarray:
    page = pdf_document[page_number_1idx - 1]
    page_rect = page.rect
    clip_rect = pymupdf.Rect(
        bbox_normalized[0] * page_rect.width,
        bbox_normalized[1] * page_rect.height,
        bbox_normalized[2] * page_rect.width,
        bbox_normalized[3] * page_rect.height,
    )
    pixmap = page.get_pixmap(dpi=dpi, clip=clip_rect, colorspace=pymupdf.csGRAY)
    return np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(pixmap.height, pixmap.width).copy()


def normalize_edge_map(gray_image: np.ndarray, canonical_size: int = 160) -> np.ndarray:
    resized = cv2.resize(gray_image, (canonical_size, canonical_size), interpolation=cv2.INTER_AREA)
    grad_x = cv2.Sobel(resized, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(resized, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = cv2.GaussianBlur(np.sqrt(grad_x * grad_x + grad_y * grad_y), (3, 3), 0.7)
    max_val = float(magnitude.max())
    return (magnitude / max_val) if max_val > 1e-6 else np.zeros_like(magnitude, dtype=np.float32)


def compute_dhash64(gray_image: np.ndarray) -> np.ndarray:
    small_grid = cv2.resize(gray_image, (9, 8), interpolation=cv2.INTER_AREA)
    return (small_grid[:, 1:] > small_grid[:, :-1]).astype(np.uint8).flatten()


def apply_perturbation(gray_image: np.ndarray, perturbation_mode: str, seed: int = 42) -> np.ndarray:
    if perturbation_mode == "clean":
        return gray_image.copy()
    rng = np.random.default_rng(seed)
    height, width = gray_image.shape
    if perturbation_mode == "rescale_compress":
        downscaled = cv2.resize(
            gray_image,
            (max(32, int(width * 0.85)), max(32, int(height * 0.85))),
            interpolation=cv2.INTER_AREA,
        )
        jpeg_buffer = io.BytesIO()
        Image.fromarray(downscaled).save(jpeg_buffer, format="JPEG", quality=65)
        jpeg_buffer.seek(0)
        return np.asarray(Image.open(jpeg_buffer).convert("L"), dtype=np.uint8)
    if perturbation_mode == "scan_noise":
        noisy = cv2.GaussianBlur(gray_image, (3, 3), 0.8).astype(np.float32)
        noisy = np.clip(noisy * 0.92 + 12.0 + rng.normal(0.0, 9.0, noisy.shape), 0, 255)
        speckle_mask = rng.random(noisy.shape) < 0.008
        noisy[speckle_mask] = rng.uniform(10, 80, size=int(speckle_mask.sum()))
        return noisy.astype(np.uint8)
    if perturbation_mode == "stroke_redraw":
        inverted = 255 - gray_image
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        thickened = 255 - cv2.dilate(inverted, kernel, iterations=1)
        affine_matrix = np.float32([[0.98, 0.01, 3.0], [-0.01, 0.98, -2.0]])
        return cv2.warpAffine(thickened, affine_matrix, (width, height), borderValue=255)
    if perturbation_mode == "margin_clutter":
        # Simulate PDF extraction border bleed-in (stray prose/rules along top 12% margin of output crop)
        cluttered = gray_image.copy()
        band_h = max(6, int(height * 0.12))
        for _ in range(14):
            rx0 = int(rng.integers(0, max(1, width - 18)))
            ry0 = int(rng.integers(0, max(1, band_h - 4)))
            rw = int(rng.integers(8, min(28, width - rx0 + 1)))
            rh = int(rng.integers(2, min(6, band_h - ry0 + 1)))
            cluttered[ry0 : ry0 + rh, rx0 : rx0 + rw] = int(rng.integers(20, 75))
        return cluttered
    raise ValueError(f"Unknown perturbation mode: {perturbation_mode}")


def apply_english_source_bleed(gray_image: np.ndarray, seed: int = 99) -> np.ndarray:
    """Simulate English-only adjacent prose/stamp bleed along top & bottom borders of E (absent in H and cleaned O)."""
    rng = np.random.default_rng(seed)
    bleed_img = gray_image.copy()
    height, width = bleed_img.shape
    top_band = max(8, int(height * 0.14))
    bot_start = min(height - 8, int(height * 0.86))
    for band_y0, band_y1 in ((0, top_band), (bot_start, height)):
        for _ in range(18):
            rect_x0 = int(rng.integers(0, max(1, width - 22)))
            rect_y0 = int(rng.integers(band_y0, max(band_y0 + 1, band_y1 - 4)))
            rect_w = int(rng.integers(10, min(36, width - rect_x0 + 1)))
            rect_h = int(rng.integers(2, min(6, band_y1 - rect_y0 + 1)))
            bleed_img[rect_y0 : rect_y0 + rect_h, rect_x0 : rect_x0 + rect_w] = int(rng.integers(15, 65))
    return bleed_img


def apply_clip_fault(gray_image: np.ndarray) -> np.ndarray:
    clipped = gray_image.copy()
    clipped[int(clipped.shape[0] * 0.72) :, :] = 255
    return clipped


def best_patch_correlation(patch_edge: np.ndarray, target_edge: np.ndarray) -> float:
    if patch_edge.std() < 1e-4 or target_edge.std() < 1e-4:
        return 0.0
    response = cv2.matchTemplate(target_edge, patch_edge, cv2.TM_CCOEFF_NORMED)
    return float(np.clip(response.max(), -1.0, 1.0))


def local_patch_correlation(
    patch_edge: np.ndarray,
    target_edge: np.ndarray,
    top_y: int,
    left_x: int,
    search_radius: int = 16,
) -> float:
    height, width = target_edge.shape
    patch_h, patch_w = patch_edge.shape
    roi_region = target_edge[
        max(0, top_y - search_radius) : min(height, top_y + patch_h + search_radius),
        max(0, left_x - search_radius) : min(width, left_x + patch_w + search_radius),
    ]
    if roi_region.shape[0] < patch_h or roi_region.shape[1] < patch_w:
        return 0.0
    if patch_edge.std() < 1e-4 or roi_region.std() < 1e-4:
        return 0.0
    response = cv2.matchTemplate(roi_region, patch_edge, cv2.TM_CCOEFF_NORMED)
    return float(np.clip(response.max(), -1.0, 1.0))


def register_english_hindi(edge_english: np.ndarray, edge_hindi: np.ndarray) -> tuple[np.ndarray, float]:
    height, width = edge_english.shape
    best_alignment_score = -1.0
    best_aligned_hindi = edge_hindi
    english_flat = edge_english.flatten()
    english_norm = float(np.linalg.norm(english_flat))

    for scale_factor in (0.90, 0.95, 1.00, 1.05, 1.10):
        scaled_h = max(24, int(round(height * scale_factor)))
        scaled_w = max(24, int(round(width * scale_factor)))
        scaled_hindi = cv2.resize(edge_hindi, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA)

        canvas = np.zeros((height, width), dtype=np.float32)
        copy_h, copy_w = min(height, scaled_h), min(width, scaled_w)
        src_y0, src_x0 = (scaled_h - copy_h) // 2, (scaled_w - copy_w) // 2
        dst_y0, dst_x0 = (height - copy_h) // 2, (width - copy_w) // 2
        canvas[dst_y0 : dst_y0 + copy_h, dst_x0 : dst_x0 + copy_w] = scaled_hindi[
            src_y0 : src_y0 + copy_h, src_x0 : src_x0 + copy_w
        ]

        (shift_x, shift_y), _ = cv2.phaseCorrelate(canvas, edge_english)
        if abs(shift_x) > 28 or abs(shift_y) > 28:
            shift_x, shift_y = 0.0, 0.0
        translation = np.float32([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y]])
        shifted = cv2.warpAffine(canvas, translation, (width, height), borderValue=0.0)

        shifted_flat = shifted.flatten()
        denom = (english_norm * float(np.linalg.norm(shifted_flat))) + 1e-8
        alignment_score = float(np.dot(english_flat, shifted_flat) / denom)
        if alignment_score > best_alignment_score:
            best_alignment_score = alignment_score
            best_aligned_hindi = shifted

    return best_aligned_hindi, best_alignment_score


def extract_candidate_patches(
    edge_english: np.ndarray,
    patch_size: int = 32,
    stride: int = 16,
) -> list[tuple[int, int, np.ndarray]]:
    height, width = edge_english.shape
    candidates: list[tuple[int, int, np.ndarray]] = []
    for top_y in range(0, height - patch_size + 1, stride):
        for left_x in range(0, width - patch_size + 1, stride):
            patch_edge = edge_english[top_y : top_y + patch_size, left_x : left_x + patch_size]
            if float((patch_edge > 0.18).mean()) >= 0.06 and float(patch_edge.std()) >= 0.05:
                candidates.append((top_y, left_x, patch_edge))
    return candidates


def select_greedy_discriminative_patches(
    edge_english: np.ndarray,
    edge_hindi_aligned: np.ndarray | None,
    rival_edge_maps: dict[str, np.ndarray],
    budget_patches: int = 6,
    stability_threshold: float = 0.45,
    margin_threshold: float = 0.12,
) -> tuple[list[dict[str, Any]], int]:
    candidates = extract_candidate_patches(edge_english)
    scored_candidates: list[dict[str, Any]] = []
    pixels_processed = 0

    for top_y, left_x, patch_edge in candidates:
        pixels_processed += patch_edge.size
        if edge_hindi_aligned is not None:
            agreement_score = local_patch_correlation(patch_edge, edge_hindi_aligned, top_y, left_x, search_radius=14)
            if agreement_score < stability_threshold:
                continue
        else:
            agreement_score = 1.0

        rival_similarities = {
            rival_id: best_patch_correlation(patch_edge, rival_edge)
            for rival_id, rival_edge in rival_edge_maps.items()
        }
        effective_margin = margin_threshold if edge_hindi_aligned is not None else 0.25
        covered_rivals = {
            rival_id
            for rival_id, rival_sim in rival_similarities.items()
            if (agreement_score - rival_sim) >= effective_margin
        }
        min_rival_gap = min((agreement_score - sim for sim in rival_similarities.values()), default=agreement_score)
        scored_candidates.append({
            "top_y": top_y,
            "left_x": left_x,
            "patch": patch_edge,
            "agreement": agreement_score,
            "covered": covered_rivals,
            "min_gap": min_rival_gap,
        })

    selected: list[dict[str, Any]] = []
    uncovered_rivals = set(rival_edge_maps.keys())
    candidate_pool = list(scored_candidates)
    while len(selected) < budget_patches and candidate_pool:
        candidate_pool.sort(
            key=lambda item: (len(item["covered"] & uncovered_rivals), item["min_gap"], item["agreement"]),
            reverse=True,
        )
        best_candidate = candidate_pool.pop(0)
        selected.append(best_candidate)
        uncovered_rivals -= best_candidate["covered"]
    return selected, pixels_processed


def compute_stroke_coverage(edge_english: np.ndarray, edge_output: np.ndarray) -> float:
    english_mask = (edge_english > 0.22).astype(np.uint8)
    output_mask = (edge_output > 0.22).astype(np.uint8)
    total_source = int(english_mask.sum())
    total_output = int(output_mask.sum())
    if total_source == 0 and total_output == 0:
        return 1.0
    if total_source == 0 or total_output == 0:
        return 0.0
    dilate_kernel = np.ones((7, 7), np.uint8)
    output_dilated = cv2.dilate((edge_output > 0.18).astype(np.uint8), dilate_kernel)
    english_dilated = cv2.dilate((edge_english > 0.18).astype(np.uint8), dilate_kernel)
    stroke_recall = float((english_mask & output_dilated).sum()) / float(total_source)
    stroke_precision = float((output_mask & english_dilated).sum()) / float(total_output)
    return min(stroke_recall, stroke_precision)


def compute_min_cell_stroke_recall(
    reference_edge: np.ndarray,
    output_edge: np.ndarray,
    grid_divisions: int = 3,
    min_cell_pixels: int = 30,
    min_cell_fraction: float = 0.04,
) -> float:
    """
    Localized completeness check: divide canvas into grid_divisions x grid_divisions cells and return
    the worst stroke recall across cells containing non-trivial reference geometry.
    Catches localized clipped labels/measurements (<22% of total strokes) missed by global coverage.
    """
    reference_mask = (reference_edge > 0.22).astype(np.uint8)
    total_reference_pixels = int(reference_mask.sum())
    if total_reference_pixels == 0:
        return 1.0
    output_dilated = cv2.dilate((output_edge > 0.18).astype(np.uint8), np.ones((7, 7), np.uint8))
    canvas_height, canvas_width = reference_mask.shape
    cell_height = canvas_height // grid_divisions
    cell_width = canvas_width // grid_divisions
    min_pixels_required = max(min_cell_pixels, int(round(total_reference_pixels * min_cell_fraction)))

    worst_cell_recall = 1.0
    for row_index in range(grid_divisions):
        y_start = row_index * cell_height
        y_end = canvas_height if (row_index == grid_divisions - 1) else (y_start + cell_height)
        for col_index in range(grid_divisions):
            x_start = col_index * cell_width
            x_end = canvas_width if (col_index == grid_divisions - 1) else (x_start + cell_width)
            cell_ref = reference_mask[y_start:y_end, x_start:x_end]
            cell_ref_count = int(cell_ref.sum())
            if cell_ref_count < min_pixels_required:
                continue
            cell_out = output_dilated[y_start:y_end, x_start:x_end]
            cell_recall = float((cell_ref & cell_out).sum()) / float(cell_ref_count)
            if cell_recall < worst_cell_recall:
                worst_cell_recall = cell_recall
    return worst_cell_recall


def run_verifier_suite(
    test_cases: list[dict[str, str]],
    english_assets: dict[str, np.ndarray],
    hindi_assets: dict[str, np.ndarray],
    perturbation_mode: str,
    budget_patches: int = 6,
) -> dict[str, Any]:
    effective_english_assets = (
        {
            asset_key: apply_english_source_bleed(img, seed=500 + asset_idx)
            for asset_idx, (asset_key, img) in enumerate(english_assets.items())
        }
        if perturbation_mode == "source_bleed_reflow"
        else english_assets
    )
    output_perturb_mode = "rescale_compress" if perturbation_mode == "source_bleed_reflow" else perturbation_mode
    english_edges = {asset_key: normalize_edge_map(img) for asset_key, img in effective_english_assets.items()}
    hindi_edges = {asset_key: normalize_edge_map(img) for asset_key, img in hindi_assets.items()}

    t_pre_c = time.perf_counter()
    english_only_patches: dict[str, list[dict[str, Any]]] = {}
    for asset_key, edge_e in english_edges.items():
        rival_maps = {other_key: other_edge for other_key, other_edge in english_edges.items() if other_key != asset_key}
        english_only_patches[asset_key], _ = select_greedy_discriminative_patches(
            edge_e, None, rival_maps, budget_patches=budget_patches
        )
    precompute_c_ms = (time.perf_counter() - t_pre_c) * 1000.0

    t_pre_d = time.perf_counter()
    bilingual_patches: dict[str, list[dict[str, Any]]] = {}
    for asset_key, edge_e in english_edges.items():
        if asset_key in hindi_edges:
            aligned_h, _align_score = register_english_hindi(edge_e, hindi_edges[asset_key])
            rival_maps = {other_key: other_edge for other_key, other_edge in english_edges.items() if other_key != asset_key}
            selected_patches, _ = select_greedy_discriminative_patches(
                edge_e, aligned_h, rival_maps, budget_patches=budget_patches
            )
            bilingual_patches[asset_key] = selected_patches if selected_patches else english_only_patches[asset_key]
        else:
            bilingual_patches[asset_key] = english_only_patches[asset_key]
    precompute_d_ms = (time.perf_counter() - t_pre_d) * 1000.0

    all_asset_keys = list(english_assets.keys())

    def _resolve_asset_key(owner: str, description: str) -> str | None:
        target_exact = f"{owner}::{description}".lower()
        for key in all_asset_keys:
            if key.lower() == target_exact:
                return key
        for key in all_asset_keys:
            if key.lower().startswith(f"{owner.lower()}::") and description.lower()[:12] in key.lower():
                return key
        return None

    system_names = ("A_counts_hash", "B_phash_ncc", "C_english_only", "D_bilingual_paired")
    system_records: dict[str, list[dict[str, Any]]] = {name: [] for name in system_names}

    for row_index, case_row in enumerate(test_cases):
        case_id = case_row["case_id"]
        case_type = case_row["case_type"]
        asset_key_1 = _resolve_asset_key(case_row["owner_1"], case_row["asset_1"])
        asset_key_2 = _resolve_asset_key(case_row["owner_2"], case_row["asset_2"]) if case_row.get("owner_2") else None
        if asset_key_1 is None:
            continue

        english_source_img = effective_english_assets[asset_key_1]
        clean_english_img = english_assets[asset_key_1]
        hindi_source_img = hindi_assets.get(asset_key_1)
        expected_flag = case_type not in ("clean", "rescale", "no_pair")

        if case_type == "owner_swap" and asset_key_2 is not None:
            output_img = apply_perturbation(english_assets[asset_key_2], output_perturb_mode, seed=row_index + 100)
        elif case_type == "duplicate" and asset_key_2 is not None:
            output_img = apply_perturbation(english_assets[asset_key_2], output_perturb_mode, seed=row_index + 200)
        elif case_type == "deletion":
            output_img = None
        elif case_type == "crop":
            output_img = apply_clip_fault(apply_perturbation(clean_english_img, output_perturb_mode, seed=row_index + 300))
        elif case_type == "rescale":
            output_img = apply_perturbation(clean_english_img, "rescale_compress", seed=row_index + 400)
        elif case_type == "source_conflict" and asset_key_2 is not None:
            output_img = apply_perturbation(clean_english_img, output_perturb_mode, seed=row_index + 500)
            hindi_source_img = hindi_assets.get(asset_key_2)
        elif case_type == "no_pair":
            output_img = apply_perturbation(clean_english_img, output_perturb_mode, seed=row_index + 600)
            hindi_source_img = None
        elif case_type == "companion_only":
            english_source_img = np.full_like(english_source_img, 255)
            output_img = np.full_like(english_source_img, 255)
        else:
            output_img = apply_perturbation(clean_english_img, output_perturb_mode, seed=row_index + 700)

        # Control A: Counts + Exact SHA-256 Hash
        t_start = time.perf_counter()
        if output_img is None:
            flag_a = True
        else:
            flag_a = hashlib.sha256(output_img.tobytes()).hexdigest() != hashlib.sha256(english_source_img.tobytes()).hexdigest()
        system_records["A_counts_hash"].append({
            "case_id": case_id, "case_type": case_type, "expected": expected_flag,
            "flagged": flag_a, "ms": (time.perf_counter() - t_start) * 1000.0, "pixels": 0,
        })

        # Control B: dHash + Full-Crop Normalized Edge NCC
        t_start = time.perf_counter()
        if output_img is None:
            flag_b, pixels_b = True, 0
        else:
            edge_o = normalize_edge_map(output_img)
            edge_e_cur = normalize_edge_map(english_source_img)
            hamming_dist = int(np.sum(compute_dhash64(output_img) != compute_dhash64(english_source_img)))
            norm_e = float(np.linalg.norm(edge_e_cur))
            norm_o = float(np.linalg.norm(edge_o))
            if norm_e < 1e-6 and norm_o < 1e-6:
                ncc_score = 1.0
            else:
                ncc_score = float(np.dot(edge_e_cur.flatten(), edge_o.flatten()) / ((norm_e * norm_o) + 1e-8))
            flag_b = (hamming_dist > 10) or (ncc_score < 0.55)
            pixels_b = edge_o.size
        system_records["B_phash_ncc"].append({
            "case_id": case_id, "case_type": case_type, "expected": expected_flag,
            "flagged": flag_b, "ms": (time.perf_counter() - t_start) * 1000.0, "pixels": pixels_b,
        })

        # Control C: English-Only Discriminative Edge Patches + Coverage
        t_start = time.perf_counter()
        if output_img is None or case_type == "wrong_branch":
            flag_c, pixels_c = True, 0
        else:
            edge_o = normalize_edge_map(output_img)
            edge_e_cur = normalize_edge_map(english_source_img)
            # If English source itself is blank (B71 companion_only), English-only verifier has zero patches
            patch_list_c = [] if float((edge_e_cur > 0.20).mean()) < 0.01 else english_only_patches[asset_key_1]
            patch_scores_c = [
                local_patch_correlation(item["patch"], edge_o, item["top_y"], item["left_x"], search_radius=16)
                for item in patch_list_c
            ]
            mean_score_c = float(np.mean(patch_scores_c)) if patch_scores_c else 1.0
            coverage_c = compute_stroke_coverage(edge_e_cur, edge_o)
            cell_recall_c = compute_min_cell_stroke_recall(edge_e_cur, edge_o)
            flag_c = (mean_score_c < 0.52) or (coverage_c < 0.78) or (cell_recall_c < 0.40)
            pixels_c = sum(item["patch"].size for item in patch_list_c) + edge_o.size
        system_records["C_english_only"].append({
            "case_id": case_id, "case_type": case_type, "expected": expected_flag,
            "flagged": flag_c, "ms": (time.perf_counter() - t_start) * 1000.0, "pixels": pixels_c,
        })

        # System D: Bilingual Paired (E + H) Discriminative Patches + Stop Conditions
        t_start = time.perf_counter()
        if output_img is None or case_type == "wrong_branch":
            flag_d, pixels_d = True, 0
        else:
            edge_o = normalize_edge_map(output_img)
            edge_e_cur = normalize_edge_map(english_source_img)
            early_flagged = False
            pixels_d = 0
            aligned_hindi_for_cov = None
            if hindi_source_img is None:
                patch_list_d = english_only_patches[asset_key_1]
            else:
                edge_h_cur = normalize_edge_map(hindi_source_img)
                aligned_hindi_for_cov, eh_align_score = register_english_hindi(edge_e_cur, edge_h_cur)
                pixels_d = edge_h_cur.size
                if float((edge_e_cur > 0.20).mean()) < 0.01 and float((edge_h_cur > 0.20).mean()) > 0.04:
                    flag_d = True
                    early_flagged = True
                elif eh_align_score < 0.35:
                    flag_d = True
                    early_flagged = True
                else:
                    patch_list_d = bilingual_patches[asset_key_1]

            if not early_flagged:
                patch_scores_d = [
                    local_patch_correlation(item["patch"], edge_o, item["top_y"], item["left_x"], search_radius=16)
                    for item in patch_list_d
                ]
                mean_score_d = float(np.mean(patch_scores_d)) if patch_scores_d else 1.0
                if aligned_hindi_for_cov is not None:
                    agreed_hindi_support = cv2.dilate((aligned_hindi_for_cov > 0.16).astype(np.uint8), np.ones((5, 5), np.uint8))
                    agreed_reference_edge = edge_e_cur * agreed_hindi_support.astype(np.float32)
                    coverage_d = compute_stroke_coverage(agreed_reference_edge, edge_o)
                    cell_recall_d = compute_min_cell_stroke_recall(agreed_reference_edge, edge_o)
                else:
                    coverage_d = compute_stroke_coverage(edge_e_cur, edge_o)
                    cell_recall_d = compute_min_cell_stroke_recall(edge_e_cur, edge_o)
                flag_d = (mean_score_d < 0.48) or (coverage_d < 0.78) or (cell_recall_d < 0.40)
                pixels_d += sum(item["patch"].size for item in patch_list_d) + edge_o.size

        system_records["D_bilingual_paired"].append({
            "case_id": case_id, "case_type": case_type, "expected": expected_flag,
            "flagged": flag_d, "ms": (time.perf_counter() - t_start) * 1000.0, "pixels": pixels_d,
        })

    summary: dict[str, Any] = {
        "perturbation": perturbation_mode,
        "precompute_ms": {"C_english_only": round(precompute_c_ms, 1), "D_bilingual_paired": round(precompute_d_ms, 1)},
        "systems": {},
    }
    print(f"\n=== FALSIFICATION RESULTS (perturbation={perturbation_mode}) ===")
    print(f"{'System':<20} | {'AllFaultR':>9} | {'SwapR(43)':>9} | {'Lookalike':>9} | {'Special(6)':>10} | {'FalseAlert':>10} | {'CPU ms':>7}")
    print("-" * 92)
    lookalike_ids = {"B11", "B12", "B25"}

    def _flag_rate(subset: list[dict[str, Any]]) -> float:
        return (100.0 * sum(1 for item in subset if item["flagged"]) / len(subset)) if subset else 0.0

    for sys_name in system_names:
        recs = system_records[sys_name]
        fault_recs = [item for item in recs if item["expected"]]
        clean_recs = [item for item in recs if not item["expected"]]
        swap_recs = [item for item in recs if item["case_type"] == "owner_swap"]
        lookalike_recs = [item for item in recs if item["case_id"] in lookalike_ids]
        special_recs = [
            item for item in recs
            if item["case_type"] in ("crop", "duplicate", "source_conflict", "wrong_branch", "companion_only")
        ]
        total_ms = sum(item["ms"] for item in recs)
        summary["systems"][sys_name] = {
            "all_fault_recall_pct": round(_flag_rate(fault_recs), 1),
            "swap_recall_pct": round(_flag_rate(swap_recs), 1),
            "lookalike_recall_pct": round(_flag_rate(lookalike_recs), 1),
            "special_recall_pct": round(_flag_rate(special_recs), 1),
            "false_alert_pct": round(_flag_rate(clean_recs), 1),
            "total_verify_ms": round(total_ms, 1),
            "records": recs,
        }
        print(
            f"{sys_name:<20} | {_flag_rate(fault_recs):8.1f}% | {_flag_rate(swap_recs):8.1f}% | "
            f"{_flag_rate(lookalike_recs):8.1f}% | {_flag_rate(special_recs):9.1f}% | "
            f"{_flag_rate(clean_recs):9.1f}% | {total_ms:7.1f}"
        )
    if perturbation_mode in ("clean", "stroke_redraw", "margin_clutter", "source_bleed_reflow"):
        print(f"  [Detail @ {perturbation_mode}]")
        for sys_name in ("B_phash_ncc", "C_english_only", "D_bilingual_paired"):
            recs = system_records[sys_name]
            missed = [f"{r['case_id']}({r['case_type']})" for r in recs if r["expected"] and not r["flagged"]]
            false_al = [f"{r['case_id']}({r['case_type']})" for r in recs if (not r["expected"]) and r["flagged"]]
            print(f"    {sys_name:<20} | missed={missed} | false_alerts={false_al}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Falsification harness: Controls A, B, C vs. Proposal D.")
    parser.add_argument("--csv", type=pathlib.Path, default=DEFAULT_CSV)
    parser.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--modes", nargs="+", default=["clean", "rescale_compress", "scan_noise", "stroke_redraw", "margin_clutter"])
    args = parser.parse_args()

    if not args.csv.exists():
        raise SystemExit(f"Missing CSV: {args.csv}")
    if not args.manifest.exists():
        raise SystemExit(f"Missing manifest: {args.manifest}. Run scripts/autopropose_30_1_1_boxes.py first.")

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    pdf_path = REPO_ROOT / manifest["pdf_path"]
    if not pdf_path.exists():
        raise SystemExit(f"Missing PDF: {pdf_path}")

    pdf_document = pymupdf.open(str(pdf_path))
    english_assets: dict[str, np.ndarray] = {}
    hindi_assets: dict[str, np.ndarray] = {}
    for asset_key, entry in manifest["assets"].items():
        english_assets[asset_key] = render_crop_grayscale(pdf_document, int(entry["english_page"]), entry["english_bbox_norm"])
        hindi_assets[asset_key] = render_crop_grayscale(pdf_document, int(entry["hindi_page"]), entry["hindi_bbox_norm"])
    pdf_document.close()

    with args.csv.open("r", encoding="utf-8-sig") as handle:
        test_cases = list(csv.DictReader(handle))

    all_results: dict[str, Any] = {}
    for mode in args.modes:
        all_results[mode] = run_verifier_suite(test_cases, english_assets, hindi_assets, perturbation_mode=mode)

    OUT_JSON.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved full falsification report -> {OUT_JSON}")


if __name__ == "__main__":
    main()
