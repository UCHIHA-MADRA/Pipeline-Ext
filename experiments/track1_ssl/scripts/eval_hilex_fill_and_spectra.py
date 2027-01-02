"""Job 2: Fill missing 15pct_ft cell for GN & Exact-N + export normalized singular-value spectra.

Strictly non-destructive: zero edits to src/, existing JSONs, or existing checkpoints.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from stem_pipeline.neural.layout_pruner import LayoutGraphPruner
from eval_hilex_gn_sigreg_ablation import (
    AblationLayoutGraphPruner,
    CachedPageDataset,
    collate_pub,
    train_downstream,
)

CACHE_DIR = REPO_ROOT / "data" / "hilex_cache"
CBSE_CKPT_DIR = REPO_ROOT / "data" / "neural_layout" / "nested_cv_ckpts"
OUT_JSON = REPO_ROOT / "data" / "neural_layout" / "hilex_gn_15pct_and_spectra.json"


@torch.no_grad()
def compute_spectra(model: LayoutGraphPruner, loader: DataLoader) -> dict[str, Any]:
    model.eval()
    H_list, Z_list = [], []
    for batch in loader:
        geom, crops, pad_mask = batch["geom"], batch["crops"], batch["pad_mask"]
        h = model.encode_nodes(geom, crops, pad_mask)
        if isinstance(h, tuple):
            h = h[0]
        vn = ~pad_mask
        h_v = h[vn]
        H_list.append(h_v.cpu().numpy())
        Z_list.append(model.jepa_ctx_proj(h_v).cpu().numpy())

    def _spec(arr: np.ndarray, top_k: int) -> dict[str, Any]:
        c = arr - arr.mean(axis=0, keepdims=True)
        sv = np.linalg.svd(c, compute_uv=False)
        p = sv / np.maximum(sv.sum(), 1e-12)
        erank = float(math.exp(-float(np.sum(p * np.log(np.maximum(p, 1e-12))))))
        stds = arr.std(axis=0)
        sv_norm_max = sv / np.maximum(sv[0], 1e-12)
        return {
            "dim": int(arr.shape[1]),
            "erank": round(erank, 2),
            "mean_std": round(float(stds.mean()), 4),
            "min_std": round(float(stds.min()), 4),
            "dead_lt_005": int((stds < 0.05).sum()),
            "sv_norm_max": [round(float(x), 6) for x in sv_norm_max[:top_k]],
            "sv_prob": [round(float(x), 6) for x in p[:top_k]],
        }

    return {
        "encoder_h": _spec(np.concatenate(H_list, axis=0), 128),
        "sigreg_z_ctx": _spec(np.concatenate(Z_list, axis=0), 64),
    }


def main() -> None:
    t0 = time.time()
    meta = json.loads((CACHE_DIR / "meta.json").read_text(encoding="utf-8"))
    num_classes = int(meta["num_classes"])
    seeds = [42, 43, 44]

    train_ds = CachedPageDataset(CACHE_DIR / "train.pt")
    val_ds = CachedPageDataset(CACHE_DIR / "val.pt")
    test_ds = CachedPageDataset(CACHE_DIR / "test.pt")

    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, collate_fn=collate_pub, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, collate_fn=collate_pub, num_workers=0)

    specs = [
        ("gn_mask_before_cnn_sqrtd", True, CACHE_DIR / "pre_gn_mask_before_cnn_sqrtd_s42.pt"),
        ("exact_n_epps_pulley_sqrtd", False, CACHE_DIR / "pre_exact_n_epps_pulley_sqrtd_s42.pt"),
    ]

    out: dict[str, Any] = {
        "dataset": "hilex",
        "regime": "15pct_ft",
        "seeds": seeds,
        "results_15pct_ft": {},
        "singular_value_spectra_val_pt": {},
    }

    for vname, use_gn, ckpt in specs:
        runs = [
            train_downstream(ckpt, use_gn, train_ds, val_loader, test_loader, num_classes, 0.15, False, s, epochs=20)
            for s in seeds
        ]
        mf1 = [r["test"]["macro_f1"] for r in runs]
        ap = [r["test"]["keep_pr_auc"] for r in runs]
        rec = [r["test"]["keep_recall"] for r in runs]
        tnr = [r["test"]["noise_tnr"] for r in runs]
        agg = {
            "macro_f1_mean": round(float(np.mean(mf1)), 4),
            "macro_f1_std": round(float(np.std(mf1, ddof=1)), 4),
            "pr_auc_mean": round(float(np.mean(ap)), 4),
            "pr_auc_std": round(float(np.std(ap, ddof=1)), 4),
            "test_recall_at_val98": round(float(np.mean(rec)), 4),
            "test_tnr_at_val98": round(float(np.mean(tnr)), 4),
            "runs": runs,
        }
        out["results_15pct_ft"][vname] = agg
        print(
            f"[15pct_ft] {vname:<28} | 6-cls MacroF1={agg['macro_f1_mean']:.4f}+/-{agg['macro_f1_std']:.4f} | "
            f"KEEP PR-AUC={agg['pr_auc_mean']:.4f} | R={agg['test_recall_at_val98']*100:5.1f}% TNR={agg['test_tnr_at_val98']*100:5.1f}%",
            flush=True,
        )

    # Singular-value spectra on val.pt for fold-0 CBSE checkpoints + GN HiLEx checkpoint
    ckpt_list = [
        ("f0_no_sigreg", CBSE_CKPT_DIR / "f0_pre_no_sigreg_s42.pt", False),
        ("f0_l2_norm_sigreg", CBSE_CKPT_DIR / "f0_pre_l2_norm_sigreg_s42.pt", False),
        ("f0_sqrtd_sigreg", CBSE_CKPT_DIR / "f0_pre_sqrtd_sigreg_s42.pt", False),
        ("f0_raw_sigreg_ours", CBSE_CKPT_DIR / "f0_pre_raw_sigreg_ours_s42.pt", False),
        ("hilex_gn_mask_before_cnn_sqrtd", CACHE_DIR / "pre_gn_mask_before_cnn_sqrtd_s42.pt", True),
    ]
    for label, ckpt_path, use_gn in ckpt_list:
        m = AblationLayoutGraphPruner(use_gn_mask_before_cnn=use_gn, geom_dim=28, vision_only=True)
        m.load_state_dict(torch.load(str(ckpt_path), map_location="cpu"), strict=False)
        spec = compute_spectra(m, val_loader)
        out["singular_value_spectra_val_pt"][label] = spec
        print(
            f"[SPECTRA] {label:<30} | enc_h eRank={spec['encoder_h']['erank']}/128 (dead={spec['encoder_h']['dead_lt_005']}) | "
            f"z_ctx eRank={spec['sigreg_z_ctx']['erank']}/64 (dead={spec['sigreg_z_ctx']['dead_lt_005']})",
            flush=True,
        )

    out["elapsed_s"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON} ({out['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
