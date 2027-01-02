"""Ablation A: Tabular & Geometry-Only Baselines on cached HiLEx tensors.

Strictly read-only with respect to src/, existing checkpoints, and hilex_transfer_results.json.
Uses the exact same 5%, 15%, and 100% page subsets and seeds [42, 43, 44] as eval_doclaynet_transfer.py.
"""

from __future__ import annotations

import json
import pathlib
import random
import time
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, recall_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE_DIR = REPO_ROOT / "data" / "hilex_cache"
REF_JSON = REPO_ROOT / "data" / "neural_layout" / "hilex_transfer_results.json"
OUT_JSON = REPO_ROOT / "data" / "neural_layout" / "hilex_tabular_baselines.json"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_pages(pt_path: pathlib.Path) -> list[dict[str, Any]]:
    return torch.load(str(pt_path), map_location="cpu")


def flatten_geom_features(pages: list[dict[str, Any]], use_12d_only: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gs, cys, kys = [], [], []
    for p in pages:
        g = p["geom"].float()
        if use_12d_only:
            g = torch.cat([g[:, :8], g[:, -4:]], dim=-1)
        gs.append(g.numpy())
        cys.append(p["cls_y"].long().numpy())
        kys.append(p["keep_y"].long().numpy())
    return np.concatenate(gs, axis=0), np.concatenate(cys, axis=0), np.concatenate(kys, axis=0)


def compute_metrics(
    cy: np.ndarray,
    cp: np.ndarray,
    ky: np.ndarray,
    kp: np.ndarray,
    calibrated_tau: float | None = None,
) -> dict[str, Any]:
    present_classes = sorted(set(int(x) for x in cy.tolist()))
    macro_f1 = float(f1_score(cy, cp, labels=present_classes, average="macro", zero_division=0))
    has_both = len(np.unique(ky)) == 2
    pr_auc = float(average_precision_score(ky, kp)) if has_both else 1.0

    if calibrated_tau is None:
        taus = np.unique(np.concatenate([[0.0], kp, [1.0]]))
        best_tnr, best_tau = 0.0, 0.0
        for t in taus:
            pr = (kp >= t).astype(np.int32)
            if recall_score(ky, pr, zero_division=0) >= 0.98:
                tnr = float(((ky == 0) & (pr == 0)).sum()) / max(1, int((ky == 0).sum()))
                if tnr >= best_tnr:
                    best_tnr, best_tau = tnr, float(t)
        calibrated_tau = best_tau

    pred_k = (kp >= calibrated_tau).astype(np.int32)
    rec = float(recall_score(ky, pred_k, zero_division=0))
    tnr = float(((ky == 0) & (pred_k == 0)).sum()) / max(1, int((ky == 0).sum())) if has_both else 0.0
    return {
        "macro_f1": round(macro_f1, 4),
        "keep_pr_auc": round(pr_auc, 4),
        "tau": round(float(calibrated_tau), 4),
        "keep_recall": round(rec, 4),
        "noise_tnr": round(tnr, 4),
    }


def eval_logreg_geom(
    X_tr: np.ndarray,
    cy_tr: np.ndarray,
    ky_tr: np.ndarray,
    X_va: np.ndarray,
    cy_va: np.ndarray,
    ky_va: np.ndarray,
    X_te: np.ndarray,
    cy_te: np.ndarray,
    ky_te: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_va_s = scaler.transform(X_va)
    X_te_s = scaler.transform(X_te)

    c_grid = [0.01, 0.1, 1.0, 10.0]
    best_cls_f1, best_cls_model, best_cls_c = -1.0, None, None
    for c_val in c_grid:
        clf = LogisticRegression(C=c_val, max_iter=1000, random_state=seed)
        clf.fit(X_tr_s, cy_tr)
        val_pred = clf.predict(X_va_s)
        present = sorted(set(int(x) for x in cy_va.tolist()))
        mf1 = float(f1_score(cy_va, val_pred, labels=present, average="macro", zero_division=0))
        if mf1 > best_cls_f1:
            best_cls_f1 = mf1
            best_cls_model = clf
            best_cls_c = c_val

    best_keep_ap, best_keep_model, best_keep_tau, best_keep_c = -1.0, None, 0.0, None
    has_both_tr = len(np.unique(ky_tr)) == 2
    for c_val in c_grid:
        if not has_both_tr:
            break
        kclf = LogisticRegression(C=c_val, max_iter=1000, random_state=seed)
        kclf.fit(X_tr_s, ky_tr)
        vp = kclf.predict_proba(X_va_s)[:, 1]
        vm = compute_metrics(cy_va, best_cls_model.predict(X_va_s), ky_va, vp, calibrated_tau=None)
        if vm["keep_pr_auc"] > best_keep_ap:
            best_keep_ap = vm["keep_pr_auc"]
            best_keep_model = kclf
            best_keep_tau = vm["tau"]
            best_keep_c = c_val

    assert best_cls_model is not None
    cp_te = best_cls_model.predict(X_te_s)
    if best_keep_model is not None:
        kp_te = best_keep_model.predict_proba(X_te_s)[:, 1]
    else:
        kp_te = np.full(len(ky_te), float(ky_tr.mean()), dtype=np.float32)

    test_m = compute_metrics(cy_te, cp_te, ky_te, kp_te, calibrated_tau=best_keep_tau)
    return {
        "val_macro_f1": round(best_cls_f1, 4),
        "best_params": {"cls_C": best_cls_c, "keep_C": best_keep_c},
        "test": test_m,
    }


def eval_gbdt_geom(
    X_tr: np.ndarray,
    cy_tr: np.ndarray,
    ky_tr: np.ndarray,
    X_va: np.ndarray,
    cy_va: np.ndarray,
    ky_va: np.ndarray,
    X_te: np.ndarray,
    cy_te: np.ndarray,
    ky_te: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    grid = [
        {"max_depth": 3, "learning_rate": 0.05},
        {"max_depth": 3, "learning_rate": 0.1},
        {"max_depth": 6, "learning_rate": 0.05},
        {"max_depth": 6, "learning_rate": 0.1},
    ]
    best_cls_f1, best_cls_model, best_cls_p = -1.0, None, None
    for p in grid:
        clf = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=p["max_depth"],
            learning_rate=p["learning_rate"],
            early_stopping=False,
            random_state=seed,
        )
        clf.fit(X_tr, cy_tr)
        val_pred = clf.predict(X_va)
        present = sorted(set(int(x) for x in cy_va.tolist()))
        mf1 = float(f1_score(cy_va, val_pred, labels=present, average="macro", zero_division=0))
        if mf1 > best_cls_f1:
            best_cls_f1 = mf1
            best_cls_model = clf
            best_cls_p = p

    best_keep_ap, best_keep_model, best_keep_tau, best_keep_p = -1.0, None, 0.0, None
    has_both_tr = len(np.unique(ky_tr)) == 2
    for p in grid:
        if not has_both_tr:
            break
        kclf = HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=p["max_depth"],
            learning_rate=p["learning_rate"],
            early_stopping=False,
            random_state=seed,
        )
        kclf.fit(X_tr, ky_tr)
        vp = kclf.predict_proba(X_va)[:, 1]
        vm = compute_metrics(cy_va, best_cls_model.predict(X_va), ky_va, vp, calibrated_tau=None)
        if vm["keep_pr_auc"] > best_keep_ap:
            best_keep_ap = vm["keep_pr_auc"]
            best_keep_model = kclf
            best_keep_tau = vm["tau"]
            best_keep_p = p

    assert best_cls_model is not None
    cp_te = best_cls_model.predict(X_te)
    if best_keep_model is not None:
        kp_te = best_keep_model.predict_proba(X_te)[:, 1]
    else:
        kp_te = np.full(len(ky_te), float(ky_tr.mean()), dtype=np.float32)

    test_m = compute_metrics(cy_te, cp_te, ky_te, kp_te, calibrated_tau=best_keep_tau)
    return {
        "val_macro_f1": round(best_cls_f1, 4),
        "best_params": {"cls": best_cls_p, "keep": best_keep_p},
        "test": test_m,
    }


class GeomOnlyMLP(nn.Module):
    def __init__(self, in_dim: int = 28, hidden_dim: int = 128, num_classes: int = 7, dropout: float = 0.15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.cls_head = nn.Linear(hidden_dim, num_classes)
        self.keep_head = nn.Linear(hidden_dim, 1)

    def forward(self, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(g)
        return self.cls_head(h), self.keep_head(h).squeeze(-1)


def eval_mlp_geom_only(
    X_tr: np.ndarray,
    cy_tr: np.ndarray,
    ky_tr: np.ndarray,
    X_va: np.ndarray,
    cy_va: np.ndarray,
    ky_va: np.ndarray,
    X_te: np.ndarray,
    cy_te: np.ndarray,
    ky_te: np.ndarray,
    num_classes: int,
    seed: int,
    epochs: int = 20,
) -> dict[str, Any]:
    set_seed(seed)
    scaler = StandardScaler()
    X_tr_t = torch.from_numpy(scaler.fit_transform(X_tr).astype(np.float32))
    cy_tr_t = torch.from_numpy(cy_tr.astype(np.int64))
    ky_tr_t = torch.from_numpy(ky_tr.astype(np.float32))

    X_va_t = torch.from_numpy(scaler.transform(X_va).astype(np.float32))
    X_te_t = torch.from_numpy(scaler.transform(X_te).astype(np.float32))

    model = GeomOnlyMLP(in_dim=X_tr.shape[1], hidden_dim=128, num_classes=num_classes, dropout=0.15)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n = X_tr_t.shape[0]
    bs = 128
    best_val_f1, best_val_tau, best_state = -1.0, 0.5, None

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            cl, kl = model(X_tr_t[idx])
            loss = F.cross_entropy(cl, cy_tr_t[idx]) + 0.5 * F.binary_cross_entropy_with_logits(kl, ky_tr_t[idx])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vcl, vkl = model(X_va_t)
            vcp = vcl.argmax(dim=-1).numpy()
            vkp = torch.sigmoid(vkl).numpy()
        vm = compute_metrics(cy_va, vcp, ky_va, vkp, calibrated_tau=None)
        if vm["macro_f1"] > best_val_f1:
            best_val_f1 = vm["macro_f1"]
            best_val_tau = vm["tau"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        tcl, tkl = model(X_te_t)
        tcp = tcl.argmax(dim=-1).numpy()
        tkp = torch.sigmoid(tkl).numpy()
    test_m = compute_metrics(cy_te, tcp, ky_te, tkp, calibrated_tau=best_val_tau)
    return {"val_macro_f1": round(best_val_f1, 4), "test": test_m}


def aggregate(runs: list[dict[str, Any]]) -> dict[str, Any]:
    mf1 = [r["test"]["macro_f1"] for r in runs]
    ap = [r["test"]["keep_pr_auc"] for r in runs]
    rec = [r["test"]["keep_recall"] for r in runs]
    tnr = [r["test"]["noise_tnr"] for r in runs]
    return {
        "macro_f1_mean": round(float(np.mean(mf1)), 4),
        "macro_f1_std": round(float(np.std(mf1, ddof=1)) if len(mf1) > 1 else 0.0, 4),
        "pr_auc_mean": round(float(np.mean(ap)), 4),
        "pr_auc_std": round(float(np.std(ap, ddof=1)) if len(ap) > 1 else 0.0, 4),
        "test_recall_at_val98": round(float(np.mean(rec)), 4),
        "test_tnr_at_val98": round(float(np.mean(tnr)), 4),
        "runs": runs,
    }


def main() -> None:
    t0 = time.time()
    meta = json.loads((CACHE_DIR / "meta.json").read_text(encoding="utf-8"))
    num_classes = int(meta["num_classes"])
    seeds = [42, 43, 44]

    train_pages = load_pages(CACHE_DIR / "train.pt")
    val_pages = load_pages(CACHE_DIR / "val.pt")
    test_pages = load_pages(CACHE_DIR / "test.pt")

    X_va, cy_va, ky_va = flatten_geom_features(val_pages, use_12d_only=False)
    X_te, cy_te, ky_te = flatten_geom_features(test_pages, use_12d_only=False)
    nonzero_cols = sorted(set(np.where(np.abs(X_va).sum(axis=0) > 0)[0].tolist()))

    # Verify exact subset consistency with eval_doclaynet_transfer.py
    regimes = [("5pct", 0.05), ("15pct", 0.15), ("100pct", 1.00)]
    out: dict[str, Any] = {
        "dataset": "hilex",
        "gbdt_backend": "sklearn.ensemble.HistGradientBoostingClassifier (lightgbm not installed)",
        "feature_note": (
            f"Full 28-dim geom tensor loaded; active nonzero cols={nonzero_cols} "
            "(12 pure 2D geometry features matching vision_only=True; cols 8..23 are zero in hilex_cache)."
        ),
        "splits": {"train_pages": len(train_pages), "val_pages": len(val_pages), "test_pages": len(test_pages)},
        "num_classes": num_classes,
        "active_eval_classes": sorted(set(int(x) for x in cy_te.tolist())),
        "seeds": seeds,
        "subset_protocol": "Exact match to eval_doclaynet_transfer.py: set_seed(s); n_sub=max(16, round(len(train)*frac)); torch.randperm(len(train))[:n_sub]",
        "results": {},
    }

    for rname, frac in regimes:
        out["results"][rname] = {}
        lr_runs, gb_runs, mlp_runs = [], [], []
        for s in seeds:
            set_seed(s)
            n_sub = max(16, int(round(len(train_pages) * frac)))
            idxs = torch.randperm(len(train_pages))[:n_sub].tolist()
            sub_pages = [train_pages[i] for i in idxs]
            X_tr, cy_tr, ky_tr = flatten_geom_features(sub_pages, use_12d_only=False)

            lr_runs.append(eval_logreg_geom(X_tr, cy_tr, ky_tr, X_va, cy_va, ky_va, X_te, cy_te, ky_te, s))
            gb_runs.append(eval_gbdt_geom(X_tr, cy_tr, ky_tr, X_va, cy_va, ky_va, X_te, cy_te, ky_te, s))
            mlp_runs.append(eval_mlp_geom_only(X_tr, cy_tr, ky_tr, X_va, cy_va, ky_va, X_te, cy_te, ky_te, num_classes, s, epochs=20))

        for mname, runs in [("logreg_geom", lr_runs), ("gbdt_geom", gb_runs), ("mlp_geom_only", mlp_runs)]:
            agg = aggregate(runs)
            out["results"][rname][mname] = agg
            print(
                f"  [{rname:<6}] {mname:<16} | 6-cls MacroF1={agg['macro_f1_mean']:.4f}+/-{agg['macro_f1_std']:.4f} | "
                f"KEEP PR-AUC={agg['pr_auc_mean']:.4f}+/-{agg['pr_auc_std']:.4f} | "
                f"R={agg['test_recall_at_val98']*100:5.1f}% TNR={agg['test_tnr_at_val98']*100:5.1f}%",
                flush=True,
            )

    if REF_JSON.exists():
        ref = json.loads(REF_JSON.read_text(encoding="utf-8"))
        out["reference_hilex_transfer"] = {
            reg: {
                v: {
                    "macro_f1_mean": st["macro_f1_mean"],
                    "macro_f1_std": st["macro_f1_std"],
                    "pr_auc_mean": st["pr_auc_mean"],
                    "pr_auc_std": st["pr_auc_std"],
                }
                for v, st in vd.items()
            }
            for reg, vd in ref.get("results", {}).items()
        }

    out["elapsed_s"] = round(time.time() - t0, 2)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON} ({out['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
