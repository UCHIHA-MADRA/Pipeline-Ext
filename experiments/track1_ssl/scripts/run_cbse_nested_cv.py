from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import pathlib
import random
import re
import sqlite3
import sys
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, recall_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Subset

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import scripts.train_layout_pruner as tlp
from scripts.run_paper_experiments import detect_batch_schema, unpack_batch
import stem_pipeline.neural.layout_pruner as lp_mod
from stem_pipeline.neural.layout_pruner import LayoutGraphPruner

DATA_DIR = REPO_ROOT / "data" / "neural_layout"
CV_DIR = DATA_DIR / "nested_cv_ckpts"
OUT_JSON = DATA_DIR / "cbse_nested_cv_results.json"

SERIES_RE = re.compile(r"(430[-_/]\d|30[-_/]\d|430\(B\)|30\(B\))", re.IGNORECASE)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_doc_id_to_filename(db_path: pathlib.Path) -> dict[str, str]:
    if not db_path.exists():
        return {}
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cols = {r[1] for r in cur.execute("PRAGMA table_info(documents)")}
    id_col = "doc_id" if "doc_id" in cols else "id"
    mapping = {str(r[0]): str(r[1]) for r in cur.execute(f"SELECT {id_col}, filename FROM documents")}
    conn.close()
    return mapping


def infer_paper_and_series(rec: dict[str, Any], doc_map: dict[str, str]) -> tuple[str, str]:
    raw_id = None
    for k in ("doc_filename", "filename", "pdf_name", "source_pdf", "paper", "doc_name", "doc_id", "source", "page_id"):
        if k in rec and rec[k]:
            val = str(rec[k])
            raw_id = doc_map.get(val, val)
            break
    if raw_id is None:
        # Fallback: inspect crop paths inside record
        for k in ("crops", "crop_paths", "blocks"):
            v = rec.get(k)
            if isinstance(v, list) and v:
                first = v[0]
                s = first.get("crop_path") or first.get("crop") or "" if isinstance(first, dict) else str(first)
                if s:
                    stem = pathlib.Path(s).name
                    prefix = stem.split("_p")[0]
                    raw_id = doc_map.get(prefix, prefix)
                    break
    paper = raw_id or "unknown"
    m = SERIES_RE.search(paper)
    series = m.group(1).replace("_", "-") if m else paper.split("_")[0]
    return paper, series


def build_series_folds(series_list: list[str], n_folds: int = 4) -> list[list[int]]:
    """Assign entire paper series to balanced outer folds (zero paper or series overlap)."""
    by_series: dict[str, list[int]] = defaultdict(list)
    for idx, s in enumerate(series_list):
        by_series[s].append(idx)
    # Largest-first bin packing across folds for balanced page counts
    ordered_series = sorted(by_series.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    fold_series: list[list[str]] = [[] for _ in range(n_folds)]
    for s_name, idxs in ordered_series:
        target = min(range(n_folds), key=lambda f: len(folds[f]))
        folds[target].extend(idxs)
        fold_series[target].append(s_name)
    for f in range(n_folds):
        print(f"  Outer Fold {f}: {len(folds[f]):3d} pages | series={fold_series[f]}", flush=True)
    return folds


@torch.no_grad()
def measure_proj_health(model: LayoutGraphPruner, loader: DataLoader, schema: dict[str, Any]) -> dict[str, Any]:
    """Measure Effective Rank and per-dim std at BOTH encoder output h and SIGReg projection z_ctx."""
    model.eval()
    H_list, Z_list = [], []
    for batch in loader:
        geom, crops, pad_mask, _, _, _ = unpack_batch(batch, schema)
        h = model.encode_nodes(geom, crops, pad_mask)
        if isinstance(h, tuple):
            h = h[0]
        vn = ~pad_mask
        h_v = h[vn]
        H_list.append(h_v.cpu().numpy())
        # Measure exact regularized SIGReg projection tensor if present on model
        for proj_name in ("ctx_proj", "jepa_ctx_proj", "proj_ctx"):
            proj = getattr(model, proj_name, None)
            if proj is not None:
                Z_list.append(proj(h_v).cpu().numpy())
                break

    def _stats(arr: np.ndarray) -> dict[str, Any]:
        c = arr - arr.mean(axis=0, keepdims=True)
        sv = np.linalg.svd(c, compute_uv=False)
        p = sv / np.maximum(sv.sum(), 1e-12)
        erank = float(math.exp(-float(np.sum(p * np.log(np.maximum(p, 1e-12))))))
        stds = arr.std(axis=0)
        return {
            "erank": round(erank, 2),
            "dim": int(arr.shape[1]),
            "mean_std": round(float(stds.mean()), 4),
            "min_std": round(float(stds.min()), 4),
            "dead_lt_005": int((stds < 0.05).sum()),
        }

    out = {"encoder_h": _stats(np.concatenate(H_list, axis=0))}
    if Z_list:
        out["sigreg_z_ctx"] = _stats(np.concatenate(Z_list, axis=0))
    return out


def pretrain_fold_variant(
    variant: str,
    fold_idx: int,
    train_loader: DataLoader,
    schema: dict[str, Any],
    epochs: int = 20,
    seed: int = 42,
) -> pathlib.Path | None:
    if variant == "scratch":
        return None
    ckpt = CV_DIR / f"f{fold_idx}_pre_{variant}_s{seed}.pt"
    if ckpt.exists():
        return ckpt

    set_seed(seed + fold_idx)
    model = LayoutGraphPruner(geom_dim=28, vision_only=True)
    fixed_pred = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 64))
    params = list(model.parameters()) + (list(fixed_pred.parameters()) if variant == "fixed_pixel_masked" else [])
    opt = torch.optim.AdamW(params, lr=8e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    orig_sigreg = lp_mod.sigreg_loss
    if variant == "l2_norm_sigreg":
        def _l2(z: torch.Tensor, *a: Any, **kw: Any) -> torch.Tensor:
            return orig_sigreg(F.normalize(z, p=2, dim=-1), *a, **kw)
        lp_mod.sigreg_loss = _l2
    elif variant == "sqrtd_sigreg":
        def _sqrtd(z: torch.Tensor, *a: Any, **kw: Any) -> torch.Tensor:
            return orig_sigreg(F.normalize(z, p=2, dim=-1) * math.sqrt(z.shape[-1]), *a, **kw)
        lp_mod.sigreg_loss = _sqrtd

    lamb = 0.0 if variant == "no_sigreg" else 0.50
    try:
        for _ep in range(epochs):
            model.train()
            for batch in train_loader:
                geom, crops, pad_mask, _, _, _ = unpack_batch(batch, schema)
                if variant == "fixed_pixel_masked":
                    B, N = geom.shape[:2]
                    tgt_pix = F.adaptive_avg_pool2d(crops.view(B * N, 1, 96, 96), (8, 8)).view(B, N, 64)
                    masked_crops = crops.clone()
                    mask_sel = torch.zeros((B, N), dtype=torch.bool)
                    for b in range(B):
                        vi = torch.where(~pad_mask[b])[0]
                        if len(vi) >= 3:
                            k = max(1, min(len(vi) - 1, round(0.40 * len(vi))))
                            ch = vi[torch.randperm(len(vi))[:k]]
                            mask_sel[b, ch] = True
                            masked_crops[b, ch] = 0.0
                    h = model.encode_nodes(geom, masked_crops, pad_mask)
                    if isinstance(h, tuple):
                        h = h[0]
                    pred_pix = fixed_pred(h)
                    loss = F.mse_loss(pred_pix[mask_sel], tgt_pix[mask_sel]) if mask_sel.any() else torch.tensor(0.0)
                else:
                    res = model.page_lejepa_loss(geom, crops, pad_mask, mask_ratio=0.40, lamb=lamb)
                    loss = res[0] if isinstance(res, tuple) else res["loss"]
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            sched.step()
    finally:
        lp_mod.sigreg_loss = orig_sigreg

    torch.save(model.state_dict(), str(ckpt))
    return ckpt


@torch.no_grad()
def eval_model_grouped(
    model: LayoutGraphPruner,
    loader: DataLoader,
    schema: dict[str, Any],
    page_papers: list[str],
    calibrated_tau: float | None = None,
) -> dict[str, Any]:
    model.eval()
    y_all, p_all, pap_all = [], [], []
    p_idx = 0
    for batch in loader:
        geom, crops, pad_mask, keep_y, _, _ = unpack_batch(batch, schema)
        kl, _ = model(geom, crops, pad_mask)
        probs = torch.sigmoid(kl)
        for b in range(geom.shape[0]):
            vn = ~pad_mask[b]
            yb = keep_y[b][vn].numpy().astype(np.int32)
            pb = probs[b][vn].numpy().astype(np.float64)
            y_all.append(yb)
            p_all.append(pb)
            pap_all.extend([page_papers[p_idx]] * len(yb))
            p_idx += 1

    y = np.concatenate(y_all)
    p = np.concatenate(p_all)
    paps = np.asarray(pap_all)

    pr_auc = float(average_precision_score(y, p))
    pred05 = (p >= 0.5).astype(np.int32)
    f1_05 = float(f1_score(y, pred05, zero_division=0))
    const_flag = "ALL-1s" if pred05.mean() == 1.0 else ("ALL-0s" if pred05.mean() == 0.0 else "")

    if calibrated_tau is None:
        taus = np.unique(np.concatenate([[0.0], p, [1.0]]))
        best_tnr, best_tau = 0.0, 0.0
        for t in taus:
            pr = (p >= t).astype(np.int32)
            if recall_score(y, pr, zero_division=0) >= 0.98:
                tnr = float(((y == 0) & (pr == 0)).sum()) / max(1, int((y == 0).sum()))
                if tnr >= best_tnr:
                    best_tnr, best_tau = tnr, float(t)
        calibrated_tau = best_tau

    pred_c = (p >= calibrated_tau).astype(np.int32)
    rec_c = float(recall_score(y, pred_c, zero_division=0))
    tnr_c = float(((y == 0) & (pred_c == 0)).sum()) / max(1, int((y == 0).sum()))

    # Equal-paper mean PR-AUC & TNR across distinct papers in this fold
    eq_aps, eq_tnrs, eq_recs = [], [], []
    for dk in sorted(set(page_papers)):
        m = (paps == dk)
        if m.sum() == 0 or y[m].sum() == 0 or (y[m] == 0).sum() == 0:
            continue
        eq_aps.append(float(average_precision_score(y[m], p[m])))
        eq_recs.append(float(recall_score(y[m], pred_c[m], zero_division=0)))
        eq_tnrs.append(float(((y[m] == 0) & (pred_c[m] == 0)).sum()) / int((y[m] == 0).sum()))

    return {
        "pr_auc": round(pr_auc, 4),
        "eq_paper_pr_auc": round(float(np.mean(eq_aps)), 4) if eq_aps else round(pr_auc, 4),
        "f1_05": round(f1_05, 4),
        "tau": round(float(calibrated_tau), 4),
        "rec_at_val98": round(rec_c, 4),
        "tnr_at_val98": round(tnr_c, 4),
        "eq_paper_tnr": round(float(np.mean(eq_tnrs)), 4) if eq_tnrs else round(tnr_c, 4),
        "n_papers": len(set(page_papers)),
        "const_flag": const_flag,
    }


def train_and_eval_nested(
    pre_ckpt: pathlib.Path | None,
    full_ds: ConcatDataset,
    inner_train_idx: list[int],
    inner_val_idx: list[int],
    outer_test_idx: list[int],
    all_papers: list[str],
    schema: dict[str, Any],
    frac: float,
    linear_probe: bool,
    seed: int,
    epochs: int = 20,
) -> dict[str, Any]:
    set_seed(seed)
    n_sub = max(16, int(round(len(inner_train_idx) * frac)))
    rng = random.Random(seed)
    sub_idx = rng.sample(inner_train_idx, min(n_sub, len(inner_train_idx)))

    sub_loader = DataLoader(Subset(full_ds, sub_idx), batch_size=16, shuffle=True, collate_fn=tlp.collate_pages, num_workers=0)
    val_loader = DataLoader(Subset(full_ds, inner_val_idx), batch_size=16, shuffle=False, collate_fn=tlp.collate_pages, num_workers=0)
    test_loader = DataLoader(Subset(full_ds, outer_test_idx), batch_size=16, shuffle=False, collate_fn=tlp.collate_pages, num_workers=0)

    val_papers = [all_papers[i] for i in inner_val_idx]
    test_papers = [all_papers[i] for i in outer_test_idx]

    model = LayoutGraphPruner(geom_dim=28, vision_only=True)
    if pre_ckpt is not None:
        model.load_state_dict(torch.load(str(pre_ckpt), map_location="cpu"), strict=False)
    if linear_probe:
        for name, p in model.named_parameters():
            if not any(h in name for h in ("keep_head", "edge_head", "cls_head", "head")):
                p.requires_grad = False
        lr = 3e-3
    else:
        lr = 1e-3

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val_ap = -1.0
    best_state = None
    best_val_tau = 0.5

    for _ in range(epochs):
        model.train()
        if linear_probe:
            # Keep frozen BatchNorm stats fixed during linear probing
            for m in model.modules():
                if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
                    m.eval()
        for batch in sub_loader:
            geom, crops, pad_mask, keep_y, edge_y, edge_valid = unpack_batch(batch, schema)
            kl, el = model(geom, crops, pad_mask)
            vn = ~pad_mask
            loss_k = F.binary_cross_entropy_with_logits(kl[vn], keep_y[vn])
            loss_e = F.binary_cross_entropy_with_logits(el[edge_valid], edge_y[edge_valid]) if edge_valid.any() else 0.0
            loss = loss_k + 0.6 * loss_e
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        # Select checkpoint & recall-matched threshold STRICTLY on inner_val
        vm = eval_model_grouped(model, val_loader, schema, val_papers, calibrated_tau=None)
        if vm["pr_auc"] > best_val_ap:
            best_val_ap = vm["pr_auc"]
            best_val_tau = vm["tau"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    # Single untouched outer-test evaluation using frozen inner-val checkpoint & threshold
    tm = eval_model_grouped(model, test_loader, schema, test_papers, calibrated_tau=best_val_tau)
    return {"inner_val_pr_auc": round(best_val_ap, 4), "outer_test": tm}


def main() -> None:
    parser = argparse.ArgumentParser(description="4-fold series-grouped nested CV on 32 CBSE papers with SelfDoc & sqrt(d)-SIGReg controls.")
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--pre-epochs", type=int, default=20)
    parser.add_argument("--ft-epochs", type=int, default=20)
    args = parser.parse_args()

    CV_DIR.mkdir(parents=True, exist_ok=True)
    crops_dir = DATA_DIR / "crops"
    tr_jsonl = DATA_DIR / "train.jsonl"
    va_jsonl = DATA_DIR / "val_unseen_layout.jsonl"

    ds_tr = tlp.PageGraphDataset(tr_jsonl, crops_dir)
    ds_va = tlp.PageGraphDataset(va_jsonl, crops_dir)
    full_ds = ConcatDataset([ds_tr, ds_va])
    schema = detect_batch_schema(ds_va)

    doc_map = load_doc_id_to_filename(REPO_ROOT / "data" / "stem_qbank.db")
    raw_recs = [
        json.loads(ln)
        for p in (tr_jsonl, va_jsonl)
        for ln in p.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(raw_recs) == len(full_ds), f"Record count mismatch: {len(raw_recs)} vs {len(full_ds)}"
    print(f"JSONL record keys: {sorted(raw_recs[0].keys())}")

    papers, series = [], []
    for rec in raw_recs:
        pa, se = infer_paper_and_series(rec, doc_map)
        papers.append(pa)
        series.append(se)

    print(f"Unified corpus: {len(full_ds)} pages | {len(set(papers))} distinct papers | {len(set(series))} paper series")
    folds = build_series_folds(series, n_folds=args.folds)

    variants = ["scratch", "fixed_pixel_masked", "no_sigreg", "l2_norm_sigreg", "sqrtd_sigreg", "raw_sigreg_ours"]
    regimes = [("5pct_probe", 0.05, True), ("5pct_ft", 0.05, False), ("15pct_ft", 0.15, False), ("100pct_ft", 1.00, False)]

    out: dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8")) if OUT_JSON.exists() else {"folds": {}, "summary": {}}

    for f in range(args.folds):
        fk = f"fold_{f}"
        out["folds"].setdefault(fk, {"health": {}, "regimes": {}})
        outer_test_idx = folds[f]
        # Next fold in ring serves as inner validation (also series-disjoint!)
        inner_val_idx = folds[(f + 1) % args.folds]
        inner_train_idx = [i for of in range(args.folds) if of not in (f, (f + 1) % args.folds) for i in folds[of]]

        pre_loader = DataLoader(Subset(full_ds, inner_train_idx), batch_size=16, shuffle=True, collate_fn=tlp.collate_pages, num_workers=0)
        outer_loader = DataLoader(Subset(full_ds, outer_test_idx), batch_size=16, shuffle=False, collate_fn=tlp.collate_pages, num_workers=0)

        print(f"\n=== OUTER FOLD {f} (inner_train={len(inner_train_idx)}, inner_val={len(inner_val_idx)}, outer_test={len(outer_test_idx)}) ===", flush=True)
        pre_ckpts: dict[str, pathlib.Path | None] = {}
        for v in variants:
            ck = pretrain_fold_variant(v, f, pre_loader, schema, epochs=args.pre_epochs, seed=42)
            pre_ckpts[v] = ck
            if v not in out["folds"][fk]["health"]:
                m_eval = LayoutGraphPruner(geom_dim=28, vision_only=True)
                if ck is not None:
                    m_eval.load_state_dict(torch.load(str(ck), map_location="cpu"), strict=False)
                out["folds"][fk]["health"][v] = measure_proj_health(m_eval, outer_loader, schema)

        for rname, frac, probe in regimes:
            out["folds"][fk]["regimes"].setdefault(rname, {})
            for v in variants:
                if v in out["folds"][fk]["regimes"][rname]:
                    continue
                res = train_and_eval_nested(
                    pre_ckpts[v], full_ds, inner_train_idx, inner_val_idx, outer_test_idx,
                    papers, schema, frac, probe, seed=42 + f, epochs=args.ft_epochs,
                )
                out["folds"][fk]["regimes"][rname][v] = res
                t = res["outer_test"]
                print(
                    f"  [F{f} {rname:<10}] {v:<19} | PR-AUC={t['pr_auc']:.4f} (EqPap={t['eq_paper_pr_auc']:.4f}) | "
                    f"TNR@val98={t['tnr_at_val98']*100:5.1f}% (R={t['rec_at_val98']*100:5.1f}%) | F1@.5={t['f1_05']:.4f} {t['const_flag']}",
                    flush=True,
                )
                OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Aggregate mean +/- std across outer series-grouped folds
    print("\n=== 4-FOLD SERIES-GROUPED NESTED CV SUMMARY (MEAN +/- STD ACROSS OUTER FOLDS) ===")
    summary: dict[str, Any] = {}
    for rname, _, _ in regimes:
        summary[rname] = {}
        print(f"\n--- Regime: {rname} ---")
        for v in variants:
            aps = [out["folds"][f"fold_{f}"]["regimes"][rname][v]["outer_test"]["pr_auc"] for f in range(args.folds)]
            eq_aps = [out["folds"][f"fold_{f}"]["regimes"][rname][v]["outer_test"]["eq_paper_pr_auc"] for f in range(args.folds)]
            tnrs = [out["folds"][f"fold_{f}"]["regimes"][rname][v]["outer_test"]["tnr_at_val98"] for f in range(args.folds)]
            recs = [out["folds"][f"fold_{f}"]["regimes"][rname][v]["outer_test"]["rec_at_val98"] for f in range(args.folds)]
            summary[rname][v] = {
                "pr_auc_mean": round(float(np.mean(aps)), 4),
                "pr_auc_std": round(float(np.std(aps, ddof=1)), 4),
                "eq_paper_pr_auc_mean": round(float(np.mean(eq_aps)), 4),
                "tnr_at_val98_mean": round(float(np.mean(tnrs)), 4),
                "tnr_at_val98_std": round(float(np.std(tnrs, ddof=1)), 4),
                "rec_at_val98_mean": round(float(np.mean(recs)), 4),
            }
            s = summary[rname][v]
            print(
                f"  {v:<19} | PR-AUC={s['pr_auc_mean']:.4f}+/-{s['pr_auc_std']:.4f} (EqPap={s['eq_paper_pr_auc_mean']:.4f}) | "
                f"TNR@val98={s['tnr_at_val98_mean']*100:5.1f}%+/-{s['tnr_at_val98_std']*100:4.1f}% (R={s['rec_at_val98_mean']*100:5.1f}%)"
            )
    out["summary"] = summary
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved nested CV report -> {OUT_JSON}")


if __name__ == "__main__":
    main()
