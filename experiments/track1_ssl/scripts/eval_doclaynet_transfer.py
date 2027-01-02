from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import sys
from typing import Any

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score, recall_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import stem_pipeline.neural.layout_pruner as lp_mod
from stem_pipeline.neural.layout_pruner import LayoutGraphPruner

DOCLAYNET_CHROME_ZERO_IDX = {1, 4, 5}  # Footnote, Page-footer, Page-header
HILEX_CHROME_NAMES = {"instruction", "instructions", "description", "header", "footer"}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_page_tensor(
    img_pil: Image.Image,
    bboxes_xywh: list[list[float]],
    cat_ids: list[int],
    chrome_set: set[int],
) -> dict[str, Any] | None:
    if len(bboxes_xywh) < 3:
        return None
    gray = img_pil.convert("L")
    W, H = gray.size
    if W <= 0 or H <= 0:
        return None

    items = []
    for box, cid in zip(bboxes_xywh, cat_ids):
        if len(box) < 4:
            continue
        x0, y0, bw, bh = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        if bw <= 1.0 or bh <= 1.0:
            continue
        x1, y1 = min(float(W), x0 + bw), min(float(H), y0 + bh)
        x0, y0 = max(0.0, x0), max(0.0, y0)
        if x1 <= x0 + 1.0 or y1 <= y0 + 1.0:
            continue
        items.append((round((y0 / H), 3), x0 / W, x0, y0, x1, y1, int(cid)))
    items.sort(key=lambda t: (t[0], t[1]))
    if len(items) < 3:
        return None
    if len(items) > 48:
        items = items[:48]

    N = len(items)
    geom = np.zeros((N, 28), dtype=np.float32)
    crops = np.zeros((N, 1, 96, 96), dtype=np.uint8)
    cls_y = np.zeros((N,), dtype=np.int64)
    keep_y = np.zeros((N,), dtype=np.int64)

    for i, (_, _, x0, y0, x1, y1, cid) in enumerate(items):
        bw, bh = x1 - x0, y1 - y0
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        geom[i, 0:8] = [x0 / W, y0 / H, x1 / W, y1 / H, bw / W, bh / H, cx / W, cy / H]
        px0, py0 = max(0, int(x0 - 4)), max(0, int(y0 - 4))
        px1, py1 = min(W, int(x1 + 4)), min(H, int(y1 + 4))
        crop = gray.crop((px0, py0, px1, py1)).resize((96, 96), Image.BILINEAR)
        crops[i, 0] = np.asarray(crop, dtype=np.uint8)
        cls_y[i] = cid
        keep_y[i] = 0 if cid in chrome_set else 1

    for i in range(N):
        if i > 0:
            geom[i, 24] = np.clip(geom[i, 1] - geom[i - 1, 3], -1.0, 1.0)
            geom[i, 26] = np.clip(geom[i, 0] - geom[i - 1, 0], -1.0, 1.0)
        if i + 1 < N:
            geom[i, 25] = np.clip(geom[i + 1, 1] - geom[i, 3], -1.0, 1.0)
            geom[i, 27] = np.clip(geom[i + 1, 0] - geom[i, 0], -1.0, 1.0)

    return {
        "geom": torch.from_numpy(geom),
        "crops": torch.from_numpy(crops),
        "cls_y": torch.from_numpy(cls_y),
        "keep_y": torch.from_numpy(keep_y),
    }


def materialize_doclaynet_1k(cache_dir: pathlib.Path, n_train: int = 700, n_val: int = 150, n_test: int = 150) -> tuple[pathlib.Path, int]:
    from datasets import load_dataset

    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "meta.json"
    splits_needed = [("train", n_train), ("val", n_val), ("test", n_test)]
    if meta_path.exists() and all((cache_dir / f"{s}.pt").exists() for s, _ in splits_needed):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return cache_dir, int(meta["num_classes"])

    print(f"Streaming DocLayNet-v1.1 ({n_train}/{n_val}/{n_test}) -> {cache_dir} ...", flush=True)
    for split_name, target_n in splits_needed:
        out_pt = cache_dir / f"{split_name}.pt"
        if out_pt.exists():
            continue
        ds = load_dataset("docling-project/DocLayNet-v1.1", split=split_name, streaming=True)
        pages = []
        for ex in ds:
            img, bboxes, cats = ex.get("image"), ex.get("bboxes"), ex.get("category_id")
            if img is None or not bboxes or not cats:
                continue
            c0 = [int(c) - 1 if int(c) >= 1 else int(c) for c in cats]
            rec = build_page_tensor(img, bboxes, c0, DOCLAYNET_CHROME_ZERO_IDX)
            if rec is not None:
                pages.append(rec)
            if len(pages) >= target_n:
                break
        torch.save(pages, str(out_pt))
        print(f"  Cached {split_name:<5}: {len(pages)} pages -> {out_pt}", flush=True)

    meta_path.write_text(json.dumps({"source": "docling-project/DocLayNet-v1.1", "num_classes": 11}, indent=2), encoding="utf-8")
    return cache_dir, 11


def _parse_coco_json(coco_path: pathlib.Path, img_index: dict[str, pathlib.Path]) -> tuple[list[dict[str, Any]], dict[int, str]]:
    data = json.loads(coco_path.read_text(encoding="utf-8"))
    raw_cats = sorted(data.get("categories", []), key=lambda c: int(c["id"]))
    cat_id_to_idx = {int(c["id"]): idx for idx, c in enumerate(raw_cats)}
    idx_to_name = {idx: str(c.get("name", f"cls_{idx}")) for idx, c in enumerate(raw_cats)}
    chrome_set = {
        idx for idx, name in idx_to_name.items()
        if any(tok in name.lower() for tok in HILEX_CHROME_NAMES)
    }

    anns_by_img: dict[int, list[dict[str, Any]]] = {}
    for ann in data.get("annotations", []):
        anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    pages: list[dict[str, Any]] = []
    for im_meta in data.get("images", []):
        im_id = int(im_meta["id"])
        anns = anns_by_img.get(im_id, [])
        if len(anns) < 3:
            continue
        fname = str(im_meta.get("file_name", ""))
        cand = coco_path.parent / fname
        if not cand.exists():
            cand = img_index.get(pathlib.Path(fname).name)
        if cand is None or not cand.exists():
            continue
        bboxes = [a["bbox"] for a in anns if "bbox" in a and int(a["category_id"]) in cat_id_to_idx]
        cids = [cat_id_to_idx[int(a["category_id"])] for a in anns if "bbox" in a and int(a["category_id"]) in cat_id_to_idx]
        with Image.open(cand) as pil_im:
            rec = build_page_tensor(pil_im, bboxes, cids, chrome_set)
        if rec is not None:
            pages.append(rec)
    return pages, idx_to_name


def materialize_hilex_coco(hilex_dir: pathlib.Path, cache_dir: pathlib.Path) -> tuple[pathlib.Path, int]:
    """Load HiLEx (ICDAR 2025) COCO JSON annotations + images into cached train/val/test .pt tensors."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "meta.json"
    if meta_path.exists() and all((cache_dir / f"{s}.pt").exists() for s in ("train", "val", "test")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return cache_dir, int(meta["num_classes"])

    if not hilex_dir.exists():
        raise SystemExit(
            f"HiLEx directory not found: {hilex_dir}\n"
            f"Clone it first:\n  git clone https://github.com/HiLEx-DLA/HiLEx.git {hilex_dir}"
        )

    # Index all images under hilex_dir by filename for robust path resolution
    img_index: dict[str, pathlib.Path] = {}
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG"):
        for p in hilex_dir.rglob(ext):
            img_index.setdefault(p.name, p)

    coco_jsons = [
        p for p in hilex_dir.rglob("*.json")
        if p.stat().st_size > 10_000 and (
            p.name.endswith(".coco.json")
            or ('"categories"' in p.read_text(encoding="utf-8", errors="ignore")[:50000]
                and '"images"' in p.read_text(encoding="utf-8", errors="ignore")[:50000])
        )
    ]
    if not coco_jsons:
        raise SystemExit(f"No COCO JSON files found under {hilex_dir}. Inspect directory contents or unzip release package.")

    print(f"Found {len(coco_jsons)} HiLEx COCO JSON file(s): {[p.relative_to(hilex_dir).as_posix() for p in coco_jsons]}", flush=True)

    split_files: dict[str, pathlib.Path] = {}
    for p in coco_jsons:
        low = p.as_posix().lower()
        if "train" in low and "train" not in split_files:
            split_files["train"] = p
        elif ("valid" in low or "val" in low) and "val" not in split_files:
            split_files["val"] = p
        elif "test" in low and "test" not in split_files:
            split_files["test"] = p

    idx_to_name: dict[int, str] = {}
    if all(k in split_files for k in ("train", "val", "test")):
        for sp in ("train", "val", "test"):
            pages, names = _parse_coco_json(split_files[sp], img_index)
            idx_to_name = names or idx_to_name
            torch.save(pages, str(cache_dir / f"{sp}.pt"))
            print(f"  Cached HiLEx {sp:<5}: {len(pages)} pages from {split_files[sp].name}", flush=True)
    else:
        # Single combined COCO file -> deterministic 80/10/10 page split (matching HiLEx paper protocol)
        all_pages, idx_to_name = _parse_coco_json(coco_jsons[0], img_index)
        rng = random.Random(42)
        rng.shuffle(all_pages)
        n = len(all_pages)
        n_tr = int(0.80 * n)
        n_va = int(0.10 * n)
        splits = {"train": all_pages[:n_tr], "val": all_pages[n_tr : n_tr + n_va], "test": all_pages[n_tr + n_va :]}
        for sp, pages in splits.items():
            torch.save(pages, str(cache_dir / f"{sp}.pt"))
            print(f"  Cached HiLEx {sp:<5}: {len(pages)} pages (80/10/10 split of {coco_jsons[0].name})", flush=True)

    num_classes = len(idx_to_name)
    meta_path.write_text(
        json.dumps({"source": f"HiLEx ({hilex_dir})", "num_classes": num_classes, "classes": idx_to_name}, indent=2),
        encoding="utf-8",
    )
    print(f"HiLEx classes ({num_classes}): {idx_to_name}", flush=True)
    return cache_dir, num_classes


class CachedPageDataset(Dataset):
    def __init__(self, pt_path: pathlib.Path) -> None:
        self.pages = torch.load(str(pt_path), map_location="cpu")

    def __len__(self) -> int:
        return len(self.pages)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        p = self.pages[idx]
        return {
            "geom": p["geom"].float(),
            "crops": p["crops"].float() / 255.0,
            "cls_y": p["cls_y"].long(),
            "keep_y": p["keep_y"].float(),
        }


def collate_pub(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    B = len(batch)
    N = max(x["geom"].shape[0] for x in batch)
    geom = torch.zeros((B, N, 28), dtype=torch.float32)
    crops = torch.zeros((B, N, 1, 96, 96), dtype=torch.float32)
    cls_y = torch.full((B, N), -100, dtype=torch.long)
    keep_y = torch.zeros((B, N), dtype=torch.float32)
    pad_mask = torch.ones((B, N), dtype=torch.bool)
    for i, x in enumerate(batch):
        n = x["geom"].shape[0]
        geom[i, :n] = x["geom"]
        crops[i, :n] = x["crops"]
        cls_y[i, :n] = x["cls_y"]
        keep_y[i, :n] = x["keep_y"]
        pad_mask[i, :n] = False
    return {"geom": geom, "crops": crops, "cls_y": cls_y, "keep_y": keep_y, "pad_mask": pad_mask}


class MultiClassPageModel(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.backbone = LayoutGraphPruner(geom_dim=28, vision_only=True)
        self.cls_head = nn.Linear(128, num_classes)
        self.keep_head = nn.Linear(128, 1)

    def forward(self, geom: torch.Tensor, crops: torch.Tensor, pad_mask: torch.Tensor):
        h = self.backbone.encode_nodes(geom, crops, pad_mask)
        if isinstance(h, tuple):
            h = h[0]
        return self.cls_head(h), self.keep_head(h).squeeze(-1)


def pretrain_variant(variant: str, cache_dir: pathlib.Path, train_loader: DataLoader, epochs: int = 20, seed: int = 42) -> pathlib.Path | None:
    if variant == "scratch":
        return None
    out_ckpt = cache_dir / f"pre_{variant}_s{seed}.pt"
    if out_ckpt.exists():
        return out_ckpt

    set_seed(seed)
    model = LayoutGraphPruner(geom_dim=28, vision_only=True)
    fixed_pred = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 64))
    params = list(model.parameters()) + (list(fixed_pred.parameters()) if variant == "fixed_pixel_masked" else [])
    opt = torch.optim.AdamW(params, lr=8e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    orig_sigreg = lp_mod.sigreg_loss
    if variant == "page_lejepa_sqrtd_sigreg":
        def _sqrtd_sigreg(z: torch.Tensor, *a: Any, **kw: Any) -> torch.Tensor:
            return orig_sigreg(F.normalize(z, p=2, dim=-1) * math.sqrt(z.shape[-1]), *a, **kw)
        lp_mod.sigreg_loss = _sqrtd_sigreg

    print(f"Pretraining [{variant}] on {len(train_loader.dataset)} pages ({epochs} ep)...", flush=True)
    try:
        for ep in range(1, epochs + 1):
            model.train()
            tot_loss = 0.0
            for batch in train_loader:
                geom, crops, pad_mask = batch["geom"], batch["crops"], batch["pad_mask"]
                if variant == "fixed_pixel_masked":
                    B, N = geom.shape[:2]
                    tgt_pix = F.adaptive_avg_pool2d(crops.view(B * N, 1, 96, 96), (8, 8)).view(B, N, 64)
                    masked_crops = crops.clone()
                    mask_sel = torch.zeros((B, N), dtype=torch.bool)
                    for b in range(B):
                        valid_idx = torch.where(~pad_mask[b])[0]
                        if len(valid_idx) >= 3:
                            k = max(1, min(len(valid_idx) - 1, round(0.40 * len(valid_idx))))
                            chosen = valid_idx[torch.randperm(len(valid_idx))[:k]]
                            mask_sel[b, chosen] = True
                            masked_crops[b, chosen] = 0.0
                    h = model.encode_nodes(geom, masked_crops, pad_mask)
                    if isinstance(h, tuple):
                        h = h[0]
                    pred_pix = fixed_pred(h)
                    loss = F.mse_loss(pred_pix[mask_sel], tgt_pix[mask_sel]) if mask_sel.any() else torch.tensor(0.0)
                else:
                    res = model.page_lejepa_loss(geom, crops, pad_mask, mask_ratio=0.40, lamb=0.50)
                    loss = res[0] if isinstance(res, tuple) else res["loss"]
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                tot_loss += float(loss.item())
            sched.step()
            if ep in (1, 10, epochs):
                print(f"  [{variant}] Ep {ep:02d}/{epochs} | loss={tot_loss/max(1, len(train_loader)):.4f}", flush=True)
    finally:
        lp_mod.sigreg_loss = orig_sigreg

    torch.save(model.state_dict(), str(out_ckpt))
    return out_ckpt


@torch.no_grad()
def evaluate_split(model: MultiClassPageModel, loader: DataLoader, calibrated_tau: float | None = None) -> dict[str, Any]:
    model.eval()
    cy_all, cp_all, ky_all, kp_all = [], [], [], []
    for batch in loader:
        geom, crops, pad_mask = batch["geom"], batch["crops"], batch["pad_mask"]
        cl, kl = model(geom, crops, pad_mask)
        vn = ~pad_mask
        cy_all.append(batch["cls_y"][vn].numpy())
        cp_all.append(cl[vn].argmax(dim=-1).numpy())
        ky_all.append(batch["keep_y"][vn].numpy().astype(np.int32))
        kp_all.append(torch.sigmoid(kl[vn]).numpy())
    cy, cp = np.concatenate(cy_all), np.concatenate(cp_all)
    ky, kp = np.concatenate(ky_all), np.concatenate(kp_all)

    present_classes = sorted(set(int(label) for label in cy.tolist()))
    macro_f1 = float(f1_score(cy, cp, labels=present_classes, average="macro", zero_division=0))
    has_both = (len(np.unique(ky)) == 2)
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


def train_downstream(
    pre_ckpt: pathlib.Path | None,
    train_ds: Dataset,
    val_loader: DataLoader,
    test_loader: DataLoader,
    num_classes: int,
    frac: float,
    linear_probe: bool,
    seed: int,
    epochs: int = 20,
) -> dict[str, Any]:
    set_seed(seed)
    n_sub = max(16, int(round(len(train_ds) * frac)))
    idxs = torch.randperm(len(train_ds))[:n_sub].tolist()
    sub_loader = DataLoader(Subset(train_ds, idxs), batch_size=16, shuffle=True, collate_fn=collate_pub, num_workers=0)

    model = MultiClassPageModel(num_classes)
    if pre_ckpt is not None:
        model.backbone.load_state_dict(torch.load(str(pre_ckpt), map_location="cpu"), strict=False)
    if linear_probe:
        for p in model.backbone.parameters():
            p.requires_grad = False
        lr = 3e-3
    else:
        lr = 1e-3

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_val_score = -1.0
    best_state = None
    best_val_tau = 0.5
    for _ in range(epochs):
        model.train()
        if linear_probe:
            model.backbone.eval()
        for batch in sub_loader:
            geom, crops, pad_mask = batch["geom"], batch["crops"], batch["pad_mask"]
            cl, kl = model(geom, crops, pad_mask)
            vn = ~pad_mask
            loss = F.cross_entropy(cl[vn], batch["cls_y"][vn]) + 0.5 * F.binary_cross_entropy_with_logits(kl[vn], batch["keep_y"][vn])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        # Model & threshold selection STRICTLY on val split
        val_m = evaluate_split(model, val_loader, calibrated_tau=None)
        if val_m["macro_f1"] > best_val_score:
            best_val_score = val_m["macro_f1"]
            best_val_tau = val_m["tau"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    test_m = evaluate_split(model, test_loader, calibrated_tau=best_val_tau)
    return {"val_macro_f1": round(best_val_score, 4), "test": test_m}


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-leakage external validation benchmark (DocLayNet-1K or HiLEx ICDAR 2025).")
    parser.add_argument("--dataset", choices=["doclaynet", "hilex"], default="hilex")
    parser.add_argument("--hilex-dir", type=pathlib.Path, default=REPO_ROOT / "data" / "hilex")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--pre-epochs", type=int, default=20)
    args = parser.parse_args()

    if args.dataset == "hilex":
        cache_dir = REPO_ROOT / "data" / "hilex_cache"
        results_json = REPO_ROOT / "data" / "neural_layout" / "hilex_transfer_results.json"
        cache_dir, num_classes = materialize_hilex_coco(args.hilex_dir, cache_dir)
    else:
        cache_dir = REPO_ROOT / "data" / "doclaynet_1k"
        results_json = REPO_ROOT / "data" / "neural_layout" / "doclaynet_1k_results.json"
        cache_dir, num_classes = materialize_doclaynet_1k(cache_dir, 700, 150, 150)

    train_ds = CachedPageDataset(cache_dir / "train.pt")
    val_ds = CachedPageDataset(cache_dir / "val.pt")
    test_ds = CachedPageDataset(cache_dir / "test.pt")
    print(f"Loaded [{args.dataset.upper()}]: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)} pages | classes={num_classes}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=collate_pub, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, collate_fn=collate_pub, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, collate_fn=collate_pub, num_workers=0)

    variants = ["scratch", "fixed_pixel_masked", "page_lejepa_sqrtd_sigreg", "page_lejepa_raw_sigreg"]
    pre_ckpts = {v: pretrain_variant(v, cache_dir, train_loader, epochs=args.pre_epochs, seed=42) for v in variants}

    regimes = [
        ("5pct_probe", 0.05, True),
        ("5pct_ft",    0.05, False),
        ("15pct_ft",   0.15, False),
        ("100pct_ft",  1.00, False),
    ]

    out: dict[str, Any] = {
        "dataset": args.dataset,
        "splits": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "num_classes": num_classes,
        "seeds": args.seeds,
        "results": {},
    }
    print(f"\n=== [{args.dataset.upper()}] UNTOUCHED TEST RESULTS (VAL-SELECTED CKPT & VAL-CALIBRATED TAU) ===")
    for rname, frac, probe in regimes:
        out["results"][rname] = {}
        for v in variants:
            runs = [
                train_downstream(pre_ckpts[v], train_ds, val_loader, test_loader, num_classes, frac, probe, s)
                for s in args.seeds
            ]
            mf1 = [r["test"]["macro_f1"] for r in runs]
            ap = [r["test"]["keep_pr_auc"] for r in runs]
            rec = [r["test"]["keep_recall"] for r in runs]
            tnr = [r["test"]["noise_tnr"] for r in runs]
            agg = {
                "macro_f1_mean": round(float(np.mean(mf1)), 4),
                "macro_f1_std": round(float(np.std(mf1, ddof=1)) if len(mf1) > 1 else 0.0, 4),
                "pr_auc_mean": round(float(np.mean(ap)), 4),
                "pr_auc_std": round(float(np.std(ap, ddof=1)) if len(ap) > 1 else 0.0, 4),
                "test_recall_at_val98": round(float(np.mean(rec)), 4),
                "test_tnr_at_val98": round(float(np.mean(tnr)), 4),
                "runs": runs,
            }
            out["results"][rname][v] = agg
            print(
                f"  [{rname:<10}] {v:<25} | {num_classes}-cls MacroF1={agg['macro_f1_mean']:.4f}+/-{agg['macro_f1_std']:.4f} | "
                f"KEEP PR-AUC={agg['pr_auc_mean']:.4f} | Test R={agg['test_recall_at_val98']*100:5.1f}% TNR={agg['test_tnr_at_val98']*100:5.1f}%",
                flush=True,
            )
            results_json.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"\nSaved zero-leakage external benchmark -> {results_json}")


if __name__ == "__main__":
    main()
