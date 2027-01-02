"""Ablation B: Leak-Free CNN (Mask-Before-CNN + GroupNorm) & Exact N-Scaled Epps-Pulley SIGReg on HiLEx.

Strictly non-destructive: zero edits to src/stem_pipeline/neural/layout_pruner.py, existing checkpoints,
or hilex_transfer_results.json. Uses cached data/hilex_cache/{train,val,test}.pt directly.
"""

from __future__ import annotations

import json
import math
import pathlib
import random
import sys
import time
from typing import Any

import numpy as np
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

CACHE_DIR = REPO_ROOT / "data" / "hilex_cache"
OUT_JSON = REPO_ROOT / "data" / "neural_layout" / "hilex_gn_exact_sigreg_ablation.json"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def replace_bn_with_gn(module: nn.Module, max_groups: int = 8) -> nn.Module:
    """Recursively replace every BatchNorm2d/BatchNorm1d with GroupNorm (zero cross-sample leakage)."""
    for name, child in list(module.named_children()):
        if isinstance(child, (nn.BatchNorm2d, nn.BatchNorm1d)):
            c = child.num_features
            g = min(max_groups, c)
            while c % g != 0 and g > 1:
                g -= 1
            setattr(module, name, nn.GroupNorm(num_groups=g, num_channels=c))
        else:
            replace_bn_with_gn(child, max_groups=max_groups)
    return module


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


class AblationLayoutGraphPruner(LayoutGraphPruner):
    """Subclass adding (1) optional GroupNorm + mask-before-CNN, and (2) optional exact N-scaled Epps-Pulley."""

    def __init__(
        self,
        use_gn_mask_before_cnn: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.use_gn_mask_before_cnn = use_gn_mask_before_cnn
        if use_gn_mask_before_cnn:
            replace_bn_with_gn(self.vision, max_groups=8)

    def encode_nodes(
        self,
        geom: torch.Tensor,
        crops: torch.Tensor,
        pad_mask: torch.Tensor,
        block_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.use_gn_mask_before_cnn and block_mask is not None:
            # Zero-mask raw pixel crops BEFORE passing through GroupNorm CNN encoder
            crops_in = crops.masked_fill(block_mask.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1), 0.0)
            v_emb = self.vision(crops_in)
            v_emb = torch.where(
                block_mask.unsqueeze(-1),
                self.mask_vis_token.expand_as(v_emb),
                v_emb,
            )
        else:
            v_emb = self.vision(crops)
            if block_mask is not None:
                v_emb = torch.where(
                    block_mask.unsqueeze(-1),
                    self.mask_vis_token.expand_as(v_emb),
                    v_emb,
                )
        g_in = self._select_geom(geom, block_mask=block_mask)
        g_emb = self.geom_proj(g_in)
        h = self.node_in(torch.cat([v_emb, g_emb], dim=-1))
        return self.page_graph(h, src_key_padding_mask=pad_mask)


def sqrtd_sigreg_raw(z: torch.Tensor, num_slices: int = 128, num_points: int = 17) -> torch.Tensor:
    z_scaled = F.normalize(z, p=2, dim=-1) * math.sqrt(z.shape[-1])
    return lp_mod.sigreg_loss(z_scaled, num_slices=num_slices, num_points=num_points)


@torch.no_grad()
def measure_proj_health(model: LayoutGraphPruner, loader: DataLoader) -> dict[str, Any]:
    """Exact same Layer-Matched eRank & dead_lt_005 formula as run_cbse_nested_cv.py."""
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

    return {
        "encoder_h": _stats(np.concatenate(H_list, axis=0)),
        "sigreg_z_ctx": _stats(np.concatenate(Z_list, axis=0)),
    }


def pretrain_ablation_variant(
    variant: str,
    use_gn_mask_before_cnn: bool,
    exact_n_epps: bool,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 20,
    seed: int = 42,
    mask_ratio: float = 0.40,
    lamb: float = 0.50,
) -> tuple[pathlib.Path, dict[str, Any], dict[str, Any]]:
    out_ckpt = CACHE_DIR / f"pre_{variant}_s{seed}.pt"
    set_seed(seed)
    model = AblationLayoutGraphPruner(
        use_gn_mask_before_cnn=use_gn_mask_before_cnn,
        geom_dim=28,
        vision_only=True,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    t0 = time.time()
    print(f"Pretraining [{variant}] (GN+mask_before_cnn={use_gn_mask_before_cnn}, exact_N={exact_n_epps}, lamb={lamb}, {epochs} ep)...", flush=True)
    ep_logs = []
    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = tot_pred = tot_reg_raw = tot_reg_scaled = tot_n = 0.0
        steps = 0
        for batch in train_loader:
            geom, crops, pad_mask = batch["geom"], batch["crops"], batch["pad_mask"]
            valid = ~pad_mask
            block_mask = torch.zeros_like(valid)
            for i in range(valid.size(0)):
                valid_idx = torch.where(valid[i])[0]
                if valid_idx.numel() < 3:
                    continue
                k = max(1, min(valid_idx.numel() - 1, int(round(valid_idx.numel() * mask_ratio))))
                perm = valid_idx[torch.randperm(valid_idx.numel(), device=valid.device)[:k]]
                block_mask[i, perm] = True
            if not block_mask.any():
                continue

            # Target latent: purely from unmasked visual crops (computed independently per sample under GroupNorm)
            v_tgt = model.vision(crops)
            z_vis = model.jepa_vis_proj(v_tgt)

            # Context view: mild contrast/noise jitter on unmasked blocks
            scale = 0.88 + 0.24 * torch.rand((crops.size(0), crops.size(1), 1, 1, 1), device=crops.device)
            crops_ctx = (crops * scale + 0.02 * torch.randn_like(crops)).clamp(0.0, 1.0)
            h_ctx = model.encode_nodes(geom, crops_ctx, pad_mask, block_mask=block_mask)
            z_ctx = model.jepa_ctx_proj(h_ctx)

            pred_vis = model.jepa_predictor(z_ctx[block_mask])
            pred_loss = F.mse_loss(pred_vis, z_vis[block_mask])

            z_vis_valid = z_vis[valid]
            z_ctx_valid = z_ctx[valid]
            n_valid = float(z_vis_valid.shape[0])

            reg_raw = 0.5 * (
                sqrtd_sigreg_raw(z_vis_valid, num_slices=model.num_slices)
                + sqrtd_sigreg_raw(z_ctx_valid, num_slices=model.num_slices)
            )
            sigreg_scale = n_valid if exact_n_epps else 10.0
            reg_scaled = sigreg_scale * reg_raw
            loss = (1.0 - lamb) * pred_loss + lamb * reg_scaled

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            tot_loss += float(loss.item())
            tot_pred += float(pred_loss.item())
            tot_reg_raw += float(reg_raw.item())
            tot_reg_scaled += float(reg_scaled.item())
            tot_n += n_valid
            steps += 1
        sched.step()
        if ep in (1, 10, epochs):
            rec = {
                "epoch": ep,
                "loss": round(tot_loss / max(1, steps), 4),
                "pred_loss": round(tot_pred / max(1, steps), 4),
                "sigreg_raw": round(tot_reg_raw / max(1, steps), 5),
                "sigreg_scaled": round(tot_reg_scaled / max(1, steps), 4),
                "mean_N_valid": round(tot_n / max(1, steps), 1),
            }
            ep_logs.append(rec)
            print(
                f"  [{variant}] Ep {ep:02d}/{epochs} | loss={rec['loss']:.4f} "
                f"(pred={rec['pred_loss']:.4f}, reg_raw={rec['sigreg_raw']:.5f}, "
                f"reg_scaled={rec['sigreg_scaled']:.4f}, mean_N={rec['mean_N_valid']:.1f})",
                flush=True,
            )

    torch.save(model.state_dict(), str(out_ckpt))
    health = measure_proj_health(model, val_loader)
    pre_meta = {
        "ckpt": out_ckpt.name,
        "use_gn_mask_before_cnn": use_gn_mask_before_cnn,
        "exact_n_epps_pulley": exact_n_epps,
        "sigreg_scale_mode": "exact_N (N_valid per batch)" if exact_n_epps else "fixed_10x",
        "lamb": lamb,
        "mask_ratio": mask_ratio,
        "pretrain_epochs": epochs,
        "pretrain_seed": seed,
        "pretrain_elapsed_s": round(time.time() - t0, 1),
        "epoch_logs": ep_logs,
    }
    print(
        f"  [{variant}] HEALTH: enc_h eRank={health['encoder_h']['erank']}/128 (dead={health['encoder_h']['dead_lt_005']}), "
        f"z_ctx eRank={health['sigreg_z_ctx']['erank']}/64 (dead={health['sigreg_z_ctx']['dead_lt_005']})",
        flush=True,
    )
    return out_ckpt, health, pre_meta


class MultiClassAblationModel(nn.Module):
    def __init__(self, num_classes: int, use_gn_mask_before_cnn: bool) -> None:
        super().__init__()
        self.backbone = AblationLayoutGraphPruner(
            use_gn_mask_before_cnn=use_gn_mask_before_cnn,
            geom_dim=28,
            vision_only=True,
        )
        self.cls_head = nn.Linear(128, num_classes)
        self.keep_head = nn.Linear(128, 1)

    def forward(self, geom: torch.Tensor, crops: torch.Tensor, pad_mask: torch.Tensor):
        h = self.backbone.encode_nodes(geom, crops, pad_mask)
        if isinstance(h, tuple):
            h = h[0]
        return self.cls_head(h), self.keep_head(h).squeeze(-1)


@torch.no_grad()
def evaluate_split(model: MultiClassAblationModel, loader: DataLoader, calibrated_tau: float | None = None) -> dict[str, Any]:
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


def train_downstream(
    pre_ckpt: pathlib.Path,
    use_gn_mask_before_cnn: bool,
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

    model = MultiClassAblationModel(num_classes, use_gn_mask_before_cnn=use_gn_mask_before_cnn)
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
    t0 = time.time()
    meta = json.loads((CACHE_DIR / "meta.json").read_text(encoding="utf-8"))
    num_classes = int(meta["num_classes"])
    seeds = [42, 43, 44]

    train_ds = CachedPageDataset(CACHE_DIR / "train.pt")
    val_ds = CachedPageDataset(CACHE_DIR / "val.pt")
    test_ds = CachedPageDataset(CACHE_DIR / "test.pt")

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, collate_fn=collate_pub, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, collate_fn=collate_pub, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, collate_fn=collate_pub, num_workers=0)

    specs = [
        ("gn_mask_before_cnn_sqrtd", True, False),
        ("exact_n_epps_pulley_sqrtd", False, True),
    ]
    regimes = [
        ("5pct_probe", 0.05, True),
        ("5pct_ft", 0.05, False),
        ("100pct_ft", 1.00, False),
    ]

    out: dict[str, Any] = {
        "dataset": "hilex",
        "splits": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "num_classes": num_classes,
        "seeds": seeds,
        "pretrain_meta": {},
        "health_on_val": {},
        "results": {r[0]: {} for r in regimes},
    }

    for vname, use_gn, exact_n in specs:
        ckpt, health, pmeta = pretrain_ablation_variant(
            variant=vname,
            use_gn_mask_before_cnn=use_gn,
            exact_n_epps=exact_n,
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=20,
            seed=42,
            mask_ratio=0.40,
            lamb=0.50,
        )
        out["pretrain_meta"][vname] = pmeta
        out["health_on_val"][vname] = health
        OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

        for rname, frac, probe in regimes:
            runs = [
                train_downstream(ckpt, use_gn, train_ds, val_loader, test_loader, num_classes, frac, probe, s, epochs=20)
                for s in seeds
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
            out["results"][rname][vname] = agg
            print(
                f"  [{rname:<10}] {vname:<28} | 6-cls MacroF1={agg['macro_f1_mean']:.4f}+/-{agg['macro_f1_std']:.4f} | "
                f"KEEP PR-AUC={agg['pr_auc_mean']:.4f}+/-{agg['pr_auc_std']:.4f} | "
                f"R={agg['test_recall_at_val98']*100:5.1f}% TNR={agg['test_tnr_at_val98']*100:5.1f}%",
                flush=True,
            )
            OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Reference baseline health (val) for context? Load existing pre_page_lejepa_sqrtd_sigreg_s42.pt read-only
    ref_ckpt = CACHE_DIR / "pre_page_lejepa_sqrtd_sigreg_s42.pt"
    if ref_ckpt.exists():
        ref_m = LayoutGraphPruner(geom_dim=28, vision_only=True)
        ref_m.load_state_dict(torch.load(str(ref_ckpt), map_location="cpu"), strict=False)
        out["health_on_val"]["page_lejepa_sqrtd_sigreg_ref"] = measure_proj_health(ref_m, val_loader)

    out["elapsed_s"] = round(time.time() - t0, 1)
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved -> {OUT_JSON} ({out['elapsed_s']:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
