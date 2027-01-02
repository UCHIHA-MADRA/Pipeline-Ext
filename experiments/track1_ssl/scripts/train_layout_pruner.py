from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
from sklearn.metrics import f1_score, precision_score, recall_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset

SRC_ROOT = pathlib.Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from stem_pipeline.neural.layout_pruner import LayoutGraphPruner


class PageGraphDataset(Dataset):
    def __init__(self, jsonl_path: pathlib.Path, crops_dir: pathlib.Path) -> None:
        self.records = [
            json.loads(line)
            for line in jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.crops_dir = crops_dir

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        blocks = rec["blocks"]
        geom = torch.tensor([b["geom_features"] for b in blocks], dtype=torch.float32)
        labels = torch.tensor([b["label"] for b in blocks], dtype=torch.float32)
        edges = torch.tensor(rec["same_q_edges"], dtype=torch.float32)

        crop_tensors = []
        for b in blocks:
            img = Image.open(self.crops_dir / b["crop_file"]).convert("L")
            arr = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).unsqueeze(0)
            crop_tensors.append(arr)
        crops = torch.stack(crop_tensors, dim=0)
        return {"geom": geom, "crops": crops, "labels": labels, "edges": edges}


def collate_pages(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    max_n = max(item["geom"].size(0) for item in batch)
    bsz = len(batch)
    geom_dim = batch[0]["geom"].size(1)

    geom = torch.zeros((bsz, max_n, geom_dim), dtype=torch.float32)
    crops = torch.ones((bsz, max_n, 1, 96, 96), dtype=torch.float32)
    labels = torch.zeros((bsz, max_n), dtype=torch.float32)
    edges = torch.zeros((bsz, max(0, max_n - 1)), dtype=torch.float32)
    pad_mask = torch.ones((bsz, max_n), dtype=torch.bool)
    edge_mask = torch.zeros((bsz, max(0, max_n - 1)), dtype=torch.bool)

    for i, item in enumerate(batch):
        n = item["geom"].size(0)
        geom[i, :n] = item["geom"]
        crops[i, :n] = item["crops"]
        labels[i, :n] = item["labels"]
        pad_mask[i, :n] = False
        if n > 1:
            edges[i, : n - 1] = item["edges"]
            edge_mask[i, : n - 1] = True

    return {
        "geom": geom,
        "crops": crops,
        "labels": labels,
        "edges": edges,
        "pad_mask": pad_mask,
        "edge_mask": edge_mask,
    }


@torch.no_grad()
def evaluate(model: LayoutGraphPruner, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    y_true, y_pred = [], []
    e_true, e_pred = [], []
    t0 = time.perf_counter()
    n_pages = 0

    for batch in loader:
        geom = batch["geom"].to(device)
        crops = batch["crops"].to(device)
        pad_mask = batch["pad_mask"].to(device)
        keep_logits, edge_logits = model(geom, crops, pad_mask)

        valid_nodes = ~pad_mask
        probs = torch.sigmoid(keep_logits[valid_nodes]).cpu().numpy()
        y_pred.extend((probs >= 0.5).astype(int).tolist())
        y_true.extend(batch["labels"][~batch["pad_mask"]].numpy().astype(int).tolist())

        valid_edges = batch["edge_mask"]
        if valid_edges.any():
            e_probs = torch.sigmoid(edge_logits[valid_edges.to(device)]).cpu().numpy()
            e_pred.extend((e_probs >= 0.5).astype(int).tolist())
            e_true.extend(batch["edges"][valid_edges].numpy().astype(int).tolist())

        n_pages += geom.size(0)

    ms_per_page = ((time.perf_counter() - t0) / max(1, n_pages)) * 1000.0
    return {
        "keep_f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "keep_prec": float(precision_score(y_true, y_pred, zero_division=0)),
        "keep_rec": float(recall_score(y_true, y_pred, zero_division=0)),
        "edge_f1": float(f1_score(e_true, e_pred, zero_division=0)) if e_true else 0.0,
        "ms_per_page": ms_per_page,
    }


def run_page_lejepa_pretrain(args: argparse.Namespace, device: torch.device) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    crops_dir = args.data_dir / "crops"
    train_ds = PageGraphDataset(args.data_dir / "train.jsonl", crops_dir)
    geom_dim = train_ds[0]["geom"].size(1)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_pages)

    model = LayoutGraphPruner(geom_dim=geom_dim, vision_only=args.vision_only).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    print(
        f"Pretraining Masked Page-Graph LeJEPA (vision_only={args.vision_only}, "
        f"mask_ratio={args.mask_ratio}, lamb={args.sigreg_lambda}, pages={len(train_ds)}) on {device}..."
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot = pred_tot = reg_tot = vis_std = ctx_std = steps = 0.0
        for batch in loader:
            geom = batch["geom"].to(device)
            crops = batch["crops"].to(device)
            pad_mask = batch["pad_mask"].to(device)

            loss, stats = model.page_lejepa_loss(
                geom,
                crops,
                pad_mask,
                mask_ratio=args.mask_ratio,
                lamb=args.sigreg_lambda,
            )
            if stats["z_vis_std"] == 0.0:
                continue
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            tot += float(loss.item())
            pred_tot += stats["pred_loss"]
            reg_tot += stats["sigreg_loss"]
            vis_std += stats["z_vis_std"]
            ctx_std += stats["z_ctx_std"]
            steps += 1.0

        scheduler.step()
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(
                f"Page-LeJEPA Ep {epoch:02d}/{args.epochs:02d} | loss={tot / max(1.0, steps):.4f} "
                f"(pred={pred_tot / max(1.0, steps):.4f}, sigreg_raw={reg_tot / max(1.0, steps):.4f}) | "
                f"std(vis={vis_std / max(1.0, steps):.3f}, ctx={ctx_std / max(1.0, steps):.3f})",
                flush=True,
            )

    torch.save(model.state_dict(), args.ckpt_out)
    print(f"Saved Masked Page-Graph LeJEPA checkpoint to {args.ckpt_out}")


def run_pruner_train(args: argparse.Namespace, device: torch.device) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    crops_dir = args.data_dir / "crops"
    full_train_ds = PageGraphDataset(args.data_dir / "train.jsonl", crops_dir)
    val_ds = PageGraphDataset(args.data_dir / "val_unseen_layout.jsonl", crops_dir)
    geom_dim = full_train_ds[0]["geom"].size(1)

    if args.train_frac < 1.0:
        n_keep = max(4, int(round(len(full_train_ds) * args.train_frac)))
        idxs = list(range(len(full_train_ds)))
        random.Random(args.seed).shuffle(idxs)
        train_ds: Dataset = Subset(full_train_ds, idxs[:n_keep])
    else:
        train_ds = full_train_ds

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_pages)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_pages)

    model = LayoutGraphPruner(geom_dim=geom_dim, vision_only=args.vision_only).to(device)

    init_tag = "SCRATCH"
    if args.init_page_lejepa is not None and args.init_page_lejepa.exists():
        state = torch.load(args.init_page_lejepa, map_location=device)
        # Load only backbone + page graph weights (keep supervised heads freshly initialized)
        backbone_state = {
            k: v for k, v in state.items()
            if not k.startswith(("keep_head.", "edge_head."))
        }
        missing, unexpected = model.load_state_dict(backbone_state, strict=False)
        init_tag = f"PAGE-LEJEPA({'PROBE' if args.linear_probe else 'FT'})"
        print(
            f"Loaded Masked Page-Graph LeJEPA from {args.init_page_lejepa} "
            f"(loaded={len(backbone_state)} tensors, fresh_heads={len(missing)})"
        )

    if args.linear_probe:
        for name, p in model.named_parameters():
            if not name.startswith(("keep_head.", "edge_head.")):
                p.requires_grad = False

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    bce = nn.BCEWithLogitsLoss(reduction="none")

    best_f1 = 0.0
    best_edge = 0.0
    best_prec = 0.0
    best_rec = 0.0
    last_ms = 0.0
    print(
        f"[{init_tag}] vision_only={args.vision_only} | train_pages={len(train_ds)}/{len(full_train_ds)} "
        f"| val_pages={len(val_ds)} | trainable={sum(p.numel() for p in trainable_params):,}"
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.linear_probe:
            # Keep pretrained BatchNorm stats frozen during linear probing
            model.vision.eval()
        total_loss = 0.0
        for batch in train_loader:
            geom = batch["geom"].to(device)
            crops = batch["crops"].to(device)
            labels = batch["labels"].to(device)
            edges = batch["edges"].to(device)
            pad_mask = batch["pad_mask"].to(device)
            edge_mask = batch["edge_mask"].to(device)

            keep_logits, edge_logits = model(geom, crops, pad_mask)
            valid_nodes = ~pad_mask
            node_loss = bce(keep_logits[valid_nodes], labels[valid_nodes]).mean()

            if edge_mask.any():
                edge_loss = bce(edge_logits[edge_mask], edges[edge_mask]).mean()
                loss = node_loss + 0.6 * edge_loss
            else:
                loss = node_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            total_loss += float(loss.item())

        scheduler.step()
        metrics = evaluate(model, val_loader, device)
        last_ms = metrics["ms_per_page"]
        if metrics["keep_f1"] >= best_f1:
            best_f1 = metrics["keep_f1"]
            best_edge = metrics["edge_f1"]
            best_prec = metrics["keep_prec"]
            best_rec = metrics["keep_rec"]
            torch.save(model.state_dict(), args.ckpt_out)

        if epoch in (1, 5, 10, 15, args.epochs):
            print(
                f"  Ep {epoch:02d}/{args.epochs:02d} | loss={total_loss / max(1, len(train_loader)):.4f} | "
                f"KEEP F1={metrics['keep_f1']:.4f} (P={metrics['keep_prec']:.3f}, R={metrics['keep_rec']:.3f}) | "
                f"Group F1={metrics['edge_f1']:.4f}",
                flush=True,
            )

    print(
        f"RESULT [{init_tag}] frac={args.train_frac:.2f} vis_only={args.vision_only} -> "
        f"Best KEEP F1={best_f1:.4f} (P={best_prec:.3f}, R={best_rec:.3f}) | "
        f"Group F1={best_edge:.4f} | {last_ms:.2f} ms/page | ckpt={args.ckpt_out}\n",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=pathlib.Path, default=pathlib.Path(r"data\neural_layout"))
    parser.add_argument("--mode", choices=["page_lejepa", "pruner"], default="pruner")
    parser.add_argument("--init-page-lejepa", type=pathlib.Path, default=None)
    parser.add_argument("--linear-probe", action="store_true")
    parser.add_argument("--vision-only", action="store_true")
    parser.add_argument("--train-frac", type=float, default=1.0)
    parser.add_argument("--mask-ratio", type=float, default=0.40)
    parser.add_argument("--sigreg-lambda", type=float, default=0.50)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ckpt-out", type=pathlib.Path, default=pathlib.Path(r"data\neural_layout\layout_pruner.pt"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "page_lejepa":
        run_page_lejepa_pretrain(args, device)
    else:
        run_pruner_train(args, device)


if __name__ == "__main__":
    main()
