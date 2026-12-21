from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def sigreg_loss(
    embeddings: torch.Tensor,
    num_slices: int = 128,
    num_points: int = 17,
) -> torch.Tensor:
    """
    Exact Sketched Isotropic Gaussian Regularization (SIGReg) in pure PyTorch.
    Tests raw (un-normalized, un-centered) projections directly against N(0, 1)
    so both zero-mean and unit isotropic covariance are enforced.
    """
    n, d = embeddings.shape
    if n < 4 or d == 0:
        return embeddings.new_zeros(())

    proj_dirs = torch.randn(d, num_slices, device=embeddings.device, dtype=embeddings.dtype)
    proj_dirs = proj_dirs / (proj_dirs.norm(p=2, dim=0, keepdim=True) + 1e-8)

    projections = embeddings @ proj_dirs  # [N, K]
    t = torch.linspace(-5.0, 5.0, num_points, device=embeddings.device, dtype=embeddings.dtype)
    cf_gauss = torch.exp(-0.5 * (t**2))  # [T]

    args = projections.unsqueeze(-1) * t.view(1, 1, -1)  # [N, K, T]
    ecf_real = torch.cos(args).mean(dim=0)
    ecf_imag = torch.sin(args).mean(dim=0)

    diff_sq = (ecf_real - cf_gauss.unsqueeze(0)) ** 2 + (ecf_imag ** 2)
    weighted_err = diff_sq * cf_gauss.unsqueeze(0)
    return torch.trapezoid(weighted_err, t, dim=-1).mean()


class CropVisionEncoder(nn.Module):
    """Lightweight visual stem supporting [M, C, H, W] and [B, N, C, H, W] crop tensors."""

    def __init__(self, out_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(64, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, crops: torch.Tensor) -> torch.Tensor:
        if crops.ndim == 4:
            return self.net(crops)
        if crops.ndim == 5:
            b, n, c, h, w = crops.shape
            feats = self.net(crops.reshape(b * n, c, h, w))
            return feats.reshape(b, n, -1)
        raise ValueError(f"Expected 4D or 5D crops tensor, got shape {tuple(crops.shape)}")


class LayoutGraphPruner(nn.Module):
    """
    Page-level spatial graph Transformer with native Masked Page-Graph LeJEPA + SIGReg pretraining.
    - Downstream heads:
        1. keep_head: KEEP vs REMOVE per block
        2. edge_head: SAME_QUESTION grouping between consecutive blocks
    - Self-supervised pretraining (page_lejepa_loss):
        Masks 40% of valid blocks on a page (retaining only 2D bbox geometry) and predicts
        each masked block's pure visual latent z_vis from page context, with SIGReg on z_vis & z_ctx.
    """

    def __init__(
        self,
        geom_dim: int = 28,
        vis_dim: int = 64,
        hidden_dim: int = 128,
        jepa_dim: int = 64,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.15,
        vision_only: bool = False,
        num_slices: int = 128,
    ) -> None:
        super().__init__()
        self.geom_dim = geom_dim
        self.vis_dim = vis_dim
        self.hidden_dim = hidden_dim
        self.vision_only = vision_only
        self.num_slices = num_slices

        self.vision = CropVisionEncoder(out_dim=vis_dim)
        # vision_only uses strictly 12 pure 2D geometry features: [:8] bbox + [-4:] neighbor dy/dx
        geom_in = 12 if vision_only else geom_dim
        geom_out = 24 if vision_only else (hidden_dim // 2)

        self.geom_proj = nn.Sequential(
            nn.Linear(geom_in, geom_out),
            nn.LayerNorm(geom_out),
            nn.GELU(),
        )
        self.node_in = nn.Sequential(
            nn.Linear(vis_dim + geom_out, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.page_graph = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            enable_nested_tensor=False,
        )

        # Supervised downstream heads
        self.keep_head = nn.Linear(hidden_dim, 1)
        self.edge_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + 4, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Masked Page-Graph LeJEPA pretraining modules (unused at downstream inference)
        self.mask_vis_token = nn.Parameter(torch.randn(1, 1, vis_dim) * 0.02)
        self.jepa_vis_proj = nn.Linear(vis_dim, jepa_dim)
        self.jepa_ctx_proj = nn.Linear(hidden_dim, jepa_dim)
        self.jepa_predictor = nn.Sequential(
            nn.Linear(jepa_dim, jepa_dim * 2),
            nn.GELU(),
            nn.Linear(jepa_dim * 2, jepa_dim),
        )

        # Mask covering content/OCR features [8 : geom_dim-4] so masked blocks keep only 2D geometry
        content_mask = torch.zeros(geom_dim, dtype=torch.bool)
        if geom_dim > 12:
            content_mask[8 : geom_dim - 4] = True
        self.register_buffer("_content_feat_mask", content_mask)

    def _select_geom(
        self,
        geom: torch.Tensor,
        block_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.vision_only:
            return torch.cat([geom[:, :, :8], geom[:, :, -4:]], dim=-1)
        if block_mask is None:
            return geom
        zero_mask = block_mask.unsqueeze(-1) & self._content_feat_mask.view(1, 1, -1)
        return geom.masked_fill(zero_mask, 0.0)

    def encode_nodes(
        self,
        geom: torch.Tensor,
        crops: torch.Tensor,
        pad_mask: torch.Tensor,
        block_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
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

    def page_lejepa_loss(
        self,
        geom: torch.Tensor,
        crops: torch.Tensor,
        pad_mask: torch.Tensor,
        mask_ratio: float = 0.40,
        lamb: float = 0.50,
        sigreg_scale: float = 10.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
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
            zero = geom.new_zeros(())
            return zero, {"pred_loss": 0.0, "sigreg_loss": 0.0, "z_vis_std": 0.0, "z_ctx_std": 0.0}

        # Target latent: purely from unmasked visual crops (impossible to cheat via bbox)
        v_tgt = self.vision(crops)
        z_vis = self.jepa_vis_proj(v_tgt)  # [B, N, jepa_dim]

        # Context view: mild contrast/noise jitter on unmasked blocks, full visual+text mask on masked blocks
        scale = 0.88 + 0.24 * torch.rand((crops.size(0), crops.size(1), 1, 1, 1), device=crops.device)
        crops_ctx = (crops * scale + 0.02 * torch.randn_like(crops)).clamp(0.0, 1.0)
        h_ctx = self.encode_nodes(geom, crops_ctx, pad_mask, block_mask=block_mask)
        z_ctx = self.jepa_ctx_proj(h_ctx)  # [B, N, jepa_dim]

        pred_vis = self.jepa_predictor(z_ctx[block_mask])
        pred_loss = F.mse_loss(pred_vis, z_vis[block_mask])

        z_vis_valid = z_vis[valid]
        z_ctx_valid = z_ctx[valid]
        reg_raw = 0.5 * (
            sigreg_loss(z_vis_valid, num_slices=self.num_slices)
            + sigreg_loss(z_ctx_valid, num_slices=self.num_slices)
        )
        reg_scaled = sigreg_scale * reg_raw
        total = (1.0 - lamb) * pred_loss + lamb * reg_scaled

        return total, {
            "pred_loss": float(pred_loss.item()),
            "sigreg_loss": float(reg_raw.item()),
            "z_vis_std": float(z_vis_valid.std().item()),
            "z_ctx_std": float(z_ctx_valid.std().item()),
        }

    def forward(
        self,
        geom: torch.Tensor,
        crops: torch.Tensor,
        pad_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encode_nodes(geom, crops, pad_mask, block_mask=None)
        keep_logits = self.keep_head(h).squeeze(-1)

        if h.size(1) > 1:
            pair_geom = geom[:, 1:, :4] - geom[:, :-1, :4]
            pair_in = torch.cat([h[:, :-1, :], h[:, 1:, :], pair_geom], dim=-1)
            edge_logits = self.edge_head(pair_in).squeeze(-1)
        else:
            edge_logits = torch.zeros((h.size(0), 0), device=h.device, dtype=h.dtype)

        return keep_logits, edge_logits
