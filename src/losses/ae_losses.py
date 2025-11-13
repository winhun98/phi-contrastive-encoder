# src/losses/ae_losses.py
# Autoencoder loss package for displacement-field reconstruction.
# Combines: reconstruction, smoothness, Jacobian lower-bound, and optional div/curl matching.
# All operators assume 1mm isotropic spacing and use central differences from geom_ops.

from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.losses.geom_ops import (
    grad_central_3d,
    grad_frobenius_sq,
    divergence,
    curl,
    jacobian_log_det,
)

__all__ = ["AELossConfig", "AELoss", "recon_l2"]


# ------------------------- config -------------------------

@dataclass
class AELossConfig:
    # weights
    w_recon: float = 1.0
    w_smooth: float = 1e-2
    w_jac_lower: float = 1e-3
    w_div: float = 5e-4         # optional
    w_curl: float = 5e-4        # optional

    # jacobian lower-bound hinge: penalize log|J| < tau
    jacobian_tau: float = -1.0

    # reconstruction options
    recon_mode: str = "l2"      # {"l2","l1","charbonnier"}
    charbonnier_eps: float = 1e-3

    # optional masking (e.g., MAE에서 마스크 영역 가중)
    use_roi_weights: bool = False  # True이면 roi_weights가 주어졌을 때 사용
    # roi_weights: Dict[int, float]는 외부에서 전달

    # numerical
    eps: float = 1e-6


# ------------------------- basic losses -------------------------

def recon_l2(y_hat: torch.Tensor, y: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """
    L2 reconstruction on vector field (B,3,D,H,W).
    mask: (B,1,D,H,W) or (B,1,...) broadcastable weights; if None -> uniform.
    """
    diff = (y_hat - y)
    if mask is not None:
        return (diff * diff * mask).mean()
    return (diff * diff).mean()


def recon_l1(y_hat: torch.Tensor, y: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    diff = (y_hat - y).abs()
    if mask is not None:
        return (diff * mask).mean()
    return diff.mean()


def recon_charbonnier(y_hat: torch.Tensor, y: torch.Tensor, eps: float, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    diff2 = (y_hat - y).pow(2)
    if mask is not None:
        return torch.sqrt(diff2 + eps * eps) .mul(mask).mean()
    return torch.sqrt(diff2 + eps * eps).mean()


def smoothness_l2(disp_hat: torch.Tensor) -> torch.Tensor:
    """
    ∥∇D̂∥_F^2 averaged.
    """
    return grad_frobenius_sq(disp_hat).mean()


def jacobian_lower_hinge(disp_hat: torch.Tensor, tau: float, eps: float) -> torch.Tensor:
    """
    mean( ReLU( tau - log|J(D̂)| ) )
    Note: Safe computation with NaN handling.
    """
    logJ = jacobian_log_det(disp_hat, eps=eps)
    # Safety: replace any remaining NaN/Inf with safe values
    logJ = torch.nan_to_num(logJ, nan=0.0, posinf=20.0, neginf=-20.0)
    hinge = F.relu(tau - logJ)
    return hinge.mean()


def div_match_l1(disp_hat: torch.Tensor, disp_gt: torch.Tensor) -> torch.Tensor:
    return (divergence(disp_hat) - divergence(disp_gt)).abs().mean()


def curl_match_l1(disp_hat: torch.Tensor, disp_gt: torch.Tensor) -> torch.Tensor:
    return (curl(disp_hat) - curl(disp_gt)).abs().mean()


# ------------------------- ROI-weighted wrapper -------------------------

def apply_roi_weights(base_loss_map: torch.Tensor, labels: torch.Tensor, weights: Dict[int, float]) -> torch.Tensor:
    """
    base_loss_map: (B,1,D,H,W) or (B,*,D,H,W) reduced to single channel via mean over features beforehand.
    labels:       (B or 1, D,H,W) int labels aligned to template space.
    weights:      {label_id: weight}
    Returns scalar: weighted mean.
    """
    assert labels.dim() == 4, "labels must be (B_or_1, D,H,W)"
    if labels.size(0) == 1 and base_loss_map.size(0) > 1:
        labels = labels.expand(base_loss_map.size(0), *labels.shape[1:])
    # ensure single-channel map
    if base_loss_map.dim() == 5 and base_loss_map.size(1) > 1:
        base_loss_map = base_loss_map.mean(dim=1, keepdim=True)
    total = 0.0
    denom = 0.0
    for lab, w in weights.items():
        mask = (labels == lab).float().unsqueeze(1)  # (B,1,D,H,W)
        if mask.sum() > 0:
            total = total + (base_loss_map * mask).sum() * w
            denom = denom + mask.sum() * w
    if denom == 0:
        return base_loss_map.mean()
    return total / denom


# ------------------------- loss aggregator -------------------------

class AELoss(nn.Module):
    """
    Combines reconstruction + smoothness + jacobian lower + optional div/curl matching.
    Supports:
      - optional pixelwise mask (e.g., MAE 마스크 가중)
      - optional ROI weights on reconstruction term
    """

    def __init__(self, cfg: AELossConfig = AELossConfig()):
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        y_hat: torch.Tensor,                 # (B,3,D,H,W)
        y: torch.Tensor,                     # (B,3,D,H,W) voxel-unit target
        *,
        recon_mask: Optional[torch.Tensor] = None,     # (B,1,D,H,W) weights (e.g., MAE masked area x2)
        roi_labels: Optional[torch.Tensor] = None,     # (B or 1, D,H,W) int labels (if use_roi_weights=True)
        roi_weights: Optional[Dict[int, float]] = None,
    ) -> Dict[str, torch.Tensor]:
        c = self.cfg
        losses: Dict[str, torch.Tensor] = {}

        # Safety check: if inputs contain NaN/Inf, return safe dummy losses
        if not torch.isfinite(y_hat).all() or not torch.isfinite(y).all():
            device = y_hat.device
            dummy = torch.tensor(float('nan'), device=device)
            return {
                "recon": dummy, "smooth": dummy, "jac_lower": dummy,
                "div_match": dummy, "curl_match": dummy, "total": dummy
            }

        # 1) reconstruction
        if c.recon_mode == "l2":
            L_rec_map = (y_hat - y).pow(2).mean(dim=1, keepdim=True)  # (B,1,D,H,W)
            if recon_mask is not None:
                L_rec_map = L_rec_map * recon_mask
            if c.use_roi_weights and (roi_labels is not None) and (roi_weights is not None):
                L_rec = apply_roi_weights(L_rec_map, roi_labels, roi_weights)
            else:
                L_rec = L_rec_map.mean()
        elif c.recon_mode == "l1":
            if recon_mask is not None:
                L_rec = recon_l1(y_hat, y, recon_mask)
            else:
                L_rec = recon_l1(y_hat, y)
        elif c.recon_mode == "charbonnier":
            if recon_mask is not None:
                L_rec = recon_charbonnier(y_hat, y, c.charbonnier_eps, recon_mask)
            else:
                L_rec = recon_charbonnier(y_hat, y, c.charbonnier_eps)
        else:
            raise ValueError(f"Unknown recon_mode: {c.recon_mode}")
        
        # Safety clamp on reconstruction loss
        L_rec = torch.clamp(L_rec, min=0.0, max=1e6)
        losses["recon"] = L_rec * c.w_recon

        # 2) smoothness
        L_sm = smoothness_l2(y_hat)
        L_sm = torch.clamp(L_sm, min=0.0, max=1e6)
        losses["smooth"] = L_sm * c.w_smooth

        # 3) jacobian lower-bound
        L_jac = jacobian_lower_hinge(y_hat, c.jacobian_tau, c.eps)
        L_jac = torch.clamp(L_jac, min=0.0, max=1e6)
        losses["jac_lower"] = L_jac * c.w_jac_lower

        # 4) optional div/curl matching
        if c.w_div > 0:
            L_div = div_match_l1(y_hat, y)
            L_div = torch.clamp(L_div, min=0.0, max=1e6)
            losses["div_match"] = L_div * c.w_div
        if c.w_curl > 0:
            L_curl = curl_match_l1(y_hat, y)
            L_curl = torch.clamp(L_curl, min=0.0, max=1e6)
            losses["curl_match"] = L_curl * c.w_curl

        # total with final NaN check
        total = sum(losses.values())
        if not torch.isfinite(total):
            # Last resort: return NaN to signal upstream
            total = torch.tensor(float('nan'), device=y_hat.device)
        losses["total"] = total
        return losses

    def config_dict(self) -> Dict:
        return asdict(self.cfg)
