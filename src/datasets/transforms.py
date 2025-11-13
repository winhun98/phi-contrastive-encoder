# src/datasets/transforms.py
# Preprocessing & feature construction for displacement fields.
# - Input D: voxel-unit backward displacement (B?, 3, D, H, W) with 1mm isotropic spacing.
# - Output: per-sample standardized channels for AE input.
#
# Channels:
#   base  : [ux, uy, uz]  (scaled to relative units by /(W-1, H-1, D-1))
#   extra : magnitude ||D||, log|J|, ||curl D||
#
# Notes:
#   * Standardization is done PER-VOLUME (same stats applied to all its patches).
#   * Derivatives are computed with central differences (geom_ops).
#   * Optionally compute derivatives at half-res to cut cost, then upsample.

from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F

from src.losses.geom_ops import (
    magnitude as vec_mag,
    jacobian_log_det,
    curl_norm,
    gaussian_blur_3d,
)

# ------------------------- helpers -------------------------

def _relative_scale(disp: torch.Tensor) -> torch.Tensor:
    """
    Scale voxel-unit displacement to relative units per axis.
    disp: (C=3, D, H, W) or (B,3,D,H,W)
    returns same shape.
    """
    batched = disp.ndim == 5
    if not batched:
        disp = disp.unsqueeze(0)
    _, _, D, H, W = disp.shape
    # per-axis scaling (x=W, y=H, z=D)
    sx = 1.0 / max(W - 1, 1)
    sy = 1.0 / max(H - 1, 1)
    sz = 1.0 / max(D - 1, 1)
    scale = disp.new_tensor([sx, sy, sz]).view(1, 3, 1, 1, 1)
    out = disp * scale
    return out if batched else out.squeeze(0)


def _zscore(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """
    Channel-wise z-score: x, mean, std shapes (C,...) or (B,C,...).
    """
    return (x - mean.reshape(-1, *([1] * (x.ndim - 1)))) / (std.reshape(-1, *([1] * (x.ndim - 1))) + eps)


def _channelwise_stats(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Mean/std over spatial dims (and batch if given).
    x: (C,D,H,W) or (B,C,D,H,W) -> returns (mean[C], std[C])
    """
    reduce_dims = tuple(range(1, x.ndim))  # all dims except channel
    mean = x.mean(dim=reduce_dims)
    std = x.std(dim=reduce_dims, unbiased=False)
    return mean, std


def _percentile_clip(x: torch.Tensor, low: float, high: float) -> torch.Tensor:
    """
    Per-channel percentile clipping on spatial dims.
    x: (C,D,H,W) or (B,C,D,H,W)
    """
    batched = x.ndim == 5
    if not batched:
        x = x.unsqueeze(0)
    B, C, D, H, W = x.shape
    xv = x.view(B, C, -1)
    lo = torch.quantile(xv, low, dim=-1, interpolation="linear").view(B, C, 1, 1, 1)
    hi = torch.quantile(xv, high, dim=-1, interpolation="linear").view(B, C, 1, 1, 1)
    x = torch.clamp(x, lo, hi)
    return x if batched else x.squeeze(0)


# ------------------------- config -------------------------

@dataclass
class TransformConfig:
    add_magnitude: bool = True
    add_logj: bool = True
    add_curlnorm: bool = True
    gaussian_preblur_sigma: float = 0.0      # e.g., 1.0 to denoise before derivs
    deriv_half_res: bool = False             # compute logJ/curl at half resolution for speed
    clip_low: float = 0.001                  # percentile clip AFTER z-score? -> we clip BEFORE z-score
    clip_high: float = 0.999
    # store stats with or without base channels
    compute_stats_on_all_channels: bool = True


@dataclass
class VolumeStats:
    mean: torch.Tensor   # (C,)
    std: torch.Tensor    # (C,)

    def to(self, device):
        return VolumeStats(self.mean.to(device), self.std.to(device))


# ------------------------- core API -------------------------

def build_channels_full(
    disp_vox: torch.Tensor,
    cfg: TransformConfig,
) -> torch.Tensor:
    assert disp_vox.ndim == 4 and disp_vox.shape[0] == 3, "disp_vox must be (3,D,H,W)"
    device, dtype = disp_vox.device, disp_vox.dtype
    C_list = []

    # base 3 channels: relative-scaled displacement
    rel = _relative_scale(disp_vox)  # (3,D,H,W)
    C_list.append(rel)

    # optional blur BEFORE derivatives
    D_for_deriv = disp_vox.unsqueeze(0)  # (1,3,D,H,W)
    if cfg.gaussian_preblur_sigma and cfg.gaussian_preblur_sigma > 0:
        D_for_deriv = gaussian_blur_3d(D_for_deriv, float(cfg.gaussian_preblur_sigma))

    # (A) magnitude
    if cfg.add_magnitude:
        # vec_mag -> (1,1,D,H,W); keep channel dim (1)
        mag = vec_mag(D_for_deriv).squeeze(0)        # (1,D,H,W)
        C_list.append(mag)                           # append as (1,D,H,W)

    # (B) log|J|, ||curl||
    if cfg.add_logj or cfg.add_curlnorm:
        if cfg.deriv_half_res:
            _, _, D, H, W = D_for_deriv.shape
            hD, hH, hW = max(D // 2, 2), max(H // 2, 2), max(W // 2, 2)
            D_low = F.interpolate(D_for_deriv, size=(hD, hH, hW), mode="trilinear", align_corners=True)
            if cfg.add_logj:
                logJ_low = jacobian_log_det(D_low)                     # (1,1,hD,hH,hW)
                # Safety: clean NaN/Inf before interpolation
                logJ_low = torch.nan_to_num(logJ_low, nan=0.0, posinf=20.0, neginf=-20.0)
                logJ = F.interpolate(logJ_low, size=(D, H, W), mode="trilinear", align_corners=True).squeeze(0)  # (1,D,H,W)
                C_list.append(logJ)
            if cfg.add_curlnorm:
                curl_low = curl_norm(D_low)                             # (1,1,hD,hH,hW)
                # Safety: clamp to reasonable range
                curl_low = torch.clamp(curl_low, min=0.0, max=1e3)
                cn = F.interpolate(curl_low, size=(D, H, W), mode="trilinear", align_corners=True).squeeze(0)     # (1,D,H,W)
                C_list.append(cn)
        else:
            if cfg.add_logj:
                logJ = jacobian_log_det(D_for_deriv).squeeze(0)        # (1,D,H,W)
                # Safety: clean NaN/Inf
                logJ = torch.nan_to_num(logJ, nan=0.0, posinf=20.0, neginf=-20.0)
                C_list.append(logJ)
            if cfg.add_curlnorm:
                cn = curl_norm(D_for_deriv).squeeze(0)                 # (1,D,H,W)
                # Safety: clamp to reasonable range
                cn = torch.clamp(cn, min=0.0, max=1e3)
                C_list.append(cn)

    # concat over channel dim -> (C,D,H,W)
    x = torch.cat(C_list, dim=0)
    return x



def compute_volume_stats(x_full: torch.Tensor, cfg: TransformConfig) -> VolumeStats:
    """
    Compute per-channel mean/std on a FULL volume (after percentile clipping).
    x_full: (C,D,H,W) from build_channels_full
    returns: VolumeStats(mean[C], std[C])
    """
    # Clip BEFORE computing stats (robust to outliers)
    x_clipped = _percentile_clip(x_full, cfg.clip_low, cfg.clip_high)
    mean, std = _channelwise_stats(x_clipped)
    # ensure nonzero std
    std = torch.clamp(std, min=1e-6)
    return VolumeStats(mean=mean.detach(), std=std.detach())


def transform_full_with_stats(x_full: torch.Tensor, stats: VolumeStats) -> torch.Tensor:
    """
    Apply z-score standardization to a FULL volume with provided stats.
    x_full: (C,D,H,W), stats computed by compute_volume_stats on the SAME volume.
    returns: (C,D,H,W) standardized
    """
    mean, std = stats.mean, stats.std
    return _zscore(x_full, mean, std)


def transform_patch_with_stats(
    patch_channels: torch.Tensor,
    stats: VolumeStats,
) -> torch.Tensor:
    """
    Standardize a PATCH by FULL-volume stats.
    patch_channels: (C,p,p,p)
    """
    mean, std = stats.mean, stats.std
    return _zscore(patch_channels, mean, std)


# ------------------------- convenience wrapper class -------------------------

class DisplacementTransform:
    """
    Stateful transformer:
      1) build channels from full displacement (voxel units)
      2) compute per-volume stats (percentile-robust)
      3) standardize full volume and patches consistently
    """

    def __init__(self, cfg: Optional[TransformConfig] = None):
        self.cfg = cfg or TransformConfig()
        self._stats: Optional[VolumeStats] = None
        self._channels_full: Optional[torch.Tensor] = None  # (C,D,H,W)

    def fit(self, disp_vox_full: torch.Tensor) -> VolumeStats:
        """
        Build channels & compute stats from a full volume.
        disp_vox_full: (3,D,H,W) voxel-unit displacement
        """
        x_full = build_channels_full(disp_vox_full, self.cfg)  # (C,D,H,W)
        stats = compute_volume_stats(x_full, self.cfg)
        self._stats = stats.to(disp_vox_full.device)
        self._channels_full = x_full
        return self._stats

    @property
    def stats(self) -> VolumeStats:
        assert self._stats is not None, "call fit() first"
        return self._stats

    @property
    def channels_full(self) -> torch.Tensor:
        assert self._channels_full is not None, "call fit() first"
        return self._channels_full

    def transform_full(self) -> torch.Tensor:
        """
        Return standardized full-volume channels.
        """
        return transform_full_with_stats(self.channels_full, self.stats)

    def transform_patch(self, patch_disp_vox: torch.Tensor) -> torch.Tensor:
        """
        For a patch displacement (voxel units), build channels then standardize with FULL stats.
        patch_disp_vox: (3,p,p,p)
        returns: (C,p,p,p)
        """
        x_patch = build_channels_full(patch_disp_vox, self.cfg)  # uses same procedure as full
        return transform_patch_with_stats(x_patch, self.stats)

    def config_dict(self) -> Dict:
        return asdict(self.cfg)
