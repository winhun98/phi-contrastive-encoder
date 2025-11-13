# src/datasets/sampler.py
# Patch-center sampler for 3D displacement fields (3×175×175×175).
# Supports: Uniform sampling, Energy-weighted sampling, and a configurable mix.
# Energy map can be provided (from cache) or computed on-the-fly (optional).

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, Dict

import torch
import torch.nn.functional as F

from src.losses.geom_ops import (
    gaussian_blur_3d,
    jacobian_log_det,
    grad_frobenius_sq,
    magnitude as vec_mag,
)


@dataclass
class SamplerConfig:
    patch_size: int = 96
    margin: int = 8
    mix_uniform_ratio: float = 0.6           # remainder goes to energy-weighted
    # energy options (used when energy map is not provided)
    energy_weights: Tuple[float, float, float] = (1.0, 0.7, 0.3)  # (|D|, |logJ|, ||∇D||_F)
    energy_preblur_sigma: float = 0.0        # e.g., 1.0 to denoise before derivs
    energy_half_res: bool = True             # compute energy at 1/2 res, then upsample
    # numerical
    eps: float = 1e-6


def _valid_center_bounds(shape: Tuple[int, int, int], patch: int, margin: int) -> Tuple[range, range, range]:
    D, H, W = shape
    r = (patch - 1) // 2
    extra = margin
    z0, z1 = r + extra, D - (r + extra) - 1
    y0, y1 = r + extra, H - (r + extra) - 1
    x0, x1 = r + extra, W - (r + extra) - 1
    if not (z1 > z0 and y1 > y0 and x1 > x0):
        raise ValueError(f"Invalid (patch={patch}, margin={margin}) for volume shape {shape}.")
    return range(z0, z1 + 1), range(y0, y1 + 1), range(x0, x1 + 1)


def _rand_choice_3d(rz: range, ry: range, rx: range, n: int, device) -> torch.Tensor:
    """Uniform random centers; returns (n,3) int tensor (x,y,z)."""
    z = torch.randint(low=rz.start, high=rz.stop, size=(n,), device=device)
    y = torch.randint(low=ry.start, high=ry.stop, size=(n,), device=device)
    x = torch.randint(low=rx.start, high=rx.stop, size=(n,), device=device)
    return torch.stack([x, y, z], dim=1)


def _normalize_prob(p: torch.Tensor, eps: float) -> torch.Tensor:
    p = p - p.min()
    p = p / (p.sum() + eps)
    # fallback to uniform if degenerate
    if torch.isnan(p).any() or (p.sum() <= eps):
        p = torch.ones_like(p) / p.numel()
    return p


def _compute_energy(
    disp_vox: torch.Tensor,   # (3,D,H,W)
    cfg: SamplerConfig,
) -> torch.Tensor:
    """
    Energy map E = a*z(|D|) + b*z(|logJ|) + c*z(||∇D||_F)
    Returns (D,H,W), float32 on same device.
    """
    assert disp_vox.ndim == 4 and disp_vox.shape[0] == 3
    device, dtype = disp_vox.device, disp_vox.dtype
    D, H, W = disp_vox.shape[1:]
    x = disp_vox.unsqueeze(0)  # (1,3,D,H,W)

    if cfg.energy_preblur_sigma and cfg.energy_preblur_sigma > 0:
        x = gaussian_blur_3d(x, float(cfg.energy_preblur_sigma))

    if cfg.energy_half_res:
        hD, hH, hW = max(D // 2, 2), max(H // 2, 2), max(W // 2, 2)
        x_low = F.interpolate(x, size=(hD, hH, hW), mode="trilinear", align_corners=True)
        mag = vec_mag(x_low)                      # (1,1,hD,hH,hW)
        logJ = jacobian_log_det(x_low)            # (1,1,hD,hH,hW)
        gF2 = grad_frobenius_sq(x_low)            # (1,1,hD,hH,hW)
        # upsample to full res
        mag = F.interpolate(mag, size=(D, H, W), mode="trilinear", align_corners=True)
        logJ = F.interpolate(logJ, size=(D, H, W), mode="trilinear", align_corners=True)
        gF2 = F.interpolate(gF2, size=(D, H, W), mode="trilinear", align_corners=True)
    else:
        mag = vec_mag(x)
        logJ = jacobian_log_det(x)
        gF2 = grad_frobenius_sq(x)

    a, b, c = cfg.energy_weights
    # z-score per map (robust-ish)
    def zscore(t):
        m = t.mean()
        s = t.std(unbiased=False).clamp_min(1e-6)
        return (t - m) / s

    E = a * zscore(mag) + b * zscore(logJ.abs()) + c * zscore(gF2.sqrt())
    return E.squeeze(0).squeeze(0).to(dtype)     # (D,H,W)


def _masked_softmax_sampling(E: torch.Tensor, rz: range, ry: range, rx: range, n: int, device, eps: float) -> torch.Tensor:
    """
    Sample centers proportional to energy within valid region only.
    E: (D,H,W)
    Returns (n,3) int tensor (x,y,z)
    """
    # mask to valid bounds
    mask = torch.zeros_like(E, dtype=torch.bool)
    mask[rz.start:rz.stop, ry.start:ry.stop, rx.start:rx.stop] = True
    Em = torch.where(mask, E, torch.as_tensor(float("-inf"), device=E.device, dtype=E.dtype))
    # temperature-less softmax over flattened valid region
    flat = Em.view(-1)
    # replace -inf with min finite to avoid nan in exp
    finite = flat[flat.isfinite()]
    if finite.numel() == 0:
        # fallback to uniform valid
        return _rand_choice_3d(rz, ry, rx, n, device)
    min_f = finite.min()
    flat = torch.where(torch.isfinite(flat), flat, min_f)
    # subtract max for stability
    flat = flat - flat.max()
    p = torch.exp(flat)
    p = _normalize_prob(p, eps)

    idx = torch.multinomial(p, num_samples=n, replacement=True)  # (n,)
    # unravel
    D, H, W = E.shape
    z = idx // (H * W)
    y = (idx % (H * W)) // W
    x = idx % W
    centers = torch.stack([x, y, z], dim=1)
    return centers.to(device)


class PatchCenterSampler:
    """
    Mixed (Uniform + Energy-weighted) patch-center sampler.

    Usage:
      sampler = PatchCenterSampler(cfg)
      centers = sampler.sample(disp_vox, num_patches, energy_map=cached_E_or_None, seed=seed)
      # centers: (num_patches, 3) int tensor of (x,y,z) voxel indices
    """

    def __init__(self, cfg: Optional[SamplerConfig] = None):
        self.cfg = cfg or SamplerConfig()

    def sample(
        self,
        disp_vox: torch.Tensor,            # (3,D,H,W), voxel-unit displacement
        num_patches: int,
        energy_map: Optional[torch.Tensor] = None,  # (D,H,W) or None
        seed: Optional[int] = None,
    ) -> torch.Tensor:
        assert disp_vox.ndim == 4 and disp_vox.shape[0] == 3
        device = disp_vox.device
        D, H, W = disp_vox.shape[1:]
        rz, ry, rx = _valid_center_bounds((D, H, W), self.cfg.patch_size, self.cfg.margin)

        if seed is not None:
            g = torch.Generator(device=device)
            g.manual_seed(seed)
            torch.random.set_rng_state(torch.random.get_rng_state())  # keep global; use generator in randint
        else:
            g = None

        n_uniform = int(round(num_patches * float(self.cfg.mix_uniform_ratio)))
        n_energy = num_patches - n_uniform

        centers = []

        # Uniform part
        if n_uniform > 0:
            if g is None:
                cu = _rand_choice_3d(rz, ry, rx, n_uniform, device)
            else:
                z = torch.randint(rz.start, rz.stop, (n_uniform,), device=device, generator=g)
                y = torch.randint(ry.start, ry.stop, (n_uniform,), device=device, generator=g)
                x = torch.randint(rx.start, rx.stop, (n_uniform,), device=device, generator=g)
                cu = torch.stack([x, y, z], dim=1)
            centers.append(cu)

        # Energy-weighted part
        if n_energy > 0:
            if energy_map is None:
                E = _compute_energy(disp_vox, self.cfg)  # (D,H,W)
            else:
                assert energy_map.shape == (D, H, W)
                E = energy_map.to(disp_vox.device, disp_vox.dtype)
            ce = _masked_softmax_sampling(E, rz, ry, rx, n_energy, device, self.cfg.eps)
            centers.append(ce)

        if len(centers) == 0:
            # Should not happen; fallback to one uniform
            centers = [ _rand_choice_3d(rz, ry, rx, num_patches, device) ]

        centers = torch.cat(centers, dim=0)

        # Optional tiny jitter de-duplication: push duplicates by ±1 within bounds
        centers = self._dedup_jitter(centers, rz, ry, rx)

        return centers

    @staticmethod
    def _dedup_jitter(centers: torch.Tensor, rz: range, ry: range, rx: range) -> torch.Tensor:
        """
        Resolve duplicate centers by small random ±1 jitter (within valid bounds).
        """
        device = centers.device
        uniq, inverse = torch.unique(centers, dim=0, return_inverse=True)
        if uniq.size(0) == centers.size(0):
            return centers  # all unique

        # For duplicated indices, jitter
        counts = torch.bincount(inverse, minlength=uniq.size(0))
        out = centers.clone()
        for i in range(uniq.size(0)):
            c = uniq[i]
            k = int(counts[i].item())
            if k <= 1:
                continue
            # find all positions equal to c
            idxs = (inverse == i).nonzero(as_tuple=False).flatten()
            # assign the first one unchanged; jitter the rest
            for j in idxs[1:]:
                dx = torch.randint(-1, 2, (1,), device=device).item()
                dy = torch.randint(-1, 2, (1,), device=device).item()
                dz = torch.randint(-1, 2, (1,), device=device).item()
                x = int(torch.clamp(torch.tensor(c[0].item() + dx, device=device), rx.start, rx.stop - 1).item())
                y = int(torch.clamp(torch.tensor(c[1].item() + dy, device=device), ry.start, ry.stop - 1).item())
                z = int(torch.clamp(torch.tensor(c[2].item() + dz, device=device), rz.start, rz.stop - 1).item())
                out[j] = torch.tensor([x, y, z], device=device, dtype=out.dtype)
        return out
