# src/datasets/energy_cache.py
from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Optional, Callable, Dict, Tuple, Union

import torch
import torch.nn.functional as F
import numpy as np

from src.datasets.sampler import SamplerConfig  # 가중치/옵션 재사용
from src.losses.geom_ops import (
    gaussian_blur_3d,
    jacobian_log_det,
    grad_frobenius_sq,
    magnitude as vec_mag,
)

VolumeLike = Union[str, torch.Tensor]  # path or preloaded (3,D,H,W)

def _load_disp_any(src: VolumeLike) -> torch.Tensor:
    """Load displacement as (3,D,H,W) float32 CPU tensor."""
    if isinstance(src, torch.Tensor):
        t = src.detach().cpu().float()
        assert t.ndim == 4 and t.shape[0] == 3, f"bad disp tensor shape: {tuple(t.shape)}"
        return t
    # file path
    if src.endswith(".pt"):
        t = torch.load(src, map_location="cpu")
        assert isinstance(t, torch.Tensor)
        t = t.detach().cpu().float()
        assert t.ndim == 4 and t.shape[0] == 3, f"bad disp tensor shape: {tuple(t.shape)}"
        return t
    elif src.endswith(".npy"):
        a = np.load(src).astype("float32")
        assert a.ndim == 4 and a.shape[0] == 3, f"bad disp npy shape: {a.shape}"
        return torch.from_numpy(a)
    else:
        raise ValueError(f"Unsupported file type: {src}")

def compute_energy_map(
    disp_vox: torch.Tensor,              # (3,D,H,W) voxel-unit
    cfg: SamplerConfig,                  # energy_* 옵션/가중치 사용
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    E = a*z(‖D‖) + b*z(|log|J||) + c*z( sqrt(‖∇D‖_F^2) )
    Returns: (D,H,W) float32 on CPU.
    """
    assert disp_vox.ndim == 4 and disp_vox.shape[0] == 3
    dev = device or torch.device("cpu")
    x = disp_vox.unsqueeze(0).to(dev)  # (1,3,D,H,W)

    if cfg.energy_preblur_sigma and cfg.energy_preblur_sigma > 0:
        x = gaussian_blur_3d(x, float(cfg.energy_preblur_sigma))

    if cfg.energy_half_res:
        D, H, W = x.shape[2:]
        hD, hH, hW = max(D // 2, 2), max(H // 2, 2), max(W // 2, 2)
        xl = F.interpolate(x, size=(hD, hH, hW), mode="trilinear", align_corners=True)
        mag = vec_mag(xl)                   # (1,1,hD,hH,hW)
        logJ = jacobian_log_det(xl)         # (1,1,hD,hH,hW)
        gF2 = grad_frobenius_sq(xl)         # (1,1,hD,hH,hW)
        # upsample to full
        mag = F.interpolate(mag, size=(D, H, W), mode="trilinear", align_corners=True)
        logJ = F.interpolate(logJ, size=(D, H, W), mode="trilinear", align_corners=True)
        gF2 = F.interpolate(gF2, size=(D, H, W), mode="trilinear", align_corners=True)
    else:
        mag = vec_mag(x)
        logJ = jacobian_log_det(x)
        gF2 = grad_frobenius_sq(x)

    a, b, c = cfg.energy_weights

    def zscore(t: torch.Tensor) -> torch.Tensor:
        m = t.mean()
        s = t.std(unbiased=False).clamp_min(1e-6)
        return (t - m) / s

    E = a * zscore(mag) + b * zscore(logJ.abs()) + c * zscore(gF2.sqrt())
    return E.squeeze(0).squeeze(0).detach().cpu().float()  # (D,H,W)

@dataclass
class EnergyCacheConfig:
    root: str                               # e.g., "data/cache/energy_maps"
    ext: str = ".pt"                        # ".pt" or ".npy"
    sampler_cfg: SamplerConfig = SamplerConfig()  # energy_* 옵션 사용
    device_for_compute: Optional[torch.device] = None

class EnergyCache:
    """
    Lazy on-disk cache for energy maps.
    Usage:
        cache = EnergyCache(EnergyCacheConfig(root="data/cache/energy_maps"))
        E = cache.get("subj001", "data/raw/subj001_disp.pt")  # -> (D,H,W) torch.float32 CPU tensor
    """
    def __init__(self, cfg: EnergyCacheConfig):
        self.cfg = cfg
        os.makedirs(self.cfg.root, exist_ok=True)

    def _path(self, subject_id: str) -> str:
        return os.path.join(self.cfg.root, f"{subject_id}_energy{self.cfg.ext}")

    def exists(self, subject_id: str) -> bool:
        return os.path.exists(self._path(subject_id))

    def load(self, subject_id: str) -> torch.Tensor:
        path = self._path(subject_id)
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        if path.endswith(".pt"):
            t = torch.load(path, map_location="cpu")
            assert isinstance(t, torch.Tensor)
            return t.detach().cpu().float()
        elif path.endswith(".npy"):
            a = np.load(path).astype("float32")
            return torch.from_numpy(a)
        else:
            raise ValueError(f"Unsupported cache ext: {path}")

    def save(self, subject_id: str, E: torch.Tensor):
        path = self._path(subject_id)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if path.endswith(".pt"):
            torch.save(E.detach().cpu().float(), path)
        elif path.endswith(".npy"):
            np.save(path, E.detach().cpu().float().numpy())
        else:
            raise ValueError(f"Unsupported cache ext: {path}")

    def get(self, subject_id: str, disp: VolumeLike) -> torch.Tensor:
        """
        Return energy map (D,H,W). If missing, compute and save.
        """
        if self.exists(subject_id):
            return self.load(subject_id)
        disp_t = _load_disp_any(disp)
        E = compute_energy_map(disp_t, self.cfg.sampler_cfg, device=self.cfg.device_for_compute)
        self.save(subject_id, E)
        return E
