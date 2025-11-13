# src/datasets/dataset.py
# Datasets for displacement-field autoencoder:
#  - PatchDataset: returns standardized feature patches + voxel-unit target displacement patches
#  - FullVolDataset: returns standardized full-volume features + voxel-unit target displacement
#
# Updates for Contrastive Learning:
#  - two_view_mode: Generate two augmented views from same subject
#  - atlas_root: Load atlas probability maps for prior conditioning
#  - Subject-side augmentation: B ∘ φ composition
#
# Notes
#  - Works with volumes given as (a) file paths + user loader, or (b) preloaded tensors.
#  - Uses SamplerConfig / TransformConfig / PatchCenterSampler / DisplacementTransform.
#  - PatchDataset pre-samples centers per subject; call reseed() to refresh between epochs.

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union
import os

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.datasets.sampler import SamplerConfig, PatchCenterSampler
from src.datasets.transforms import TransformConfig, DisplacementTransform, build_channels_full, compute_volume_stats
from src.datasets.augmentation import AugmentConfig, augment_displacement_subject_side
from src.datasets.augmentation_reparam import (
    generate_augmentation_field,
    reparameterize_displacement_field,
    transform_atlas,
)


# ----------------------------- types -----------------------------

VolumeLike = Union[str, torch.Tensor]  # path or preloaded (3,D,H,W), float32/16
EnergyProvider = Callable[[str], torch.Tensor]  # returns (D,H,W) on CPU/GPU, optional


# ----------------------------- utils -----------------------------

def _crop_patch_centered(disp_vox: torch.Tensor, center_xyz: Tuple[int,int,int], patch: int) -> torch.Tensor:
    """
    Crop a (C,patch,patch,patch) patch centered at center_xyz.
    Handles even/odd patch sizes correctly.
    Works with any number of channels C (e.g., 3 for displacement, 21 for atlas).
    """
    assert disp_vox.ndim == 4, f"Expected 4D tensor (C,D,H,W), got {disp_vox.ndim}D"
    x, y, z = center_xyz
    r = patch // 2
    if patch % 2 == 0:
        # even: symmetric extents [x-r, x+r) -> length = patch
        x0, x1 = x - r, x + r
        y0, y1 = y - r, y + r
        z0, z1 = z - r, z + r
    else:
        # odd: [x-r, x+r+1) with r=(patch-1)//2
        r = (patch - 1) // 2
        x0, x1 = x - r, x + r + 1
        y0, y1 = y - r, y + r + 1
        z0, z1 = z - r, z + r + 1
    return disp_vox[:, z0:z1, y0:y1, x0:x1]

# ----------------------------- configs -----------------------------

@dataclass
class PatchDatasetConfig:
    sampler: SamplerConfig
    transform: TransformConfig
    patches_per_volume: int = 24
    # caching
    cache_full_channels: bool = False   # keep built full channels in RAM (per subject)
    cache_stats: bool = True            # keep per-volume stats in RAM
    # contrastive learning
    two_view_mode: bool = False         # generate two views per sample
    augment: Optional[AugmentConfig] = None  # augmentation config for two_view_mode
    atlas_root: Optional[str] = None    # path to atlas probability maps
    atlas_file: str = "atlas_prob_21ch.pt"  # atlas filename
    atlas_channels: int = 21  # number of atlas probability channels
    atlas_target_shape: Tuple[int, int, int] = (175, 175, 175)  # expected D,H,W for atlas


@dataclass
class FullDatasetConfig:
    transform: TransformConfig
    cache_full_channels: bool = False   # keep standardized full channels in RAM


# ----------------------------- dataset: Patch -----------------------------

class PatchDataset(Dataset):
    """
    Patch dataset for AE pretraining on displacement fields.

    Standard mode returns:
      {
        "x":  (C, p, p, p)   # standardized feature patch
        "y":  (3, p, p, p)   # voxel-unit displacement target
        "meta": {
            "subject": str,
            "center": (x,y,z)
        }
      }
    
    Contrastive (two_view) mode returns:
      {
        "phi1": (3, p, p, p)    # augmented displacement view 1
        "phi2": (3, p, p, p)    # augmented displacement view 2
        "atlas": (C_atlas, p, p, p)  # atlas probability map patch
        "meta": {
            "subject": str,
            "center": (x,y,z)
        }
      }

    Parameters:
      items: list of subject identifiers
      volumes: mapping subject -> VolumeLike (path or tensor)
      loader: callable(path) -> torch.Tensor (3,D,H,W), if using paths
      energy_provider: optional callable(subject) -> (D,H,W) for energy-weighted sampling
      device_for_prep: 'cpu' or CUDA device for building channels/stats; patches are returned on 'cpu' by default
    """

    def __init__(
        self,
        items: Sequence[str],
        volumes: Dict[str, VolumeLike],
        cfg: PatchDatasetConfig,
        loader: Optional[Callable[[str], torch.Tensor]] = None,
        energy_provider: Optional[EnergyProvider] = None,
        device_for_prep: Optional[torch.device] = None,
    ):
        super().__init__()
        self.items = list(items)
        self.volumes = volumes
        self.cfg = cfg
        self.loader = loader
        self.energy_provider = energy_provider
        self.device_for_prep = device_for_prep or torch.device("cpu")

        # components
        self._sampler = PatchCenterSampler(cfg.sampler)

        # per-subject caches
        self._stats: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}          # mean/std on CPU (C,), (C,)
        self._full_channels: Dict[str, torch.Tensor] = {}                       # (C,D,H,W) standardized or raw per cfg
        self._centers: Dict[str, torch.Tensor] = {}                             # (N,3) centers for current epoch
        self._disp_refs: Dict[str, torch.Tensor] = {}                           # original disp (CPU) reference if needed
        
        # contrastive learning: atlas cache
        self._atlas_cache: Optional[torch.Tensor] = None  # (C_atlas, D, H, W)
        if cfg.two_view_mode and cfg.atlas_root is not None:
            self._load_atlas_cache()

        # pre-sample centers for initial epoch
        self.reseed(None)

    # -------------- core Dataset API --------------

    def __len__(self) -> int:
        return len(self.items) * self.cfg.patches_per_volume

    def __getitem__(self, idx: int):
        # map global index -> subject, local patch index
        n = self.cfg.patches_per_volume
        subj_idx = idx // n
        patch_idx = idx % n
        subject = self.items[subj_idx]

        # ensure per-subject prep (stats, centers) are ready
        centers = self._centers.get(subject, None)
        if centers is None or centers.size(0) < n:
            self._prepare_subject(subject)
            centers = self._centers[subject]

        center = centers[patch_idx]
        cx, cy, cz = int(center[0]), int(center[1]), int(center[2])

        # load original displacement (voxel-unit) — prefer CPU here
        disp_vox = self._load_disp(subject)  # (3,D,H,W) cpu/float32

        # ========== TWO-VIEW MODE (Contrastive Learning) ==========
        if self.cfg.two_view_mode:
            return self._getitem_two_view(disp_vox, (cx, cy, cz), subject)
        
        # ========== STANDARD MODE (Autoencoder) ==========
        # crop target voxel-unit displacement patch
        y_patch = _crop_patch_centered(disp_vox, (cx, cy, cz), self.cfg.sampler.patch_size)  # (3,p,p,p)

        # build & standardize feature patch using FULL-volume stats
        stats = self._get_stats(subject, disp_vox)
        x_patch = self._build_and_standardize_patch(subject, disp_vox, (cx, cy, cz), stats)

        return {
            "x": x_patch,       # (C,p,p,p), float32, CPU
            "y": y_patch,       # (3,p,p,p), float32, CPU (voxel units)
            "meta": {"subject": subject, "center": (cx, cy, cz)},
        }
    
    def _getitem_two_view(
        self,
        disp_vox: torch.Tensor,
        center: Tuple[int, int, int],
        subject: str,
    ) -> dict:
        """
        Get two augmented views for contrastive learning using reparameterization.
        
        Uses proper reparameterization: φ̃ = φ ∘ a^(-1), atlas̃ = atlas ∘ a^(-1)
        where a is a shared augmentation field.
        
        Returns:
            {
                "phi1": (3, p, p, p) reparameterized displacement view 1
                "phi2": (3, p, p, p) reparameterized displacement view 2 (same as view 1)
                "atlas": (C_atlas, p, p, p) transformed atlas patch
                "meta": {"subject": str, "center": tuple}
            }
        """
        assert self.cfg.augment is not None, "AugmentConfig required for two_view_mode"
        
        disp_vox = disp_vox.to(self.device_for_prep)
        D, H, W = disp_vox.shape[1:]
        
        # Generate shared augmentation field a: Ω_MNI → Ω_MNI
        a_field = generate_augmentation_field(
            shape=(D, H, W),
            rotation_deg=self.cfg.augment.rotation_deg,
            scale_range=tuple(self.cfg.augment.scale_range),
            translation_range=self.cfg.augment.translation_range,
            elastic_rms=self.cfg.augment.elastic_rms,
            elastic_grid_spacing=self.cfg.augment.elastic_grid_spacing,
            elastic_enabled=self.cfg.augment.elastic_enabled,
            device=self.device_for_prep,
            seed=None,  # Random seed for each sample
        )
        
        # Reparameterize displacement field: φ̃ = φ ∘ a^(-1)
        phi_reparam = reparameterize_displacement_field(
            disp_vox,
            a_field,
            use_conjugate=False,  # Use simple reparameterization
        )
        
        # Crop patch from reparameterized displacement
        # Both phi1 and phi2 are the same (difference comes from prior dropout in model)
        phi1_patch = _crop_patch_centered(phi_reparam.cpu(), center, self.cfg.sampler.patch_size)  # (3,p,p,p)
        phi2_patch = phi1_patch.clone()  # Same displacement, different processing in model
        
        # Crop atlas patch FIRST, then transform (much faster!)
        # This avoids transforming the entire volume
        if self._atlas_cache is not None:
            # Crop from original atlas (CPU)
            atlas_patch_orig = _crop_patch_centered(self._atlas_cache, center, self.cfg.sampler.patch_size)  # (C,p,p,p)
            
            # Transform only the patch (small, fast)
            atlas_patch_orig = atlas_patch_orig.to(self.device_for_prep)
            
            # Crop a_field patch as well (for transformation)
            a_field_patch = _crop_patch_centered(a_field.cpu(), center, self.cfg.sampler.patch_size)  # (3,p,p,p)
            a_field_patch = a_field_patch.to(self.device_for_prep)
            
            # Transform atlas patch: atlas̃ = atlas ∘ a^(-1)
            atlas_patch = transform_atlas(atlas_patch_orig, a_field_patch)  # (C,p,p,p)
            atlas_patch = atlas_patch.cpu()
        else:
            # If no atlas, return zeros
            C_atlas = 21  # default
            p = self.cfg.sampler.patch_size
            atlas_patch = torch.zeros(C_atlas, p, p, p, dtype=torch.float32)
        
        # Compute augmentation RMS for logging
        aug_rms = torch.sqrt((a_field ** 2).mean()).item()
        
        return {
            "phi1": phi1_patch,      # (3, p, p, p)
            "phi2": phi2_patch,      # (3, p, p, p) - same as phi1
            "atlas": atlas_patch,    # (C_atlas, p, p, p) - transformed
            "meta": {
                "subject": subject,
                "center": center,
                "aug_rms": aug_rms,  # Single augmentation RMS
            },
        }

    # -------------- atlas loading --------------
    
    def _load_atlas_cache(self):
        """Load atlas probability map into memory (shared across all samples)"""
        if self.cfg.atlas_root is None:
            print("[WARNING] atlas_root not specified, atlas will be zeros")
            return
        
        atlas_path = os.path.join(self.cfg.atlas_root, self.cfg.atlas_file)
        
        if not os.path.exists(atlas_path):
            print(f"[WARNING] Atlas not found: {atlas_path}")
            print(f"          Atlas will be zeros. Please prepare atlas at this location.")
            return
        
        # Load atlas
        if atlas_path.endswith('.pt'):
            self._atlas_cache = torch.load(atlas_path, map_location='cpu')
        elif atlas_path.endswith('.npy'):
            import numpy as np
            self._atlas_cache = torch.from_numpy(np.load(atlas_path))
        else:
            raise ValueError(f"Unsupported atlas format: {atlas_path}")
        
        # Ensure float32
        self._atlas_cache = self._atlas_cache.float()
        
        # Validate shape
        assert self._atlas_cache.ndim == 4, f"Atlas should be (C, D, H, W), got {self._atlas_cache.shape}"
        C_atlas, D, H, W = self._atlas_cache.shape
        
        print(f"[INFO] Loaded atlas: {atlas_path}")
        print(f"       Shape: {self._atlas_cache.shape}")
        print(f"       Range: [{self._atlas_cache.min():.4f}, {self._atlas_cache.max():.4f}]")

    # -------------- subject preparation --------------

    def _prepare_subject(self, subject: str):
        """Prepare centers (and optionally caches) for a subject."""
        disp_vox = self._load_disp(subject)  # CPU
        D, H, W = disp_vox.shape[1:]

        # get energy map either from provider or compute lazily inside sampler via disp
        energy_map = None
        if self.energy_provider is not None:
            energy_map = self.energy_provider(subject)
            assert energy_map.shape == (D, H, W)

        # sample centers
        centers = self._sampler.sample(
            disp_vox.to(self.device_for_prep),
            num_patches=self.cfg.patches_per_volume,
            energy_map=energy_map.to(self.device_for_prep) if energy_map is not None else None,
        ).cpu()
        self._centers[subject] = centers

        # optionally cache full channels and/or stats to avoid recompute per patch
        # (only relevant for standard mode)
        if not self.cfg.two_view_mode:
            if self.cfg.cache_full_channels or self.cfg.cache_stats:
                x_full = build_channels_full(disp_vox.to(self.device_for_prep), self.cfg.transform)  # (C,D,H,W)
                stats = compute_volume_stats(x_full, self.cfg.transform)
                if self.cfg.cache_stats:
                    self._stats[subject] = (stats.mean.cpu(), stats.std.cpu())
                if self.cfg.cache_full_channels:
                    self._full_channels[subject] = x_full.cpu()

    def _load_disp(self, subject: str) -> torch.Tensor:
        """Load displacement (3,D,H,W) in voxel units as float32 on CPU."""
        if subject in self._disp_refs:
            return self._disp_refs[subject]
        src = self.volumes[subject]
        if isinstance(src, torch.Tensor):
            disp = src.detach().cpu().float()
        else:
            assert self.loader is not None, "loader(path)->Tensor is required when using file paths."
            disp = self.loader(src).detach().cpu().float()
        # cache lightweight pointer if reused often
        self._disp_refs[subject] = disp
        return disp

    def _get_stats(self, subject: str, disp_vox: torch.Tensor):
        """Get per-volume stats (mean,std) for subject; compute if missing."""
        if subject in self._stats:
            mean, std = self._stats[subject]
            return mean, std
        # compute on the fly (no caching case)
        x_full = build_channels_full(disp_vox.to(self.device_for_prep), self.cfg.transform)
        stats = compute_volume_stats(x_full, self.cfg.transform)
        return stats.mean.cpu(), stats.std.cpu()

    def _build_and_standardize_patch(
        self,
        subject: str,
        disp_vox: torch.Tensor,
        center: Tuple[int, int, int],
        stats_pair: Tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """
        Build patch channels and standardize with FULL-volume stats.
        Note: we build channels from the patch's displacement directly for speed;
              statistics are computed from the FULL volume to keep consistency.
        """
        mean, std = stats_pair
        # crop voxel-unit displacement patch
        d_patch = _crop_patch_centered(disp_vox, center, self.cfg.sampler.patch_size)  # (3,p,p,p)
        # build channels (same logic as full, but on patch)
        # This re-computes derivs on patch which is cheaper than full; acceptable in practice.
        x_patch = build_channels_full(d_patch, self.cfg.transform)  # (C,p,p,p)
        # standardize with FULL-volume stats
        # transform_patch_with_stats expects VolumeStats, but we can inline z-score to avoid constructing class
        x_std = (x_patch - mean.view(-1, 1, 1, 1)) / (std.view(-1, 1, 1, 1) + 1e-6)
        return x_std.cpu()

    # -------------- public helpers --------------

    def reseed(self, seed: Optional[int]):
        """
        Re-sample centers for all subjects (call at each epoch start).
        """
        # clear only centers; keep stats/cache per config
        self._centers.clear()
        # If desired, we could incorporate seed into sampling inside sampler.sample by setting torch.Generator,
        # but here we simply prepare lazily on first access per subject after reseed().
        if seed is not None:
            torch.manual_seed(seed)


# ----------------------------- dataset: Full volume -----------------------------

class FullVolDataset(Dataset):
    """
    Full-volume dataset for fine-tuning / evaluation.

    Returns a dict:
      {
        "x":  (C, D, H, W)   # standardized features
        "y":  (3, D, H, W)   # voxel-unit displacement target
        "meta": {"subject": str}
      }
    """

    def __init__(
        self,
        items: Sequence[str],
        volumes: Dict[str, VolumeLike],
        cfg: FullDatasetConfig,
        loader: Optional[Callable[[str], torch.Tensor]] = None,
        device_for_prep: Optional[torch.device] = None,
    ):
        super().__init__()
        self.items = list(items)
        self.volumes = volumes
        self.cfg = cfg
        self.loader = loader
        self.device_for_prep = device_for_prep or torch.device("cpu")

        # caches
        self._x_cache: Dict[str, torch.Tensor] = {}   # standardized full features (C,D,H,W)
        self._y_cache: Dict[str, torch.Tensor] = {}   # voxel-unit disp (3,D,H,W)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        subject = self.items[idx]
        if subject in self._x_cache and subject in self._y_cache:
            return {"x": self._x_cache[subject], "y": self._y_cache[subject], "meta": {"subject": subject}}

        disp = self._load_disp(subject)  # CPU float32
        x_full_raw = build_channels_full(disp.to(self.device_for_prep), self.cfg.transform)               # (C,D,H,W)
        stats = compute_volume_stats(x_full_raw, self.cfg.transform)
        x_std = (x_full_raw - stats.mean.view(-1, 1, 1, 1)) / (stats.std.view(-1, 1, 1, 1) + 1e-6)

        if self.cfg.cache_full_channels:
            self._x_cache[subject] = x_std.cpu()
            self._y_cache[subject] = disp.cpu()

        return {"x": x_std.cpu(), "y": disp.cpu(), "meta": {"subject": subject}}

    def _load_disp(self, subject: str) -> torch.Tensor:
        src = self.volumes[subject]
        if isinstance(src, torch.Tensor):
            return src.detach().cpu().float()
        else:
            assert self.loader is not None, "loader(path)->Tensor is required when using file paths."
            return self.loader(src).detach().cpu().float()
