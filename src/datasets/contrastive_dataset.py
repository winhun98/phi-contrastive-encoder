# src/datasets/contrastive_dataset.py
"""
Contrastive Pair Dataset for Patient-level Contrastive Learning

Each patient has two displacement fields: MRI and CT.
- Positive pairs: MRI and CT from the same patient
- Negative pairs: displacements from different patients

Dataset returns patches from the same spatial location in both MRI and CT.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union
import os

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.datasets.sampler import SamplerConfig, PatchCenterSampler
from src.datasets.transforms import TransformConfig, DisplacementTransform, build_channels_full, compute_volume_stats
from src.datasets.augmentation import AugmentConfig
from src.datasets.augmentation_reparam import (
    generate_augmentation_field,
    reparameterize_displacement_field,
    transform_atlas,
)


# ----------------------------- types -----------------------------

VolumeLike = Union[str, torch.Tensor]  # path or preloaded (3,D,H,W), float32/16
EnergyProvider = Callable[[str, str], torch.Tensor]  # (patient_id, modality) -> (D,H,W), optional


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


def scan_patient_pairs(tensor_root: str) -> Dict[str, Dict[str, str]]:
    """
    Scan tensor_root for patient folders containing MRI and CT subfolders.
    
    Returns:
        {patient_id: {'MRI': path_to_mri_file, 'CT': path_to_ct_file}}
    """
    pairs = {}
    
    if not os.path.exists(tensor_root):
        raise FileNotFoundError(f"tensor_root not found: {tensor_root}")
    
    for patient_id in os.listdir(tensor_root):
        patient_dir = os.path.join(tensor_root, patient_id)
        
        if not os.path.isdir(patient_dir):
            continue
        
        mri_dir = os.path.join(patient_dir, "MRI")
        ct_dir = os.path.join(patient_dir, "CT")
        
        # Check if both MRI and CT directories exist
        if not (os.path.exists(mri_dir) and os.path.exists(ct_dir)):
            print(f"[WARNING] Patient {patient_id} missing MRI or CT folder, skipping")
            continue
        
        # Find displacement files in each folder
        mri_files = [f for f in os.listdir(mri_dir) if f.endswith('.pt') or f.endswith('.npy')]
        ct_files = [f for f in os.listdir(ct_dir) if f.endswith('.pt') or f.endswith('.npy')]
        
        if len(mri_files) == 0 or len(ct_files) == 0:
            print(f"[WARNING] Patient {patient_id} has empty MRI or CT folder, skipping")
            continue
        
        # Take the first file (should be only one per folder)
        mri_path = os.path.join(mri_dir, mri_files[0])
        ct_path = os.path.join(ct_dir, ct_files[0])
        
        pairs[patient_id] = {
            'MRI': mri_path,
            'CT': ct_path,
        }
    
    return pairs


# ----------------------------- configs -----------------------------

@dataclass
class ContrastivePairDatasetConfig:
    sampler: SamplerConfig
    transform: TransformConfig
    patches_per_patient: int = 24
    # caching
    cache_full_channels: bool = False   # keep built full channels in RAM (per volume)
    cache_stats: bool = True            # keep per-volume stats in RAM
    # augmentation
    augment: Optional[AugmentConfig] = None  # augmentation config
    atlas_root: Optional[str] = None    # path to atlas probability maps
    atlas_file: str = "atlas_prob_21ch.pt"  # atlas filename
    atlas_channels: int = 21  # number of atlas probability channels
    # mode
    use_augmentation: bool = True  # whether to apply augmentation to patches


# ----------------------------- dataset -----------------------------

class ContrastivePairDataset(Dataset):
    """
    Dataset for patient-level contrastive learning on displacement fields.
    
    Returns patches from the SAME spatial location in both MRI and CT for each patient.
    
    Standard mode returns:
      {
        "phi_mri": (3, p, p, p)   # MRI displacement patch (voxel units)
        "phi_ct":  (3, p, p, p)   # CT displacement patch (voxel units)
        "atlas": (C_atlas, p, p, p) # Atlas probability map patch (optional)
        "meta": {
            "patient": str,
            "center": (x, y, z)
        }
      }
    
    Parameters:
      patient_ids: list of patient identifiers
      patient_pairs: mapping patient_id -> {'MRI': path, 'CT': path}
      cfg: ContrastivePairDatasetConfig
      loader: callable(path) -> torch.Tensor (3,D,H,W), if using paths
      energy_provider: optional callable(patient_id, modality) -> (D,H,W) for energy-weighted sampling
      device_for_prep: 'cpu' or CUDA device for building channels/stats
    """

    def __init__(
        self,
        patient_ids: Sequence[str],
        patient_pairs: Dict[str, Dict[str, str]],
        cfg: ContrastivePairDatasetConfig,
        loader: Optional[Callable[[str], torch.Tensor]] = None,
        energy_provider: Optional[EnergyProvider] = None,
        device_for_prep: Optional[torch.device] = None,
    ):
        super().__init__()
        self.patient_ids = list(patient_ids)
        self.patient_pairs = patient_pairs
        self.cfg = cfg
        self.loader = loader
        self.energy_provider = energy_provider
        self.device_for_prep = device_for_prep or torch.device("cpu")

        # components
        self._sampler = PatchCenterSampler(cfg.sampler)

        # per-patient-modality caches
        self._stats: Dict[Tuple[str, str], Tuple[torch.Tensor, torch.Tensor]] = {}  # (patient, modality) -> (mean, std)
        self._centers: Dict[str, torch.Tensor] = {}  # patient_id -> (N,3) centers for current epoch
        self._disp_refs: Dict[Tuple[str, str], torch.Tensor] = {}  # (patient, modality) -> disp tensor
        
        # contrastive learning: atlas cache
        self._atlas_cache: Optional[torch.Tensor] = None  # (C_atlas, D, H, W)
        if cfg.atlas_root is not None:
            self._load_atlas_cache()

        # pre-sample centers for initial epoch
        self.reseed(None)

    # -------------- core Dataset API --------------

    def __len__(self) -> int:
        return len(self.patient_ids) * self.cfg.patches_per_patient

    def __getitem__(self, idx: int):
        # map global index -> patient, local patch index
        n = self.cfg.patches_per_patient
        patient_idx = idx // n
        patch_idx = idx % n
        patient_id = self.patient_ids[patient_idx]

        # ensure per-patient prep (centers) are ready
        centers = self._centers.get(patient_id, None)
        if centers is None or centers.size(0) < n:
            self._prepare_patient(patient_id)
            centers = self._centers[patient_id]

        center = centers[patch_idx]
        cx, cy, cz = int(center[0]), int(center[1]), int(center[2])

        # load MRI and CT displacement (voxel-unit) — prefer CPU here
        disp_mri = self._load_disp(patient_id, 'MRI')  # (3,D,H,W) cpu/float32
        disp_ct = self._load_disp(patient_id, 'CT')    # (3,D,H,W) cpu/float32

        # Ensure same shape
        assert disp_mri.shape == disp_ct.shape, f"MRI and CT shape mismatch for {patient_id}"

        # Apply augmentation if enabled
        if self.cfg.use_augmentation and self.cfg.augment is not None:
            phi_mri_patch, phi_ct_patch, atlas_patch = self._getitem_augmented(
                disp_mri, disp_ct, (cx, cy, cz), patient_id
            )
        else:
            # No augmentation: just crop patches
            phi_mri_patch = _crop_patch_centered(disp_mri, (cx, cy, cz), self.cfg.sampler.patch_size)
            phi_ct_patch = _crop_patch_centered(disp_ct, (cx, cy, cz), self.cfg.sampler.patch_size)
            
            # Atlas patch (if available)
            if self._atlas_cache is not None:
                atlas_patch = _crop_patch_centered(self._atlas_cache, (cx, cy, cz), self.cfg.sampler.patch_size)
            else:
                C_atlas = self.cfg.atlas_channels
                p = self.cfg.sampler.patch_size
                atlas_patch = torch.zeros(C_atlas, p, p, p, dtype=torch.float32)

        return {
            "phi_mri": phi_mri_patch,  # (3, p, p, p)
            "phi_ct": phi_ct_patch,    # (3, p, p, p)
            "atlas": atlas_patch,      # (C_atlas, p, p, p)
            "meta": {
                "patient": patient_id,
                "center": (cx, cy, cz),
            },
        }
    
    def _getitem_augmented(
        self,
        disp_mri: torch.Tensor,
        disp_ct: torch.Tensor,
        center: Tuple[int, int, int],
        patient_id: str,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Apply augmentation to both MRI and CT using the SAME augmentation field.
        This ensures they remain aligned (positive pair).
        
        Returns:
            (phi_mri_patch, phi_ct_patch, atlas_patch)
        """
        assert self.cfg.augment is not None, "AugmentConfig required for augmentation"
        
        disp_mri = disp_mri.to(self.device_for_prep)
        disp_ct = disp_ct.to(self.device_for_prep)
        D, H, W = disp_mri.shape[1:]
        
        # Generate SHARED augmentation field for both MRI and CT
        # This is critical: same augmentation maintains alignment (positive pair property)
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
        
        # Reparameterize both MRI and CT with the SAME augmentation field
        phi_mri_reparam = reparameterize_displacement_field(
            disp_mri,
            a_field,
            use_conjugate=False,
        )
        
        phi_ct_reparam = reparameterize_displacement_field(
            disp_ct,
            a_field,
            use_conjugate=False,
        )
        
        # Crop patches from reparameterized displacements
        phi_mri_patch = _crop_patch_centered(phi_mri_reparam.cpu(), center, self.cfg.sampler.patch_size)
        phi_ct_patch = _crop_patch_centered(phi_ct_reparam.cpu(), center, self.cfg.sampler.patch_size)
        
        # Crop and transform atlas patch
        if self._atlas_cache is not None:
            # Crop from original atlas (CPU)
            atlas_patch_orig = _crop_patch_centered(self._atlas_cache, center, self.cfg.sampler.patch_size)
            
            # Transform only the patch (small, fast)
            atlas_patch_orig = atlas_patch_orig.to(self.device_for_prep)
            
            # Crop a_field patch as well (for transformation)
            a_field_patch = _crop_patch_centered(a_field.cpu(), center, self.cfg.sampler.patch_size)
            a_field_patch = a_field_patch.to(self.device_for_prep)
            
            # Transform atlas patch
            atlas_patch = transform_atlas(atlas_patch_orig, a_field_patch)
            atlas_patch = atlas_patch.cpu()
        else:
            # If no atlas, return zeros
            C_atlas = self.cfg.atlas_channels
            p = self.cfg.sampler.patch_size
            atlas_patch = torch.zeros(C_atlas, p, p, p, dtype=torch.float32)
        
        return phi_mri_patch, phi_ct_patch, atlas_patch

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

    # -------------- patient preparation --------------

    def _prepare_patient(self, patient_id: str):
        """Prepare centers for a patient (using MRI as reference)."""
        # Use MRI as reference for sampling centers (could also use CT or average)
        disp_mri = self._load_disp(patient_id, 'MRI')  # CPU
        D, H, W = disp_mri.shape[1:]

        # get energy map either from provider or compute lazily inside sampler via disp
        energy_map = None
        if self.energy_provider is not None:
            energy_map = self.energy_provider(patient_id, 'MRI')
            assert energy_map.shape == (D, H, W)

        # sample centers
        centers = self._sampler.sample(
            disp_mri.to(self.device_for_prep),
            num_patches=self.cfg.patches_per_patient,
            energy_map=energy_map.to(self.device_for_prep) if energy_map is not None else None,
        ).cpu()
        self._centers[patient_id] = centers

    def _load_disp(self, patient_id: str, modality: str) -> torch.Tensor:
        """Load displacement (3,D,H,W) in voxel units as float32 on CPU."""
        key = (patient_id, modality)
        if key in self._disp_refs:
            return self._disp_refs[key]
        
        if patient_id not in self.patient_pairs:
            raise KeyError(f"Patient {patient_id} not found in patient_pairs")
        
        path = self.patient_pairs[patient_id][modality]
        
        assert self.loader is not None, "loader(path)->Tensor is required when using file paths."
        disp = self.loader(path).detach().cpu().float()
        
        # cache lightweight pointer if reused often
        self._disp_refs[key] = disp
        return disp

    # -------------- public helpers --------------

    def reseed(self, seed: Optional[int]):
        """
        Re-sample centers for all patients (call at each epoch start).
        """
        # clear only centers; keep stats/cache per config
        self._centers.clear()
        if seed is not None:
            torch.manual_seed(seed)


# ----------------------------- helpers -----------------------------

def default_loader(path: str) -> torch.Tensor:
    """
    Load (3,D,H,W) voxel-unit displacement from .pt/.npy on CPU float32.
    """
    if path.endswith(".pt"):
        t = torch.load(path, map_location="cpu")
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{path} does not contain a torch.Tensor")
        t = t.detach().cpu().float()
        assert t.ndim == 4 and t.shape[0] == 3, f"bad disp tensor shape: {tuple(t.shape)}"
        return t
    elif path.endswith(".npy"):
        import numpy as np
        a = np.load(path).astype("float32", copy=False)
        assert a.ndim == 4 and a.shape[0] == 3, f"bad disp npy shape: {a.shape}"
        return torch.from_numpy(a).cpu()
    else:
        raise ValueError(f"Unsupported file type: {path}")

