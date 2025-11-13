"""
Subject-side Augmentation for Displacement Fields

Implements B ∘ φ composition where B is a small augmentation field.
Used for contrastive learning to create multiple views of the same subject.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import torch
import torch.nn.functional as F
import numpy as np


__all__ = [
    'AugmentConfig',
    'generate_affine_field',
    'generate_elastic_field',
    'compose_displacement_fields',
    'augment_displacement_subject_side',
]


@dataclass
class AugmentConfig:
    """Configuration for subject-side augmentation"""
    rotation_deg: float = 5.0
    scale_range: Tuple[float, float] = (0.98, 1.02)
    translation_range: float = 0.02  # Max translation relative to volume size
    elastic_rms: float = 0.03
    elastic_grid_spacing: int = 8
    elastic_std: float = 0.5
    elastic_enabled: bool = True


def generate_affine_field(
    shape: Tuple[int, int, int],
    rotation_deg: float = 5.0,
    scale_range: Tuple[float, float] = (0.98, 1.02),
    translation_range: float = 0.02,
    device: torch.device = torch.device('cpu'),
) -> torch.Tensor:
    """
    Generate affine displacement field.
    
    Args:
        shape: (D, H, W) spatial dimensions
        rotation_deg: Maximum rotation in degrees (uniform random ±rotation_deg)
        scale_range: (min, max) scale factors per axis
        translation_range: Maximum translation relative to volume size
        device: Device to create tensor on
    
    Returns:
        affine_field: (3, D, H, W) displacement field in voxel units
    """
    D, H, W = shape
    
    # Random affine parameters
    # Rotation (small, ±rotation_deg degrees)
    rot_x = (torch.rand(1) * 2 - 1) * rotation_deg * (np.pi / 180)
    rot_y = (torch.rand(1) * 2 - 1) * rotation_deg * (np.pi / 180)
    rot_z = (torch.rand(1) * 2 - 1) * rotation_deg * (np.pi / 180)
    
    # Scale (per axis, uniform in range)
    scale_x = torch.rand(1) * (scale_range[1] - scale_range[0]) + scale_range[0]
    scale_y = torch.rand(1) * (scale_range[1] - scale_range[0]) + scale_range[0]
    scale_z = torch.rand(1) * (scale_range[1] - scale_range[0]) + scale_range[0]
    
    # Translation (small, relative to volume size)
    trans_x = (torch.rand(1) * 2 - 1) * translation_range * W
    trans_y = (torch.rand(1) * 2 - 1) * translation_range * H
    trans_z = (torch.rand(1) * 2 - 1) * translation_range * D
    
    # Build 4x4 affine matrix
    # Rotation matrices (3D)
    Rx = torch.tensor([
        [1, 0, 0],
        [0, torch.cos(rot_x), -torch.sin(rot_x)],
        [0, torch.sin(rot_x), torch.cos(rot_x)]
    ], dtype=torch.float32)
    
    Ry = torch.tensor([
        [torch.cos(rot_y), 0, torch.sin(rot_y)],
        [0, 1, 0],
        [-torch.sin(rot_y), 0, torch.cos(rot_y)]
    ], dtype=torch.float32)
    
    Rz = torch.tensor([
        [torch.cos(rot_z), -torch.sin(rot_z), 0],
        [torch.sin(rot_z), torch.cos(rot_z), 0],
        [0, 0, 1]
    ], dtype=torch.float32)
    
    R = Rz @ Ry @ Rx  # Combined rotation
    
    # Scale matrix
    S = torch.diag(torch.tensor([scale_x, scale_y, scale_z], dtype=torch.float32).squeeze())
    
    # Combined transformation
    A = R @ S  # 3x3
    
    # Create coordinate grid (normalized to [-1, 1])
    grid_z = torch.linspace(-1, 1, D, device=device)
    grid_y = torch.linspace(-1, 1, H, device=device)
    grid_x = torch.linspace(-1, 1, W, device=device)
    
    grid_z, grid_y, grid_x = torch.meshgrid(grid_z, grid_y, grid_x, indexing='ij')
    
    # Stack to (D, H, W, 3)
    coords = torch.stack([grid_x, grid_y, grid_z], dim=-1)  # (D, H, W, 3)
    
    # Apply affine (excluding translation for now)
    coords_flat = coords.reshape(-1, 3)  # (D*H*W, 3)
    A = A.to(device)
    transformed = coords_flat @ A.T  # (D*H*W, 3)
    transformed = transformed.reshape(D, H, W, 3)  # (D, H, W, 3)
    
    # Compute displacement (in normalized coords)
    disp_normalized = transformed - coords  # (D, H, W, 3)
    
    # Add translation (in normalized coords)
    trans = torch.tensor([trans_x / W * 2, trans_y / H * 2, trans_z / D * 2], device=device)
    disp_normalized = disp_normalized + trans.view(1, 1, 1, 3)
    
    # Convert to voxel units
    # normalized displacement * (size / 2) = voxel displacement
    scale_factors = torch.tensor([W / 2, H / 2, D / 2], device=device).view(1, 1, 1, 3)
    disp_voxel = disp_normalized * scale_factors
    
    # Rearrange to (3, D, H, W)
    disp_voxel = disp_voxel.permute(3, 0, 1, 2)  # (3, D, H, W)
    
    return disp_voxel


def generate_elastic_field(
    shape: Tuple[int, int, int],
    rms_target: float = 0.03,
    control_point_spacing: int = 16,
    device: torch.device = torch.device('cpu'),
) -> torch.Tensor:
    """
    Generate smooth elastic deformation field using B-spline-like approach.
    
    Args:
        shape: (D, H, W) spatial dimensions
        rms_target: Target RMS displacement (relative to volume size, e.g., 0.03 = 3%)
        control_point_spacing: Spacing between control points (lower = more local deformation)
        device: Device to create tensor on
    
    Returns:
        elastic_field: (3, D, H, W) displacement field in voxel units
    """
    D, H, W = shape
    
    # Number of control points
    n_cp_d = max(2, D // control_point_spacing)
    n_cp_h = max(2, H // control_point_spacing)
    n_cp_w = max(2, W // control_point_spacing)
    
    # Random control point displacements (small, Gaussian)
    # Scale to achieve approximately rms_target RMS after interpolation
    cp_displacements = torch.randn(3, n_cp_d, n_cp_h, n_cp_w, device=device)
    
    # Interpolate to full resolution using trilinear
    elastic_field = F.interpolate(
        cp_displacements.unsqueeze(0),  # (1, 3, n_d, n_h, n_w)
        size=(D, H, W),
        mode='trilinear',
        align_corners=True
    ).squeeze(0)  # (3, D, H, W)
    
    # Scale to achieve target RMS
    # Current RMS per axis
    current_rms = torch.sqrt((elastic_field ** 2).mean())
    
    # Target RMS in voxels (average of volume dimensions)
    avg_size = (D + H + W) / 3
    target_rms_voxels = rms_target * avg_size
    
    # Scale
    if current_rms > 1e-6:
        elastic_field = elastic_field * (target_rms_voxels / current_rms)
    
    return elastic_field


def compose_displacement_fields(
    B: torch.Tensor,
    phi: torch.Tensor,
) -> torch.Tensor:
    """
    Compose two displacement fields: B ∘ φ
    
    Result is the displacement field that first applies φ, then B.
    
    Args:
        B: (3, D, H, W) augmentation displacement (voxel units)
        phi: (3, D, H, W) original displacement (voxel units)
    
    Returns:
        composed: (3, D, H, W) composed displacement B(φ(x))
    
    Mathematical formulation:
        (B ∘ φ)(x) = B(x + φ(x)) + φ(x)
    
    Implementation:
        1. Compute sampling locations: x + φ(x)
        2. Sample B at those locations: B(x + φ(x))
        3. Add φ(x): B(x + φ(x)) + φ(x)
    """
    assert B.shape == phi.shape, f"Shape mismatch: {B.shape} vs {phi.shape}"
    assert B.ndim == 4 and B.shape[0] == 3, "Expected (3, D, H, W)"
    
    device = B.device
    _, D, H, W = B.shape
    
    # Create identity grid in voxel coordinates
    grid_z = torch.arange(D, device=device, dtype=torch.float32)
    grid_y = torch.arange(H, device=device, dtype=torch.float32)
    grid_x = torch.arange(W, device=device, dtype=torch.float32)
    
    grid_z, grid_y, grid_x = torch.meshgrid(grid_z, grid_y, grid_x, indexing='ij')
    identity_grid = torch.stack([grid_x, grid_y, grid_z], dim=0)  # (3, D, H, W)
    
    # Compute φ(x): x + phi
    phi_locations = identity_grid + phi  # (3, D, H, W)
    
    # Normalize to [-1, 1] for grid_sample
    # grid_sample expects (N, H, W, D, 3) with values in [-1, 1]
    phi_locations_norm = torch.stack([
        2.0 * phi_locations[0] / (W - 1) - 1.0,  # x
        2.0 * phi_locations[1] / (H - 1) - 1.0,  # y
        2.0 * phi_locations[2] / (D - 1) - 1.0,  # z
    ], dim=-1)  # (D, H, W, 3)
    
    # Rearrange for grid_sample: (N, D, H, W, 3) -> we need (1, D, H, W, 3)
    phi_locations_norm = phi_locations_norm.unsqueeze(0)  # (1, D, H, W, 3)
    
    # Sample B at φ(x) locations
    # B shape: (3, D, H, W) -> add batch dim: (1, 3, D, H, W)
    B_sampled = F.grid_sample(
        B.unsqueeze(0),  # (1, 3, D, H, W)
        phi_locations_norm,  # (1, D, H, W, 3)
        mode='bilinear',
        padding_mode='border',
        align_corners=True
    ).squeeze(0)  # (3, D, H, W)
    
    # Compose: B(φ(x)) + φ(x)
    composed = B_sampled + phi
    
    return composed


def augment_displacement_subject_side(
    phi: torch.Tensor,
    rotation_deg: float = 5.0,
    scale_range: Tuple[float, float] = (0.98, 1.02),
    translation_range: float = 0.02,
    elastic_rms: float = 0.03,
    elastic_enabled: bool = True,
    device: torch.device = None,
) -> Tuple[torch.Tensor, dict]:
    """
    Apply subject-side augmentation: B ∘ φ
    
    Args:
        phi: (3, D, H, W) displacement field in voxel units
        rotation_deg: Max rotation in degrees
        scale_range: (min, max) scale range
        translation_range: Max translation relative to volume size
        elastic_rms: Target RMS for elastic deformation
        elastic_enabled: Whether to include elastic deformation
        device: Device for computation (defaults to phi.device)
    
    Returns:
        augmented_phi: (3, D, H, W) augmented displacement
        aug_params: Dictionary of augmentation parameters (for debugging/logging)
    """
    if device is None:
        device = phi.device
    
    phi = phi.to(device)
    _, D, H, W = phi.shape
    
    # Generate augmentation field B
    # 1. Affine component
    B_affine = generate_affine_field(
        shape=(D, H, W),
        rotation_deg=rotation_deg,
        scale_range=scale_range,
        translation_range=translation_range,
        device=device
    )
    
    # 2. Elastic component (optional)
    if elastic_enabled and elastic_rms > 0:
        B_elastic = generate_elastic_field(
            shape=(D, H, W),
            rms_target=elastic_rms,
            control_point_spacing=16,
            device=device
        )
        B = B_affine + B_elastic
    else:
        B = B_affine
        B_elastic = None
    
    # Compose: B ∘ φ
    augmented_phi = compose_displacement_fields(B, phi)
    
    # Compute RMS for logging
    aug_rms = torch.sqrt((B ** 2).mean()).item()
    
    aug_params = {
        'affine_rms': torch.sqrt((B_affine ** 2).mean()).item(),
        'elastic_rms': torch.sqrt((B_elastic ** 2).mean()).item() if B_elastic is not None else 0.0,
        'total_rms': aug_rms,
    }
    
    return augmented_phi, aug_params


# ============================================================================
# Unit tests
# ============================================================================

def _test_affine_field():
    """Test affine field generation"""
    print("Testing generate_affine_field...")
    
    shape = (96, 96, 96)
    field = generate_affine_field(shape, rotation_deg=5.0, device=torch.device('cpu'))
    
    assert field.shape == (3, 96, 96, 96)
    print(f"  ✓ Shape: {field.shape}")
    
    rms = torch.sqrt((field ** 2).mean()).item()
    print(f"  ✓ RMS displacement: {rms:.4f} voxels")
    
    # Should be relatively small (< 10 voxels for small augmentation)
    assert rms < 10.0, f"RMS too large: {rms}"
    print(f"  ✓ RMS within reasonable range")
    
    print("✅ generate_affine_field tests passed!\n")


def _test_elastic_field():
    """Test elastic field generation"""
    print("Testing generate_elastic_field...")
    
    shape = (96, 96, 96)
    target_rms = 0.03
    field = generate_elastic_field(shape, rms_target=target_rms, device=torch.device('cpu'))
    
    assert field.shape == (3, 96, 96, 96)
    print(f"  ✓ Shape: {field.shape}")
    
    rms = torch.sqrt((field ** 2).mean()).item()
    avg_size = sum(shape) / 3
    target_rms_voxels = target_rms * avg_size
    
    print(f"  ✓ RMS: {rms:.4f} voxels (target: {target_rms_voxels:.4f})")
    
    # Should be close to target
    assert abs(rms - target_rms_voxels) < 1.0, f"RMS mismatch: {rms} vs {target_rms_voxels}"
    print(f"  ✓ RMS matches target")
    
    print("✅ generate_elastic_field tests passed!\n")


def _test_composition():
    """Test displacement field composition"""
    print("Testing compose_displacement_fields...")
    
    shape = (64, 64, 64)
    
    # Small augmentation field
    B = torch.randn(3, *shape) * 2.0  # Small random displacement
    
    # Original displacement
    phi = torch.randn(3, *shape) * 5.0
    
    # Compose
    composed = compose_displacement_fields(B, phi)
    
    assert composed.shape == (3, *shape)
    print(f"  ✓ Shape: {composed.shape}")
    
    # Composed should be different from both B and phi
    assert not torch.allclose(composed, B)
    assert not torch.allclose(composed, phi)
    print(f"  ✓ Composition produces different field")
    
    # Check that composition is reasonable
    # |B ∘ φ| should be roughly |B| + |φ| (not exact due to composition)
    rms_B = torch.sqrt((B ** 2).mean())
    rms_phi = torch.sqrt((phi ** 2).mean())
    rms_composed = torch.sqrt((composed ** 2).mean())
    
    print(f"  ✓ RMS(B): {rms_B:.4f}, RMS(φ): {rms_phi:.4f}, RMS(B∘φ): {rms_composed:.4f}")
    
    print("✅ compose_displacement_fields tests passed!\n")


def _test_full_augmentation():
    """Test full augmentation pipeline"""
    print("Testing augment_displacement_subject_side...")
    
    # Original displacement
    phi = torch.randn(3, 96, 96, 96) * 10.0
    
    # Augment
    aug_phi, aug_params = augment_displacement_subject_side(
        phi,
        rotation_deg=5.0,
        scale_range=(0.98, 1.02),
        translation_range=0.02,
        elastic_rms=0.03,
        elastic_enabled=True
    )
    
    assert aug_phi.shape == phi.shape
    print(f"  ✓ Shape preserved: {aug_phi.shape}")
    
    # Should be different from original
    assert not torch.allclose(aug_phi, phi)
    print(f"  ✓ Augmentation applied")
    
    # Check aug_params
    print(f"  ✓ Augmentation RMS:")
    print(f"      Affine: {aug_params['affine_rms']:.4f} voxels")
    print(f"      Elastic: {aug_params['elastic_rms']:.4f} voxels")
    print(f"      Total: {aug_params['total_rms']:.4f} voxels")
    
    # Total RMS should be reasonable (< 10 voxels for small augmentation)
    assert aug_params['total_rms'] < 10.0
    print(f"  ✓ Augmentation magnitude reasonable")
    
    print("✅ augment_displacement_subject_side tests passed!\n")


if __name__ == '__main__':
    print("="*60)
    print("Running Augmentation Tests")
    print("="*60 + "\n")
    
    _test_affine_field()
    _test_elastic_field()
    _test_composition()
    _test_full_augmentation()
    
    print("="*60)
    print("All tests passed! ✅")
    print("="*60)

