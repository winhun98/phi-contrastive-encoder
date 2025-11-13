"""
Reparameterization-based Augmentation for Displacement Fields

Implements proper reparameterization: φ̃ = φ ∘ a^(-1), atlas̃ = atlas ∘ a^(-1)
where a is a shared transformation applied to all samples in a batch.

This preserves the coordinate meaning of displacement fields and atlas.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple, Optional
import torch
import torch.nn.functional as F
import numpy as np


__all__ = [
    'ReparamAugmentConfig',
    'generate_augmentation_field',
    'reparameterize_displacement_field',
    'transform_atlas',
]


@dataclass
class ReparamAugmentConfig:
    """Configuration for reparameterization-based augmentation"""
    rotation_deg: float = 5.0
    scale_range: Tuple[float, float] = (0.98, 1.02)
    translation_range: float = 0.02
    elastic_rms: float = 0.03
    elastic_grid_spacing: int = 8
    elastic_std: float = 0.5
    elastic_enabled: bool = True
    use_conjugate: bool = False  # If True, use a ∘ φ ∘ a^(-1) instead of φ ∘ a^(-1)


def generate_augmentation_field(
    shape: Tuple[int, int, int],
    rotation_deg: float = 5.0,
    scale_range: Tuple[float, float] = (0.98, 1.02),
    translation_range: float = 0.02,
    elastic_rms: float = 0.03,
    elastic_grid_spacing: int = 8,
    elastic_enabled: bool = True,
    device: torch.device = torch.device('cpu'),
    seed: Optional[int] = None,  # For deterministic generation
) -> torch.Tensor:
    """
    Generate augmentation field a: Ω_MNI → Ω_MNI
    
    Args:
        shape: (D, H, W) spatial dimensions
        rotation_deg: Maximum rotation in degrees
        scale_range: (min, max) scale factors per axis
        translation_range: Maximum translation relative to volume size
        elastic_rms: Target RMS for elastic deformation
        elastic_grid_spacing: Control point spacing for elastic deformation
        elastic_enabled: Whether to include elastic deformation
        device: Device to create tensor on
        seed: Random seed for deterministic generation (for batch sharing)
    
    Returns:
        a_field: (3, D, H, W) augmentation displacement field in voxel units
    """
    if seed is not None:
        # Set seed for deterministic generation
        rng_state = torch.get_rng_state()
        torch.manual_seed(seed)
    
    D, H, W = shape
    
    # Random affine parameters
    rot_x = (torch.rand(1) * 2 - 1) * rotation_deg * (np.pi / 180)
    rot_y = (torch.rand(1) * 2 - 1) * rotation_deg * (np.pi / 180)
    rot_z = (torch.rand(1) * 2 - 1) * rotation_deg * (np.pi / 180)
    
    scale_x = torch.rand(1) * (scale_range[1] - scale_range[0]) + scale_range[0]
    scale_y = torch.rand(1) * (scale_range[1] - scale_range[0]) + scale_range[0]
    scale_z = torch.rand(1) * (scale_range[1] - scale_range[0]) + scale_range[0]
    
    trans_x = (torch.rand(1) * 2 - 1) * translation_range * W
    trans_y = (torch.rand(1) * 2 - 1) * translation_range * H
    trans_z = (torch.rand(1) * 2 - 1) * translation_range * D
    
    # Build rotation matrices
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
    
    R = Rz @ Ry @ Rx
    S = torch.diag(torch.tensor([scale_x, scale_y, scale_z], dtype=torch.float32).squeeze())
    A = R @ S
    
    # Create coordinate grid (normalized to [-1, 1])
    grid_z = torch.linspace(-1, 1, D, device=device)
    grid_y = torch.linspace(-1, 1, H, device=device)
    grid_x = torch.linspace(-1, 1, W, device=device)
    
    grid_z, grid_y, grid_x = torch.meshgrid(grid_z, grid_y, grid_x, indexing='ij')
    coords = torch.stack([grid_x, grid_y, grid_z], dim=-1)  # (D, H, W, 3)
    
    # Apply affine transformation
    coords_flat = coords.reshape(-1, 3)
    A = A.to(device)
    transformed = coords_flat @ A.T
    transformed = transformed.reshape(D, H, W, 3)
    
    # Compute displacement (in normalized coords)
    disp_normalized = transformed - coords
    
    # Add translation
    trans = torch.tensor([trans_x / W * 2, trans_y / H * 2, trans_z / D * 2], device=device)
    disp_normalized = disp_normalized + trans.view(1, 1, 1, 3)
    
    # Convert to voxel units
    scale_factors = torch.tensor([W / 2, H / 2, D / 2], device=device).view(1, 1, 1, 3)
    a_affine = disp_normalized * scale_factors
    a_affine = a_affine.permute(3, 0, 1, 2)  # (3, D, H, W)
    
    # Add elastic component if enabled
    if elastic_enabled and elastic_rms > 0:
        # Generate elastic field
        spacing = elastic_grid_spacing if elastic_grid_spacing > 0 else 8
        n_cp_d = max(2, D // spacing)
        n_cp_h = max(2, H // spacing)
        n_cp_w = max(2, W // spacing)
        
        cp_displacements = torch.randn(3, n_cp_d, n_cp_h, n_cp_w, device=device)
        # Use trilinear for F.interpolate (different from grid_sample)
        a_elastic = F.interpolate(
            cp_displacements.unsqueeze(0),
            size=(D, H, W),
            mode='trilinear',
            align_corners=True
        ).squeeze(0)
        
        # Scale to target RMS
        current_rms = torch.sqrt((a_elastic ** 2).mean())
        avg_size = (D + H + W) / 3
        target_rms_voxels = elastic_rms * avg_size
        
        if current_rms > 1e-6:
            a_elastic = a_elastic * (target_rms_voxels / current_rms)
        
        a_field = a_affine + a_elastic
    else:
        a_field = a_affine
    
    if seed is not None:
        # Restore RNG state
        torch.set_rng_state(rng_state)
    
    return a_field


def compute_inverse_field(
    a: torch.Tensor,
) -> torch.Tensor:
    """
    Compute inverse field a^(-1) such that a^(-1)(a(x)) ≈ x
    
    For small displacements, approximate inverse: a^(-1) ≈ -a
    
    For larger displacements, use iterative method or direct inversion.
    Here we use the approximation for small augmentations.
    
    Args:
        a: (3, D, H, W) forward transformation field
    
    Returns:
        a_inv: (3, D, H, W) inverse transformation field
    """
    # For small augmentations, approximate: a^(-1) ≈ -a
    # This is valid when ||a|| is small relative to volume size
    a_inv = -a
    
    # TODO: For larger augmentations, implement proper inverse computation
    # using iterative method or direct inversion
    
    return a_inv


def reparameterize_displacement_field(
    phi: torch.Tensor,
    a: torch.Tensor,
    use_conjugate: bool = False,
) -> torch.Tensor:
    """
    Reparameterize displacement field: φ̃ = φ ∘ a^(-1)
    
    For conjugate transformation: φ̃ = a ∘ φ ∘ a^(-1)
    
    Args:
        phi: (3, D, H, W) displacement field φ: Ω_MNI → Ω_subject
        a: (3, D, H, W) augmentation field a: Ω_MNI → Ω_MNI
        use_conjugate: If True, use a ∘ φ ∘ a^(-1), else use φ ∘ a^(-1)
    
    Returns:
        phi_tilde: (3, D, H, W) reparameterized displacement field
    """
    assert phi.shape == a.shape, f"Shape mismatch: {phi.shape} vs {a.shape}"
    assert phi.ndim == 4 and phi.shape[0] == 3, "Expected (3, D, H, W)"
    
    device = phi.device
    _, D, H, W = phi.shape
    
    # Compute inverse field
    a_inv = compute_inverse_field(a)
    
    if use_conjugate:
        # Conjugate transformation: a ∘ φ ∘ a^(-1)
        # Step 1: Apply a^(-1) to coordinates: x' = x + a_inv(x)
        # Step 2: Sample φ at x': phi_at_x' = φ(x')
        # Step 3: Apply a to phi: a(phi_at_x')
        
        # Create identity grid
        grid_z = torch.arange(D, device=device, dtype=torch.float32)
        grid_y = torch.arange(H, device=device, dtype=torch.float32)
        grid_x = torch.arange(W, device=device, dtype=torch.float32)
        grid_z, grid_y, grid_x = torch.meshgrid(grid_z, grid_y, grid_x, indexing='ij')
        identity_grid = torch.stack([grid_x, grid_y, grid_z], dim=0)  # (3, D, H, W)
        
        # Apply a^(-1): x' = x + a_inv(x)
        x_prime = identity_grid + a_inv  # (3, D, H, W)
        
        # Normalize for grid_sample
        x_prime_norm = torch.stack([
            2.0 * x_prime[0] / (W - 1) - 1.0,
            2.0 * x_prime[1] / (H - 1) - 1.0,
            2.0 * x_prime[2] / (D - 1) - 1.0,
        ], dim=-1).unsqueeze(0)  # (1, D, H, W, 3)
        
        # Sample φ at x': φ(x')
        phi_at_xprime = F.grid_sample(
            phi.unsqueeze(0),
            x_prime_norm,
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        ).squeeze(0)  # (3, D, H, W)
        
        # Apply a to phi: a(φ(x'))
        phi_at_xprime_norm = torch.stack([
            2.0 * (identity_grid[0] + phi_at_xprime[0]) / (W - 1) - 1.0,
            2.0 * (identity_grid[1] + phi_at_xprime[1]) / (H - 1) - 1.0,
            2.0 * (identity_grid[2] + phi_at_xprime[2]) / (D - 1) - 1.0,
        ], dim=-1).unsqueeze(0)
        
        a_at_phixprime = F.grid_sample(
            a.unsqueeze(0),
            phi_at_xprime_norm,
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        ).squeeze(0)
        
        # Final: a(φ(x')) + φ(x')
        phi_tilde = a_at_phixprime + phi_at_xprime
        
    else:
        # Simple reparameterization: φ ∘ a^(-1)
        # Sample φ at locations transformed by a^(-1)
        
        # Create identity grid
        grid_z = torch.arange(D, device=device, dtype=torch.float32)
        grid_y = torch.arange(H, device=device, dtype=torch.float32)
        grid_x = torch.arange(W, device=device, dtype=torch.float32)
        grid_z, grid_y, grid_x = torch.meshgrid(grid_z, grid_y, grid_x, indexing='ij')
        identity_grid = torch.stack([grid_x, grid_y, grid_z], dim=0)  # (3, D, H, W)
        
        # Apply a^(-1) to coordinates: x' = x + a_inv(x)
        x_prime = identity_grid + a_inv  # (3, D, H, W)
        
        # Normalize for grid_sample
        x_prime_norm = torch.stack([
            2.0 * x_prime[0] / (W - 1) - 1.0,
            2.0 * x_prime[1] / (H - 1) - 1.0,
            2.0 * x_prime[2] / (D - 1) - 1.0,
        ], dim=-1).unsqueeze(0)  # (1, D, H, W, 3)
        
        # Sample φ at x': φ(x') = φ ∘ a^(-1)
        phi_tilde = F.grid_sample(
            phi.unsqueeze(0),
            x_prime_norm,
            mode='bilinear',
            padding_mode='border',
            align_corners=True
        ).squeeze(0)  # (3, D, H, W)
    
    return phi_tilde


def transform_atlas(
    atlas: torch.Tensor,
    a: torch.Tensor,
) -> torch.Tensor:
    """
    Transform atlas: atlas̃ = atlas ∘ a^(-1)
    
    Args:
        atlas: (C, D, H, W) atlas probability maps
        a: (3, D, H, W) augmentation field a: Ω_MNI → Ω_MNI
    
    Returns:
        atlas_tilde: (C, D, H, W) transformed atlas
    """
    assert atlas.ndim == 4, f"Expected (C, D, H, W), got {atlas.shape}"
    C, D, H, W = atlas.shape
    assert a.shape == (3, D, H, W), f"Shape mismatch: {a.shape} vs (3, {D}, {H}, {W})"
    
    device = atlas.device
    
    # Compute inverse field
    a_inv = compute_inverse_field(a)
    
    # Create identity grid
    grid_z = torch.arange(D, device=device, dtype=torch.float32)
    grid_y = torch.arange(H, device=device, dtype=torch.float32)
    grid_x = torch.arange(W, device=device, dtype=torch.float32)
    grid_z, grid_y, grid_x = torch.meshgrid(grid_z, grid_y, grid_x, indexing='ij')
    identity_grid = torch.stack([grid_x, grid_y, grid_z], dim=0)  # (3, D, H, W)
    
    # Apply a^(-1) to coordinates: x' = x + a_inv(x)
    x_prime = identity_grid + a_inv  # (3, D, H, W)
    
    # Normalize for grid_sample
    x_prime_norm = torch.stack([
        2.0 * x_prime[0] / (W - 1) - 1.0,
        2.0 * x_prime[1] / (H - 1) - 1.0,
        2.0 * x_prime[2] / (D - 1) - 1.0,
    ], dim=-1).unsqueeze(0)  # (1, D, H, W, 3)
    
    # Sample atlas at x': atlas(x') = atlas ∘ a^(-1)
    # Use bilinear interpolation for 3D (grid_sample doesn't support 'trilinear')
    atlas_tilde = F.grid_sample(
        atlas.unsqueeze(0),  # (1, C, D, H, W)
        x_prime_norm,  # (1, D, H, W, 3)
        mode='bilinear',
        padding_mode='border',
        align_corners=True
    ).squeeze(0)  # (C, D, H, W)
    
    # Renormalize probabilities (each channel should sum to 1)
    # Clip to avoid numerical issues
    atlas_tilde = torch.clamp(atlas_tilde, min=1e-6, max=1.0 - 1e-6)
    
    # Normalize per spatial location: sum over channels = 1
    channel_sum = atlas_tilde.sum(dim=0, keepdim=True)  # (1, D, H, W)
    atlas_tilde = atlas_tilde / (channel_sum + 1e-8)
    
    return atlas_tilde

