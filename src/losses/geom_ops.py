# src/losses/geom_ops.py
# Geometry-aware 3D vector-field ops for displacement fields (PyTorch)
# All ops assume voxel spacing = 1 (1mm isotropic) and use central differences.
# Shapes:
#   - Scalar volume: (B, 1, D, H, W)
#   - Vector field (displacement): (B, 3, D, H, W)

from __future__ import annotations
import math
from typing import Tuple
import torch
import torch.nn.functional as F


# ------------------------- finite differences -------------------------

def _central_kernel_1d(device, dtype) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns 1D central-difference kernels for x,y,z axes:
      [-0.5, 0, 0.5] arranged for conv3d along W(x), H(y), D(z).
    Shapes:
      kx: (1,1,1,1,3), ky: (1,1,1,3,1), kz: (1,1,3,1,1)
    """
    k = torch.tensor([-0.5, 0.0, 0.5], device=device, dtype=dtype)
    kx = k.view(1, 1, 1, 1, 3)
    ky = k.view(1, 1, 1, 3, 1)
    kz = k.view(1, 1, 3, 1, 1)
    return kx, ky, kz


def _replicate_pad(u: torch.Tensor, axis: str) -> torch.Tensor:
    """
    Replicate padding for central differences.
    axis in {'x','y','z'}.
    """
    if axis == 'x':   # width (W)
        pad = (1, 1, 0, 0, 0, 0)
    elif axis == 'y': # height (H)
        pad = (0, 0, 1, 1, 0, 0)
    elif axis == 'z': # depth (D)
        pad = (0, 0, 0, 0, 1, 1)
    else:
        raise ValueError("axis must be one of {'x','y','z'}")
    return F.pad(u, pad, mode='replicate')


def grad_central_3d(u: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Central differences (replicate padding), keeping size.
    Input:
      u: (B, 1, D, H, W) scalar volume
    Returns:
      (gx, gy, gz) each (B, 1, D, H, W)
    """
    assert u.dim() == 5 and u.size(1) == 1, "u must be (B,1,D,H,W)"
    device, dtype = u.device, u.dtype
    kx, ky, kz = _central_kernel_1d(device, dtype)
    gx = F.conv3d(_replicate_pad(u, 'x'), kx)
    gy = F.conv3d(_replicate_pad(u, 'y'), ky)
    gz = F.conv3d(_replicate_pad(u, 'z'), kz)
    return gx, gy, gz


def vector_field_partials(disp: torch.Tensor):
    """
    All first-order partial derivatives of a vector field.
    Input:
      disp: (B, 3, D, H, W), components [ux, uy, uz]
    Returns:
      tuple of 9 tensors (B,1,D,H,W):
        dux_dx, dux_dy, dux_dz,
        duy_dx, duy_dy, duy_dz,
        duz_dx, duz_dy, duz_dz
    """
    assert disp.dim() == 5 and disp.size(1) == 3, "disp must be (B,3,D,H,W)"
    ux, uy, uz = disp[:, 0:1], disp[:, 1:2], disp[:, 2:3]
    dux_dx, dux_dy, dux_dz = grad_central_3d(ux)
    duy_dx, duy_dy, duy_dz = grad_central_3d(uy)
    duz_dx, duz_dy, duz_dz = grad_central_3d(uz)
    return (dux_dx, dux_dy, dux_dz,
            duy_dx, duy_dy, duy_dz,
            duz_dx, duz_dy, duz_dz)


# ------------------------- scalar/vector differential operators -------------------------

def divergence(disp: torch.Tensor) -> torch.Tensor:
    """
    div D = dux/dx + duy/dy + duz/dz
    Input:  disp (B,3,D,H,W)
    Return: (B,1,D,H,W)
    """
    dux_dx, _, _, _, duy_dy, _, _, _, duz_dz = vector_field_partials(disp)
    return dux_dx + duy_dy + duz_dz


def curl(disp: torch.Tensor) -> torch.Tensor:
    """
    curl D = [duz/dy - duy/dz, dux/dz - duz/dx, duy/dx - dux/dy]
    Input:  disp (B,3,D,H,W)
    Return: (B,3,D,H,W)
    """
    dux_dx, dux_dy, dux_dz, duy_dx, duy_dy, duy_dz, duz_dx, duz_dy, duz_dz = vector_field_partials(disp)
    cx = duz_dy - duy_dz
    cy = dux_dz - duz_dx
    cz = duy_dx - dux_dy
    return torch.cat([cx, cy, cz], dim=1)


def grad_frobenius_sq(disp: torch.Tensor) -> torch.Tensor:
    """
    ||∇D||_F^2 = sum of squares of all nine partials.
    Input:  disp (B,3,D,H,W)
    Return: (B,1,D,H,W)
    """
    parts = vector_field_partials(disp)
    acc = torch.zeros_like(parts[0])
    for t in parts:
        acc = acc + t * t
    return acc


def jacobian_log_det(disp: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """
    log|J| where J = I + ∇D  (finite differences, replicate padding)
    Input:  disp (B,3,D,H,W)
    Return: (B,1,D,H,W)  (log |det J|)
    
    Note: Enhanced numerical stability with tighter clamping to prevent NaN.
    """
    (dux_dx, dux_dy, dux_dz,
     duy_dx, duy_dy, duy_dz,
     duz_dx, duz_dy, duz_dz) = vector_field_partials(disp)

    Ixx = 1.0 + dux_dx; Ixy = dux_dy;     Ixz = dux_dz
    Iyx = duy_dx;     Iyy = 1.0 + duy_dy; Iyz = duy_dz
    Izx = duz_dx;     Izy = duz_dy;       Izz = 1.0 + duz_dz

    # 3x3 determinant (per-voxel)
    detJ = (
        Ixx * (Iyy * Izz - Iyz * Izy)
        - Ixy * (Iyx * Izz - Iyz * Izx)
        + Ixz * (Iyx * Izy - Iyy * Izx)
    )
    # Clamp to safe range: [eps, 1e4] to prevent extreme values in log
    detJ = detJ.clamp(min=eps, max=1e4)
    logJ = detJ.log()
    # Final safety: clamp log|J| to [-20, 20] to prevent overflow in loss computation
    logJ = logJ.clamp(min=-20.0, max=20.0)
    return logJ


# ------------------------- Gaussian smoothing (separable) -------------------------

def gaussian_blur_3d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """
    Separable 3D Gaussian blur with replicate padding.
    Input:
      x: (B,C,D,H,W)
      sigma: std in voxels; if <=0, returns x unchanged.
    """
    if sigma is None or sigma <= 0:
        return x

    device, dtype = x.device, x.dtype
    s = float(sigma)
    ksize = int(2 * math.ceil(3 * s) + 1)
    coords = torch.arange(ksize, device=device, dtype=dtype) - (ksize - 1) / 2
    ker = torch.exp(-0.5 * (coords / s) ** 2)
    ker = (ker / ker.sum()).to(dtype)

    C = x.size(1)
    # depth (D)
    kD = ker.view(1, 1, ksize, 1, 1).repeat(C, 1, 1, 1, 1)
    x = F.conv3d(F.pad(x, (0, 0, 0, 0, ksize // 2, ksize // 2), mode='replicate'), kD, groups=C)
    # height (H)
    kH = ker.view(1, 1, 1, ksize, 1).repeat(C, 1, 1, 1, 1)
    x = F.conv3d(F.pad(x, (0, 0, ksize // 2, ksize // 2, 0, 0), mode='replicate'), kH, groups=C)
    # width (W)
    kW = ker.view(1, 1, 1, 1, ksize).repeat(C, 1, 1, 1, 1)
    x = F.conv3d(F.pad(x, (ksize // 2, ksize // 2, 0, 0, 0, 0), mode='replicate'), kW, groups=C)
    return x


# ------------------------- convenience wrappers -------------------------

def magnitude(disp: torch.Tensor, keepdim: bool = True) -> torch.Tensor:
    """
    ||D||_2 per voxel.
    Input:  disp (B,3,D,H,W)
    Return: (B,1,D,H,W) if keepdim else (B,D,H,W)
    """
    mag = torch.sqrt((disp ** 2).sum(dim=1, keepdim=True).clamp_min(1e-12))
    return mag if keepdim else mag[:, 0]


def curl_norm(disp: torch.Tensor, keepdim: bool = True) -> torch.Tensor:
    """
    ||curl D||_2 per voxel.
    """
    c = curl(disp)
    cn = torch.sqrt((c ** 2).sum(dim=1, keepdim=True).clamp_min(1e-12))
    return cn if keepdim else cn[:, 0]


# ------------------------- quick self-check (optional) -------------------------

if __name__ == "__main__":
    # quick smoke tests on synthetic fields
    torch.manual_seed(0)
    B, D, H, W = 2, 20, 20, 20
    # pure translation: div=0, curl=0, log|J|=0
    t = torch.zeros(B, 3, D, H, W)
    t[:, 0] = 1.0  # ux = 1 everywhere
    print("div (translation) mean:", divergence(t).abs().mean().item())
    print("curl (translation) mean:", curl(t).abs().mean().item())
    print("log|J| (translation) mean:", jacobian_log_det(t).abs().mean().item())

    # random smooth field
    r = torch.randn(B, 3, D, H, W)
    r = gaussian_blur_3d(r, 1.5)
    print("magnitude:", magnitude(r).mean().item())
    print("grad Frobenius^2:", grad_frobenius_sq(r).mean().item())
