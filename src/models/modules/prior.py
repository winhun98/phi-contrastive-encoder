"""
Atlas Prior Processing Module

Provides:
1. AtlasPriorCompressor: Compress multi-channel atlas probability maps
2. prior_dropout: Channel and spatial dropout for prior embeddings
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


__all__ = ['AtlasPriorCompressor', 'prior_dropout']


class AtlasPriorCompressor(nn.Module):
    """
    Compress atlas probability maps from C channels to c_prior channels.
    
    Pipeline:
    1. Logit transform: logit(p, eps=1e-6)
    2. Channel-wise z-normalization (batch statistics)
    3. 1x1x1 convolution: C -> c_prior
    
    Args:
        in_channels: Number of input atlas channels (e.g., 21 or 24)
        c_prior: Number of output prior embedding channels (e.g., 8)
    """
    
    def __init__(self, in_channels: int = 21, c_prior: int = 8):
        super().__init__()
        self.in_channels = in_channels
        self.c_prior = c_prior
        
        # 1x1x1 convolution for channel compression
        self.conv = nn.Conv3d(
            in_channels, 
            c_prior, 
            kernel_size=1, 
            stride=1, 
            padding=0,
            bias=True
        )
        
        # Small initialization for weak conditioning
        self._init_weights()
    
    def _init_weights(self):
        """Initialize with small weights for weak prior influence"""
        nn.init.normal_(self.conv.weight, mean=0.0, std=1e-3)
        if self.conv.bias is not None:
            nn.init.zeros_(self.conv.bias)
    
    def forward(self, atlas_prob: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            atlas_prob: (B, C, D, H, W) or (C, D, H, W) probability maps in [0, 1]
            eps: Small constant for numerical stability
        
        Returns:
            prior_emb: (B, c_prior, D, H, W) or (c_prior, D, H, W) compressed embeddings
        """
        # Handle unbatched input
        unbatched = atlas_prob.ndim == 4
        if unbatched:
            atlas_prob = atlas_prob.unsqueeze(0)  # (C,D,H,W) -> (1,C,D,H,W)
        
        B, C, D, H, W = atlas_prob.shape
        assert C == self.in_channels, \
            f"Expected {self.in_channels} channels, got {C}"
        
        # 1. Logit transform: inverse of sigmoid
        # logit(p) = log(p / (1 - p))
        # Clamp to avoid infinities
        atlas_prob = torch.clamp(atlas_prob, min=eps, max=1.0 - eps)
        x = torch.logit(atlas_prob, eps=eps)  # (B, C, D, H, W)
        
        # 2. Channel-wise z-normalization (batch statistics)
        # Compute mean and std over spatial dimensions for each channel
        # Shape: (B, C) for mean and std
        x_flat = x.view(B, C, -1)  # (B, C, D*H*W)
        mean = x_flat.mean(dim=2, keepdim=True)  # (B, C, 1)
        std = x_flat.std(dim=2, keepdim=True, unbiased=False)  # (B, C, 1)
        
        # Reshape for broadcasting
        mean = mean.view(B, C, 1, 1, 1)
        std = std.view(B, C, 1, 1, 1)
        
        # Normalize
        x = (x - mean) / (std + eps)  # (B, C, D, H, W)
        
        # 3. 1x1x1 convolution
        prior_emb = self.conv(x)  # (B, c_prior, D, H, W)
        
        # Remove batch dimension if input was unbatched
        if unbatched:
            prior_emb = prior_emb.squeeze(0)
        
        return prior_emb


def prior_dropout(
    x: torch.Tensor,
    p_channel: float = 0.2,
    p_spatial: float = 0.2,
    box_ratio: Tuple[float, float, float] = (0.3, 0.3, 0.3),
    training: bool = True,
) -> torch.Tensor:
    """
    Apply dropout to prior embeddings during training.
    
    Two types of dropout:
    1. Channel dropout: Randomly zero out entire channels
    2. Spatial dropout: Randomly zero out 3D box regions
    
    Args:
        x: (B, C, D, H, W) prior embeddings
        p_channel: Probability of dropping each channel
        p_spatial: Probability of applying spatial dropout
        box_ratio: (ratio_d, ratio_h, ratio_w) - size of dropout box relative to volume
        training: If False, return x unchanged
    
    Returns:
        x_dropped: (B, C, D, H, W) with dropout applied
    """
    if not training or (p_channel == 0 and p_spatial == 0):
        return x
    
    B, C, D, H, W = x.shape
    device = x.device
    x = x.clone()  # Don't modify in-place
    
    # 1. Channel dropout
    if p_channel > 0:
        # Generate channel mask: (B, C, 1, 1, 1)
        channel_mask = torch.bernoulli(
            torch.full((B, C, 1, 1, 1), 1 - p_channel, device=device)
        )
        x = x * channel_mask
    
    # 2. Spatial dropout (random 3D box)
    if p_spatial > 0:
        for b in range(B):
            if torch.rand(1).item() < p_spatial:
                # Random box size
                box_d = int(D * box_ratio[0])
                box_h = int(H * box_ratio[1])
                box_w = int(W * box_ratio[2])
                
                # Random box position
                start_d = torch.randint(0, D - box_d + 1, (1,)).item()
                start_h = torch.randint(0, H - box_h + 1, (1,)).item()
                start_w = torch.randint(0, W - box_w + 1, (1,)).item()
                
                # Zero out box region
                x[b, :, 
                  start_d:start_d+box_d,
                  start_h:start_h+box_h,
                  start_w:start_w+box_w] = 0.0
    
    return x


# ============================================================================
# Unit tests (can be run with pytest)
# ============================================================================

def _test_atlas_prior_compressor():
    """Test AtlasPriorCompressor module"""
    print("Testing AtlasPriorCompressor...")
    
    # Test with batched input
    compressor = AtlasPriorCompressor(in_channels=21, c_prior=8)
    x = torch.rand(2, 21, 96, 96, 96)  # Batched
    out = compressor(x)
    assert out.shape == (2, 8, 96, 96, 96), f"Expected (2, 8, 96, 96, 96), got {out.shape}"
    print(f"  ✓ Batched input: {x.shape} -> {out.shape}")
    
    # Test with unbatched input
    x_single = torch.rand(21, 96, 96, 96)
    out_single = compressor(x_single)
    assert out_single.shape == (8, 96, 96, 96), f"Expected (8, 96, 96, 96), got {out_single.shape}"
    print(f"  ✓ Unbatched input: {x_single.shape} -> {out_single.shape}")
    
    # Test with different size
    x_large = torch.rand(1, 21, 175, 175, 175)
    out_large = compressor(x_large)
    assert out_large.shape == (1, 8, 175, 175, 175)
    print(f"  ✓ Large input: {x_large.shape} -> {out_large.shape}")
    
    # Test gradients
    out = compressor(x)
    loss = out.sum()
    loss.backward()
    assert compressor.conv.weight.grad is not None
    print(f"  ✓ Gradients computed")
    
    print("✅ AtlasPriorCompressor tests passed!\n")


def _test_prior_dropout():
    """Test prior_dropout function"""
    print("Testing prior_dropout...")
    
    x = torch.ones(2, 8, 96, 96, 96)
    
    # Test training mode
    out_train = prior_dropout(x, p_channel=0.5, p_spatial=0.5, training=True)
    assert out_train.shape == x.shape
    assert (out_train == 0).any(), "Expected some zeros from dropout"
    print(f"  ✓ Training mode: {(out_train == 0).sum().item()} / {out_train.numel()} zeros")
    
    # Test eval mode (no dropout)
    out_eval = prior_dropout(x, p_channel=0.5, p_spatial=0.5, training=False)
    assert torch.allclose(out_eval, x), "Expected no change in eval mode"
    print(f"  ✓ Eval mode: unchanged")
    
    # Test channel dropout only
    out_ch = prior_dropout(x, p_channel=0.5, p_spatial=0.0, training=True)
    print(f"  ✓ Channel dropout: {(out_ch == 0).sum().item()} zeros")
    
    # Test spatial dropout only
    out_sp = prior_dropout(x, p_channel=0.0, p_spatial=1.0, training=True)
    assert (out_sp == 0).any(), "Expected some zeros from spatial dropout"
    print(f"  ✓ Spatial dropout: {(out_sp == 0).sum().item()} zeros")
    
    print("✅ prior_dropout tests passed!\n")


if __name__ == '__main__':
    """Run tests when executed as script"""
    print("="*60)
    print("Running Prior Module Tests")
    print("="*60 + "\n")
    
    _test_atlas_prior_compressor()
    _test_prior_dropout()
    
    print("="*60)
    print("All tests passed! ✅")
    print("="*60)

