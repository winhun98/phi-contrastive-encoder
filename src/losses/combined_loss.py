"""
Combined Loss for Contrastive Autoencoder

Combines:
- InfoNCE contrastive loss (for two views)
- Reconstruction loss (AELoss)
- Optional prior-conditioning regularization
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn

from src.losses.ae_losses import AELoss, AELossConfig
from src.models.modules.moco.nce import InfoNCELoss


__all__ = ['CombinedLossConfig', 'CombinedLoss']


@dataclass
class CombinedLossConfig:
    """Configuration for combined contrastive + reconstruction loss"""
    # Reconstruction loss
    ae_loss_cfg: AELossConfig = None
    w_recon: float = 1.0  # Weight for reconstruction loss
    
    # Contrastive loss
    w_contrastive: float = 1.0  # Weight for InfoNCE loss
    temperature: float = 0.1  # Temperature for InfoNCE
    
    # Training phase control
    use_contrastive: bool = True  # Enable contrastive loss
    use_reconstruction: bool = True  # Enable reconstruction loss
    
    def __post_init__(self):
        if self.ae_loss_cfg is None:
            self.ae_loss_cfg = AELossConfig()


class CombinedLoss(nn.Module):
    """
    Combined loss for contrastive autoencoder.
    
    Supports:
    1. Pure contrastive pre-training (use_reconstruction=False)
    2. Pure reconstruction (use_contrastive=False, standard AE)
    3. Joint training (both=True)
    
    Usage:
        >>> loss_fn = CombinedLoss(cfg)
        >>> 
        >>> # Contrastive pre-training phase
        >>> loss_dict = loss_fn(
        ...     z_q=z1_proj,  # Query projections
        ...     z_k=z2_proj,  # Key projections
        ...     queue=queue_features,
        ...     recon=None,   # No reconstruction
        ...     target=None
        ... )
        >>> 
        >>> # Joint training phase
        >>> loss_dict = loss_fn(
        ...     z_q=z1_proj,
        ...     z_k=z2_proj,
        ...     queue=queue_features,
        ...     recon=y_hat,  # Reconstructed displacement
        ...     target=y      # Target displacement
        ... )
    """
    
    def __init__(self, cfg: CombinedLossConfig):
        super().__init__()
        self.cfg = cfg
        
        # Reconstruction loss
        if cfg.use_reconstruction:
            self.ae_loss = AELoss(cfg.ae_loss_cfg)
        else:
            self.ae_loss = None
        
        # Contrastive loss
        if cfg.use_contrastive:
            self.nce_loss = InfoNCELoss(temperature=cfg.temperature)
        else:
            self.nce_loss = None
    
    def forward(
        self,
        z_q: Optional[torch.Tensor] = None,  # Query projections (B, D)
        z_k: Optional[torch.Tensor] = None,  # Key projections (B, D)
        queue: Optional[torch.Tensor] = None,  # Queue features (D, K)
        recon: Optional[torch.Tensor] = None,  # Reconstructed displacement (B, 3, D, H, W)
        target: Optional[torch.Tensor] = None,  # Target displacement (B, 3, D, H, W)
    ) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss.
        
        Args:
            z_q: Query projections from view 1 (B, proj_dim), L2 normalized
            z_k: Key projections from view 2 (B, proj_dim), L2 normalized
            queue: Feature queue (proj_dim, queue_size), L2 normalized
            recon: Reconstructed displacement field (B, 3, D, H, W)
            target: Target displacement field (B, 3, D, H, W)
        
        Returns:
            Dictionary with loss components and total loss.
        """
        losses = {}
        
        # 1. Contrastive loss
        if self.cfg.use_contrastive:
            if z_q is None or z_k is None or queue is None:
                # If contrastive inputs are missing, skip
                losses['contrastive'] = torch.tensor(0.0, device=recon.device if recon is not None else 'cpu')
            else:
                nce_loss = self.nce_loss(z_q, z_k, queue)
                losses['contrastive'] = self.cfg.w_contrastive * nce_loss
        
        # 2. Reconstruction loss
        if self.cfg.use_reconstruction:
            if recon is None or target is None:
                # If reconstruction inputs are missing, skip
                losses['recon'] = torch.tensor(0.0, device=z_q.device if z_q is not None else 'cpu')
                # Add dummy components for compatibility
                losses['recon_base'] = losses['recon']
                losses['smooth'] = losses['recon']
                losses['jac_lower'] = losses['recon']
                losses['div_match'] = losses['recon']
                losses['curl_match'] = losses['recon']
            else:
                ae_losses = self.ae_loss(recon, target)
                # Scale reconstruction losses
                for key, value in ae_losses.items():
                    if key == 'total':
                        losses['recon'] = self.cfg.w_recon * value
                    else:
                        losses[key] = value  # Keep individual components unscaled for logging
        
        # 3. Total loss
        total = torch.tensor(0.0, device=list(losses.values())[0].device)
        if 'contrastive' in losses:
            total = total + losses['contrastive']
        if 'recon' in losses:
            total = total + losses['recon']
        
        losses['total'] = total
        
        return losses


# ============================================================================
# Unit tests
# ============================================================================

def _test_combined_loss():
    """Test CombinedLoss in different modes"""
    print("Testing CombinedLoss...")
    
    B, D, H, W = 2, 48, 48, 48
    proj_dim = 64
    queue_size = 128
    
    # Create test data
    z_q = torch.randn(B, proj_dim)
    z_q = torch.nn.functional.normalize(z_q, dim=1)
    
    z_k = torch.randn(B, proj_dim)
    z_k = torch.nn.functional.normalize(z_k, dim=1)
    
    queue = torch.randn(proj_dim, queue_size)
    queue = torch.nn.functional.normalize(queue, dim=0)
    
    recon = torch.randn(B, 3, D, H, W) * 5.0  # Simulated reconstruction
    target = torch.randn(B, 3, D, H, W) * 5.0  # Simulated target
    
    # Test 1: Pure contrastive
    print("\n  Test 1: Pure contrastive (pre-training)")
    cfg_contrastive = CombinedLossConfig(
        use_contrastive=True,
        use_reconstruction=False,
        w_contrastive=1.0,
        temperature=0.1,
    )
    loss_fn = CombinedLoss(cfg_contrastive)
    losses = loss_fn(z_q=z_q, z_k=z_k, queue=queue)
    
    assert 'contrastive' in losses
    assert 'total' in losses
    assert torch.isfinite(losses['total'])
    print(f"    Contrastive loss: {losses['contrastive'].item():.4f}")
    print(f"    Total loss: {losses['total'].item():.4f}")
    print("    ✓ Pure contrastive mode working")
    
    # Test 2: Pure reconstruction
    print("\n  Test 2: Pure reconstruction (standard AE)")
    cfg_recon = CombinedLossConfig(
        use_contrastive=False,
        use_reconstruction=True,
        w_recon=1.0,
    )
    loss_fn = CombinedLoss(cfg_recon)
    losses = loss_fn(recon=recon, target=target)
    
    assert 'recon' in losses
    assert 'total' in losses
    assert torch.isfinite(losses['total'])
    print(f"    Recon loss: {losses['recon'].item():.4f}")
    print(f"    Total loss: {losses['total'].item():.4f}")
    print("    ✓ Pure reconstruction mode working")
    
    # Test 3: Joint training
    print("\n  Test 3: Joint training (contrastive + reconstruction)")
    cfg_joint = CombinedLossConfig(
        use_contrastive=True,
        use_reconstruction=True,
        w_contrastive=1.0,
        w_recon=1.0,
        temperature=0.1,
    )
    loss_fn = CombinedLoss(cfg_joint)
    losses = loss_fn(z_q=z_q, z_k=z_k, queue=queue, recon=recon, target=target)
    
    assert 'contrastive' in losses
    assert 'recon' in losses
    assert 'total' in losses
    assert torch.isfinite(losses['total'])
    print(f"    Contrastive loss: {losses['contrastive'].item():.4f}")
    print(f"    Recon loss: {losses['recon'].item():.4f}")
    print(f"    Total loss: {losses['total'].item():.4f}")
    print("    ✓ Joint training mode working")
    
    # Test 4: Gradient flow
    print("\n  Test 4: Gradient flow")
    z_q_raw = torch.randn(B, proj_dim, requires_grad=True)
    z_q_norm = torch.nn.functional.normalize(z_q_raw, dim=1)
    recon_grad = torch.randn(B, 3, D, H, W, requires_grad=True)
    
    loss_fn = CombinedLoss(cfg_joint)
    losses = loss_fn(z_q=z_q_norm, z_k=z_k, queue=queue, recon=recon_grad, target=target)
    losses['total'].backward()
    
    # Check gradient on leaf tensors
    assert z_q_raw.grad is not None
    assert recon_grad.grad is not None
    assert torch.isfinite(z_q_raw.grad).all()
    assert torch.isfinite(recon_grad.grad).all()
    print("    ✓ Gradients flow correctly")
    
    print("\n✅ CombinedLoss tests passed!")


if __name__ == '__main__':
    print("="*60)
    print("Running CombinedLoss Tests")
    print("="*60)
    
    _test_combined_loss()
    
    print("\n" + "="*60)
    print("All tests passed! ✅")
    print("="*60)

