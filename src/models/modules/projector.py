"""
Projector Head for Contrastive Learning

Projects encoder features into a lower-dimensional space for contrastive learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = ['ProjectorMLP']


class ProjectorMLP(nn.Module):
    """
    MLP projection head for contrastive learning.
    
    Architecture:
        Linear -> BatchNorm -> ReLU -> Linear -> L2 Normalize
    
    Args:
        in_dim: Input feature dimension (e.g., 256 from encoder)
        hidden_dim: Hidden layer dimension (default: 512)
        out_dim: Output projection dimension (default: 128)
    
    Usage:
        >>> projector = ProjectorMLP(in_dim=256, hidden_dim=512, out_dim=128)
        >>> z = encoder(x)  # (B, 256)
        >>> z_proj = projector(z)  # (B, 128), L2 normalized
    """
    
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 512,
        out_dim: int = 128,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        
        # MLP layers
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.bn = nn.BatchNorm1d(hidden_dim)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Linear(hidden_dim, out_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with L2 normalization.
        
        Args:
            x: (B, in_dim) input features
        
        Returns:
            z: (B, out_dim) projected and L2 normalized features
        """
        # MLP
        h = self.fc1(x)  # (B, hidden_dim)
        h = self.bn(h)
        h = self.relu(h)
        z = self.fc2(h)  # (B, out_dim)
        
        # L2 normalization
        z = F.normalize(z, dim=1, p=2)  # ||z|| = 1
        
        return z


# ============================================================================
# Unit tests
# ============================================================================

def _test_projector_mlp():
    """Test ProjectorMLP"""
    print("Testing ProjectorMLP...")
    
    # Create projector
    projector = ProjectorMLP(in_dim=256, hidden_dim=512, out_dim=128)
    
    # Test forward pass
    x = torch.randn(16, 256)
    z = projector(x)
    
    # Check output shape
    assert z.shape == (16, 128), f"Expected (16, 128), got {z.shape}"
    print(f"  ✓ Output shape: {z.shape}")
    
    # Check L2 normalization
    norms = torch.norm(z, p=2, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5), \
        "Output should be L2 normalized"
    print(f"  ✓ L2 normalized: mean norm={norms.mean():.6f}, std={norms.std():.6f}")
    
    # Test with different batch sizes (skip batch_size=1 in training mode)
    projector.eval()  # Use eval mode to avoid BatchNorm issues with batch_size=1
    with torch.no_grad():
        for batch_size in [1, 4, 32, 64]:
            x_test = torch.randn(batch_size, 256)
            z_test = projector(x_test)
            assert z_test.shape == (batch_size, 128)
            norms = torch.norm(z_test, p=2, dim=1)
            assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    projector.train()  # Back to training mode
    print(f"  ✓ Works with various batch sizes")
    
    # Test gradients
    x_grad = torch.randn(16, 256, requires_grad=True)
    z = projector(x_grad)
    loss = z.sum()
    loss.backward()
    assert x_grad.grad is not None
    assert torch.isfinite(x_grad.grad).all()
    print(f"  ✓ Gradients computed (mean: {x_grad.grad.abs().mean():.6f})")
    
    # Test eval mode (BatchNorm behavior)
    projector.eval()
    with torch.no_grad():
        z_eval = projector(x)
    assert z_eval.shape == (16, 128)
    print(f"  ✓ Eval mode working")
    
    # Test different dimensions
    projector_small = ProjectorMLP(in_dim=128, hidden_dim=256, out_dim=64)
    x_small = torch.randn(8, 128)
    z_small = projector_small(x_small)
    assert z_small.shape == (8, 64)
    print(f"  ✓ Different dimensions working: {x_small.shape} -> {z_small.shape}")
    
    print("✅ ProjectorMLP tests passed!\n")


def _test_projector_properties():
    """Test projector properties for contrastive learning"""
    print("Testing Projector properties...")
    
    projector = ProjectorMLP(in_dim=256, hidden_dim=512, out_dim=128)
    projector.eval()  # Use eval mode for batch_size=1
    
    # Test that similar inputs give similar outputs
    with torch.no_grad():
        x1 = torch.randn(1, 256)
        x2 = x1 + torch.randn(1, 256) * 0.01  # Small perturbation
        
        z1 = projector(x1)
        z2 = projector(x2)
    
        # Cosine similarity should be high
        cosine_sim = F.cosine_similarity(z1, z2, dim=1)
        print(f"  ✓ Similar inputs similarity: {cosine_sim.item():.4f}")
        
        # Test that different inputs give different outputs
        x3 = torch.randn(1, 256)
        z3 = projector(x3)
        
        cosine_sim_diff = F.cosine_similarity(z1, z3, dim=1)
        print(f"  ✓ Different inputs similarity: {cosine_sim_diff.item():.4f}")
        
        # Batch processing should be consistent
        x_batch = torch.cat([x1, x2, x3], dim=0)
        z_batch = projector(x_batch)
        
        assert torch.allclose(z_batch[0], z1, atol=1e-5)
        assert torch.allclose(z_batch[1], z2, atol=1e-5)
        assert torch.allclose(z_batch[2], z3, atol=1e-5)
        print(f"  ✓ Batch processing consistent")
    
    print("✅ Projector properties tests passed!\n")


if __name__ == '__main__':
    print("="*60)
    print("Running Projector Tests")
    print("="*60 + "\n")
    
    _test_projector_mlp()
    _test_projector_properties()
    
    print("="*60)
    print("All tests passed! ✅")
    print("="*60)

