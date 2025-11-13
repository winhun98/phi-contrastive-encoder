"""
Momentum Encoder for MoCo

Key encoder that is updated via exponential moving average of the query encoder.
"""

import torch
import torch.nn as nn
from copy import deepcopy


__all__ = ['MomentumEncoder']


class MomentumEncoder(nn.Module):
    """
    Momentum-updated encoder for contrastive learning (MoCo style).
    
    The key encoder is initialized as a copy of the query encoder and updated
    via exponential moving average:
        θ_key = m * θ_key + (1 - m) * θ_query
    
    Args:
        encoder: Query encoder module (will be copied)
        momentum: Momentum coefficient (default: 0.999)
    
    Usage:
        >>> query_encoder = MyEncoder()
        >>> key_encoder = MomentumEncoder(query_encoder, momentum=0.999)
        >>> 
        >>> # During training
        >>> with torch.no_grad():
        >>>     keys = key_encoder(x_key)
        >>> 
        >>> # Update momentum encoder
        >>> key_encoder.update(query_encoder)
    """
    
    def __init__(self, encoder: nn.Module, momentum: float = 0.999):
        super().__init__()
        self.momentum = momentum
        
        # Create a copy of the encoder for key encoding
        self.encoder = deepcopy(encoder)
        
        # Freeze parameters (no gradient computation)
        for param in self.encoder.parameters():
            param.requires_grad = False
    
    @torch.no_grad()
    def update(self, query_encoder: nn.Module):
        """
        Update key encoder parameters via exponential moving average.
        
        Args:
            query_encoder: Current query encoder with updated parameters
        """
        m = self.momentum
        
        # Update each parameter
        for param_q, param_k in zip(
            query_encoder.parameters(),
            self.encoder.parameters()
        ):
            param_k.data.mul_(m).add_(param_q.data, alpha=1.0 - m)
    
    @torch.no_grad()
    def forward(self, x):
        """
        Forward pass (no gradients computed)
        
        Args:
            x: Input tensor
        
        Returns:
            Output from key encoder
        """
        return self.encoder(x)


# ============================================================================
# Unit tests
# ============================================================================

def _test_momentum_encoder():
    """Test MomentumEncoder"""
    print("Testing MomentumEncoder...")
    
    # Create dummy encoder
    class DummyEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(10, 5)
        
        def forward(self, x):
            return self.fc(x)
    
    # Create query and key encoders
    query_encoder = DummyEncoder()
    key_encoder = MomentumEncoder(query_encoder, momentum=0.999)
    
    # Check that parameters are copied
    for p_q, p_k in zip(query_encoder.parameters(), key_encoder.encoder.parameters()):
        assert torch.allclose(p_q, p_k), "Initial parameters should be identical"
    print("  ✓ Parameters copied correctly")
    
    # Check that key encoder parameters don't require grad
    for param in key_encoder.encoder.parameters():
        assert not param.requires_grad, "Key encoder should not require gradients"
    print("  ✓ Key encoder frozen")
    
    # Simulate query encoder update (training step)
    x = torch.randn(4, 10)
    query_out = query_encoder(x)
    loss = query_out.sum()
    loss.backward()
    
    # Update query encoder parameters
    with torch.no_grad():
        for param in query_encoder.parameters():
            param.add_(param.grad, alpha=-0.01)  # Simple SGD step
        query_encoder.zero_grad()
    
    # Now parameters should be different
    params_diff = False
    for p_q, p_k in zip(query_encoder.parameters(), key_encoder.encoder.parameters()):
        if not torch.allclose(p_q, p_k):
            params_diff = True
            break
    assert params_diff, "Query encoder parameters should have changed"
    print("  ✓ Query encoder updated")
    
    # Update key encoder via momentum
    key_encoder.update(query_encoder)
    
    # Check momentum update
    # Key encoder should be closer to query encoder but not identical (due to momentum)
    max_diff = 0.0
    for p_q, p_k in zip(query_encoder.parameters(), key_encoder.encoder.parameters()):
        diff = (p_q - p_k).abs().max().item()
        max_diff = max(max_diff, diff)
    # Should be different (not exactly equal) but close (due to high momentum)
    assert max_diff > 1e-6, "After momentum update, should be different"
    assert max_diff < 0.1, "Should be close due to high momentum"
    print(f"  ✓ Momentum update working (max_diff={max_diff:.6f})")
    
    # Test forward pass (no gradients)
    with torch.no_grad():
        key_out = key_encoder(x)
    assert key_out.shape == (4, 5)
    assert not key_out.requires_grad
    print("  ✓ Forward pass working")
    
    print("✅ MomentumEncoder tests passed!\n")


if __name__ == '__main__':
    print("="*60)
    print("Running Momentum Encoder Tests")
    print("="*60 + "\n")
    
    _test_momentum_encoder()
    
    print("="*60)
    print("All tests passed! ✅")
    print("="*60)

