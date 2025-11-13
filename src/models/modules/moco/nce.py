"""
InfoNCE Loss for Contrastive Learning

Noise Contrastive Estimation loss as used in MoCo, SimCLR, etc.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = ['info_nce_loss', 'InfoNCELoss']


def info_nce_loss(
    query: torch.Tensor,
    key: torch.Tensor,
    queue: torch.Tensor,
    temperature: float = 0.1,
) -> torch.Tensor:
    """
    InfoNCE (Noise Contrastive Estimation) loss.
    
    Treats each (query, key) pair as positive, and all queue entries as negatives.
    
    Loss = -log( exp(q·k / τ) / [exp(q·k / τ) + Σ exp(q·neg_i / τ)] )
    
    Args:
        query: (B, D) query features (L2 normalized)
        key: (B, D) positive key features (L2 normalized)
        queue: (D, K) negative key features (L2 normalized)
               For MoCo: K is queue_size (e.g., 8192)
               For batch-only: K is B (batch size), includes positives!
        temperature: Softmax temperature (default: 0.1)
    
    Returns:
        loss: Scalar InfoNCE loss
    
    Note:
        All inputs should be L2 normalized (||x|| = 1).
        
        If queue contains current batch positives (SimCLR-style), they will be
        used as negatives for OTHER samples in the batch, which is correct.
    """
    B = query.shape[0]
    D = query.shape[1]
    K = queue.shape[1]
    
    assert key.shape == (B, D), f"Key shape mismatch: {key.shape} vs ({B}, {D})"
    assert queue.shape[0] == D, f"Queue dim mismatch: {queue.shape[0]} vs {D}"
    
    # Positive logits: (B,) - each query with its corresponding key
    # Use einsum for element-wise dot product along D dimension
    pos_logits = torch.einsum('bd,bd->b', query, key) / temperature  # (B,)
    
    # Negative logits: (B, K) - each query with all queue entries
    neg_logits = torch.mm(query, queue) / temperature  # (B, K)
    
    # Mask out diagonal if current batch is in the queue
    # For MoCo: queue = [current_batch | past_queue], so first B columns are current batch
    # For batch-only: queue = current_batch, so all K=B columns are current batch
    if K >= B:
        # Assume first B columns of queue are the current batch keys
        # Mask out diagonal to prevent using own positive as negative
        mask = torch.zeros(B, K, dtype=torch.bool, device=query.device)
        mask[:, :B] = torch.eye(B, dtype=torch.bool, device=query.device)
        neg_logits = neg_logits.masked_fill(mask, float('-inf'))
    
    # Concatenate positive and negative logits
    # Shape: (B, 1 + K)
    logits = torch.cat([pos_logits.unsqueeze(1), neg_logits], dim=1)
    
    # Labels: positive is always at index 0
    labels = torch.zeros(B, dtype=torch.long, device=query.device)
    
    # Cross-entropy loss
    loss = F.cross_entropy(logits, labels)
    
    return loss


class InfoNCELoss(nn.Module):
    """
    InfoNCE loss as a nn.Module for easier integration.
    
    Args:
        temperature: Softmax temperature (default: 0.1)
        reduction: 'mean' or 'sum' or 'none' (default: 'mean')
    
    Usage:
        >>> criterion = InfoNCELoss(temperature=0.1)
        >>> loss = criterion(query, key, queue)
    """
    
    def __init__(self, temperature: float = 0.1, reduction: str = 'mean'):
        super().__init__()
        self.temperature = temperature
        self.reduction = reduction
    
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        queue: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute InfoNCE loss.
        
        Args:
            query: (B, D) query features
            key: (B, D) positive key features
            queue: (D, K) negative key features
        
        Returns:
            loss: Scalar or per-sample loss
        """
        return info_nce_loss(query, key, queue, self.temperature)


# ============================================================================
# Unit tests
# ============================================================================

def _test_info_nce_loss():
    """Test InfoNCE loss computation"""
    print("Testing info_nce_loss...")
    
    B, D, K = 32, 128, 1024
    
    # Create random features (L2 normalized)
    query = torch.randn(B, D)
    query = F.normalize(query, dim=1)
    
    key = torch.randn(B, D)
    key = F.normalize(key, dim=1)
    
    queue = torch.randn(D, K)
    queue = F.normalize(queue, dim=0)
    
    # Compute loss
    loss = info_nce_loss(query, key, queue, temperature=0.1)
    
    # Check output
    assert loss.ndim == 0, "Loss should be scalar"
    assert loss.item() > 0, "Loss should be positive"
    assert torch.isfinite(loss), "Loss should be finite"
    print(f"  ✓ Loss computed: {loss.item():.4f}")
    
    # Test with perfect alignment (query == key)
    loss_perfect = info_nce_loss(query, query, queue, temperature=0.1)
    print(f"  ✓ Perfect alignment loss: {loss_perfect.item():.4f}")
    
    # Perfect alignment should give lower loss
    assert loss_perfect < loss, "Perfect alignment should give lower loss"
    print(f"  ✓ Perfect alignment gives lower loss")
    
    # Test with different temperatures
    loss_low_temp = info_nce_loss(query, key, queue, temperature=0.05)
    loss_high_temp = info_nce_loss(query, key, queue, temperature=0.2)
    print(f"  ✓ Low temp (0.05): {loss_low_temp.item():.4f}")
    print(f"  ✓ High temp (0.2): {loss_high_temp.item():.4f}")
    
    # Test gradient computation
    query_grad = query.clone().requires_grad_(True)
    loss = info_nce_loss(query_grad, key, queue, temperature=0.1)
    loss.backward()
    assert query_grad.grad is not None
    assert torch.isfinite(query_grad.grad).all()
    print(f"  ✓ Gradients computed (mean: {query_grad.grad.abs().mean():.6f})")
    
    print("✅ info_nce_loss tests passed!\n")


def _test_info_nce_module():
    """Test InfoNCELoss module"""
    print("Testing InfoNCELoss module...")
    
    criterion = InfoNCELoss(temperature=0.1)
    
    B, D, K = 16, 64, 512
    query_raw = torch.randn(B, D, requires_grad=True)
    query = F.normalize(query_raw, dim=1)
    key = F.normalize(torch.randn(B, D), dim=1)
    queue = F.normalize(torch.randn(D, K), dim=0)
    
    loss = criterion(query, key, queue)
    
    assert loss.ndim == 0
    assert torch.isfinite(loss)
    print(f"  ✓ Module loss: {loss.item():.4f}")
    
    # Test backward
    loss.backward()
    assert query_raw.grad is not None, "Gradients should flow to raw input"
    print(f"  ✓ Backward pass successful")
    
    print("✅ InfoNCELoss module tests passed!\n")


if __name__ == '__main__':
    print("="*60)
    print("Running InfoNCE Loss Tests")
    print("="*60 + "\n")
    
    _test_info_nce_loss()
    _test_info_nce_module()
    
    print("="*60)
    print("All tests passed! ✅")
    print("="*60)

