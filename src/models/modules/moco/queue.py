"""
Feature Queue for MoCo

FIFO queue to store negative sample features for contrastive learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = ['FeatureQueue']


class FeatureQueue(nn.Module):
    """
    FIFO queue for storing feature vectors (negative samples in MoCo).
    
    The queue stores K feature vectors of dimension D. When new features
    are enqueued, the oldest features are dequeued.
    
    Args:
        dim: Feature dimension (e.g., 128)
        size: Queue size (e.g., 65536)
    
    Usage:
        >>> queue = FeatureQueue(dim=128, size=65536)
        >>> 
        >>> # During training
        >>> with torch.no_grad():
        >>>     keys = encoder(x_key)  # (B, 128)
        >>>     keys = F.normalize(keys, dim=1)
        >>>     queue.enqueue_dequeue(keys)
        >>> 
        >>> # Use queue for contrastive loss
        >>> neg_logits = torch.mm(queries, queue.queue)  # (B, K)
    """
    
    def __init__(self, dim: int = 128, size: int = 65536):
        super().__init__()
        self.dim = dim
        self.size = size
        
        # Register queue as buffer (not a parameter, but saved in state_dict)
        # Shape: (D, K) - each column is a feature vector
        self.register_buffer(
            "queue",
            torch.randn(dim, size)
        )
        # Initialize with L2 normalized random vectors
        self.queue = F.normalize(self.queue, dim=0)
        
        # Queue pointer (tracks where to insert next)
        self.register_buffer(
            "queue_ptr",
            torch.zeros(1, dtype=torch.long)
        )
    
    @torch.no_grad()
    def enqueue_dequeue(self, keys: torch.Tensor):
        """
        Enqueue new keys and dequeue old ones (FIFO).
        
        Args:
            keys: (B, D) feature vectors (should be L2 normalized)
        """
        batch_size = keys.shape[0]
        
        assert keys.shape[1] == self.dim, \
            f"Key dimension mismatch: {keys.shape[1]} vs {self.dim}"
        
        ptr = int(self.queue_ptr)
        
        # Handle wrapping
        if ptr + batch_size <= self.size:
            # No wrapping needed
            self.queue[:, ptr:ptr + batch_size] = keys.T
        else:
            # Wrapping needed
            # First part: from ptr to end
            remaining = self.size - ptr
            self.queue[:, ptr:] = keys[:remaining].T
            
            # Second part: from beginning
            overflow = batch_size - remaining
            self.queue[:, :overflow] = keys[remaining:].T
        
        # Update pointer
        self.queue_ptr[0] = (ptr + batch_size) % self.size
    
    def get_queue(self) -> torch.Tensor:
        """
        Get the current queue.
        
        Returns:
            queue: (D, K) feature matrix
        """
        return self.queue.clone()


# ============================================================================
# Unit tests
# ============================================================================

def _test_feature_queue():
    """Test FeatureQueue"""
    print("Testing FeatureQueue...")
    
    # Create queue
    queue = FeatureQueue(dim=128, size=1000)
    
    # Check initialization
    assert queue.queue.shape == (128, 1000)
    assert queue.queue_ptr.item() == 0
    print(f"  ✓ Initialized: shape={queue.queue.shape}, ptr={queue.queue_ptr.item()}")
    
    # Check L2 normalization
    norms = torch.norm(queue.queue, dim=0)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5), \
        "Queue should be L2 normalized"
    print(f"  ✓ Initial queue L2 normalized: mean norm={norms.mean():.4f}")
    
    # Enqueue some keys
    keys1 = torch.randn(32, 128)
    keys1 = F.normalize(keys1, dim=1)
    
    queue.enqueue_dequeue(keys1)
    assert queue.queue_ptr.item() == 32
    print(f"  ✓ Enqueued 32 keys, ptr={queue.queue_ptr.item()}")
    
    # Check that keys are in the queue
    assert torch.allclose(queue.queue[:, :32], keys1.T, atol=1e-5)
    print(f"  ✓ Keys correctly stored")
    
    # Enqueue more keys
    keys2 = torch.randn(64, 128)
    keys2 = F.normalize(keys2, dim=1)
    queue.enqueue_dequeue(keys2)
    assert queue.queue_ptr.item() == 96
    print(f"  ✓ Enqueued 64 more keys, ptr={queue.queue_ptr.item()}")
    
    # Test wrapping
    # Fill up to near the end
    remaining_to_fill = 1000 - 96
    keys3 = torch.randn(remaining_to_fill + 50, 128)  # Overflow by 50
    keys3 = F.normalize(keys3, dim=1)
    queue.enqueue_dequeue(keys3)
    
    expected_ptr = (96 + remaining_to_fill + 50) % 1000
    assert queue.queue_ptr.item() == expected_ptr
    print(f"  ✓ Wrapping works, ptr={queue.queue_ptr.item()}")
    
    # Check that wrapped keys are at the beginning
    assert torch.allclose(queue.queue[:, :50], keys3[-50:].T, atol=1e-5)
    print(f"  ✓ Wrapped keys correctly stored at beginning")
    
    # Test get_queue
    queue_copy = queue.get_queue()
    assert torch.allclose(queue_copy, queue.queue)
    assert queue_copy.data_ptr() != queue.queue.data_ptr()  # Should be a copy
    print(f"  ✓ get_queue returns correct copy")
    
    print("✅ FeatureQueue tests passed!\n")


if __name__ == '__main__':
    print("="*60)
    print("Running Feature Queue Tests")
    print("="*60 + "\n")
    
    _test_feature_queue()
    
    print("="*60)
    print("All tests passed! ✅")
    print("="*60)

