"""
Momentum Contrast (MoCo) Components

Implements key components for contrastive learning:
- MomentumEncoder: Key encoder with momentum update
- FeatureQueue: FIFO queue for negative samples
- info_nce_loss: InfoNCE contrastive loss
"""

from .momentum_encoder import MomentumEncoder
from .feature_queue import FeatureQueue
from .nce import info_nce_loss

__all__ = [
    'MomentumEncoder',
    'FeatureQueue',
    'info_nce_loss',
]

