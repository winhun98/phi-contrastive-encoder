"""
AE + NCE Integrated Model

Combines:
- Encoder (with atlas prior conditioning)
- Decoder (for reconstruction)
- Projector (for contrastive learning)
- Atlas Prior Compressor
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn

from src.models.encoder_unet import EncoderUNet3D, EncoderUNet3DConfig
from src.models.decoder_unet import DecoderUNet3D, DecoderUNet3DConfig
from src.models.modules.projector import ProjectorMLP
from src.models.modules.prior import AtlasPriorCompressor, prior_dropout
from src.datasets.transforms import DisplacementTransform, TransformConfig


__all__ = ['AE_NCE_Model', 'AE_NCE_Config']


@dataclass
class AE_NCE_Config:
    """Configuration for AE+NCE model"""
    # Encoder
    encoder_in_ch: int = 14  # 6 (disp features: 3 + mag + logJ + curl) + 8 (prior)
    encoder_chs: tuple = (64, 128, 256, 512)
    z_dim: int = 256
    
    # Decoder
    decoder_out_ch: int = 3  # displacement field
    
    # Projector
    projector_hidden: int = 512
    projector_out: int = 128
    
    # Atlas Prior
    atlas_in_ch: int = 21
    atlas_c_prior: int = 8
    alpha: float = 0.25  # prior scaling factor
    dropout_channel: float = 0.2
    dropout_spatial: float = 0.2
    
    # Transform
    transform_cfg: Optional[TransformConfig] = None


class AE_NCE_Model(nn.Module):
    """
    Integrated model for contrastive autoencoder with atlas prior.
    
    Pipeline:
        1. Atlas (C_atlas, D, H, W) → AtlasPriorCompressor → (c_prior, D, H, W)
        2. Displacement (3, D, H, W) → Transform → (C_disp, D, H, W)
        3. Concat [disp_features, prior * alpha] → (C_in, D, H, W)
        4. Encoder → z (z_dim)
        5. Projector → z_proj (proj_dim) [for contrastive]
        6. Decoder → reconstruction (3, D, H, W)
    
    Args:
        cfg: AE_NCE_Config configuration
    
    Usage:
        >>> model = AE_NCE_Model(cfg)
        >>> 
        >>> # Prepare inputs
        >>> phi = ...  # (B, 3, D, H, W) displacement
        >>> atlas = ...  # (B, C_atlas, D, H, W) atlas probability
        >>> 
        >>> # Process
        >>> outputs = model(phi, atlas, prior_free=False, return_reconstruction=True)
        >>> # outputs: {'z', 'z_proj', 'recon'}
    """
    
    def __init__(self, cfg: AE_NCE_Config):
        super().__init__()
        self.cfg = cfg
        
        # Components
        self.atlas_compressor = AtlasPriorCompressor(
            in_channels=cfg.atlas_in_ch,
            c_prior=cfg.atlas_c_prior
        )
        
        self.encoder = EncoderUNet3D(
            EncoderUNet3DConfig(
                in_ch=cfg.encoder_in_ch,
                chs=cfg.encoder_chs,
                z_dim=cfg.z_dim,
            )
        )
        
        self.decoder = DecoderUNet3D(
            DecoderUNet3DConfig(
                out_ch=cfg.decoder_out_ch,
                chs=cfg.encoder_chs,  # Mirror encoder channels
            )
        )
        
        self.projector = ProjectorMLP(
            in_dim=cfg.z_dim,
            hidden_dim=cfg.projector_hidden,
            out_dim=cfg.projector_out,
        )
        
        # Transform (for preprocessing displacement fields)
        if cfg.transform_cfg is not None:
            self.transformer = DisplacementTransform(cfg.transform_cfg)
        else:
            # Default transform config
            self.transformer = DisplacementTransform(TransformConfig(
                add_magnitude=True,
                add_logj=True,
                add_curlnorm=True,
            ))
    
    def prepare_input(
        self,
        phi: torch.Tensor,
        atlas: torch.Tensor,
        prior_free: bool = False,
        apply_dropout: bool = False,
    ) -> torch.Tensor:
        """
        Prepare model input from displacement and atlas.
        
        Args:
            phi: (B, 3, D, H, W) displacement in voxel units
            atlas: (B, C_atlas, D, H, W) atlas probability maps
            prior_free: If True, set prior to zero (for view 2 in contrastive learning)
            apply_dropout: If True, apply prior dropout (training only)
        
        Returns:
            x: (B, C_in, D, H, W) preprocessed input
        """
        B = phi.shape[0]
        device = phi.device
        
        # 1. Transform displacement → features
        # Note: DisplacementTransform expects unbatched input, so process each sample
        disp_features_list = []
        for i in range(B):
            stats = self.transformer.fit(phi[i])  # Fit on single sample
            disp_feat = self.transformer.transform_full()  # (C_disp, D, H, W)
            disp_features_list.append(disp_feat)
        
        disp_features = torch.stack(disp_features_list, dim=0).to(device)  # (B, C_disp, D, H, W)
        
        # 2. Process atlas prior
        if prior_free:
            # Prior-free view: zero prior
            prior_emb = torch.zeros(
                B, self.cfg.atlas_c_prior, *phi.shape[2:],
                device=device, dtype=phi.dtype
            )
        else:
            # Compress atlas
            prior_emb = self.atlas_compressor(atlas)  # (B, c_prior, D, H, W)
            
            # Apply dropout (training only)
            if apply_dropout and self.training:
                prior_emb = prior_dropout(
                    prior_emb,
                    p_channel=self.cfg.dropout_channel,
                    p_spatial=self.cfg.dropout_spatial,
                    training=True,
                )
            
            # Scale by alpha
            prior_emb = prior_emb * self.cfg.alpha
        
        # 3. Concatenate
        x = torch.cat([disp_features, prior_emb], dim=1)  # (B, C_disp+c_prior, D, H, W)
        
        return x
    
    def forward(
        self,
        phi: torch.Tensor,
        atlas: torch.Tensor,
        prior_free: bool = False,
        apply_dropout: bool = False,
        return_projection: bool = True,
        return_reconstruction: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            phi: (B, 3, D, H, W) displacement field
            atlas: (B, C_atlas, D, H, W) atlas probability maps
            prior_free: If True, use zero prior
            apply_dropout: If True, apply prior dropout
            return_projection: If True, compute z_proj for contrastive learning
            return_reconstruction: If True, compute reconstruction
        
        Returns:
            Dictionary with keys:
            - 'z': (B, z_dim) latent representation
            - 'z_proj': (B, proj_dim) projected features (if return_projection)
            - 'recon': (B, 3, D, H, W) reconstructed displacement (if return_reconstruction)
            - 'feat': (B, C4, D', H', W') bottleneck features
            - 'skips': list of skip connection features
        """
        # Prepare input
        x = self.prepare_input(phi, atlas, prior_free, apply_dropout)  # (B, C_in, D, H, W)
        
        # Encode
        enc_out = self.encoder(x)
        z = enc_out['z']          # (B, z_dim)
        feat = enc_out['feat']    # (B, C4, D', H', W')
        skips = enc_out['skips']  # [f0, f1, f2]
        
        outputs = {
            'z': z,
            'feat': feat,
            'skips': skips,
        }
        
        # Project (for contrastive learning)
        if return_projection:
            z_proj = self.projector(z)  # (B, proj_dim), L2 normalized
            outputs['z_proj'] = z_proj
        
        # Reconstruct (for autoencoder loss)
        if return_reconstruction:
            recon = self.decoder(feat, skips)  # (B, 3, D, H, W)
            outputs['recon'] = recon
        
        return outputs


# ============================================================================
# Unit tests
# ============================================================================

def _test_ae_nce_model():
    """Test AE_NCE_Model"""
    print("Testing AE_NCE_Model...")
    
    # Create config
    cfg = AE_NCE_Config(
        encoder_in_ch=14,  # 6 (disp features) + 8 (prior)
        encoder_chs=(32, 64, 128, 256),  # Smaller for testing
        z_dim=128,
        projector_hidden=256,
        projector_out=64,
        atlas_in_ch=21,
        atlas_c_prior=8,
        alpha=0.25,
    )
    
    # Create model
    model = AE_NCE_Model(cfg)
    model.eval()
    
    print(f"  ✓ Model created")
    print(f"    Encoder in_ch: {cfg.encoder_in_ch}")
    print(f"    Atlas: {cfg.atlas_in_ch} → {cfg.atlas_c_prior}")
    print(f"    Z dim: {cfg.z_dim}")
    print(f"    Proj dim: {cfg.projector_out}")
    
    # Test input
    B, D, H, W = 2, 96, 96, 96
    phi = torch.randn(B, 3, D, H, W)
    atlas = torch.rand(B, 21, D, H, W)  # Probabilities [0, 1]
    
    # Test forward pass
    with torch.no_grad():
        outputs = model(
            phi, atlas,
            prior_free=False,
            return_projection=True,
            return_reconstruction=True,
        )
    
    # Check outputs
    assert 'z' in outputs
    assert 'z_proj' in outputs
    assert 'recon' in outputs
    
    print(f"  ✓ Forward pass successful")
    print(f"    z shape: {outputs['z'].shape}")
    print(f"    z_proj shape: {outputs['z_proj'].shape}")
    print(f"    recon shape: {outputs['recon'].shape}")
    
    # Check shapes
    assert outputs['z'].shape == (B, cfg.z_dim)
    assert outputs['z_proj'].shape == (B, cfg.projector_out)
    assert outputs['recon'].shape == (B, 3, D, H, W)
    print(f"  ✓ Output shapes correct")
    
    # Check z_proj is normalized
    norms = torch.norm(outputs['z_proj'], p=2, dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    print(f"  ✓ z_proj is L2 normalized")
    
    # Test prior-free mode
    with torch.no_grad():
        outputs_pf = model(
            phi, atlas,
            prior_free=True,
            return_projection=False,
            return_reconstruction=True,
        )
    
    assert 'z' in outputs_pf
    assert 'recon' in outputs_pf
    assert 'z_proj' not in outputs_pf
    print(f"  ✓ Prior-free mode working")
    
    # Test prepare_input separately
    with torch.no_grad():
        x = model.prepare_input(phi, atlas, prior_free=False)
    
    assert x.shape == (B, cfg.encoder_in_ch, D, H, W)
    print(f"  ✓ prepare_input working: {x.shape}")
    
    # Test with prior-free
    with torch.no_grad():
        x_pf = model.prepare_input(phi, atlas, prior_free=True)
    
    # Check that prior channels are zero
    prior_channels = x_pf[:, -cfg.atlas_c_prior:, :, :, :]
    assert torch.allclose(prior_channels, torch.zeros_like(prior_channels))
    print(f"  ✓ Prior-free correctly zeroes prior channels")
    
    print("✅ AE_NCE_Model tests passed!\n")


def _test_gradients():
    """Test gradient flow"""
    print("Testing gradient flow...")
    
    cfg = AE_NCE_Config(
        encoder_in_ch=14,  # 6 + 8
        encoder_chs=(16, 32, 64, 128),  # Very small for speed
        z_dim=64,
        projector_hidden=128,
        projector_out=32,
    )
    
    model = AE_NCE_Model(cfg)
    model.train()
    
    # Small input (batch_size=2 to avoid BatchNorm1d issue)
    phi = torch.randn(2, 3, 48, 48, 48, requires_grad=True)
    atlas = torch.rand(2, 21, 48, 48, 48)
    
    # Forward
    outputs = model(phi, atlas)
    
    # Dummy loss
    loss = outputs['z'].sum() + outputs['z_proj'].sum() + outputs['recon'].sum()
    
    # Backward
    loss.backward()
    
    # Check gradients
    assert phi.grad is not None
    assert torch.isfinite(phi.grad).all()
    print(f"  ✓ Gradients flow to input")
    
    # Check model parameters have gradients
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"No gradient for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
    
    print(f"  ✓ All parameters have finite gradients")
    
    print("✅ Gradient flow tests passed!\n")


if __name__ == '__main__':
    print("="*60)
    print("Running AE_NCE_Model Tests")
    print("="*60 + "\n")
    
    _test_ae_nce_model()
    _test_gradients()
    
    print("="*60)
    print("All tests passed! ✅")
    print("="*60)

