# src/models/autoencoder.py
# Autoencoder wrapper for displacement-field reconstruction.
# Pairs EncoderUNet3D (backbone) with DecoderUNet3D (upsampling head).
#
# Input:
#   x : (B, C_in, P, P, P)  -- standardized feature tensor (e.g., 6ch, 96³)
# Output dict:
#   {
#     "y_hat": (B, 3, P, P, P),   # reconstructed voxel-unit displacement
#     "z":     (B, z_dim),        # latent
#     "mu":    (B, z_dim) or None,# VAE mean (if use_vae)
#     "logvar":(B, z_dim) or None # VAE log-variance (if use_vae)
#   }

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Dict

import torch
import torch.nn as nn

from src.models.encoder_unet import EncoderUNet3D, EncoderUNet3DConfig
from src.models.decoder_unet import DecoderUNet3D, DecoderUNet3DConfig


__all__ = ["DisplacementAutoencoder", "AutoEncoderConfig"]


@dataclass
class AutoEncoderConfig:
    # encoder / decoder configs
    enc: EncoderUNet3DConfig = EncoderUNet3DConfig()
    dec: DecoderUNet3DConfig = DecoderUNet3DConfig()
    # latent / VAE
    use_vae: bool = False
    z_dim: int = 256                 # must match enc.z_dim
    # regularization
    z_dropout: float = 0.0           # small dropout on z for stability (optional)


class DisplacementAutoencoder(nn.Module):
    def __init__(self, cfg: AutoEncoderConfig = AutoEncoderConfig()):
        super().__init__()
        self.cfg = cfg

        # ensure z_dim consistency
        if cfg.z_dim != cfg.enc.z_dim:
            raise ValueError(f"cfg.z_dim ({cfg.z_dim}) must match cfg.enc.z_dim ({cfg.enc.z_dim}).")

        self.encoder = EncoderUNet3D(cfg.enc)
        self.decoder = DecoderUNet3D(cfg.dec)

        # VAE heads (optional)
        if cfg.use_vae:
            self.fc_mu = nn.Linear(cfg.z_dim, cfg.z_dim)
            self.fc_logvar = nn.Linear(cfg.z_dim, cfg.z_dim)
        else:
            self.fc_mu = None
            self.fc_logvar = None

        self.z_dropout = nn.Dropout(p=cfg.z_dropout) if cfg.z_dropout > 0 else nn.Identity()

        # small projection back to bottleneck feature map if using VAE sampling
        # not strictly necessary since decoder consumes spatial feat from encoder,
        # but keep y_hat driven primarily by skips + bottleneck.
        # Here, we do NOT regenerate spatial feat from z; decoder uses encoder's feat/skips.

    @torch.no_grad()
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def _reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor) -> Dict[str, Optional[torch.Tensor]]:
        """
        x: (B, C_in, P, P, P), standardized features from transforms.
        """
        enc_out = self.encoder(x)                  # {"z", "feat", "skips"}
        z = enc_out["z"]

        if self.cfg.use_vae:
            mu = self.fc_mu(z)
            logvar = self.fc_logvar(z)
            z_smpl = self._reparameterize(mu, logvar)
            z_smpl = self.z_dropout(z_smpl)        # (B, z_dim)  (kept for downstream/probing)
            # Note: decoder does not take z directly; it uses encoder features (feat/skips).
            # This keeps reconstruction aligned with spatial pathway; KL loss handled externally.
            y_hat = self.decoder(enc_out["feat"], enc_out["skips"])
            return {"y_hat": y_hat, "z": z_smpl, "mu": mu, "logvar": logvar}
        else:
            z = self.z_dropout(z)
            y_hat = self.decoder(enc_out["feat"], enc_out["skips"])
            return {"y_hat": y_hat, "z": z, "mu": None, "logvar": None}
