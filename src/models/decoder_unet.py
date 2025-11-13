# src/models/decoder_unet.py
# 3D UNet-style decoder (trilinear upsample + Conv) with skip connections.
# Pairs with EncoderUNet3D (src/models/encoder_unet.py).
#
# Input:
#   feat  : (B, C4, D/8, H/8, W/8)   # bottleneck feature from encoder
#   skips : [f0, f1, f2]              # f0:(B,C1,D,H,W), f1:(B,C2,D/2,H/2,W/2), f2:(B,C3,D/4,H/4,W/4)
# Output:
#   y_hat : (B, 3, D, H, W)           # reconstructed voxel-unit displacement (no activation)
#
# Notes:
#   - Uses GroupNorm + SiLU.
#   - Trilinear upsampling + 3x3 conv; concatenates skip features channel-wise.
#   - Channel plan mirrors the encoder's (C1,C2,C3,C4) = (64,128,256,512) by default.

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = ["DecoderUNet3D", "DecoderUNet3DConfig"]


# ------------------------- building blocks -------------------------

class ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1, groups: int | None = None):
        super().__init__()
        if groups is None:
            g = max(4, out_ch // 8)
            while out_ch % g != 0:
                g -= 1
        else:
            g = groups
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False)
        self.gn = nn.GroupNorm(g, out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.gn(self.conv(x)))


class UpBlock(nn.Module):
    """
    Upsample by factor 2, concat skip, then two ConvGNAct.
    """
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        """
        in_ch   : channels of the incoming (low-res) feature
        skip_ch : channels from the encoder skip at this scale
        out_ch  : output channels after two convs
        """
        super().__init__()
        self.conv1 = ConvGNAct(in_ch + skip_ch, out_ch, k=3, s=1, p=1)
        self.conv2 = ConvGNAct(out_ch, out_ch, k=3, s=1, p=1)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        # trilinear upsample to skip spatial size
        x = F.interpolate(x, size=skip.shape[2:], mode="trilinear", align_corners=True)
        x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


# ------------------------- config -------------------------

@dataclass
class DecoderUNet3DConfig:
    out_ch: int = 3                           # reconstruct displacement (ux,uy,uz)
    chs: Tuple[int, int, int, int] = (64, 128, 256, 512)  # (C1, C2, C3, C4) must match encoder
    # initialization
    kaiming_mode: str = "fan_out"
    kaiming_nonlinearity: str = "relu"


# ------------------------- decoder -------------------------

class DecoderUNet3D(nn.Module):
    """
    3-stage UNet decoder: up x3 with skip connections to reconstruct to encoder's input spatial size.
    Pairs with EncoderUNet3D which returns:
        - f0 @ full:   (B,C1,D,H,W)
        - f1 @ /2 :    (B,C2,D/2,H/2,W/2)
        - f2 @ /4 :    (B,C3,D/4,H/4,W/4)
        - feat bottl.: (B,C4,D/8,H/8,W/8)
    """
    def __init__(self, cfg: DecoderUNet3DConfig = DecoderUNet3DConfig()):
        super().__init__()
        self.cfg = cfg
        C1, C2, C3, C4 = cfg.chs

        # up from /8 -> /4 with skip f2 (C3)
        self.up2 = UpBlock(in_ch=C4, skip_ch=C3, out_ch=C3)
        # up from /4 -> /2 with skip f1 (C2)
        self.up1 = UpBlock(in_ch=C3, skip_ch=C2, out_ch=C2)
        # up from /2 -> /1 with skip f0 (C1)
        self.up0 = UpBlock(in_ch=C2, skip_ch=C1, out_ch=C1)

        # final head to 3 channels (displacement)
        self.head = nn.Conv3d(C1, cfg.out_ch, kernel_size=3, stride=1, padding=1, bias=True)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode=self.cfg.kaiming_mode, nonlinearity=self.cfg.kaiming_nonlinearity)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, feat: torch.Tensor, skips: List[torch.Tensor]) -> torch.Tensor:
        """
        feat  : (B, C4, D/8, H/8, W/8)
        skips : [f0, f1, f2] as described above
        returns:
          y_hat: (B, 3, D, H, W)
        """
        assert isinstance(skips, (list, tuple)) and len(skips) == 3, "skips must be [f0,f1,f2]"
        f0, f1, f2 = skips  # full, /2, /4

        x = self.up2(feat, f2)     # -> /4
        x = self.up1(x, f1)        # -> /2
        x = self.up0(x, f0)        # -> /1
        y_hat = self.head(x)       # (B,3,D,H,W)
        return y_hat
