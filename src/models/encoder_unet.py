# src/models/encoder_unet.py
# 3D UNet-style encoder backbone (GN + SiLU) for displacement-field AE.
# Input:  (B, C_in, 96, 96, 96)   [default C_in=6]
# Output: {
#   "z":     (B, z_dim),                 # latent vector (after GAP + Linear)
#   "feat":  (B, C4, 12, 12, 12),        # bottleneck feature map
#   "skips": [f0, f1, f2]                # skip features for decoder
# }
# where C1=64, C2=128, C3=256, C4=512, and f0,f1,f2 are the outputs of stem, stage1, stage2 respectively.

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = ["EncoderUNet3D", "EncoderUNet3DConfig"]


# ------------------------- building blocks -------------------------

class ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, s: int = 1, p: int = 1, groups: int | None = None):
        super().__init__()
        if groups is None:
            # heuristic: ~8 channels per group, but at least 4 and divides out_ch
            g = max(4, out_ch // 8)
            # make g a divisor of out_ch
            while out_ch % g != 0:
                g -= 1
            groups = g
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False)
        self.gn = nn.GroupNorm(groups, out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.gn(self.conv(x)))


class ResBlock(nn.Module):
    """
    Two ConvGNAct with residual. If channel dims differ or stride>1, uses 1x1x1 projection on skip.
    """
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = ConvGNAct(in_ch, out_ch, k=3, s=stride, p=1)
        self.conv2 = ConvGNAct(out_ch, out_ch, k=3, s=1, p=1)
        self.need_proj = (in_ch != out_ch) or (stride != 1)
        self.proj = nn.Conv3d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False) if self.need_proj else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv1(x)
        y = self.conv2(y)
        s = self.proj(x)
        return y + s


# ------------------------- configuration -------------------------

@dataclass
class EncoderUNet3DConfig:
    in_ch: int = 6
    chs: Tuple[int, int, int, int] = (64, 128, 256, 512)  # C1..C4
    z_dim: int = 256
    # initialization
    kaiming_mode: str = "fan_out"
    kaiming_nonlinearity: str = "relu"  # SiLU close enough for He init


# ------------------------- encoder -------------------------

class EncoderUNet3D(nn.Module):
    """
    4-stage UNet-style encoder:
      Stem(Conv-Conv-Res) @96
      Stage1 Down @48
      Stage2 Down @24
      Stage3 Down @12  -> bottleneck
      GAP -> Linear -> z

    Notes:
      - GroupNorm + SiLU throughout.
      - Returns 'skips' = [stem_out, s1_out, s2_out] for decoder skip connections.
      - Designed to pair with a 3-level upsampling decoder back to 96³.
    """
    def __init__(self, cfg: EncoderUNet3DConfig = EncoderUNet3DConfig()):
        super().__init__()
        self.cfg = cfg
        C1, C2, C3, C4 = cfg.chs

        # Stem @96
        self.stem_conv1 = ConvGNAct(cfg.in_ch, C1, k=3, s=1, p=1)
        self.stem_conv2 = ConvGNAct(C1, C1, k=3, s=1, p=1)
        self.stem_res = ResBlock(C1, C1, stride=1)

        # Stage1 @96->48
        self.down1 = nn.Conv3d(C1, C2, kernel_size=3, stride=2, padding=1, bias=False)
        self.block1a = ResBlock(C2, C2, stride=1)
        self.block1b = ResBlock(C2, C2, stride=1)

        # Stage2 @48->24
        self.down2 = nn.Conv3d(C2, C3, kernel_size=3, stride=2, padding=1, bias=False)
        self.block2a = ResBlock(C3, C3, stride=1)
        self.block2b = ResBlock(C3, C3, stride=1)

        # Stage3 @24->12 (bottleneck)
        self.down3 = nn.Conv3d(C3, C4, kernel_size=3, stride=2, padding=1, bias=False)
        self.block3a = ResBlock(C4, C4, stride=1)
        self.block3b = ResBlock(C4, C4, stride=1)

        # Head: GAP -> Linear -> z
        self.gap = nn.AdaptiveAvgPool3d(1)
        self.proj = nn.Linear(C4, cfg.z_dim)

        self._init_weights()

    # weight init
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode=self.cfg.kaiming_mode, nonlinearity=self.cfg.kaiming_nonlinearity)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor | List[torch.Tensor]]:
        """
        x: (B, C_in, 96, 96, 96)   [works for any divisible-by-8 spatial size; shapes scale accordingly]
        """
        # stem
        x = self.stem_conv1(x)
        x = self.stem_conv2(x)
        f0 = self.stem_res(x)           # (B, C1, 96, 96, 96)

        # stage1
        x = self.down1(f0)              # (B, C2, 48, 48, 48)
        x = self.block1a(x)
        f1 = self.block1b(x)            # (B, C2, 48, 48, 48)

        # stage2
        x = self.down2(f1)              # (B, C3, 24, 24, 24)
        x = self.block2a(x)
        f2 = self.block2b(x)            # (B, C3, 24, 24, 24)

        # stage3 (bottleneck)
        x = self.down3(f2)              # (B, C4, 12, 12, 12)
        x = self.block3a(x)
        f3 = self.block3b(x)            # (B, C4, 12, 12, 12)

        # head
        h = self.gap(f3).flatten(1)     # (B, C4)
        z = self.proj(h)                # (B, z_dim)

        return {"z": z, "feat": f3, "skips": [f0, f1, f2]}


# small dependency for init (math.sqrt) without extra imports above
import math
