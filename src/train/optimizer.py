# src/train/optimizer.py
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Iterable, Tuple, Dict, List

import torch
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR

from src.utils.misc import build_cosine_with_warmup_scheduler

@dataclass
class OptimConfig:
    lr_enc: float = 1e-4
    lr_dec: float = 5e-4
    weight_decay: float = 1e-2
    betas: Tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8
    # scheduler
    warmup_steps: int = 1000
    max_steps: int = 100_000

def _separate_params(model: torch.nn.Module) -> Dict[str, List[torch.nn.Parameter]]:
    enc_params: List[torch.nn.Parameter] = []
    dec_params: List[torch.nn.Parameter] = []
    other_params: List[torch.nn.Parameter] = []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("encoder."):
            enc_params.append(p)
        elif n.startswith("decoder."):
            dec_params.append(p)
        else:
            other_params.append(p)
    return {"enc": enc_params, "dec": dec_params, "other": other_params}

def build_optimizer(model: torch.nn.Module, cfg: OptimConfig) -> Optimizer:
    groups = _separate_params(model)
    param_groups = []
    if groups["enc"]:
        param_groups.append({"params": groups["enc"], "lr": cfg.lr_enc})
    if groups["dec"]:
        param_groups.append({"params": groups["dec"], "lr": cfg.lr_dec})
    if groups["other"]:
        # rare; e.g., VAE heads; default to decoder lr
        param_groups.append({"params": groups["other"], "lr": cfg.lr_dec})

    opt = AdamW(param_groups, lr=cfg.lr_dec, betas=cfg.betas, eps=cfg.eps, weight_decay=cfg.weight_decay)
    return opt

def build_scheduler(optimizer: Optimizer, cfg: OptimConfig) -> LambdaLR:
    return build_cosine_with_warmup_scheduler(optimizer, warmup_steps=cfg.warmup_steps, max_steps=cfg.max_steps)
