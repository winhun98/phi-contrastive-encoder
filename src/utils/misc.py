# src/utils/misc.py
from __future__ import annotations
import math
import time
from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

# -------- device / timer --------

def get_device(pref: str | None = None) -> torch.device:
    if pref is not None:
        return torch.device(pref)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

class Timer:
    def __enter__(self):
        self.t0 = time.time()
        return self
    def __exit__(self, exc_type, exc, tb):
        self.dt = time.time() - self.t0

# -------- EMA --------

class EMA:
    """Exponential Moving Average for model parameters."""
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow: Dict[str, torch.Tensor] = {}
        self.collected: Dict[str, torch.Tensor] = {}
        self.register(model)

    @torch.no_grad()
    def register(self, model: torch.nn.Module):
        self.shadow.clear()
        for n, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[n] = p.detach().clone()

    @torch.no_grad()
    def update(self, model: torch.nn.Module):
        d = self.decay
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            assert n in self.shadow
            self.shadow[n].mul_(d).add_(p.detach(), alpha=1.0 - d)

    @torch.no_grad()
    def store(self, model: torch.nn.Module):
        self.collected = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def copy_to(self, model: torch.nn.Module):
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.shadow:
                p.data.copy_(self.shadow[n].data)

    @torch.no_grad()
    def restore(self, model: torch.nn.Module):
        for n, p in model.named_parameters():
            if p.requires_grad and n in self.collected:
                p.data.copy_(self.collected[n].data)
        self.collected = {}

# -------- meters --------

class AverageMeter:
    def __init__(self):
        self.reset()
    def reset(self):
        self.sum = 0.0
        self.cnt = 0
    def update(self, val: float, n: int = 1):
        self.sum += float(val) * n
        self.cnt += n
    @property
    def avg(self) -> float:
        return self.sum / max(1, self.cnt)

# -------- schedulers --------

def cosine_with_warmup_lambda(current_step: int, *, warmup_steps: int, max_steps: int) -> float:
    if current_step < warmup_steps:
        return float(current_step) / max(1, warmup_steps)
    progress = (current_step - warmup_steps) / max(1, max_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * progress))

def build_cosine_with_warmup_scheduler(optimizer: Optimizer, warmup_steps: int, max_steps: int) -> LambdaLR:
    return LambdaLR(
        optimizer,
        lr_lambda=lambda step: cosine_with_warmup_lambda(step, warmup_steps=warmup_steps, max_steps=max_steps)
    )
