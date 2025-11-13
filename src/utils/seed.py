# src/utils/seed.py
from __future__ import annotations
import os
import random
import numpy as np
import torch

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

def configure_cudnn(deterministic: bool = True, benchmark: bool = False) -> None:
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = bool(benchmark)

def worker_init_fn(worker_id: int) -> None:
    """Use in DataLoader to keep workers deterministic."""
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)
