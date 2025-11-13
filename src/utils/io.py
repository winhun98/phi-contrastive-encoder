# src/utils/io.py
# I/O helpers for this project:
#  - load/save displacement fields (3,175,175,175) from .pt/.npy
#  - read split files and build {subject_id: filepath} dicts
#  - checkpoint save/load (model/optimizer/scheduler/extra)
#  - small filesystem utilities

from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import torch
import numpy as np

# ----------------------------- filesystem -----------------------------

def ensure_dir(path: str) -> None:
    """Create directory if not exists."""
    if path and not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

def resolve_path(*parts: str) -> str:
    """Join and expand ~ to absolute path."""
    return os.path.abspath(os.path.expanduser(os.path.join(*parts)))

# ----------------------------- displacement I/O -----------------------------

TensorLike = Union[torch.Tensor, np.ndarray]

def load_disp(path: str, *, map_location: str = "cpu", dtype=torch.float32) -> torch.Tensor:
    """
    Load voxel-unit displacement from .pt or .npy.
    Returns: torch.Tensor (3,D,H,W) on CPU by default.
    """
    path = resolve_path(path)
    if path.endswith(".pt"):
        t = torch.load(path, map_location=map_location)
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{path} does not contain a torch.Tensor")
        t = t.detach().to(dtype=torch.float32)
        assert t.ndim == 4 and t.shape[0] == 3, f"bad disp tensor shape: {tuple(t.shape)}"
        return t.cpu() if map_location == "cpu" else t
    elif path.endswith(".npy"):
        a = np.load(path).astype("float32", copy=False)
        assert a.ndim == 4 and a.shape[0] == 3, f"bad disp npy shape: {a.shape}"
        return torch.from_numpy(a).to(dtype).cpu()
    else:
        raise ValueError(f"Unsupported file type: {path}")

def save_disp(path: str, disp: TensorLike) -> None:
    """
    Save displacement to .pt or .npy. Expects shape (3,D,H,W).
    """
    disp_t = torch.as_tensor(disp, dtype=torch.float32)
    assert disp_t.ndim == 4 and disp_t.shape[0] == 3, f"bad disp tensor shape: {tuple(disp_t.shape)}"
    path = resolve_path(path)
    ensure_dir(os.path.dirname(path))
    if path.endswith(".pt"):
        torch.save(disp_t.cpu(), path)
    elif path.endswith(".npy"):
        np.save(path, disp_t.cpu().numpy())
    else:
        raise ValueError(f"Unsupported file type for saving: {path}")

# ----------------------------- splits & volumes -----------------------------

def read_split(txt_path: str) -> List[str]:
    """
    Read split file: one subject_id per line.
    """
    txt_path = resolve_path(txt_path)
    with open(txt_path, "r") as f:
        ids = [ln.strip() for ln in f if ln.strip()]
    return ids

def build_volumes_from_split(
    raw_root: str,
    subject_ids: List[str],
    *,
    prefer_ext: Tuple[str, ...] = (".pt", ".npy"),
    filename_suffix: str = "_disp",
) -> Dict[str, str]:
    """
    Build {subject_id: filepath} mapping under raw_root, trying preferred extensions in order.
    Looks for files like: {raw_root}/{sid}{suffix}.pt  or .npy
    """
    raw_root = resolve_path(raw_root)
    out: Dict[str, str] = {}
    for sid in subject_ids:
        found = None
        for ext in prefer_ext:
            cand = os.path.join(raw_root, f"{sid}{filename_suffix}{ext}")
            if os.path.exists(cand):
                found = cand
                break
        if found is None:
            raise FileNotFoundError(f"No file for subject '{sid}' under {raw_root} with suffix '{filename_suffix}' and exts {prefer_ext}")
        out[sid] = found
    return out

# ----------------------------- checkpoints -----------------------------

@dataclass
class Checkpoint:
    epoch: int
    step: int
    model: dict
    opt: Optional[dict] = None
    sched: Optional[dict] = None
    best_metric: Optional[float] = None
    extra: Optional[dict] = None

def save_checkpoint(
    path: str,
    *,
    epoch: int,
    step: int,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    best_metric: Optional[float] = None,
    extra: Optional[dict] = None,
) -> None:
    """
    Save training state to a single .pt file.
    """
    path = resolve_path(path)
    ensure_dir(os.path.dirname(path))
    state = {
        "epoch": int(epoch),
        "step": int(step),
        "model": model.state_dict(),
        "opt": optimizer.state_dict() if optimizer is not None else None,
        "sched": scheduler.state_dict() if scheduler is not None else None,
        "best_metric": best_metric,
        "extra": extra or {},
    }
    torch.save(state, path)

def load_checkpoint(
    path: str,
    *,
    model: Optional[torch.nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    map_location: str = "cpu",
) -> Checkpoint:
    """
    Load checkpoint; optionally restore model/optimizer/scheduler.
    Returns a Checkpoint dataclass with raw dicts.
    """
    path = resolve_path(path)
    state = torch.load(path, map_location=map_location)
    if model is not None:
        model.load_state_dict(state["model"], strict=True)
    if optimizer is not None and state.get("opt") is not None:
        optimizer.load_state_dict(state["opt"])
    if scheduler is not None and state.get("sched") is not None:
        scheduler.load_state_dict(state["sched"])
    return Checkpoint(
        epoch=int(state.get("epoch", 0)),
        step=int(state.get("step", 0)),
        model=state.get("model", {}),
        opt=state.get("opt", None),
        sched=state.get("sched", None),
        best_metric=state.get("best_metric", None),
        extra=state.get("extra", {}),
    )
