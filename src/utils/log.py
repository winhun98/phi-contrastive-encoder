# src/utils/log.py
# Minimal logger with optional WandB support.
from __future__ import annotations
from typing import Dict, Optional

import os
import json
import datetime as dt

class Logger:
    def __init__(self, use_wandb: bool = False, project: Optional[str] = None, run_name: Optional[str] = None):
        self.use_wandb = use_wandb
        self.wb = None
        if use_wandb:
            try:
                import wandb
                self.wb = wandb
                self.wb.init(project=project or "phi-ae", name=run_name)
            except Exception as e:
                print(f"[Logger] WandB init failed: {e}. Falling back to stdout.")
                self.use_wandb = False

    def log(self, payload: Dict, step: Optional[int] = None):
        if self.use_wandb and self.wb is not None:
            self.wb.log(payload, step=step)
        else:
            stamp = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{stamp}] step={step} | " + " ".join(f"{k}={v:.6f}" if isinstance(v, float) else f"{k}={v}" for k, v in payload.items()))
