# src/train/loop.py
# Training loop for displacement-field AE on patches, with EMA/AMP/grad-accum and periodic validation.
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Optional, Dict

import torch
# --- 기존 import 중 amp 관련 라인들을 아래로 교체 ---
try:
    # PyTorch >= 2.0
    from torch.amp import autocast as _autocast, GradScaler as _GradScaler
    _HAS_TORCH_AMP = True
except Exception:
    # PyTorch < 2.0
    from torch.cuda.amp import autocast as _autocast, GradScaler as _GradScaler
    _HAS_TORCH_AMP = False

from torch.utils.data import DataLoader

from src.models.autoencoder import DisplacementAutoencoder, AutoEncoderConfig
from src.losses.ae_losses import AELoss, AELossConfig
from src.train.optimizer import OptimConfig, build_optimizer, build_scheduler
from src.train.evaluate import eval_on_loader
from src.utils.misc import EMA, AverageMeter
from src.utils.log import Logger

@dataclass
class TrainConfig:
    epochs: int = 240
    grad_clip: float = 1.0
    amp: bool = True
    ema_decay: float = 0.999
    validate_every: int = 1           # epochs
    log_every: int = 50               # steps
    accum_steps: int = 1
    ckpt_dir: str = "checkpoints"
    ckpt_best_by: str = "val_total"   # or "val_mse", etc.
    max_nan_skip: int = 10            # max consecutive NaN batches before abort
    nan_skip_enabled: bool = True     # enable NaN detection & skip

class Trainer:
    def __init__(
        self,
        model: DisplacementAutoencoder,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        loss_cfg: AELossConfig,
        optim_cfg: OptimConfig,
        train_cfg: TrainConfig,
        device: torch.device,
        logger: Optional[Logger] = None,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_fn = AELoss(loss_cfg).to(device)
        self.optim_cfg = optim_cfg
        self.train_cfg = train_cfg
        self.device = device
        self.logger = logger or Logger()

        self.opt = build_optimizer(self.model, optim_cfg)
        total_steps = train_cfg.epochs * max(1, len(train_loader))
        self.sched = build_scheduler(self.opt, OptimConfig(
            **{**asdict(optim_cfg), "max_steps": total_steps}
        ))
        if _HAS_TORCH_AMP:
            # torch.amp.GradScaler 는 device 키워드 지원
            self.scaler = _GradScaler(
                enabled=train_cfg.amp,
                device=("cuda" if self.device.type == "cuda" else "cpu"),
            )
        else:
            # torch.cuda.amp.GradScaler 는 device 인자 없음
            self.scaler = _GradScaler(enabled=train_cfg.amp)
        self.ema = EMA(self.model, decay=train_cfg.ema_decay) if train_cfg.ema_decay > 0 else None

        self.best_metric = float("inf")
        self.global_step = 0
        self.nan_skip_count = 0  # consecutive NaN batch counter
        self.global_epoch = 0    # track actual epoch number across multiple train() calls

    def _forward_loss(self, batch) -> Dict[str, torch.Tensor]:
        x = batch["x"].to(self.device, non_blocking=True)  # standardized features
        y = batch["y"].to(self.device, non_blocking=True)  # voxel-unit targets
        if _HAS_TORCH_AMP:
            ctx = _autocast(device_type=("cuda" if self.device.type == "cuda" else "cpu"),
                            enabled=self.train_cfg.amp)
        else:
            ctx = _autocast(enabled=self.train_cfg.amp)
        with ctx:
            out = self.model(x)
            y_hat = out["y_hat"]
            losses = self.loss_fn(y_hat, y)
        return losses

    def train(self):
        for epoch in range(1, self.train_cfg.epochs + 1):
            self.global_epoch += 1  # increment global epoch counter
            self.model.train()
            meter = {k: AverageMeter() for k in ["total","recon","smooth","jac_lower","div_match","curl_match"]}
            self.opt.zero_grad(set_to_none=True)

            for it, batch in enumerate(self.train_loader, 1):
                losses = self._forward_loss(batch)
                loss = losses["total"] / self.train_cfg.accum_steps

                # NaN detection & handling
                if self.train_cfg.nan_skip_enabled:
                    if not torch.isfinite(loss):
                        self.nan_skip_count += 1
                        print(f"[WARNING] NaN/Inf detected at step {self.global_step} (consecutive: {self.nan_skip_count}). Skipping batch.")
                        
                        # Check if exceeded max consecutive NaN
                        if self.nan_skip_count >= self.train_cfg.max_nan_skip:
                            print(f"[ERROR] Exceeded {self.train_cfg.max_nan_skip} consecutive NaN batches. Training aborted.")
                            print("Possible causes: numerical instability, corrupted data, or extreme values.")
                            print("Consider: reducing learning rate, disabling AMP, or checking data quality.")
                            raise RuntimeError("Training stopped due to persistent NaN losses.")
                        
                        # Skip this batch: zero gradients and continue
                        self.opt.zero_grad(set_to_none=True)
                        self.global_step += 1
                        continue
                    else:
                        # Reset counter on successful batch
                        self.nan_skip_count = 0

                self.scaler.scale(loss).backward()

                if it % self.train_cfg.accum_steps == 0:
                    if self.train_cfg.grad_clip and self.train_cfg.grad_clip > 0:
                        self.scaler.unscale_(self.opt)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.train_cfg.grad_clip)
                    self.scaler.step(self.opt)
                    self.scaler.update()
                    self.opt.zero_grad(set_to_none=True)
                    self.sched.step()

                    if self.ema is not None:
                        self.ema.update(self.model)

                # meters
                for k, v in losses.items():
                    meter[k].update(float(v.detach().item()))

                self.global_step += 1
                if self.global_step % self.train_cfg.log_every == 0:
                    log_payload = {f"train/{k}": m.avg for k, m in meter.items() if m.cnt > 0}
                    log_payload["lr/enc"] = self.opt.param_groups[0]["lr"]
                    if len(self.opt.param_groups) > 1:
                        log_payload["lr/dec"] = self.opt.param_groups[1]["lr"]
                    self.logger.log(log_payload, step=self.global_step)

            # end epoch: validation
            if (self.val_loader is not None) and (epoch % self.train_cfg.validate_every == 0):
                val_res = self.validate(use_ema=True)
                self._save_ckpts(self.global_epoch, val_res)  # use global epoch counter

    @torch.no_grad()
    def validate(self, use_ema: bool = True):
        # swap to EMA weights for eval if requested
        if use_ema and self.ema is not None:
            self.ema.store(self.model)
            self.ema.copy_to(self.model)

        res = eval_on_loader(self.model, self.val_loader or self.train_loader, self.loss_fn, device=self.device)
        # log
        payload = {f"val/{k}": v for k, v in res.losses.items()}
        payload.update({
            "val/jac_neg_ratio": res.jac_neg_ratio,
            "val/jac_logdet_p01": res.jac_p01
        })
        self.logger.log(payload, step=self.global_step)

        # restore original weights
        if use_ema and self.ema is not None:
            self.ema.restore(self.model)

        return res

    def _save_ckpts(self, epoch: int, val_res):
        import os
        os.makedirs(self.train_cfg.ckpt_dir, exist_ok=True)
        # criterion
        metric = val_res.losses.get("total", 0.0)
        is_best = metric < self.best_metric
        if is_best:
            self.best_metric = metric

        state = {
            "epoch": epoch,
            "step": self.global_step,
            "model": self.model.state_dict(),
            "opt": self.opt.state_dict(),
            "sched": self.sched.state_dict(),
            "best_metric": self.best_metric,
        }
        torch.save(state, f"{self.train_cfg.ckpt_dir}/last.pt")
        if is_best:
            torch.save(state, f"{self.train_cfg.ckpt_dir}/best.pt")
            self.logger.log({"ckpt/best_epoch": epoch, "ckpt/best_metric": metric}, step=self.global_step)
