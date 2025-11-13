# src/train/contrastive_loop.py
"""
Training loop for Patient-level Contrastive Learning on Displacement Fields

Uses InfoNCE loss where:
- Positive pairs: MRI and CT from the same patient (query/key chosen randomly per batch)
- Negative pairs: MRI/CT from different patients within the batch
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Optional, Dict
import random

import torch
try:
    # PyTorch >= 2.0
    from torch.amp import autocast as _autocast, GradScaler as _GradScaler
    _HAS_TORCH_AMP = True
except Exception:
    # PyTorch < 2.0
    from torch.cuda.amp import autocast as _autocast, GradScaler as _GradScaler
    _HAS_TORCH_AMP = False

from torch.utils.data import DataLoader

from src.models.ae_nce_model import AE_NCE_Model, AE_NCE_Config
from src.losses.combined_loss import CombinedLoss, CombinedLossConfig
from src.train.optimizer import OptimConfig, build_optimizer, build_scheduler
from src.utils.misc import EMA, AverageMeter
from src.utils.log import Logger
from src.models.modules.moco.momentum_encoder import MomentumEncoder
from src.models.modules.moco.queue import FeatureQueue


@dataclass
class ContrastiveTrainConfig:
    epochs: int = 240
    grad_clip: float = 1.0
    amp: bool = True
    ema_decay: float = 0.999
    validate_every: int = 1           # epochs
    log_every: int = 50               # steps
    accum_steps: int = 1
    ckpt_dir: str = "checkpoints"
    ckpt_best_by: str = "val_contrastive"   # or "val_total"
    max_nan_skip: int = 10            # max consecutive NaN batches before abort
    nan_skip_enabled: bool = True     # enable NaN detection & skip
    # Contrastive-specific
    use_queue: bool = False           # Use MoCo-style queue (future enhancement)
    queue_size: int = 4096            # Queue size for negative samples
    momentum: float = 0.999           # Momentum for momentum encoder
    resume_ckpt: Optional[str] = None


class ContrastiveTrainer:
    """
    Trainer for patient-level contrastive learning.
    
    Supports:
    1. Pure contrastive pre-training (use_reconstruction=False in loss config)
    2. Joint contrastive + reconstruction training
    
    InfoNCE loss formulation:
    - Query: MRI embeddings from batch
    - Key (positive): CT embeddings from same patient
    - Key (negative): CT embeddings from different patients
    """
    
    def __init__(
        self,
        model: AE_NCE_Model,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        loss_cfg: CombinedLossConfig,
        optim_cfg: OptimConfig,
        train_cfg: ContrastiveTrainConfig,
        device: torch.device,
        logger: Optional[Logger] = None,
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_fn = CombinedLoss(loss_cfg).to(device)
        self.loss_cfg = loss_cfg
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
            self.scaler = _GradScaler(
                enabled=train_cfg.amp,
                device=("cuda" if self.device.type == "cuda" else "cpu"),
            )
        else:
            self.scaler = _GradScaler(enabled=train_cfg.amp)
        
        self.ema = EMA(self.model, decay=train_cfg.ema_decay) if train_cfg.ema_decay > 0 else None

        self.best_metric = float("inf")
        self.global_step = 0
        self.nan_skip_count = 0
        self.global_epoch = 0
        
        # MoCo components (optional)
        self.use_queue = train_cfg.use_queue
        self.momentum_encoder = None
        self.queue = None
        
        if self.use_queue:
            # Initialize momentum encoder (copy of main model)
            self.momentum_encoder = MomentumEncoder(
                self.model, 
                momentum=train_cfg.momentum
            ).to(device)
            
            # Initialize feature queue
            proj_dim = model.cfg.projector_out
            self.queue = FeatureQueue(
                dim=proj_dim,
                size=train_cfg.queue_size
            ).to(device)
            
            print(f"[MoCo] Enabled with queue_size={train_cfg.queue_size}, momentum={train_cfg.momentum}")
            print(f"[MoCo] Effective negative samples: batch + {train_cfg.queue_size}")

    def _forward_contrastive_loss(self, batch) -> Dict[str, torch.Tensor]:
        """
        Forward pass for contrastive learning.
        
        Batch contains:
          phi_mri: (B, 3, p, p, p) - MRI displacement patches
          phi_ct:  (B, 3, p, p, p) - CT displacement patches
          atlas:   (B, C, p, p, p) - Atlas probability patches
          meta:    {'patient': [str, ...], 'center': [(x,y,z), ...]}
        
        InfoNCE formulation (with per-sample random view assignment):
          - Query (q): MRI or CT embeddings (random per sample, not per batch)
          - Key (k+): the other modality from same patient (momentum encoder if MoCo enabled)
          - Negatives: queue entries (+ current batch keys when MoCo enabled)
        
        Each sample independently chooses which modality is query/key, preventing
        modality bias by ensuring the model cannot use modality as a shortcut.
        
        Loss = -log( exp(q·k+ / τ) / [exp(q·k+ / τ) + Σ exp(q·neg_i / τ)] )
        """
        phi_mri = batch["phi_mri"].to(self.device, non_blocking=True)  # (B, 3, p, p, p)
        phi_ct = batch["phi_ct"].to(self.device, non_blocking=True)    # (B, 3, p, p, p)
        atlas = batch["atlas"].to(self.device, non_blocking=True)      # (B, C, p, p, p)
        
        B = phi_mri.shape[0]
        
        # FIXED: Randomly mix MRI and CT for each sample independently
        # This prevents modality bias by ensuring the model cannot use modality as a shortcut
        swap_mask = torch.rand(B, device=self.device) > 0.5  # (B,) boolean mask
        swap_mask = swap_mask.view(B, 1, 1, 1, 1)  # (B, 1, 1, 1, 1) for broadcasting
        
        # Vectorized assignment: mix MRI and CT based on per-sample random mask
        # swap_mask==True: Query=CT, Key=MRI
        # swap_mask==False: Query=MRI, Key=CT
        phi_query = torch.where(swap_mask, phi_ct, phi_mri)
        phi_key = torch.where(swap_mask, phi_mri, phi_ct)
        
        if _HAS_TORCH_AMP:
            ctx = _autocast(device_type=("cuda" if self.device.type == "cuda" else "cpu"),
                            enabled=self.train_cfg.amp)
        else:
            ctx = _autocast(enabled=self.train_cfg.amp)
        
        with ctx:
            # Encode query view (main model)
            out_query = self.model(
                phi=phi_query,
                atlas=atlas,
                prior_free=False,
                apply_dropout=True,
                return_projection=True,
                return_reconstruction=self.loss_cfg.use_reconstruction,
            )
            z_query = out_query['z_proj']  # (B, proj_dim), L2 normalized
            
            # Encode key view (positive)
            if self.use_queue:
                # Momentum encoder processes keys without dropout
                with torch.no_grad():
                    out_key = self.momentum_encoder.encoder(
                        phi=phi_key,
                        atlas=atlas,
                        prior_free=False,
                        apply_dropout=False,  # No dropout for momentum encoder
                        return_projection=True,
                        return_reconstruction=False,  # No reconstruction from momentum encoder
                    )
                    z_key = out_key['z_proj']  # (B, proj_dim), L2 normalized
            else:
                # Fallback: use main model for keys when queue disabled
                out_key = self.model(
                    phi=phi_key,
                    atlas=atlas,
                    prior_free=False,
                    apply_dropout=True,
                    return_projection=True,
                    return_reconstruction=self.loss_cfg.use_reconstruction,
                )
                z_key = out_key['z_proj']  # (B, proj_dim), L2 normalized
            
            # Build negatives queue
            if self.use_queue:
                # MoCo strategy: use both current batch AND queue as negatives
                # Negatives = current batch (B samples) + queue (K past samples)
                # InfoNCE will handle diagonal masking for current batch
                batch_keys = z_key.t()  # (D, B)
                queue_keys = self.queue.queue  # (D, K)
                full_queue = torch.cat([batch_keys, queue_keys], dim=1)  # (D, B+K)
            else:
                # Standard batch-only contrastive: use all batch samples as negatives
                # (InfoNCE will handle positive pair extraction internally)
                full_queue = z_key.t()  # (proj_dim, B)
            
            # Compute contrastive loss
            losses = self.loss_fn(
                z_q=z_query,
                z_k=z_key,
                queue=full_queue,
                recon=out_query['recon'] if 'recon' in out_query else None,
                target=phi_query if self.loss_cfg.use_reconstruction else None,
            )
        
        # Update queue (after loss computation, no gradients needed)
        if self.use_queue:
            with torch.no_grad():
                # Enqueue current batch's CT features
                self.queue.enqueue_dequeue(z_key.detach())
        
        return losses

    def train(self):
        for epoch in range(1, self.train_cfg.epochs + 1):
            self.global_epoch += 1
            self.model.train()
            
            # Meters for logging
            meter = {k: AverageMeter() for k in ["total", "contrastive", "recon"]}
            self.opt.zero_grad(set_to_none=True)

            for it, batch in enumerate(self.train_loader, 1):
                losses = self._forward_contrastive_loss(batch)
                loss = losses["total"] / self.train_cfg.accum_steps

                # NaN detection & handling
                if self.train_cfg.nan_skip_enabled:
                    if not torch.isfinite(loss):
                        self.nan_skip_count += 1
                        print(f"[WARNING] NaN/Inf detected at step {self.global_step} (consecutive: {self.nan_skip_count}). Skipping batch.")
                        
                        if self.nan_skip_count >= self.train_cfg.max_nan_skip:
                            print(f"[ERROR] Exceeded {self.train_cfg.max_nan_skip} consecutive NaN batches. Training aborted.")
                            raise RuntimeError("Training stopped due to persistent NaN losses.")
                        
                        self.opt.zero_grad(set_to_none=True)
                        self.global_step += 1
                        continue
                    else:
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
                    
                    # Update momentum encoder (MoCo)
                    if self.use_queue and self.momentum_encoder is not None:
                        self.momentum_encoder.update(self.model)

                # meters
                for k, v in losses.items():
                    if k in meter:
                        meter[k].update(float(v.detach().item()))

                self.global_step += 1
                if self.global_step % self.train_cfg.log_every == 0:
                    log_payload = {f"train/{k}": m.avg for k, m in meter.items() if m.cnt > 0}
                    log_payload["lr"] = self.opt.param_groups[0]["lr"]
                    self.logger.log(log_payload, step=self.global_step)

            # end epoch: validation
            # Use global_epoch for validation check (not local epoch)
            if (self.val_loader is not None) and (self.global_epoch % self.train_cfg.validate_every == 0):
                val_res = self.validate(use_ema=True)
                self._save_ckpts(self.global_epoch, val_res)

    @torch.no_grad()
    def validate(self, use_ema: bool = True):
        # swap to EMA weights for eval if requested
        if use_ema and self.ema is not None:
            self.ema.store(self.model)
            self.ema.copy_to(self.model)

        self.model.eval()
        meter = {k: AverageMeter() for k in ["total", "contrastive", "recon"]}
        
        for batch in self.val_loader or self.train_loader:
            losses = self._forward_contrastive_loss(batch)
            
            for k, v in losses.items():
                if k in meter:
                    meter[k].update(float(v.detach().item()))
        
        # Prepare results
        results = {k: m.avg for k, m in meter.items() if m.cnt > 0}
        
        # log
        payload = {f"val/{k}": v for k, v in results.items()}
        self.logger.log(payload, step=self.global_step)

        # restore original weights and train mode
        if use_ema and self.ema is not None:
            self.ema.restore(self.model)
        
        self.model.train()  # Restore train mode

        return results

    def _save_ckpts(self, epoch: int, val_res):
        import os
        os.makedirs(self.train_cfg.ckpt_dir, exist_ok=True)
        
        # criterion
        metric = val_res.get(self.train_cfg.ckpt_best_by.replace("val_", ""), val_res.get("total", 0.0))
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
        
        # Save MoCo components if enabled
        if self.use_queue:
            if self.momentum_encoder is not None:
                state["momentum_encoder"] = self.momentum_encoder.encoder.state_dict()
            if self.queue is not None:
                state["queue"] = self.queue.state_dict()
        
        torch.save(state, f"{self.train_cfg.ckpt_dir}/last.pt")
        if is_best:
            torch.save(state, f"{self.train_cfg.ckpt_dir}/best.pt")
            self.logger.log({"ckpt/best_epoch": epoch, "ckpt/best_metric": metric}, step=self.global_step)

