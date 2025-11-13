# src/cli/train_contrastive_patch.py
"""
Patient-level Contrastive Learning Training Script

Trains a displacement field encoder using contrastive learning where:
- Positive pairs: MRI and CT from the same patient
- Negative pairs: MRI/CT from different patients

Usage:
  python -m src.cli.train_contrastive_patch --config configs/train_contrastive.yaml

Optional overrides:
  --override train.epochs=100 train.batch_size=16 optim.lr=1e-4
"""

from __future__ import annotations
import argparse
import os
import random
import yaml
from copy import deepcopy
from typing import Dict, Any, Optional, List

import torch
from torch.utils.data import DataLoader
import torch.multiprocessing as mp

from src.utils.seed import set_seed, configure_cudnn, worker_init_fn
from src.utils.misc import get_device
from src.utils.log import Logger

from src.datasets.transforms import TransformConfig
from src.datasets.sampler import SamplerConfig
from src.datasets.augmentation import AugmentConfig
from src.datasets.contrastive_dataset import (
    ContrastivePairDataset,
    ContrastivePairDatasetConfig,
    scan_patient_pairs,
    default_loader,
)

from src.models.ae_nce_model import AE_NCE_Model, AE_NCE_Config
from src.losses.ae_losses import AELossConfig
from src.losses.combined_loss import CombinedLossConfig
from src.train.optimizer import OptimConfig
from src.train.contrastive_loop import ContrastiveTrainer, ContrastiveTrainConfig


# ------------------ helpers ------------------

def load_yaml(path: str) -> Dict[str, Any]:
    with open(os.path.expanduser(path), "r") as f:
        return yaml.safe_load(f)


def apply_overrides(cfg: Dict[str, Any], overrides: Optional[List[str]]) -> Dict[str, Any]:
    """
    Minimal "a.b.c=val" override parser.
    """
    out = deepcopy(cfg)
    for ov in overrides or []:
        if "=" not in ov:
            continue
        k, v = ov.split("=", 1)
        try:
            v_parsed = yaml.safe_load(v)
        except Exception:
            v_parsed = v
        ref = out
        parts = k.split(".")
        for p in parts[:-1]:
            if p not in ref or not isinstance(ref[p], dict):
                ref[p] = {}
            ref = ref[p]
        ref[parts[-1]] = v_parsed
    return out


def split_patients_auto(patient_ids: List[str], ratio: float, seed: int) -> tuple[List[str], List[str]]:
    """
    Split patient IDs into train/val sets.
    
    Args:
        patient_ids: List of patient IDs
        ratio: Train ratio (e.g., 0.8 for 80% train)
        seed: Random seed for reproducibility
    
    Returns:
        (train_ids, val_ids)
    """
    random.seed(seed)
    ids = patient_ids[:]
    random.shuffle(ids)
    k = max(1, int(len(ids) * ratio))
    train, val = ids[:k], ids[k:]
    if len(val) == 0:
        val = train[-1:]
        train = train[:-1]
    return train, val


# ------------------ main ------------------

def main():
    parser = argparse.ArgumentParser(
        description="Patient-level contrastive learning for displacement fields"
    )
    parser.add_argument("--config", type=str, required=True, help="YAML config file")
    parser.add_argument("--override", type=str, nargs="*", default=None, help="Override config: key.subkey=val ...")
    args = parser.parse_args()

    # load config (+overrides)
    cfg_raw = load_yaml(args.config)
    cfg = apply_overrides(cfg_raw, args.override)

    # seeds / device
    seed = int(cfg["seed"])
    set_seed(seed)
    configure_cudnn(deterministic=True, benchmark=False)
    device = get_device(cfg["train"].get("device", None))
    
    if torch.cuda.is_available() and device.type == "cuda":
        try:
            mp.set_start_method("spawn", force=True)
        except RuntimeError:
            pass  # already set

    # logger
    log_cfg = cfg.get("log", {})
    logger = Logger(
        use_wandb=bool(log_cfg.get("use_wandb", False)),
        project=log_cfg.get("project", None),
        run_name=log_cfg.get("run_name", None)
    )

    # -------- scan patient pairs --------
    tensor_root = cfg["paths"]["tensor_root"]
    patient_pairs = scan_patient_pairs(tensor_root)
    
    if not patient_pairs:
        raise ValueError(f"No patient pairs found in {tensor_root}")
    
    all_patient_ids = sorted(patient_pairs.keys())
    print(f"[Dataset] Found {len(all_patient_ids)} patients with MRI/CT pairs")

    # -------- split patients --------
    split_file_train = cfg["paths"].get("train_split", None)
    split_file_val = cfg["paths"].get("val_split", None)
    
    if split_file_train and os.path.exists(split_file_train):
        # Load from split files
        with open(split_file_train, "r") as f:
            train_ids = [line.strip() for line in f if line.strip()]
        
        if split_file_val and os.path.exists(split_file_val):
            with open(split_file_val, "r") as f:
                val_ids = [line.strip() for line in f if line.strip()]
        else:
            # Use train as val if val not specified
            val_ids = train_ids
        
        print(f"[Dataset] Loaded splits from files: train={len(train_ids)}, val={len(val_ids)}")
    else:
        # Auto split
        ratio = float(cfg.get("data", {}).get("split_ratio", 0.8))
        train_ids, val_ids = split_patients_auto(all_patient_ids, ratio=ratio, seed=seed)
        print(f"[Dataset] Auto-split (ratio={ratio}): train={len(train_ids)}, val={len(val_ids)}")
    
    # Validate that all IDs exist in patient_pairs
    missing_train = [pid for pid in train_ids if pid not in patient_pairs]
    missing_val = [pid for pid in val_ids if pid not in patient_pairs]
    if missing_train:
        print(f"[WARNING] {len(missing_train)} train patients not found in tensor_root: {missing_train[:5]}")
        train_ids = [pid for pid in train_ids if pid in patient_pairs]
    if missing_val:
        print(f"[WARNING] {len(missing_val)} val patients not found in tensor_root: {missing_val[:5]}")
        val_ids = [pid for pid in val_ids if pid in patient_pairs]
    
    print(f"[Dataset] Final: train={len(train_ids)}, val={len(val_ids)}")

    # -------- datasets / loaders --------
    tcfg = TransformConfig(**cfg["transform"])
    scfg = SamplerConfig(**cfg["sampler"])
    
    # Augmentation config (optional)
    augment_cfg = None
    if "augmentation" in cfg and cfg["augmentation"].get("enable", False):
        # Remove 'enable' key before passing to AugmentConfig
        aug_params = {k: v for k, v in cfg["augmentation"].items() if k != "enable"}
        augment_cfg = AugmentConfig(**aug_params)
    
    pdcfg = ContrastivePairDatasetConfig(
        sampler=scfg,
        transform=tcfg,
        patches_per_patient=int(cfg["patch"].get("per_patient", 24)),
        cache_full_channels=bool(cfg["patch"].get("cache_full_channels", False)),
        cache_stats=bool(cfg["patch"].get("cache_stats", True)),
        augment=augment_cfg,
        atlas_root=cfg["paths"].get("atlas_root", None),
        atlas_file=cfg["paths"].get("atlas_file", "atlas_prob_21ch.pt"),
        atlas_channels=int(cfg.get("model", {}).get("atlas_in_ch", 21)),
        use_augmentation=bool(cfg.get("augmentation", {}).get("enable", True)),
    )

    # Keep augmentation on CPU to avoid DataLoader worker conflicts
    device_for_prep = torch.device("cpu")

    train_ds = ContrastivePairDataset(
        patient_ids=train_ids,
        patient_pairs=patient_pairs,
        cfg=pdcfg,
        loader=default_loader,
        energy_provider=None,  # Optional: implement energy-based sampling
        device_for_prep=device_for_prep,
    )
    train_ds.reseed(seed)

    val_ds = ContrastivePairDataset(
        patient_ids=val_ids,
        patient_pairs=patient_pairs,
        cfg=pdcfg,
        loader=default_loader,
        energy_provider=None,
        device_for_prep=device_for_prep,
    )
    val_ds.reseed(seed + 1)

    # DataLoader settings
    dl_num_workers = int(cfg["data"].get("num_workers", 4))
    persistent = bool(cfg["data"].get("persistent_workers", dl_num_workers > 0))
    prefetch_factor = int(cfg["data"].get("prefetch_factor", 2)) if dl_num_workers > 0 else None
    mp_ctx = mp.get_context("spawn") if (device.type == "cuda" and dl_num_workers > 0) else None

    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg["train"]["batch_size"]),
        shuffle=True,
        num_workers=dl_num_workers,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=worker_init_fn,
        persistent_workers=persistent,
        prefetch_factor=prefetch_factor,
        multiprocessing_context=mp_ctx,
    )
    
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg["train"].get("val_batch_size", cfg["train"]["batch_size"])),
        shuffle=False,
        num_workers=dl_num_workers,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=worker_init_fn,
        persistent_workers=persistent,
        prefetch_factor=prefetch_factor,
        multiprocessing_context=mp_ctx,
    )

    est_train_patches = len(train_ids) * pdcfg.patches_per_patient
    est_val_patches = len(val_ids) * pdcfg.patches_per_patient
    print(f"[Dataset] Estimated patches/epoch: train ≈ {est_train_patches}, val ≈ {est_val_patches}")

    # -------- model / loss / optim / trainer --------
    # Convert encoder_chs list to tuple if needed
    model_params = cfg["model"].copy()
    if "encoder_chs" in model_params and isinstance(model_params["encoder_chs"], list):
        model_params["encoder_chs"] = tuple(model_params["encoder_chs"])
    
    model_cfg = AE_NCE_Config(**model_params)
    model = AE_NCE_Model(model_cfg)

    # Loss config
    ae_loss_cfg = None
    if cfg.get("loss", {}).get("use_reconstruction", False):
        ae_loss_cfg = AELossConfig(**cfg["loss"].get("ae_loss", {}))
    
    loss_cfg = CombinedLossConfig(
        ae_loss_cfg=ae_loss_cfg,
        w_recon=float(cfg["loss"].get("w_recon", 1.0)),
        w_contrastive=float(cfg["loss"].get("w_contrastive", 1.0)),
        temperature=float(cfg["loss"].get("temperature", 0.1)),
        use_contrastive=bool(cfg["loss"].get("use_contrastive", True)),
        use_reconstruction=bool(cfg["loss"].get("use_reconstruction", False)),
    )
    
    optim_cfg = OptimConfig(**cfg["optim"])

    # Train config (filter only allowed keys)
    _train_allowed = {
        "epochs", "grad_clip", "amp", "ema_decay",
        "validate_every", "log_every", "accum_steps",
        "ckpt_dir", "ckpt_best_by", "max_nan_skip", "nan_skip_enabled",
        "use_queue", "queue_size", "momentum",
        "resume_ckpt",
    }
    train_cfg_kwargs = {k: v for k, v in cfg["train"].items() if k in _train_allowed}
    train_cfg = ContrastiveTrainConfig(**train_cfg_kwargs)

    trainer = ContrastiveTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_cfg=loss_cfg,
        optim_cfg=optim_cfg,
        train_cfg=train_cfg,
        device=device,
        logger=logger,
    )

    # Optional resume from checkpoint
    resume_ckpt = trainer.train_cfg.resume_ckpt
    if resume_ckpt:
        resume_ckpt = os.path.expanduser(resume_ckpt)
        if not os.path.isfile(resume_ckpt):
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_ckpt}")

        state = torch.load(resume_ckpt, map_location=device)
        trainer.model.load_state_dict(state["model"], strict=True)

        if "opt" in state and state["opt"] is not None:
            trainer.opt.load_state_dict(state["opt"])
        if "sched" in state and state["sched"] is not None:
            trainer.sched.load_state_dict(state["sched"])

        trainer.best_metric = float(state.get("best_metric", trainer.best_metric))
        trainer.global_step = int(state.get("step", trainer.global_step))
        trainer.global_epoch = int(state.get("epoch", trainer.global_epoch))

        if trainer.use_queue:
            if trainer.momentum_encoder is not None and "momentum_encoder" in state:
                trainer.momentum_encoder.encoder.load_state_dict(state["momentum_encoder"], strict=True)
            if trainer.queue is not None and "queue" in state:
                trainer.queue.load_state_dict(state["queue"])

        print(f"[Resume] Loaded checkpoint from {resume_ckpt} (epoch={state.get('epoch')}, step={state.get('step')})")

    # Training loop with per-epoch reseeding
    total_epochs = train_cfg.epochs
    start_epoch = trainer.global_epoch
    if start_epoch >= total_epochs:
        print(f"[Resume] Checkpoint already completed {start_epoch} epochs (target={total_epochs}). Nothing to do.")
        return

    for ep in range(start_epoch, total_epochs):
        train_ds.reseed(seed + ep)
        val_ds.reseed(seed + 10_000 + ep)
        
        # Run one epoch
        orig_epochs = trainer.train_cfg.epochs
        trainer.train_cfg.epochs = 1
        trainer.train()
        trainer.train_cfg.epochs = orig_epochs

    print("Training finished.")


if __name__ == "__main__":
    main()

