# src/cli/finetune_full.py
# Full-volume fine-tuning entrypoint (after patch-stage training).
# Usage:
#   python -m src.cli.finetune_full --config configs/finetune_full.yaml --ckpt checkpoints/best.pt

from __future__ import annotations
import argparse
import os
import yaml
from copy import deepcopy
from typing import Dict, Any

import torch
from torch.utils.data import DataLoader

from src.utils.seed import set_seed, configure_cudnn, worker_init_fn
from src.utils.misc import get_device
from src.utils.io import read_split, build_volumes_from_split, load_checkpoint
from src.utils.log import Logger

from src.datasets.transforms import TransformConfig
from src.datasets.dataset import FullVolDataset, FullDatasetConfig

from src.models.autoencoder import DisplacementAutoencoder, AutoEncoderConfig
from src.models.encoder_unet import EncoderUNet3DConfig
from src.models.decoder_unet import DecoderUNet3DConfig

from src.losses.ae_losses import AELossConfig
from src.train.optimizer import OptimConfig
from src.train.loop import Trainer, TrainConfig


def load_yaml(path: str) -> Dict[str, Any]:
    with open(os.path.expanduser(path), "r") as f:
        return yaml.safe_load(f)

def apply_overrides(cfg: Dict[str, Any], overrides: list[str]) -> Dict[str, Any]:
    out = deepcopy(cfg)
    for ov in overrides or []:
        if "=" not in ov: continue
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


def main():
    parser = argparse.ArgumentParser(description="Full-volume fine-tuning for displacement-field AE")
    parser.add_argument("--config", type=str, required=True, help="YAML config file (finetune_full.yaml)")
    parser.add_argument("--ckpt", type=str, required=True, help="Checkpoint from patch-stage (best.pt)")
    parser.add_argument("--override", type=str, nargs="*", default=None)
    args = parser.parse_args()

    cfg_raw = load_yaml(args.config)
    cfg = apply_overrides(cfg_raw, args.override)

    seed = int(cfg["seed"])
    set_seed(seed)
    configure_cudnn(deterministic=True, benchmark=False)
    device = get_device(cfg["train"].get("device", None))

    logger = Logger(use_wandb=bool(cfg["log"].get("use_wandb", False)),
                    project=cfg["log"].get("project", None),
                    run_name=cfg["log"].get("run_name", "finetune_full"))

    # splits / volumes
    paths = cfg["paths"]
    train_ids = read_split(paths["train_split"])
    val_ids   = read_split(paths.get("val_split", paths["train_split"]))
    volumes   = build_volumes_from_split(paths["raw_root"], train_ids + list(set(val_ids) - set(train_ids)))

    # datasets
    tcfg = TransformConfig(**cfg["transform"])
    fdcfg = FullDatasetConfig(transform=tcfg,
                              cache_full_channels=bool(cfg["full"].get("cache_full_channels", False)))
    train_ds = FullVolDataset(items=train_ids, volumes={k: volumes[k]}, cfg=fdcfg, loader=None,
                              device_for_prep=device if device.type == "cuda" else torch.device("cpu"))
    val_ds   = FullVolDataset(items=val_ids,   volumes={k: volumes[k]}, cfg=fdcfg, loader=None,
                              device_for_prep=device if device.type == "cuda" else torch.device("cpu"))

    # loaders (full volumes → 작은 배치 권장)
    train_loader = DataLoader(train_ds,
                              batch_size=int(cfg["train"]["batch_size"]),
                              shuffle=True,
                              num_workers=int(cfg["data"].get("num_workers", 2)),
                              pin_memory=(device.type == "cuda"),
                              worker_init_fn=worker_init_fn)
    val_loader   = DataLoader(val_ds,
                              batch_size=int(cfg["train"].get("val_batch_size", 1)),
                              shuffle=False,
                              num_workers=int(cfg["data"].get("num_workers", 2)),
                              pin_memory=(device.type == "cuda"),
                              worker_init_fn=worker_init_fn)

    # model (same config as patch-stage)
    enc_cfg = EncoderUNet3DConfig(**cfg["model"]["encoder"])
    dec_cfg = DecoderUNet3DConfig(**cfg["model"]["decoder"])
    ae_cfg  = AutoEncoderConfig(enc=enc_cfg, dec=dec_cfg, use_vae=bool(cfg["model"].get("use_vae", False)),
                                z_dim=int(cfg["model"].get("z_dim", enc_cfg.z_dim)),
                                z_dropout=float(cfg["model"].get("z_dropout", 0.0)))
    model = DisplacementAutoencoder(ae_cfg)

    # load checkpoint (weights only)
    _ = load_checkpoint(args.ckpt, model=model, map_location=str(device))

    # loss / optim / trainer
    loss_cfg = AELossConfig(**cfg["loss"])
    # fine-tune: often smaller LR (e.g., ×0.3); allow direct values from yaml
    optim_cfg = OptimConfig(**cfg["optim"])
    train_cfg = TrainConfig(**cfg["train"])

    trainer = Trainer(model=model,
                      train_loader=train_loader,
                      val_loader=val_loader,
                      loss_cfg=loss_cfg,
                      optim_cfg=optim_cfg,
                      train_cfg=train_cfg,
                      device=device,
                      logger=logger)

    trainer.train()
    print("Finetuning finished.")

if __name__ == "__main__":
    main()
