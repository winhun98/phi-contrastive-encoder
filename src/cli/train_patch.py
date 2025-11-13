# src/cli/train_patch.py
# Patch-level training entrypoint for the displacement-field Autoencoder.
# Usage:
#   python -m src.cli.train_patch --config configs/train_patch.yaml
# Optional overrides:
#   --override train.epochs=100 train.batch_size=32 optim.lr_enc=5e-5
#
# 변경사항 요약:
# - 스플릿 파일이 없을 때 raw 폴더에서 자동 분할(옵션) 지원
# - .pt/.npy 로더 내장 (Dataset에 경로를 넘겨도 동작)
# - DataLoader 옵션(persistent_workers, prefetch_factor) 지원
# - 학습 시작 전 train/val 건수/패치 수 로그

from __future__ import annotations
import argparse
import os
import glob
import random
import yaml
from copy import deepcopy
from typing import Dict, Any, Optional, List

import numpy as np
import torch
from torch.utils.data import DataLoader
import torch.multiprocessing as mp


from src.utils.seed import set_seed, configure_cudnn, worker_init_fn
from src.utils.misc import get_device
from src.utils.io import read_split, build_volumes_from_split
from src.utils.log import Logger

from src.datasets.transforms import TransformConfig
from src.datasets.sampler import SamplerConfig
from src.datasets.dataset import PatchDataset, PatchDatasetConfig
from src.datasets.energy_cache import EnergyCache, EnergyCacheConfig

from src.models.autoencoder import DisplacementAutoencoder, AutoEncoderConfig
from src.models.encoder_unet import EncoderUNet3DConfig
from src.models.decoder_unet import DecoderUNet3DConfig

from src.losses.ae_losses import AELossConfig
from src.train.optimizer import OptimConfig
from src.train.loop import Trainer, TrainConfig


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

def scan_subjects_from_raw(raw_root: str, suffix: str = "_disp") -> List[str]:
    pats = glob.glob(os.path.join(raw_root, f"*{suffix}.pt")) + \
           glob.glob(os.path.join(raw_root, f"*{suffix}.npy"))
    sids = []
    for p in pats:
        base = os.path.basename(p)
        if base.endswith(f"{suffix}.pt"):
            sids.append(base[: -len(f"{suffix}.pt")])
        elif base.endswith(f"{suffix}.npy"):
            sids.append(base[: -len(f"{suffix}.npy")])
    return sorted(set(sids))

def split_ids_auto(sids: List[str], ratio: float, seed: int) -> tuple[List[str], List[str]]:
    random.seed(seed)
    s = sids[:]
    random.shuffle(s)
    k = max(1, int(len(s) * ratio))
    train, val = s[:k], s[k:]
    if len(val) == 0:
        val = train[-1:]
        train = train[:-1]
    return train, val

def default_loader(path: str) -> torch.Tensor:
    """
    Load (3,D,H,W) voxel-unit displacement from .pt/.npy on CPU float32.
    """
    if path.endswith(".pt"):
        t = torch.load(path, map_location="cpu")
        if not isinstance(t, torch.Tensor):
            raise TypeError(f"{path} does not contain a torch.Tensor")
        t = t.detach().cpu().float()
        assert t.ndim == 4 and t.shape[0] == 3, f"bad disp tensor shape: {tuple(t.shape)}"
        return t
    elif path.endswith(".npy"):
        a = np.load(path).astype("float32", copy=False)
        assert a.ndim == 4 and a.shape[0] == 3, f"bad disp npy shape: {a.shape}"
        return torch.from_numpy(a).cpu()
    else:
        raise ValueError(f"Unsupported file type: {path}")

def maybe_build_energy_provider(cfg_data: Dict[str, Any], volumes: Dict[str, str], device: torch.device):
    ecfg = cfg_data.get("energy_cache", None)
    if not ecfg or not ecfg.get("enable", False):
        return None
    cache = EnergyCache(EnergyCacheConfig(
        root=ecfg["root"],
        ext=ecfg.get("ext", ".pt"),
        sampler_cfg=SamplerConfig(
            patch_size=cfg_data["sampler"].get("patch_size", 96),
            margin=cfg_data["sampler"].get("margin", 8),
            mix_uniform_ratio=cfg_data["sampler"].get("mix_uniform_ratio", 0.6),
            energy_weights=tuple(ecfg.get("energy_weights", (1.0, 0.7, 0.3))),
            energy_preblur_sigma=ecfg.get("energy_preblur_sigma", 0.0),
            energy_half_res=ecfg.get("energy_half_res", True),
        ),
        device_for_compute=device if device.type == "cuda" else torch.device("cpu"),
    ))
    def provider(subject_id: str):
        return cache.get(subject_id, volumes[subject_id])
    return provider


# ------------------ main ------------------

def main():
    parser = argparse.ArgumentParser(description="Patch-level training for displacement-field AE")
    parser.add_argument("--config", type=str, required=True, help="YAML config file (train_patch.yaml)")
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
            pass  # 이미 설정된 경우 무시

    # logger
    log_cfg = cfg.get("log", {})
    logger = Logger(use_wandb=bool(log_cfg.get("use_wandb", False)),
                    project=log_cfg.get("project", None),
                    run_name=log_cfg.get("run_name", None))

    # -------- splits / volumes (with optional auto split) --------
    paths = cfg["paths"]
    raw_root  = paths["raw_root"]
    train_txt = paths.get("train_split")
    val_txt   = paths.get("val_split")

    auto_flag = bool(cfg.get("data", {}).get("auto_split", False))
    ratio     = float(cfg.get("data", {}).get("auto_split_ratio", 0.8))
    suffix    = str(cfg.get("data", {}).get("raw_suffix", "_disp"))

    if auto_flag and (not train_txt or not os.path.exists(train_txt) or not val_txt or not os.path.exists(val_txt)):
        # auto split from raw_root
        all_ids = scan_subjects_from_raw(raw_root, suffix=suffix)
        if not all_ids:
            raise FileNotFoundError(f"No *{suffix}.pt|npy under {raw_root}")
        train_ids, val_ids = split_ids_auto(all_ids, ratio=ratio, seed=seed)
        # build volumes mapping
        def id2path(sid: str) -> str:
            pt = os.path.join(raw_root, f"{sid}{suffix}.pt")
            npy = os.path.join(raw_root, f"{sid}{suffix}.npy")
            if os.path.exists(pt): return pt
            if os.path.exists(npy): return npy
            raise FileNotFoundError(f"Missing file for {sid} in {raw_root}")
        volumes = {sid: id2path(sid) for sid in set(train_ids + val_ids)}
        print(f"[AutoSplit] subjects={len(all_ids)} train={len(train_ids)} val={len(val_ids)}")
    else:
        if not (train_txt and os.path.exists(train_txt)):
            raise FileNotFoundError(f"train_split not found: {train_txt}")
        if not (val_txt and os.path.exists(val_txt)):
            print(f"[Warn] val_split not found: {val_txt}. Falling back to train split for val.")
            val_txt = train_txt
        train_ids = read_split(train_txt)
        val_ids   = read_split(val_txt)
        # only build for union once
        union_ids = train_ids + list(set(val_ids) - set(train_ids))
        volumes   = build_volumes_from_split(raw_root, union_ids)

    print(f"[Dataset] #train IDs={len(train_ids)}  #val IDs={len(val_ids)}")

    # energy provider (optional)
    energy_provider = maybe_build_energy_provider(cfg, volumes, device)

    # -------- datasets / loaders --------
    tcfg = TransformConfig(**cfg["transform"])
    scfg = SamplerConfig(**cfg["sampler"])
    pdcfg = PatchDatasetConfig(
        sampler=scfg,
        transform=tcfg,
        patches_per_volume=int(cfg["patch"].get("per_volume", 24)),
        cache_full_channels=bool(cfg["patch"].get("cache_full_channels", False)),
        cache_stats=bool(cfg["patch"].get("cache_stats", True)),
    )

    # IMPORTANT: pass a loader because volumes hold file paths
    # --- 교체 후 ---
    # 스플릿에 맞는 서브 맵 구성
    missing_train = [sid for sid in train_ids if sid not in volumes]
    missing_val   = [sid for sid in val_ids   if sid not in volumes]
    if missing_train or missing_val:
        raise KeyError(f"Missing subjects in volumes. train:{missing_train} val:{missing_val}")

    train_vols = {sid: volumes[sid] for sid in train_ids}
    val_vols   = {sid: volumes[sid] for sid in val_ids}

    device_for_prep = torch.device("cpu")

    train_ds = PatchDataset(
        items=train_ids,
        volumes=train_vols,
        cfg=pdcfg,
        loader=default_loader,
        energy_provider=energy_provider,
        device_for_prep=device_for_prep,
    )
    train_ds.reseed(seed)

    val_ds = PatchDataset(
        items=val_ids,
        volumes=val_vols,
        cfg=pdcfg,
        loader=default_loader,
        energy_provider=energy_provider,
        device_for_prep=device_for_prep,
    )
    val_ds.reseed(seed + 1)


    dl_num_workers   = int(cfg["data"].get("num_workers", 4))
    persistent       = bool(cfg["data"].get("persistent_workers", dl_num_workers > 0))
    prefetch_factor  = int(cfg["data"].get("prefetch_factor", 2)) if dl_num_workers > 0 else None
    mp_ctx = mp.get_context("spawn") if (device.type == "cuda" and dl_num_workers > 0) else None

    train_loader = DataLoader(train_ds,
                              batch_size=int(cfg["train"]["batch_size"]),
                              shuffle=True,
                              num_workers=dl_num_workers,
                              pin_memory=(device.type == "cuda"),
                              worker_init_fn=worker_init_fn,
                              persistent_workers=persistent,
                              prefetch_factor=prefetch_factor,
                              multiprocessing_context=mp_ctx,
                              )
    val_loader   = DataLoader(val_ds,
                              batch_size=int(cfg["train"].get("val_batch_size", cfg["train"]["batch_size"])),
                              shuffle=False,
                              num_workers=dl_num_workers,
                              pin_memory=(device.type == "cuda"),
                              worker_init_fn=worker_init_fn,
                              persistent_workers=persistent,
                              prefetch_factor=prefetch_factor,
                              multiprocessing_context=mp_ctx,
                              )

    est_train_patches = len(train_ids) * pdcfg.patches_per_volume
    est_val_patches   = len(val_ids)   * pdcfg.patches_per_volume
    print(f"[Dataset] est train patches/epoch ≈ {est_train_patches} | val ≈ {est_val_patches}")

    # -------- model / loss / optim / trainer --------
    enc_cfg = EncoderUNet3DConfig(**cfg["model"]["encoder"])
    dec_cfg = DecoderUNet3DConfig(**cfg["model"]["decoder"])
    ae_cfg  = AutoEncoderConfig(
        enc=enc_cfg,
        dec=dec_cfg,
        use_vae=bool(cfg["model"].get("use_vae", False)),
        z_dim=int(cfg["model"].get("z_dim", enc_cfg.z_dim)),
        z_dropout=float(cfg["model"].get("z_dropout", 0.0)),
    )
    model = DisplacementAutoencoder(ae_cfg)

    loss_cfg  = AELossConfig(**cfg["loss"])
    optim_cfg = OptimConfig(**cfg["optim"])

    # ⚠️ TrainConfig는 batch_size/val_batch_size/device 같은 키를 받지 않습니다.
    # 허용 키만 선별해서 생성합니다.
    _train_allowed = {
        "epochs", "grad_clip", "amp", "ema_decay",
        "validate_every", "log_every", "accum_steps",
        "ckpt_dir", "ckpt_best_by",
    }
    train_cfg_kwargs = {k: v for k, v in cfg["train"].items() if k in _train_allowed}
    train_cfg = TrainConfig(**train_cfg_kwargs)

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_cfg=loss_cfg,
        optim_cfg=optim_cfg,
        train_cfg=train_cfg,
        device=device,
        logger=logger,
    )


    # reseed centers per epoch (to refresh spatial coverage)
    total_epochs = train_cfg.epochs
    for ep in range(total_epochs):
        train_ds.reseed(seed + ep)
        val_ds.reseed(seed + 10_000 + ep)
        # run one epoch by temporarily setting epochs=1
        orig_epochs = trainer.train_cfg.epochs
        trainer.train_cfg.epochs = 1
        trainer.train()
        trainer.train_cfg.epochs = orig_epochs

    print("Training finished.")

if __name__ == "__main__":
    main()
