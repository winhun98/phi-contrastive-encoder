# src/cli/eval_full.py
# Full-volume evaluation / visualization entrypoint.
# Usage:
#   python -m src.cli.eval_full --config configs/finetune_full.yaml --ckpt checkpoints/best.pt --out runs/eval_full

from __future__ import annotations
import argparse
import os
import yaml
from typing import Dict, Any

import torch
from torch.utils.data import DataLoader

from src.utils.seed import set_seed, configure_cudnn, worker_init_fn
from src.utils.misc import get_device
from src.utils.io import read_split, build_volumes_from_split, load_checkpoint, ensure_dir
from src.datasets.transforms import TransformConfig
from src.datasets.dataset import FullVolDataset, FullDatasetConfig
from src.models.autoencoder import DisplacementAutoencoder, AutoEncoderConfig
from src.models.encoder_unet import EncoderUNet3DConfig
from src.models.decoder_unet import DecoderUNet3DConfig
from src.train.evaluate import eval_on_loader


def load_yaml(path: str) -> Dict[str, Any]:
    with open(os.path.expanduser(path), "r") as f:
        return yaml.safe_load(f)

def save_volume(path: str, t: torch.Tensor):
    ensure_dir(os.path.dirname(path))
    torch.save(t.detach().cpu(), path)

def main():
    parser = argparse.ArgumentParser(description="Full-volume evaluation for displacement-field AE")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out", type=str, required=False, default="runs/eval_full")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    seed = int(cfg["seed"])
    set_seed(seed)
    configure_cudnn(deterministic=True, benchmark=False)
    device = get_device(cfg["train"].get("device", None))

    # datasets
    paths = cfg["paths"]
    test_ids = cfg["paths"].get("test_split", None)
    if test_ids:
        ids = read_split(paths["test_split"])
    else:
        ids = read_split(paths.get("val_split", paths["train_split"]))
    volumes = build_volumes_from_split(paths["raw_root"], ids)

    tcfg = TransformConfig(**cfg["transform"])
    fdcfg = FullDatasetConfig(transform=tcfg, cache_full_channels=False)
    ds = FullVolDataset(items=ids, volumes=volumes, cfg=fdcfg, loader=None,
                        device_for_prep=device if device.type == "cuda" else torch.device("cpu"))
    loader = DataLoader(ds, batch_size=1, shuffle=False,
                        num_workers=int(cfg["data"].get("num_workers", 2)),
                        pin_memory=(device.type == "cuda"),
                        worker_init_fn=worker_init_fn)

    # model
    enc_cfg = EncoderUNet3DConfig(**cfg["model"]["encoder"])
    dec_cfg = DecoderUNet3DConfig(**cfg["model"]["decoder"])
    ae_cfg  = AutoEncoderConfig(enc=enc_cfg, dec=dec_cfg, use_vae=bool(cfg["model"].get("use_vae", False)),
                                z_dim=int(cfg["model"].get("z_dim", enc_cfg.z_dim)),
                                z_dropout=float(cfg["model"].get("z_dropout", 0.0)))
    model = DisplacementAutoencoder(ae_cfg).to(device)
    _ = load_checkpoint(args.ckpt, model=model, map_location=str(device))

    # evaluate
    res = eval_on_loader(model, loader, device=device)
    print("[Eval] losses:", res.losses)
    print("[Eval] jac_neg_ratio:", res.jac_neg_ratio, "jac_logdet_p01:", res.jac_p01)

    # optional: save a few reconstructions for manual inspection
    ensure_dir(args.out)
    with torch.no_grad():
        for i, batch in enumerate(loader):
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            out = model(x)
            y_hat = out["y_hat"]
            # save first 3 volumes (pred and gt)
            if i < 3:
                save_volume(os.path.join(args.out, f"{ids[i]}_yhat.pt"), y_hat[0])
                save_volume(os.path.join(args.out, f"{ids[i]}_ytgt.pt"),  y[0])

    print("Evaluation finished. Outputs (if any) are in:", args.out)

if __name__ == "__main__":
    main()
