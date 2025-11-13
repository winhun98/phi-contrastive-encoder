# src/cli/smoke_patch.py
# 소수의 subject로 임시 스플릿을 만들고, train_patch를 1에폭 스모크로 실행한다.

from __future__ import annotations
import argparse, os, sys, subprocess, glob, random, shlex

def scan_subjects(raw_root: str, suffix: str) -> list[str]:
    pts  = glob.glob(os.path.join(raw_root, f"*{suffix}.pt"))
    npys = glob.glob(os.path.join(raw_root, f"*{suffix}.npy"))
    sids = []
    for p in pts + npys:
        base = os.path.basename(p)
        if base.endswith(f"{suffix}.pt"):
            sids.append(base[:-len(f"{suffix}.pt")])
        elif base.endswith(f"{suffix}.npy"):
            sids.append(base[:-len(f"{suffix}.npy")])
    return sorted(set(sids))

def write_split(path: str, ids: list[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(ids) + "\n")

def main():
    ap = argparse.ArgumentParser(description="Smoke run for patch training with tiny splits")
    ap.add_argument("--config", required=True, help="configs/train_patch.yaml")
    ap.add_argument("--raw_root", default="data/raw")
    ap.add_argument("--suffix", default="", help="subject id suffix before .pt/.npy (e.g., _disp)")
    ap.add_argument("--out_dir", default="data/splits_smoke")
    ap.add_argument("--train_ids", nargs="*", default=None, help="explicit train subject ids")
    ap.add_argument("--val_ids", nargs="*", default=None, help="explicit val subject ids")
    ap.add_argument("--train_n", type=int, default=3, help="use first N subjects for train if train_ids not given")
    ap.add_argument("--val_n", type=int, default=1, help="use next N subjects for val if val_ids not given")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cpu", action="store_true", help="force CPU by setting CUDA_VISIBLE_DEVICES=''")
    # 스모크 실행 기본값 (필요 시 변경)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--per_volume", type=int, default=2)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=1)
    ap.add_argument("--validate_every", type=int, default=1)
    args = ap.parse_args()

    # 1) 스플릿 구성
    if args.train_ids is None or args.val_ids is None:
        sids = scan_subjects(args.raw_root, args.suffix)
        if len(sids) < (args.train_n + args.val_n):
            raise SystemExit(f"Not enough subjects under {args.raw_root} for suffix {args.suffix}: {len(sids)} found")
        random.seed(args.seed)
        # 굳이 셔플하지 않으려면 주석 처리
        random.shuffle(sids)
        train_ids = sids[:args.train_n] if args.train_ids is None else args.train_ids
        val_ids   = sids[args.train_n:args.train_n+args.val_n] if args.val_ids is None else args.val_ids
    else:
        train_ids, val_ids = args.train_ids, args.val_ids

    train_txt = os.path.join(args.out_dir, "train.txt")
    val_txt   = os.path.join(args.out_dir, "val.txt")
    write_split(train_txt, train_ids)
    write_split(val_txt, val_ids)
    print(f"[Smoke] train IDs: {train_ids}")
    print(f"[Smoke] val   IDs: {val_ids}")
    print(f"[Smoke] wrote: {train_txt}, {val_txt}")

    # 2) train_patch 실행 커맨드 구성
    overrides = {
        "data.auto_split": "false",
        "paths.train_split": train_txt,
        "paths.val_split": val_txt,
        "train.epochs": str(args.epochs),
        "train.batch_size": str(args.batch_size),
        "train.val_batch_size": str(args.batch_size),
        "train.validate_every": str(args.validate_every),
        "train.log_every": str(args.log_every),
        "data.num_workers": str(args.num_workers),
        "patch.per_volume": str(args.per_volume),
        "transform.deriv_half_res": "true",
        "patch.cache_full_channels": "true",
        "train.amp": "false",
        "train.ckpt_dir": "checkpoints/smoke",
    }
    ov_list = [f'{k}={v}' for k, v in overrides.items()]
    cmd = [
        sys.executable, "-m", "src.cli.train_patch",
        "--config", args.config,
        "--override", *ov_list
    ]
    env = os.environ.copy()
    if args.cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""  # GPU 숨김

    print("[Smoke] launching:", " ".join(shlex.quote(x) for x in cmd))
    ret = subprocess.run(cmd, env=env)
    sys.exit(ret.returncode)

if __name__ == "__main__":
    main()
