# src/train/evaluate.py
from __future__ import annotations
from typing import Dict, Optional
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader

from src.losses.ae_losses import AELoss, AELossConfig
from src.losses.geom_ops import jacobian_log_det


@dataclass
class EvalResult:
    losses: Dict[str, float]
    jac_neg_ratio: float
    jac_p01: float
    count: int


def _reduce_losses(losses_accum: Dict[str, float], count: int) -> Dict[str, float]:
    return {k: (v / max(1, count)) for k, v in losses_accum.items()}


@torch.no_grad()
def eval_on_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    loss_fn: Optional[AELoss] = None,
    device: torch.device = torch.device("cpu"),
    *,
    max_samples: int = 1_000_000,     # log|J| 샘플 상한(메모리 보호)
    per_batch_cap: int = 200_000,     # 배치당 최대 샘플
    quantile_q: float = 0.01,         # p01
) -> EvalResult:
    """
    메모리 안전한 검증 루틴:
      - 손실은 배치 평균을 정확히 계산한다.
      - jac_neg_ratio는 러닝 카운트로 정확 계산한다.
      - jac_p01은 무작위 서브샘플(상한 max_samples)에 대한 근사 분위수로 계산한다.
    """
    model.eval()
    loss_fn = loss_fn or AELoss(AELossConfig())

    losses_accum: Dict[str, float] = {}
    n_batches = 0

    # jacobian 통계(정확/근사 혼합)
    neg_vox_cnt = 0           # 정확 카운트
    total_vox_cnt = 0
    sample_buf = None         # 근사 분위수용 샘플 저장소 (1D tensor, cpu)

    g = torch.Generator(device="cpu")
    g.manual_seed(0xC0FFEE)

    for batch in loader:
        x = batch["x"].to(device, non_blocking=True)
        y = batch["y"].to(device, non_blocking=True)

        out = model(x)
        y_hat = out["y_hat"]

        # (1) 손실 누적
        losses = loss_fn(y_hat, y)
        for k, v in losses.items():
            losses_accum[k] = losses_accum.get(k, 0.0) + float(v.detach().cpu())
        n_batches += 1

        # (2) log|J| 안정 계산
        try:
            logJ = jacobian_log_det(y_hat)  # (B,*,*,*)
        except Exception:
            continue  # 해당 배치는 통계 제외(손실은 이미 누적)
        logJ = torch.nan_to_num(logJ, nan=0.0, posinf=20.0, neginf=-20.0)
        logJ = logJ.reshape(-1).detach().cpu()

        # 정확 카운트(음수 비율)
        neg_vox_cnt += int((logJ < 0.0).sum().item())
        total_vox_cnt += int(logJ.numel())

        # (3) 근사 분위수용 서브샘플링
        # 배치 내에서 per_batch_cap까지 무작위 추출(중복 없음)
        nb = logJ.numel()
        if nb == 0:
            continue
        k = min(per_batch_cap, nb)
        if k < nb:
            idx = torch.randperm(nb, generator=g)[:k]
            samp = logJ.index_select(0, idx)
        else:
            samp = logJ  # 이미 작으면 전체 사용

        # sample_buf에 누적(상한: max_samples)
        if sample_buf is None:
            sample_buf = samp.clone()
        else:
            remaining = max_samples - sample_buf.numel()
            if remaining <= 0:
                continue
            if samp.numel() > remaining:
                samp = samp[:remaining]
            sample_buf = torch.cat([sample_buf, samp], dim=0)

    # 손실 평균
    losses_mean = _reduce_losses(losses_accum, n_batches)

    # jacobian 통계 집계
    if total_vox_cnt > 0:
        jac_neg_ratio = neg_vox_cnt / float(total_vox_cnt)
    else:
        jac_neg_ratio = float("nan")

    if sample_buf is not None and sample_buf.numel() > 0:
        # 근사 p01
        try:
            jac_p01 = torch.quantile(sample_buf, quantile_q).item()
        except Exception:
            # 예비 방어: 정렬 후 수동 인덱스
            srt = torch.sort(sample_buf).values
            i = max(0, int(quantile_q * (srt.numel() - 1)))
            jac_p01 = float(srt[i].item())
    else:
        jac_p01 = float("nan")

    return EvalResult(losses=losses_mean, jac_neg_ratio=jac_neg_ratio, jac_p01=jac_p01, count=n_batches)
