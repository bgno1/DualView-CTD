"""Loss functions, logit fusion, and learning-rate schedule for cross-teacher distillation."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def fuse_teacher_logits(
    direct_logits: torch.Tensor,
    ic_logits: torch.Tensor,
    beta: float,
) -> torch.Tensor:
    """Convex logit fusion of the Direct and IC-Dual teachers (Eq. 7)."""
    if not 0.0 <= beta <= 1.0:
        raise ValueError(f"beta must lie in [0, 1], got {beta}")
    return beta * direct_logits + (1.0 - beta) * ic_logits


def weighted_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_weights: torch.Tensor,
) -> torch.Tensor:
    """Batch-normalized inverse square-root weighted cross-entropy loss (Eq. 3)."""
    return F.cross_entropy(logits, targets, weight=class_weights)


def kd_kl_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Temperature-scaled KL divergence loss in FP32 (Eqs. 8-10)."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    log_p = F.log_softmax(student_logits.float() / temperature, dim=1)
    q = F.softmax(teacher_logits.float() / temperature, dim=1)
    return F.kl_div(log_p, q, reduction="batchmean") * (temperature**2)


def ctd_loss(
    student_logits: torch.Tensor,
    targets: torch.Tensor,
    teacher_logits: torch.Tensor,
    class_weights: torch.Tensor,
    kd_weight: float,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Combined classification and distillation objective (Eq. 11)."""
    if not 0.0 <= kd_weight <= 1.0:
        raise ValueError(f"kd_weight must lie in [0, 1], got {kd_weight}")
    ce = weighted_ce_loss(student_logits, targets, class_weights)
    kd = kd_kl_loss(student_logits, teacher_logits, temperature)
    total = (1.0 - kd_weight) * ce + kd_weight * kd
    return total, ce, kd


def cosine_warmup_lr(
    epoch: int,
    total_epochs: int,
    base_lr: float,
    warmup_epochs: int = 3,
    min_lr_ratio: float = 0.01,
) -> float:
    """Linear warmup followed by cosine decay for 1-indexed epochs."""
    warmup = min(1.0, epoch / float(warmup_epochs))
    denom = max(1, total_epochs - 1)
    cosine = 0.5 * (1.0 + math.cos(math.pi * (epoch - 1) / denom))
    return base_lr * warmup * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)
