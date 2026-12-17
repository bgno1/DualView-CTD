"""Classification metrics, teacher complementarity analysis, and complexity profiling."""

from __future__ import annotations

import copy
from typing import Mapping

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from thop import profile


def classification_metrics(targets: np.ndarray, predictions: np.ndarray) -> dict:
    """Compute overall accuracy, macro-F1, and per-class F1 scores."""
    per_class = f1_score(targets, predictions, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "per_class_f1": [float(v) for v in per_class],
    }


def teacher_complementarity(
    targets: np.ndarray,
    direct_preds: np.ndarray,
    ic_preds: np.ndarray,
    student_preds: Mapping[str, np.ndarray] | None = None,
) -> dict:
    """Partition samples by teacher correctness and decompose student accuracy gains."""
    d_ok = direct_preds == targets
    i_ok = ic_preds == targets
    groups = {
        "both_correct": d_ok & i_ok,
        "direct_only": d_ok & (~i_ok),
        "dual_view_only": (~d_ok) & i_ok,
        "both_wrong": (~d_ok) & (~i_ok),
    }

    n_samples = len(targets)
    classes = np.unique(targets)
    sample_share = {}
    class_equal_share = {}
    for name, mask in groups.items():
        sample_share[name] = float(mask.mean())
        per_cls = [float(mask[targets == c].mean()) for c in classes]
        class_equal_share[name] = float(np.mean(per_cls))

    result: dict = {
        "n_samples": int(n_samples),
        "sample_share": sample_share,
        "class_equal_share": class_equal_share,
    }

    if student_preds:
        within_group_acc: dict[str, dict[str, float]] = {}
        for model_name, preds in student_preds.items():
            correct = preds == targets
            within_group_acc[model_name] = {
                name: float(correct[mask].mean()) if mask.any() else 0.0
                for name, mask in groups.items()
            }
        result["within_group_accuracy"] = within_group_acc

        if "ctd" in student_preds:
            ctd_ok = (student_preds["ctd"] == targets).astype(np.float64)
            gain_decomp: dict[str, dict[str, float]] = {}
            for ref_name in ("direct_kd", "ic_kd"):
                if ref_name not in student_preds:
                    continue
                ref_ok = (student_preds[ref_name] == targets).astype(np.float64)
                diff = ctd_ok - ref_ok
                parts = {name: float(diff[mask].sum() / n_samples) for name, mask in groups.items()}
                parts["net_gain"] = float(diff.mean())
                gain_decomp[f"ctd_vs_{ref_name}"] = parts
            if gain_decomp:
                result["accuracy_gain_decomposition"] = gain_decomp

    return result


def count_parameters(model: torch.nn.Module) -> int:
    """Count unique parameter elements in a model."""
    return int(sum(p.numel() for p in model.parameters()))


def compute_gflops(
    model: torch.nn.Module,
    img_size: int = 256,
    device: torch.device | str = "cpu",
) -> float:
    """Compute forward-pass GFLOPs (2 x THOP MACs) on an isolated copy of the model."""
    probe = copy.deepcopy(model).to(device).eval()
    dummy = torch.zeros(1, 3, img_size, img_size, device=device)
    with torch.inference_mode():
        macs, _ = profile(probe, inputs=(dummy,), verbose=False)
    return float(2.0 * macs / 1e9)
