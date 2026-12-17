"""Evaluate checkpoints on test metrics, complexity, CPU latency, and teacher complementarity."""

from __future__ import annotations

import os
import sys

# Enforce single-thread BLAS/OpenMP before importing NumPy/PyTorch during CPU latency benchmarks.
if "--benchmark-latency" in sys.argv:
    for _env_key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[_env_key] = "1"

import argparse
import io
import json
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import build_transform, load_split
from src.metrics import classification_metrics, compute_gflops, count_parameters, teacher_complementarity
from src.models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained model or analyze teacher complementarity.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to model checkpoint (best.pt).")
    parser.add_argument("--data", type=Path, default=None, help="Dataset root containing train/val/test.")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--output", type=Path, required=True, help="Directory for evaluation results.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="")

    # Optional single-core FP32 CPU latency benchmark
    parser.add_argument("--benchmark-latency", action="store_true")
    parser.add_argument("--latency-samples", type=int, default=1024)
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--latency-seed", type=int, default=20261104)
    parser.add_argument("--cpu-core", type=int, default=None, help="Optional logical CPU ID for affinity pinning.")

    # Optional teacher complementarity & student transfer breakdown
    parser.add_argument("--complementarity", action="store_true")
    parser.add_argument("--direct-logits", type=Path, default=None)
    parser.add_argument("--ic-logits", type=Path, default=None)
    parser.add_argument("--direct-kd-logits", type=Path, default=None)
    parser.add_argument("--ic-kd-logits", type=Path, default=None)
    parser.add_argument("--ctd-logits", type=Path, default=None)
    return parser.parse_args()


def stratified_indices(targets: np.ndarray, n_samples: int, seed: int) -> np.ndarray:
    """Proportional stratified sample guaranteeing at least one sample per present class."""
    n_total = len(targets)
    if n_samples >= n_total:
        return np.arange(n_total, dtype=np.int64)
    classes, counts = np.unique(targets, return_counts=True)
    if n_samples < len(classes):
        rng = np.random.default_rng(seed)
        return rng.choice(n_total, size=n_samples, replace=False)

    alloc = np.ones(len(classes), dtype=np.int64)
    remaining = n_samples - len(classes)
    if remaining > 0 and (n_total - len(classes)) > 0:
        quota = remaining * (counts - 1) / float(n_total - len(classes))
        alloc += np.floor(quota).astype(np.int64)
        shortfall = n_samples - int(alloc.sum())
        if shortfall > 0:
            order = np.argsort(-(quota - np.floor(quota)))
            alloc[order[:shortfall]] += 1

    rng = np.random.default_rng(seed)
    chosen = [
        rng.choice(np.flatnonzero(targets == cls), size=int(k), replace=False)
        for cls, k in zip(classes, alloc)
    ]
    indices = np.concatenate(chosen)
    rng.shuffle(indices)
    return indices


def benchmark_cpu_latency(
    model: torch.nn.Module,
    dataset,
    img_size: int,
    n_samples: int,
    warmup: int,
    seed: int,
    cpu_core: int | None,
) -> dict:
    """Single-thread FP32 end-to-end latency from in-memory encoded image bytes to predicted class."""
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    if cpu_core is not None:
        try:
            import psutil

            psutil.Process().cpu_affinity([cpu_core])
        except ImportError as exc:
            raise RuntimeError("psutil is required when --cpu-core is specified.") from exc

    cpu_model = model.float().cpu().eval()
    transform = build_transform(img_size)
    indices = stratified_indices(np.asarray(dataset.targets), n_samples, seed)
    blobs = [Path(dataset.samples[int(idx)][0]).read_bytes() for idx in indices]

    def predict_one(raw_bytes: bytes) -> int:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            tensor = transform(img.convert("RGB")).unsqueeze(0)
        return int(cpu_model(tensor).argmax(dim=1).item())

    with torch.inference_mode():
        for i in range(min(warmup, len(blobs))):
            predict_one(blobs[i])
        latencies_ms = []
        for raw_bytes in blobs:
            t0 = time.perf_counter_ns()
            predict_one(raw_bytes)
            latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "n_samples": len(blobs),
        "warmup": min(warmup, len(blobs)),
        "p50_ms": float(np.median(arr)),
        "p90_ms": float(np.percentile(arr, 90)),
        "mean_ms": float(np.mean(arr)),
    }


def evaluate_checkpoint(args: argparse.Namespace) -> dict:
    if args.checkpoint is None or args.data is None:
        raise ValueError("--checkpoint and --data are required for model evaluation.")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    img_size = int(ckpt.get("img_size", 256))
    dataset = load_split(args.data, args.split, img_size=img_size, indexed=False)
    if ckpt["classes"] != dataset.classes:
        raise RuntimeError("Class order mismatch between checkpoint and dataset split.")

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = device.type == "cuda"
    model = build_model(
        arch=ckpt["arch"],
        variant=ckpt.get("variant", "direct"),
        num_classes=len(ckpt["classes"]),
        pretrained=False,
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model = model.to(device).eval()

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=use_amp,
    )
    logits_all, targets_all = [], []
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device, non_blocking=use_amp)
            ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
            with ctx:
                logits = model(images)
            logits_all.append(logits.float().cpu().numpy())
            targets_all.append(targets.numpy())

    logits_np = np.concatenate(logits_all, axis=0)
    targets_np = np.concatenate(targets_all, axis=0)
    metrics = classification_metrics(targets_np, logits_np.argmax(axis=1))
    params = count_parameters(model)
    gflops = compute_gflops(model, img_size=img_size, device=device)

    np.savez_compressed(
        args.output / f"{args.split}_logits.npz",
        logits=logits_np.astype(np.float32),
        targets=targets_np.astype(np.int64),
        classes=np.asarray(dataset.classes),
    )

    result = {
        "split": args.split,
        "arch": ckpt["arch"],
        "variant": ckpt.get("variant", "direct"),
        "method": ckpt.get("method", ckpt.get("variant", "direct")),
        "seed": ckpt.get("seed"),
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "params": params,
        "params_m": params / 1e6,
        "gflops": gflops,
        "per_class_f1": metrics["per_class_f1"],
    }
    if args.benchmark_latency:
        result["cpu_latency"] = benchmark_cpu_latency(
            model=model,
            dataset=dataset,
            img_size=img_size,
            n_samples=args.latency_samples,
            warmup=args.warmup,
            seed=args.latency_seed,
            cpu_core=args.cpu_core,
        )

    (args.output / f"{args.split}_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_complementarity(args: argparse.Namespace) -> dict:
    if args.direct_logits is None or args.ic_logits is None:
        raise ValueError("--direct-logits and --ic-logits are required when --complementarity is set.")
    direct = np.load(args.direct_logits, allow_pickle=False)
    ic = np.load(args.ic_logits, allow_pickle=False)
    if not np.array_equal(direct["targets"], ic["targets"]):
        raise RuntimeError("Target mismatch between Direct and IC-Dual logit files.")
    targets = direct["targets"]

    student_preds = {}
    for key, path in (
        ("direct_kd", args.direct_kd_logits),
        ("ic_kd", args.ic_kd_logits),
        ("ctd", args.ctd_logits),
    ):
        if path is None:
            continue
        arr = np.load(path, allow_pickle=False)
        if not np.array_equal(arr["targets"], targets):
            raise RuntimeError(f"Target mismatch in {key} logit file: {path}")
        student_preds[key] = arr["logits"].argmax(axis=1)

    report = teacher_complementarity(
        targets=targets,
        direct_preds=direct["logits"].argmax(axis=1),
        ic_preds=ic["logits"].argmax(axis=1),
        student_preds=student_preds or None,
    )
    (args.output / "complementarity.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.checkpoint and not args.complementarity:
        raise ValueError("Specify --checkpoint for model evaluation, --complementarity for teacher analysis, or both.")
    outputs = {}
    if args.checkpoint is not None:
        outputs["evaluation"] = evaluate_checkpoint(args)
    if args.complementarity:
        outputs["complementarity"] = run_complementarity(args)
    print(json.dumps(outputs, indent=2), flush=True)


if __name__ == "__main__":
    main()
