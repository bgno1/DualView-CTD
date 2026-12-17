"""Train a single-stream student via Direct-KD, IC-KD, or Cross-Teacher Distillation (CTD)."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import timm
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import compute_class_weights, load_split, seed_worker, set_seed
from src.distillation import cosine_warmup_lr, ctd_loss, fuse_teacher_logits
from src.metrics import classification_metrics, compute_gflops, count_parameters
from src.models import BACKBONE_SPECS, build_model

# Validation-selected (beta, lambda, temperature) per backbone.
ARCH_DEFAULTS = {
    "mv4": (0.5, 0.25, 4.0),
    "convnext": (0.6, 0.50, 2.0),
    "r18fpn": (0.7, 0.75, 4.0),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a single-stream student with teacher distillation.")
    parser.add_argument("--data", type=Path, required=True, help="Root directory with train/val/test folders.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for student checkpoints and logs.")
    parser.add_argument("--arch", choices=tuple(BACKBONE_SPECS), default="mv4")
    parser.add_argument("--method", choices=("direct_kd", "ic_kd", "ctd"), default="ctd")
    parser.add_argument(
        "--direct-teacher",
        type=Path,
        default=None,
        help="Path to Direct teacher checkpoint (best.pt) or cached train_logits.npz.",
    )
    parser.add_argument(
        "--ic-teacher",
        type=Path,
        default=None,
        help="Path to IC-Dual teacher checkpoint (best.pt) or cached train_logits.npz.",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=None,
        help="Fusion weight on Direct logits for CTD (defaults to the validation-selected value for --arch).",
    )
    parser.add_argument(
        "--lam",
        type=float,
        default=None,
        help="Distillation loss weight lambda in Eq. 11 (defaults to the validation-selected value for --arch).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Softmax temperature T in Eqs. 8-10 (defaults to the validation-selected value for --arch).",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.0 / 3000.0)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def load_or_infer_teacher_logits(
    source: Path,
    train_set,
    batch_size: int,
    workers: int,
    device: torch.device,
) -> torch.Tensor:
    """Load precomputed training logits (.npz) or run one frozen inference pass from a checkpoint (.pt)."""
    if source.suffix == ".npz":
        cached = np.load(source, allow_pickle=False)
        if cached["classes"].tolist() != train_set.classes:
            raise RuntimeError(f"Class order mismatch in cached teacher logits: {source}")
        if not np.array_equal(cached["targets"], np.asarray(train_set.targets)):
            raise RuntimeError(f"Sample order mismatch in cached teacher logits: {source}")
        return torch.from_numpy(cached["logits"].astype(np.float32))

    ckpt = torch.load(source, map_location="cpu", weights_only=False)
    if ckpt["classes"] != train_set.classes:
        raise RuntimeError(f"Class order mismatch in teacher checkpoint: {source}")
    teacher = build_model(
        arch=ckpt["arch"],
        variant=ckpt["variant"],
        num_classes=len(ckpt["classes"]),
        pretrained=False,
    )
    teacher.load_state_dict(ckpt["state_dict"], strict=True)
    teacher = teacher.to(device).eval()

    use_amp = device.type == "cuda"
    loader = DataLoader(
        train_set,
        batch_size=min(batch_size * 2, 512),
        shuffle=False,
        num_workers=workers,
        pin_memory=use_amp,
    )
    logits = torch.empty((len(train_set), len(train_set.classes)), dtype=torch.float32)
    with torch.inference_mode():
        for images, _, indices in loader:
            images = images.to(device, non_blocking=use_amp)
            ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
            with ctx:
                out = teacher(images)
            logits[indices] = out.float().cpu()
    del teacher
    if use_amp:
        torch.cuda.empty_cache()
    return logits


def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    use_amp = device.type == "cuda"
    logits_all, targets_all = [], []
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device, non_blocking=use_amp)
            ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
            with ctx:
                logits = model(images)
            logits_all.append(logits.float().cpu().numpy())
            targets_all.append(targets.numpy())
    return np.concatenate(logits_all, axis=0), np.concatenate(targets_all, axis=0)


def main() -> None:
    args = parse_args()
    default_beta, default_lam, default_temp = ARCH_DEFAULTS[args.arch]
    if args.beta is None:
        args.beta = default_beta
    if args.lam is None:
        args.lam = default_lam
    if args.temperature is None:
        args.temperature = default_temp

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = device.type == "cuda"
    args.output.mkdir(parents=True, exist_ok=True)

    train_set = load_split(args.data, "train", img_size=args.img_size, indexed=True)
    val_set = load_split(args.data, "val", img_size=args.img_size, indexed=False)
    if train_set.classes != val_set.classes:
        raise RuntimeError("Class order mismatch between train and val splits.")
    num_classes = len(train_set.classes)

    if args.method == "direct_kd":
        if args.direct_teacher is None:
            raise ValueError("--direct-teacher is required when --method direct_kd.")
        beta = 1.0
        teacher_logits = load_or_infer_teacher_logits(
            args.direct_teacher, train_set, args.batch_size, args.workers, device
        )
    elif args.method == "ic_kd":
        if args.ic_teacher is None:
            raise ValueError("--ic-teacher is required when --method ic_kd.")
        beta = 0.0
        teacher_logits = load_or_infer_teacher_logits(
            args.ic_teacher, train_set, args.batch_size, args.workers, device
        )
    else:
        if args.direct_teacher is None or args.ic_teacher is None:
            raise ValueError("Both --direct-teacher and --ic-teacher are required when --method ctd.")
        beta = args.beta
        direct_logits = load_or_infer_teacher_logits(
            args.direct_teacher, train_set, args.batch_size, args.workers, device
        )
        ic_logits = load_or_infer_teacher_logits(
            args.ic_teacher, train_set, args.batch_size, args.workers, device
        )
        teacher_logits = fuse_teacher_logits(direct_logits, ic_logits, beta=beta)
        del direct_logits, ic_logits

    # Seed after teacher logit loading so student initialization is independent of teacher inference.
    set_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    loader_kwargs = {
        "num_workers": args.workers,
        "pin_memory": use_amp,
        "persistent_workers": args.workers > 0,
        "worker_init_fn": seed_worker if args.workers > 0 else None,
    }
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=min(args.batch_size * 2, 512),
        shuffle=False,
        **loader_kwargs,
    )

    class_weights = compute_class_weights(train_set.targets, num_classes).to(device)
    student = build_model(
        arch=args.arch,
        variant="direct",
        num_classes=num_classes,
        pretrained=not args.no_pretrained,
    ).to(device)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: list[dict] = []
    best_f1 = -1.0
    best_epoch = 0
    stale = 0
    started = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        lr = cosine_warmup_lr(epoch, args.epochs, args.lr)
        for group in optimizer.param_groups:
            group["lr"] = lr

        student.train()
        total_sum = ce_sum = kd_sum = 0.0
        seen = 0
        for images, targets, indices in train_loader:
            images = images.to(device, non_blocking=use_amp)
            targets = targets.to(device, non_blocking=use_amp)
            t_logits = teacher_logits[indices].to(device, non_blocking=use_amp)

            optimizer.zero_grad(set_to_none=True)
            ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
            with ctx:
                s_logits = student(images)
                loss, ce, kd = ctd_loss(
                    student_logits=s_logits,
                    targets=targets,
                    teacher_logits=t_logits,
                    class_weights=class_weights,
                    kd_weight=args.lam,
                    temperature=args.temperature,
                )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite distillation loss at epoch {epoch}.")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_n = len(targets)
            total_sum += float(loss.detach().item()) * batch_n
            ce_sum += float(ce.detach().item()) * batch_n
            kd_sum += float(kd.detach().item()) * batch_n
            seen += batch_n

        val_logits, val_targets = evaluate(student, val_loader, device)
        val_metrics = classification_metrics(val_targets, val_logits.argmax(axis=1))
        row = {
            "epoch": epoch,
            "elapsed_s": round(time.perf_counter() - started, 2),
            "lr": lr,
            "train_loss": total_sum / seen,
            "train_ce": ce_sum / seen,
            "train_kd": kd_sum / seen,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        }
        history.append(row)
        print(
            f"epoch={epoch:02d}/{args.epochs:02d} "
            f"loss={row['train_loss']:.4f} (ce={row['train_ce']:.4f}, kd={row['train_kd']:.4f}) "
            f"val_acc={row['val_accuracy']*100:.2f}% "
            f"val_macro_f1={row['val_macro_f1']*100:.2f}%",
            flush=True,
        )

        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_epoch = epoch
            stale = 0
            checkpoint = {
                "arch": args.arch,
                "variant": "direct",
                "method": args.method,
                "seed": args.seed,
                "epoch": epoch,
                "img_size": args.img_size,
                "beta": beta,
                "lam": args.lam,
                "temperature": args.temperature,
                "classes": train_set.classes,
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "config": {
                    "epochs": args.epochs,
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "weight_decay": args.weight_decay,
                    "patience": args.patience,
                    "amp": use_amp,
                },
                "versions": {
                    "python": platform.python_version(),
                    "torch": torch.__version__,
                    "timm": timm.__version__,
                },
                "state_dict": student.state_dict(),
            }
            torch.save(checkpoint, args.output / "best.pt")
            np.savez_compressed(
                args.output / "val_logits.npz",
                logits=val_logits.astype(np.float32),
                targets=val_targets.astype(np.int64),
                classes=np.asarray(train_set.classes),
            )
        else:
            stale += 1
            if stale >= args.patience:
                break

    with (args.output / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)

    best_ckpt = torch.load(args.output / "best.pt", map_location="cpu", weights_only=False)
    student.load_state_dict(best_ckpt["state_dict"], strict=True)
    summary = {
        "arch": args.arch,
        "method": args.method,
        "seed": args.seed,
        "beta": beta,
        "lam": args.lam,
        "temperature": args.temperature,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_ckpt["val_accuracy"],
        "best_val_macro_f1": best_ckpt["val_macro_f1"],
        "params": count_parameters(student),
        "gflops": compute_gflops(student, img_size=args.img_size, device=device),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
