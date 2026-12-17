"""Train a Direct or IC-Dual teacher and export validation/training logits."""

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
from src.distillation import cosine_warmup_lr, weighted_ce_loss
from src.metrics import classification_metrics, compute_gflops, count_parameters
from src.models import BACKBONE_SPECS, build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a Direct or IC-Dual teacher model.")
    parser.add_argument("--data", type=Path, required=True, help="Root directory with train/val/test folders.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for checkpoints and logs.")
    parser.add_argument("--arch", choices=tuple(BACKBONE_SPECS), default="mv4")
    parser.add_argument("--variant", choices=("direct", "ic_dual"), default="direct")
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
    parser.add_argument("--skip-train-cache", action="store_true")
    return parser.parse_args()


def collect_logits(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    use_amp = device.type == "cuda"
    logits_all, targets_all = [], []
    with torch.inference_mode():
        for batch in loader:
            images, targets = batch[0], batch[1]
            images = images.to(device, non_blocking=use_amp)
            ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
            with ctx:
                logits = model(images)
            logits_all.append(logits.float().cpu().numpy())
            targets_all.append(targets.numpy())
    return np.concatenate(logits_all, axis=0), np.concatenate(targets_all, axis=0)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = device.type == "cuda"
    args.output.mkdir(parents=True, exist_ok=True)

    train_set = load_split(args.data, "train", img_size=args.img_size, indexed=False)
    val_set = load_split(args.data, "val", img_size=args.img_size, indexed=False)
    if train_set.classes != val_set.classes:
        raise RuntimeError("Class order mismatch between train and val splits.")
    num_classes = len(train_set.classes)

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
    model = build_model(
        arch=args.arch,
        variant=args.variant,
        num_classes=num_classes,
        pretrained=not args.no_pretrained,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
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

        model.train()
        loss_sum = 0.0
        seen = 0
        for images, targets in train_loader:
            images = images.to(device, non_blocking=use_amp)
            targets = targets.to(device, non_blocking=use_amp)
            optimizer.zero_grad(set_to_none=True)
            ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_amp else nullcontext()
            with ctx:
                logits = model(images)
                loss = weighted_ce_loss(logits, targets, class_weights)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at epoch {epoch}.")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            batch_n = len(targets)
            loss_sum += float(loss.detach().item()) * batch_n
            seen += batch_n

        val_logits, val_targets = collect_logits(model, val_loader, device)
        val_metrics = classification_metrics(val_targets, val_logits.argmax(axis=1))
        row = {
            "epoch": epoch,
            "elapsed_s": round(time.perf_counter() - started, 2),
            "lr": lr,
            "train_loss": loss_sum / seen,
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        }
        history.append(row)
        print(
            f"epoch={epoch:02d}/{args.epochs:02d} "
            f"loss={row['train_loss']:.4f} "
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
                "variant": args.variant,
                "seed": args.seed,
                "epoch": epoch,
                "img_size": args.img_size,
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
                "state_dict": model.state_dict(),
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
    model.load_state_dict(best_ckpt["state_dict"], strict=True)
    model.eval()

    if not args.skip_train_cache:
        cache_loader = DataLoader(
            train_set,
            batch_size=min(args.batch_size * 2, 512),
            shuffle=False,
            **loader_kwargs,
        )
        train_logits, train_targets = collect_logits(model, cache_loader, device)
        np.savez_compressed(
            args.output / "train_logits.npz",
            logits=train_logits.astype(np.float32),
            targets=train_targets.astype(np.int64),
            classes=np.asarray(train_set.classes),
        )

    summary = {
        "arch": args.arch,
        "variant": args.variant,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_ckpt["val_accuracy"],
        "best_val_macro_f1": best_ckpt["val_macro_f1"],
        "params": count_parameters(model),
        "gflops": compute_gflops(model, img_size=args.img_size, device=device),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
