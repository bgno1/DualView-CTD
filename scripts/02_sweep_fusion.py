"""Sweep the validation teacher fusion weight beta across paired teacher runs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.metrics import classification_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select validation fusion weight beta for Direct and IC-Dual teachers.")
    parser.add_argument(
        "--direct-dirs",
        type=Path,
        nargs="+",
        required=True,
        help="One or more Direct teacher run directories containing val_logits.npz.",
    )
    parser.add_argument(
        "--ic-dirs",
        type=Path,
        nargs="+",
        required=True,
        help="Matched IC-Dual teacher run directories containing val_logits.npz.",
    )
    parser.add_argument("--output", type=Path, required=True, help="Directory for sweep outputs.")
    parser.add_argument(
        "--grid",
        type=float,
        nargs="+",
        default=[round(0.1 * i, 1) for i in range(11)],
        help="Candidate beta values weighting Direct logits (default: 0.0 to 1.0 in steps of 0.1).",
    )
    parser.add_argument(
        "--select-interior",
        action="store_true",
        help="Restrict optimal beta selection to 0 < beta < 1 while still reporting endpoints.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.direct_dirs) != len(args.ic_dirs):
        raise ValueError("--direct-dirs and --ic-dirs must contain the same number of paired runs.")
    args.output.mkdir(parents=True, exist_ok=True)

    pairs = []
    for d_dir, i_dir in zip(args.direct_dirs, args.ic_dirs):
        direct = np.load(d_dir / "val_logits.npz", allow_pickle=False)
        ic = np.load(i_dir / "val_logits.npz", allow_pickle=False)
        if not np.array_equal(direct["targets"], ic["targets"]):
            raise RuntimeError(f"Validation target mismatch between {d_dir} and {i_dir}.")
        if not np.array_equal(direct["classes"], ic["classes"]):
            raise RuntimeError(f"Class order mismatch between {d_dir} and {i_dir}.")
        pairs.append((direct["logits"], ic["logits"], direct["targets"]))

    summary_rows = []
    for beta in args.grid:
        accs, f1s = [], []
        for d_logits, i_logits, targets in pairs:
            fused = beta * d_logits + (1.0 - beta) * i_logits
            m = classification_metrics(targets, fused.argmax(axis=1))
            accs.append(m["accuracy"])
            f1s.append(m["macro_f1"])
        ddof = 1 if len(pairs) > 1 else 0
        summary_rows.append(
            {
                "beta": float(beta),
                "val_accuracy_mean": float(np.mean(accs)),
                "val_accuracy_sd": float(np.std(accs, ddof=ddof)),
                "val_macro_f1_mean": float(np.mean(f1s)),
                "val_macro_f1_sd": float(np.std(f1s, ddof=ddof)),
            }
        )

    candidates = [r for r in summary_rows if 0.0 < r["beta"] < 1.0] if args.select_interior else summary_rows
    best = max(
        candidates,
        key=lambda r: (r["val_macro_f1_mean"], r["val_accuracy_mean"], -abs(r["beta"] - 0.5)),
    )

    with (args.output / "beta_sweep.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)

    payload = {
        "num_runs": len(pairs),
        "best_beta": best["beta"],
        "best": best,
        "summary": summary_rows,
    }
    (args.output / "beta_sweep.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
