# DualView-CTD

PyTorch implementation of **Android Malware Classification via Dual-View Modeling and Cross-Teacher Distillation**.

Three-channel Android byte images are decomposed into a byte-intensity view and a channel-composition view, where a lightweight modulation branch injects composition cues into intermediate backbone features via zero-initialized FiLM. During training, class scores from the direct three-channel teacher (`Direct`) and the dual-view teacher (`IC-Dual`) are fused into soft targets to supervise a single-stream student (`CTD`). At inference, only the single-stream student is executed, preserving the exact parameter count and FLOPs of the direct baseline.

## Repository Structure

```text
DualView-CTD/
├── LICENSE
├── requirements.txt
├── src/
│   ├── data.py           # MalNet-Image-Tiny loader, inverse-sqrt class weights, seeding
│   ├── models.py         # Direct backbones, IC-Dual decomposition, modulation branch, zero-init FiLM
│   ├── distillation.py   # Weighted CE, teacher logit fusion, temperature-scaled KL, LR schedule
│   └── metrics.py        # Accuracy, macro-F1, complementarity decomposition, Params & FLOPs
└── scripts/
    ├── 01_train_teacher.py   # Train Direct or IC-Dual teacher and cache logits
    ├── 02_sweep_fusion.py    # Validation sweep for fusion weight beta
    ├── 03_train_student.py   # Train single-stream student (Direct-KD, IC-KD, or CTD)
    └── 04_evaluate.py        # Test metrics, Params/FLOPs, pooled CPU latency, complementarity analysis
```

## Environment

Tested with Python 3.11, PyTorch 2.11 (CUDA 12.8), torchvision 0.26, and `timm` 1.0.28. Install a CUDA-enabled PyTorch build matching your system, then install the core requirements:

```bash
pip install -r requirements.txt
```

For pinned single-core CPU latency benchmarking (`--cpu-core`), also install `psutil`:

```bash
pip install psutil
```

## Dataset Preparation

Download **MalNet-Image-Tiny** (43 classes: 61,201 train / 8,743 val / 17,486 test images) from [https://mal-net.org/](https://mal-net.org/) and organize it in standard `ImageFolder` layout:

```text
data/malnet-images-tiny/
├── train/<class_name>/*.png
├── val/<class_name>/*.png
└── test/<class_name>/*.png
```

## Usage

All experiments resize inputs to `256 x 256` with ImageNet normalization and no data augmentation, using AdamW (`lr=3.333e-4`, `weight_decay=0.01`), CUDA FP16 automatic mixed precision, batch size 256, and five seeds (`0..4`). At epoch `t` in `1..20`, the learning rate follows `lr0 * min(1, t / 3) * (0.01 + 0.99 * 0.5 * (1 + cos(pi * (t - 1) / 19)))`, with early stopping (`patience=10` on validation macro-F1). Best-effort determinism is configured via `torch.use_deterministic_algorithms(True, warn_only=True)`.

Supported `--arch` values: `mv4` (`MobileNetV4-Conv-S`), `convnext` (`ConvNeXt V2-Atto`), and `r18fpn` (`ResNet18+FPN`).

### 1. Train Direct and IC-Dual Teachers

```bash
for s in 0 1 2 3 4; do
  python scripts/01_train_teacher.py \
    --data data/malnet-images-tiny \
    --arch mv4 --variant direct --seed $s \
    --output runs/mv4/direct_seed$s

  python scripts/01_train_teacher.py \
    --data data/malnet-images-tiny \
    --arch mv4 --variant ic_dual --seed $s \
    --output runs/mv4/ic_dual_seed$s
done
```

Each run saves `best.pt`, `val_logits.npz`, `train_logits.npz`, `history.csv`, and `summary.json`.

### 2. Sweep Validation Fusion Weight (`beta`)

```bash
python scripts/02_sweep_fusion.py \
  --direct-dirs runs/mv4/direct_seed0 runs/mv4/direct_seed1 runs/mv4/direct_seed2 runs/mv4/direct_seed3 runs/mv4/direct_seed4 \
  --ic-dirs runs/mv4/ic_dual_seed0 runs/mv4/ic_dual_seed1 runs/mv4/ic_dual_seed2 runs/mv4/ic_dual_seed3 runs/mv4/ic_dual_seed4 \
  --select-interior \
  --output runs/mv4/beta_sweep
```

Validation-selected distillation settings per backbone (applied automatically by `03_train_student.py` for each `--arch` unless overridden):

| Backbone (`--arch`) | `timm` Identifier | `beta` | `lambda` | `T` |
| --- | --- | :---: | :---: | :---: |
| `mv4` | `mobilenetv4_conv_small.e3600_r256_in1k` | 0.5 | 0.25 | 4 |
| `convnext` | `convnextv2_atto.fcmae_ft_in1k` | 0.6 | 0.50 | 2 |
| `r18fpn` | `resnet18.tv_in1k` | 0.7 | 0.75 | 4 |

### 3. Train Single-Stream Students

```bash
for s in 0 1 2 3 4; do
  python scripts/03_train_student.py \
    --data data/malnet-images-tiny \
    --arch mv4 --method ctd --seed $s \
    --direct-teacher runs/mv4/direct_seed$s/train_logits.npz \
    --ic-teacher runs/mv4/ic_dual_seed$s/train_logits.npz \
    --output runs/mv4/ctd_seed$s
done
```

For single-teacher ablations, pass `--method direct_kd` (with `--direct-teacher`) or `--method ic_kd` (with `--ic-teacher`). Teacher `.pt` checkpoints are also accepted directly in place of cached `train_logits.npz`.

### 4. Evaluate, Benchmark Pooled CPU Latency, and Analyze Complementarity

Evaluate each trained model on the test split:

```bash
for s in 0 1 2 3 4; do
  python scripts/04_evaluate.py \
    --data data/malnet-images-tiny --split test \
    --checkpoint runs/mv4/ctd_seed$s/best.pt \
    --output runs/mv4/eval_ctd_seed$s
done
```

Measure pooled single-core FP32 CPU latency across all five checkpoints (5 × 1,024 = 5,120 timed samples, saved to `latency_samples.csv` and `latency_summary.json`):

```bash
python scripts/04_evaluate.py \
  --data data/malnet-images-tiny --split test \
  --checkpoints runs/mv4/ctd_seed0/best.pt runs/mv4/ctd_seed1/best.pt runs/mv4/ctd_seed2/best.pt runs/mv4/ctd_seed3/best.pt runs/mv4/ctd_seed4/best.pt \
  --benchmark-latency --cpu-core 0 \
  --output runs/mv4/latency_ctd
```

Compute the four-group teacher complementarity and student accuracy-gain decomposition for a seed (after evaluating the corresponding teacher and student checkpoints):

```bash
python scripts/04_evaluate.py \
  --complementarity \
  --direct-logits runs/mv4/eval_direct_seed0/test_logits.npz \
  --ic-logits runs/mv4/eval_ic_dual_seed0/test_logits.npz \
  --direct-kd-logits runs/mv4/eval_direct_kd_seed0/test_logits.npz \
  --ic-kd-logits runs/mv4/eval_ic_kd_seed0/test_logits.npz \
  --ctd-logits runs/mv4/eval_ctd_seed0/test_logits.npz \
  --output runs/mv4/complementarity_seed0
```

## Main Results on MalNet-Image-Tiny

Five-run mean ± s.d. on the test split (17,486 images). FLOPs denote 2 × MACs at 256 × 256 input; latency is single-thread FP32 CPU median per-sample time pooled over 5,120 measurements (Intel Core Ultra 7 270K Plus).

| Method | Accuracy (%) | Macro-F1 (%) | Params (M) | FLOPs (G) | Latency (ms) |
| --- | :---: | :---: | :---: | :---: | :---: |
| Direct-MV4 | 77.30 ± 0.10 | 66.58 ± 0.42 | 2.548 | 0.482 | 7.62 |
| IC-Dual-MV4 | 77.29 ± 0.14 | 66.13 ± 0.40 | 2.586 | 0.531 | 9.76 |
| Direct-KD (MV4) | 78.36 ± 0.25 | 67.45 ± 0.29 | 2.548 | 0.482 | 7.65 |
| IC-KD (MV4) | 78.54 ± 0.27 | 67.85 ± 0.30 | 2.548 | 0.482 | 7.59 |
| CTD-MV4 | 78.83 ± 0.20 | 68.09 ± 0.35 | 2.548 | 0.482 | 7.66 |
| ConvNeXt V2-Atto | 77.72 ± 0.18 | 66.76 ± 0.28 | 3.401 | 1.429 | 25.95 |
| CTD-ConvNeXt V2-Atto | 78.78 ± 0.04 | 67.88 ± 0.23 | 3.401 | 1.429 | 25.96 |
| ResNet18+FPN | 78.70 ± 0.31 | 68.41 ± 0.62 | 11.467 | 5.015 | 51.79 |
| CTD-ResNet18+FPN | 79.84 ± 0.25 | 69.19 ± 0.29 | 11.467 | 5.015 | 51.71 |

## License

Released under the [MIT License](LICENSE).
