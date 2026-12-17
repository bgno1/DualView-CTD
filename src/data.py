"""Dataset loading, preprocessing, seeding, and class-weight utilities."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torchvision.datasets import ImageFolder
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class IndexedImageFolder(ImageFolder):
    """ImageFolder returning (image, target, sample_index) for cached logit lookup."""

    def __getitem__(self, index: int):
        image, target = super().__getitem__(index)
        return image, target, index


def build_transform(img_size: int = 256) -> Compose:
    """Deterministic resize and ImageNet normalization without data augmentation."""
    return Compose(
        [
            Resize((img_size, img_size), antialias=True),
            ToTensor(),
            Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def load_split(
    data_root: str | Path,
    split: str,
    img_size: int = 256,
    indexed: bool = False,
) -> ImageFolder:
    """Load one split (train, val, or test) from an ImageFolder directory."""
    split_dir = Path(data_root) / split
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Dataset split directory not found: {split_dir}")
    dataset_cls = IndexedImageFolder if indexed else ImageFolder
    return dataset_cls(split_dir, transform=build_transform(img_size))


def compute_class_weights(targets: Sequence[int], num_classes: int) -> torch.Tensor:
    """Inverse square-root class weights normalized to unit mean (Eq. 2)."""
    counts = np.bincount(np.asarray(targets, dtype=np.int64), minlength=num_classes)
    if np.any(counts == 0):
        raise ValueError("Every class in the training split must contain at least one sample.")
    weights = np.sqrt(counts.sum() / (num_classes * counts.astype(np.float64)))
    weights /= weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


def set_seed(seed: int) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id: int) -> None:
    """Deterministic seed initialization for PyTorch DataLoader workers."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)
