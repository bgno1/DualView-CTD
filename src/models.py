"""Backbone architectures and intensity-composition dual-view modeling."""

from __future__ import annotations

import timm
import torch
from torch import nn
import torch.nn.functional as F

from src.data import IMAGENET_MEAN, IMAGENET_STD

BACKBONE_SPECS = {
    "mv4": "mobilenetv4_conv_small.e3600_r256_in1k",
    "convnext": "convnextv2_atto.fcmae_ft_in1k",
    "r18fpn": "resnet18.tv_in1k",
}


class ResNet18FPN(nn.Module):
    """ResNet18 backbone with a four-level top-down feature pyramid head."""

    def __init__(self, num_classes: int = 43, pretrained: bool = True) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            BACKBONE_SPECS["r18fpn"],
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3, 4),
        )
        self.lateral = nn.ModuleList(
            nn.Conv2d(ch, 256, kernel_size=1) for ch in self.backbone.feature_info.channels()
        )
        self.classifier = nn.Linear(256 * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        pyramid = [None] * 4
        pyramid[3] = self.lateral[3](feats[3])
        for idx in (2, 1, 0):
            upsampled = F.interpolate(pyramid[idx + 1], size=feats[idx].shape[-2:], mode="nearest")
            pyramid[idx] = self.lateral[idx](feats[idx]) + upsampled
        pooled = [F.adaptive_avg_pool2d(level, 1).flatten(1) for level in pyramid]
        return self.classifier(torch.cat(pooled, dim=1))


def decompose_dual_views(
    normalized_rgb: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decompose an ImageNet-normalized byte image into intensity and composition views (Eqs. 4-5)."""
    rgb = (normalized_rgb * std + mean).clamp(0.0, 1.0)
    intensity = rgb.amax(dim=1, keepdim=True).repeat(1, 3, 1, 1)
    intensity_norm = (intensity - mean) / std
    total = rgb.sum(dim=1, keepdim=True)
    composition = torch.where(total > eps, rgb / total.clamp_min(eps), torch.zeros_like(rgb))
    return intensity_norm, composition


class DepthwiseSeparableDownsample(nn.Module):
    """Stride-2 depthwise-separable block with single-group GroupNorm and SiLU."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                groups=in_channels,
                bias=False,
            ),
            nn.GroupNorm(1, in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(1, out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CompositionEncoder(nn.Module):
    """Lightweight modulation branch producing 1/8 (64-ch) and 1/16 (96-ch) composition features."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 12, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(1, 12),
            nn.SiLU(inplace=True),
        )
        self.stage0 = DepthwiseSeparableDownsample(12, 32)
        self.stage1 = DepthwiseSeparableDownsample(32, 64)
        self.stage2 = DepthwiseSeparableDownsample(64, 96)

    def forward(self, composition: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.stage0(self.stem(composition))
        feat_8 = self.stage1(feat)
        feat_16 = self.stage2(feat_8)
        return feat_8, feat_16


class ZeroInitFiLM(nn.Module):
    """Spatially varying FiLM layer initialized to an exact identity mapping (Eq. 6)."""

    def __init__(self, in_channels: int, target_channels: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, 2 * target_channels, kernel_size=1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, feat: torch.Tensor, comp_feat: torch.Tensor) -> torch.Tensor:
        if feat.shape[-2:] != comp_feat.shape[-2:]:
            raise ValueError(f"Spatial size mismatch: {feat.shape[-2:]} vs {comp_feat.shape[-2:]}")
        gamma, delta = self.proj(comp_feat).chunk(2, dim=1)
        return feat * (1.0 + torch.tanh(gamma)) + delta


class DualViewMobileNetV4(nn.Module):
    """IC-Dual wrapper for MobileNetV4-Conv-S with FiLM modulation at 1/8 and 1/16 scales."""

    def __init__(self, base_model: nn.Module) -> None:
        super().__init__()
        self.base = base_model
        self.comp_encoder = CompositionEncoder()
        self.film1 = ZeroInitFiLM(64, 64)
        self.film2 = ZeroInitFiLM(96, 96)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN)[None, :, None, None])
        self.register_buffer("std", torch.tensor(IMAGENET_STD)[None, :, None, None])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        intensity, composition = decompose_dual_views(x, self.mean, self.std)
        comp_8, comp_16 = self.comp_encoder(composition)

        h = self.base.bn1(self.base.conv_stem(intensity))
        h = self.base.blocks[0](h)
        h = self.film1(self.base.blocks[1](h), comp_8)
        h = self.film2(self.base.blocks[2](h), comp_16)
        h = self.base.blocks[3](h)
        h = self.base.blocks[4](h)
        return self.base.forward_head(h)


class DualViewHookedModel(nn.Module):
    """IC-Dual wrapper applying 1/8 and 1/16 FiLM modulation via forward hooks."""

    def __init__(self, base_model: nn.Module, arch: str) -> None:
        super().__init__()
        self.base = base_model
        self.comp_encoder = CompositionEncoder()
        if arch == "convnext":
            stages = (base_model.stages[1], base_model.stages[2])
            channels = (
                base_model.feature_info[1]["num_chs"],
                base_model.feature_info[2]["num_chs"],
            )
        elif arch == "r18fpn":
            stages = (base_model.backbone.layer2, base_model.backbone.layer3)
            channels = (128, 256)
        else:
            raise ValueError(f"Unsupported hooked architecture: {arch}")

        self.film1 = ZeroInitFiLM(64, channels[0])
        self.film2 = ZeroInitFiLM(96, channels[1])
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN)[None, :, None, None])
        self.register_buffer("std", torch.tensor(IMAGENET_STD)[None, :, None, None])
        self._comp_8: torch.Tensor | None = None
        self._comp_16: torch.Tensor | None = None
        stages[0].register_forward_hook(self._modulate_stage1)
        stages[1].register_forward_hook(self._modulate_stage2)

    def _modulate_stage1(self, _module: nn.Module, _inputs: tuple, output: torch.Tensor) -> torch.Tensor:
        if self._comp_8 is None:
            return output
        return self.film1(output, self._comp_8)

    def _modulate_stage2(self, _module: nn.Module, _inputs: tuple, output: torch.Tensor) -> torch.Tensor:
        if self._comp_16 is None:
            return output
        return self.film2(output, self._comp_16)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        intensity, composition = decompose_dual_views(x, self.mean, self.std)
        self._comp_8, self._comp_16 = self.comp_encoder(composition)
        try:
            return self.base(intensity)
        finally:
            self._comp_8 = None
            self._comp_16 = None


def build_model(
    arch: str,
    variant: str = "direct",
    num_classes: int = 43,
    pretrained: bool = True,
) -> nn.Module:
    """Build a Direct single-stream model or an IC-Dual teacher for the given backbone."""
    if arch not in BACKBONE_SPECS:
        raise ValueError(f"Unknown architecture {arch!r}; expected one of {tuple(BACKBONE_SPECS)}")
    if variant not in ("direct", "ic_dual"):
        raise ValueError(f"Unknown variant {variant!r}; expected 'direct' or 'ic_dual'")

    if arch == "r18fpn":
        base = ResNet18FPN(num_classes=num_classes, pretrained=pretrained)
    else:
        base = timm.create_model(BACKBONE_SPECS[arch], pretrained=pretrained, num_classes=num_classes)

    if variant == "direct":
        return base
    if arch == "mv4":
        return DualViewMobileNetV4(base)
    return DualViewHookedModel(base, arch=arch)
