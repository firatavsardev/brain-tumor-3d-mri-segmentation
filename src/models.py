"""Three comparable 3D volumetric deep learning models for multi-modal brain tumor segmentation:
1. UNet3D (Baseline - Cicek et al., 2016)
2. AttentionUNet3D (Oktay et al., 2018 - 3D additive attention gates)
3. SegResNet3D (Primary / Proposed - Myronenko, 2018, BraTS 1st place via MONAI)
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from monai.networks.nets import SegResNet


class ConvBlock3D(nn.Module):
    """Double 3D convolution with InstanceNorm3d and LeakyReLU."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm3d(out_ch, affine=True),
            nn.LeakyReLU(0.01, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AttentionGate3D(nn.Module):
    """3D Additive Attention Gate suppressing irrelevant healthy background on skip paths."""

    def __init__(self, f_g: int, f_l: int, f_int: int) -> None:
        super().__init__()
        self.w_g = nn.Sequential(
            nn.Conv3d(f_g, f_int, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm3d(f_int, affine=True),
        )
        self.w_x = nn.Sequential(
            nn.Conv3d(f_l, f_int, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm3d(f_int, affine=True),
        )
        self.psi = nn.Sequential(
            nn.Conv3d(f_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.w_g(g)
        x1 = self.w_x(x)
        psi = self.relu(g1 + x1)
        alpha = self.psi(psi)
        return x * alpha


class UNet3D(nn.Module):
    """Standard 4-level 3D U-Net baseline (Cicek et al., 2016)."""

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        channels: Tuple[int, int, int, int] = (16, 32, 64, 128),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = channels
        self.enc1 = ConvBlock3D(in_channels, c1)
        self.pool1 = nn.MaxPool3d(2)
        self.enc2 = ConvBlock3D(c1, c2)
        self.pool2 = nn.MaxPool3d(2)
        self.enc3 = ConvBlock3D(c2, c3)
        self.pool3 = nn.MaxPool3d(2)
        self.bottleneck = nn.Sequential(ConvBlock3D(c3, c4), nn.Dropout3d(p=dropout))

        self.up3 = nn.ConvTranspose3d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ConvBlock3D(c3 * 2, c3)
        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock3D(c2 * 2, c2)
        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ConvBlock3D(c1 * 2, c1)

        self.head = nn.Conv3d(c1, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))

        d3 = self.up3(b)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.head(d1)


class AttentionUNet3D(nn.Module):
    """3D Attention U-Net (Oktay et al., 2018 extension) with gated skip connections."""

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        channels: Tuple[int, int, int, int] = (16, 32, 64, 128),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = channels
        self.enc1 = ConvBlock3D(in_channels, c1)
        self.pool1 = nn.MaxPool3d(2)
        self.enc2 = ConvBlock3D(c1, c2)
        self.pool2 = nn.MaxPool3d(2)
        self.enc3 = ConvBlock3D(c2, c3)
        self.pool3 = nn.MaxPool3d(2)
        self.bottleneck = nn.Sequential(ConvBlock3D(c3, c4), nn.Dropout3d(p=dropout))

        self.up3 = nn.ConvTranspose3d(c4, c3, kernel_size=2, stride=2)
        self.ag3 = AttentionGate3D(c3, c3, max(c3 // 2, 8))
        self.dec3 = ConvBlock3D(c3 * 2, c3)

        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.ag2 = AttentionGate3D(c2, c2, max(c2 // 2, 8))
        self.dec2 = ConvBlock3D(c2 * 2, c2)

        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.ag1 = AttentionGate3D(c1, c1, max(c1 // 2, 8))
        self.dec1 = ConvBlock3D(c1 * 2, c1)

        self.head = nn.Conv3d(c1, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))

        d3 = self.up3(b)
        e3_g = self.ag3(g=d3, x=e3)
        d3 = self.dec3(torch.cat([d3, e3_g], dim=1))

        d2 = self.up2(d3)
        e2_g = self.ag2(g=d2, x=e2)
        d2 = self.dec2(torch.cat([d2, e2_g], dim=1))

        d1 = self.up1(d2)
        e1_g = self.ag1(g=d1, x=e1)
        d1 = self.dec1(torch.cat([d1, e1_g], dim=1))
        return self.head(d1)


def build_model(model_name: str, in_channels: int = 4, out_channels: int = 3) -> nn.Module:
    """Instantiate one of the 3 benchmark 3D segmentation architectures."""
    name = model_name.lower().strip()
    if name == "unet3d":
        return UNet3D(in_channels=in_channels, out_channels=out_channels, channels=(16, 32, 64, 128), dropout=0.1)
    if name == "attention_unet3d":
        return AttentionUNet3D(in_channels=in_channels, out_channels=out_channels, channels=(16, 32, 64, 128), dropout=0.1)
    if name == "segresnet3d":
        return SegResNet(
            spatial_dims=3,
            init_filters=16,
            in_channels=in_channels,
            out_channels=out_channels,
            dropout_prob=0.15,
            blocks_down=(1, 2, 2, 4),
            blocks_up=(1, 1, 1),
            norm=("GROUP", {"num_groups": 8}),
        )
    raise ValueError(f"Unknown model_name: {model_name}")


def count_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
