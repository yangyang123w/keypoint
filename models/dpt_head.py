from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, groups: int = 8):
        super().__init__()
        groups = min(groups, out_ch)
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FeatureFusionBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = ConvGNAct(channels, channels)
        self.conv2 = ConvGNAct(channels, channels)

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
        if residual is not None:
            residual = F.interpolate(residual, size=x.shape[-2:], mode="bilinear", align_corners=False)
            x = x + residual
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class DPTKeypointHead(nn.Module):
    """DINOv3-style multi-scale DPT decoder for dense keypoint heatmaps."""

    def __init__(self, in_dim: int, num_keypoints: int, features: int = 256, dropout: float = 0.1):
        super().__init__()
        self.proj1 = nn.Conv2d(in_dim, features, kernel_size=1)
        self.proj2 = nn.Conv2d(in_dim, features, kernel_size=1)
        self.proj3 = nn.Conv2d(in_dim, features, kernel_size=1)
        self.proj4 = nn.Conv2d(in_dim, features, kernel_size=1)

        self.resample1 = nn.Sequential(
            nn.ConvTranspose2d(features, features, kernel_size=4, stride=4),
            nn.GroupNorm(8, features),
            nn.GELU(),
        )
        self.resample2 = nn.Sequential(
            nn.ConvTranspose2d(features, features, kernel_size=2, stride=2),
            nn.GroupNorm(8, features),
            nn.GELU(),
        )
        self.resample3 = nn.Identity()
        self.resample4 = nn.Sequential(
            nn.Conv2d(features, features, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, features),
            nn.GELU(),
        )

        self.fuse4 = FeatureFusionBlock(features)
        self.fuse3 = FeatureFusionBlock(features)
        self.fuse2 = FeatureFusionBlock(features)
        self.fuse1 = FeatureFusionBlock(features)
        self.head = nn.Sequential(
            ConvGNAct(features, features),
            nn.Dropout2d(dropout),
            nn.Conv2d(features, num_keypoints, kernel_size=1),
        )

    def forward(self, feats: List[torch.Tensor], out_size=None):
        if len(feats) != 4:
            raise ValueError(f"DPTKeypointHead expects 4 feature maps, got {len(feats)}")
        f1 = self.resample1(self.proj1(feats[0]))
        f2 = self.resample2(self.proj2(feats[1]))
        f3 = self.resample3(self.proj3(feats[2]))
        f4 = self.resample4(self.proj4(feats[3]))
        p4 = self.fuse4(f4)
        p3 = self.fuse3(f3, p4)
        p2 = self.fuse2(f2, p3)
        p1 = self.fuse1(f1, p2)
        logits = self.head(p1)
        if out_size is not None:
            logits = F.interpolate(logits, size=out_size, mode="bilinear", align_corners=False)
        return logits
