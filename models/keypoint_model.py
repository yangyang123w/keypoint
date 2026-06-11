import torch
import torch.nn as nn
import torch.nn.functional as F

from models.backbones import build_backbone
from models.dpt_head import DPTKeypointHead


class LinearProbeHead(nn.Module):
    def __init__(self, in_dim: int, num_keypoints: int):
        super().__init__()
        self.proj = nn.Conv2d(in_dim, num_keypoints, kernel_size=1)

    def forward(self, feat, out_size=None):
        logits = self.proj(feat)
        if out_size is not None:
            logits = F.interpolate(logits, size=out_size, mode="bilinear", align_corners=False)
        return logits


class ConvProbeHead(nn.Module):
    def __init__(self, in_dim: int, num_keypoints: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_dim, hidden_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, num_keypoints, 1),
        )

    def forward(self, feat, out_size=None):
        logits = self.net(feat)
        if out_size is not None:
            logits = F.interpolate(logits, size=out_size, mode="bilinear", align_corners=False)
        return logits


class BackboneDPTHeatmapKeypoint(nn.Module):
    def __init__(
        self,
        num_keypoints: int,
        backbone: str,
        weight_path: str,
        image_size: int = 224,
        head_type: str = "dpt",
        hidden_dim: int = 256,
        freeze_backbone: bool = True,
    ):
        super().__init__()
        self.image_size = int(image_size)
        self.head_type = head_type
        self.backbone = build_backbone(backbone, weight_path=weight_path, freeze=freeze_backbone)
        c = self.backbone.out_dim
        if head_type in ["linear", "linear_probe", "dinov2_linear_probe"]:
            self.head = LinearProbeHead(c, num_keypoints)
        elif head_type in ["conv", "conv_probe"]:
            self.head = ConvProbeHead(c, num_keypoints, hidden_dim=hidden_dim)
        elif head_type in ["dpt", "dpt_head", "dinov2_dpt"]:
            self.head = DPTKeypointHead(c, num_keypoints, features=hidden_dim)
        else:
            raise ValueError(f"Unknown head_type={head_type}. Use dpt, linear_probe, or conv_probe.")
        self.set_backbone_trainable(not freeze_backbone)

    def set_backbone_trainable(self, trainable: bool):
        self.backbone.set_trainable(trainable)

    def _backbone_forward(self, x):
        if self.head_type in ["dpt", "dpt_head", "dinov2_dpt"]:
            return self.backbone.forward_intermediates(x)
        return self.backbone(x)

    def forward(self, x, out_size=None):
        frozen = not any(p.requires_grad for p in self.backbone.parameters())
        if frozen:
            self.backbone.eval()
            with torch.no_grad():
                feat = self._backbone_forward(x)
        else:
            feat = self._backbone_forward(x)
        return self.head(feat, out_size=out_size)
