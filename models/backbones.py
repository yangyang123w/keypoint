from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from models.dinov3 import DINOv3FeatureBackbone
from models.fetalclip import FetalCLIPFeatureBackbone
from models.openus import OpenUSFeatureBackbone
from models.usfm import USFMFeatureBackbone


def _as_feature_list(feats: torch.Tensor | Sequence[torch.Tensor]) -> list[torch.Tensor]:
    if isinstance(feats, (list, tuple)):
        return list(feats)
    return [feats, feats, feats, feats]


class UnifiedBackbone(nn.Module):
    """Backbone adapter returning dense feature maps for the shared DPT head."""

    def __init__(self, name: str, weight_path: str, freeze: bool = True) -> None:
        super().__init__()
        self.name = name.lower()
        self.freeze = bool(freeze)
        if self.name == "dinov3":
            self.backbone = DINOv3FeatureBackbone(weight_path, freeze=freeze)
            self.dpt_layers = (2, 5, 8, 11)
        elif self.name == "usfm":
            self.backbone = USFMFeatureBackbone(weight_path, freeze=freeze)
            self.dpt_layers = (3, 5, 7, 11)
        elif self.name == "fetalclip":
            self.backbone = FetalCLIPFeatureBackbone(weight_path, freeze=freeze)
            self.dpt_layers = None
        elif self.name == "openus":
            self.backbone = OpenUSFeatureBackbone(weight_path, freeze=freeze)
            self.dpt_layers = None
        else:
            raise ValueError(f"Unsupported backbone: {name}. Use dinov3, usfm, fetalclip, or openus.")
        self.out_dim = int(self.backbone.out_dim)

    def set_trainable(self, trainable: bool) -> None:
        for param in self.backbone.parameters():
            param.requires_grad = trainable
        if hasattr(self.backbone, "freeze"):
            self.backbone.freeze = not trainable
        self.backbone.train(trainable)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_intermediates(x)
        return feats[-1]

    def forward_intermediates(self, x: torch.Tensor) -> list[torch.Tensor]:
        if self.name == "dinov3":
            feats = self.backbone.backbone.get_intermediate_layers(
                x,
                n=self.dpt_layers,
                reshape=True,
                return_class_token=False,
                return_extra_tokens=False,
                norm=True,
            )
            return list(feats)

        raw = self.backbone.backbone(x) if self.name == "usfm" else self.backbone(x)
        feats = _as_feature_list(raw)
        if len(feats) == 1:
            return [feats[0], feats[0], feats[0], feats[0]]
        if len(feats) < 4:
            return [feats[-1], feats[-1], feats[-1], feats[-1]]
        return feats[-4:]


def build_backbone(name: str, weight_path: str, freeze: bool = True) -> UnifiedBackbone:
    return UnifiedBackbone(name=name, weight_path=weight_path, freeze=freeze)

