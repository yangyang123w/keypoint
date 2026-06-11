import torch
import torch.nn as nn


class KeypointHeatmapLoss(nn.Module):
    def __init__(self, pos_weight: float = 10.0, loss_type: str = 'mse'):
        super().__init__()
        self.pos_weight = float(pos_weight)
        self.loss_type = loss_type

    def forward(self, logits, target, visible):
        # logits/target: [B,C,H,W], visible: [B,C]
        pred = torch.sigmoid(logits)
        mask = visible[:, :, None, None]
        if self.loss_type == 'bce':
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction='none')
            weight = 1.0 + self.pos_weight * target
            loss = loss * weight * mask
        else:
            loss = (pred - target) ** 2
            weight = 1.0 + self.pos_weight * target
            loss = loss * weight * mask
        denom = mask.sum() * target.shape[-1] * target.shape[-2] + 1e-6
        return loss.sum() / denom
