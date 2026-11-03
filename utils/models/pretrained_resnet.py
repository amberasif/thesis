"""
Pretrained ResNet18 (ImageNet) fine-tuned on skeletal feature maps.

Treats (T, F) window as a 1-channel "image", upsamples to 3x64x64,
and classifies with a pretrained ResNet backbone (transfer learning).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import ResNet18_Weights


class IntentPretrainedResNet(nn.Module):
    def __init__(self, n_feat: int, T: int, freeze_backbone: bool = True):
        super().__init__()
        self.n_feat = n_feat
        self.T = T
        weights = ResNet18_Weights.DEFAULT
        backbone = models.resnet18(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        if freeze_backbone:
            for p in backbone.parameters():
                p.requires_grad = False
            # unfreeze last block for light adaptation
            for p in backbone.layer4.parameters():
                p.requires_grad = True
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(in_features, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def _to_image(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) -> (B, 1, T, F) -> resize to 64x64 -> 3-channel
        b = x.size(0)
        img = x.unsqueeze(1)  # (B, 1, T, F)
        img = F.interpolate(img, size=(64, 64), mode="bilinear", align_corners=False)
        img = img.repeat(1, 3, 1, 1)
        # normalize roughly like ImageNet
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        # map features to ~[0,1] via tanh-ish scale
        img = torch.tanh(img) * 0.5 + 0.5
        return (img - mean) / std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        img = self._to_image(x)
        feat = self.backbone(img)
        return self.head(feat).squeeze(-1)
