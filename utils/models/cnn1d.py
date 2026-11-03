"""1D CNN over time for skeletal feature sequences."""

from __future__ import annotations

import torch
import torch.nn as nn


class IntentCNN1D(nn.Module):
    def __init__(self, n_feat: int, hidden: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_feat, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(hidden, hidden, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) -> (B, F, T)
        h = self.conv(x.transpose(1, 2)).squeeze(-1)
        return self.fc(h).squeeze(-1)
