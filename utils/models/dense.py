"""Dense (MLP) classifier — flattens temporal skeleton window."""

from __future__ import annotations

import torch
import torch.nn as nn


class IntentDense(nn.Module):
    def __init__(self, n_feat: int, T: int, hidden: int = 64):
        super().__init__()
        inp = n_feat * T
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(inp, hidden * 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden * 2, hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        return self.net(x).squeeze(-1)
