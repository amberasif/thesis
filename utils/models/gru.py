"""GRU classifier for crossing intent."""

from __future__ import annotations

import torch
import torch.nn as nn


class IntentGRU(nn.Module):
    def __init__(self, n_feat: int, hidden: int = 64):
        super().__init__()
        self.gru = nn.GRU(n_feat, hidden, batch_first=True, num_layers=1)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :]).squeeze(-1)
