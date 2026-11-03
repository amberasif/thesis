"""Bidirectional LSTM for crossing intent."""

from __future__ import annotations

import torch
import torch.nn as nn


class IntentBiLSTM(nn.Module):
    def __init__(self, n_feat: int, hidden: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, batch_first=True, num_layers=1, bidirectional=True)
        self.fc = nn.Linear(hidden * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)
