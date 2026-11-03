"""Small Transformer encoder for intent sequences."""

from __future__ import annotations

import torch
import torch.nn as nn


class IntentTransformer(nn.Module):
    def __init__(self, n_feat: int, T: int, hidden: int = 64, nhead: int = 4, nlayers: int = 2):
        super().__init__()
        # project features to d_model divisible by nhead
        d_model = max(nhead * ((hidden + nhead - 1) // nhead), nhead * 8)
        self.proj = nn.Linear(n_feat, d_model)
        self.pos = nn.Parameter(torch.zeros(1, T, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=0.1, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=nlayers)
        self.fc = nn.Linear(d_model, 1)
        nn.init.normal_(self.pos, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F)
        t = x.size(1)
        h = self.proj(x) + self.pos[:, :t, :]
        h = self.encoder(h)
        return self.fc(h[:, -1, :]).squeeze(-1)
