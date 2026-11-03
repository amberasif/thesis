"""Intent classifiers: LSTM + registry for Dense / GRU / CNN / Transformer / BiLSTM / pretrained."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from utils.models.bilstm import IntentBiLSTM
from utils.models.cnn1d import IntentCNN1D
from utils.models.dense import IntentDense
from utils.models.gru import IntentGRU
from utils.models.pretrained_resnet import IntentPretrainedResNet
from utils.models.transformer import IntentTransformer


class IntentLSTM(nn.Module):
    def __init__(self, n_feat: int, hidden: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, batch_first=True, num_layers=1)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


MODEL_BUILDERS = {
    "lstm": lambda n_feat, T, hidden, **kw: IntentLSTM(n_feat, hidden=hidden),
    "dense": lambda n_feat, T, hidden, **kw: IntentDense(n_feat, T, hidden=hidden),
    "gru": lambda n_feat, T, hidden, **kw: IntentGRU(n_feat, hidden=hidden),
    "cnn1d": lambda n_feat, T, hidden, **kw: IntentCNN1D(n_feat, hidden=hidden),
    "transformer": lambda n_feat, T, hidden, **kw: IntentTransformer(n_feat, T, hidden=hidden),
    "bilstm": lambda n_feat, T, hidden, **kw: IntentBiLSTM(n_feat, hidden=hidden),
    "pretrained_resnet": lambda n_feat, T, hidden, **kw: IntentPretrainedResNet(
        n_feat, T, freeze_backbone=kw.get("freeze_backbone", True)
    ),
}


def build_model(name: str, n_feat: int, T: int = 10, hidden: int = 64, **kw) -> nn.Module:
    key = name.lower().replace("-", "_")
    if key not in MODEL_BUILDERS:
        raise ValueError(f"Unknown model '{name}'. Choose from: {sorted(MODEL_BUILDERS)}")
    return MODEL_BUILDERS[key](n_feat, T, hidden, **kw)


def load_intent_model(path: Path | str, map_location: str | torch.device = "cpu"):
    """Load any intent checkpoint; returns (model, ckpt)."""
    path = Path(path)
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    n_feat = int(ckpt["n_feat"])
    hidden = int(ckpt.get("hidden", 64))
    T = int(ckpt.get("T", 10))
    name = str(ckpt.get("model_name", "lstm"))
    # Infer from filename if old LSTM ckpt
    if "model_name" not in ckpt:
        stem = path.stem.lower()
        for k in MODEL_BUILDERS:
            if k in stem:
                name = k
                break
        else:
            name = "lstm"
    kw = {}
    if name == "pretrained_resnet":
        kw["freeze_backbone"] = bool(ckpt.get("freeze_backbone", True))
    model = build_model(name, n_feat, T=T, hidden=hidden, **kw)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
