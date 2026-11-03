"""Train a classifier from numpy arrays (for CV); returns metrics + fitted model."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from utils.intent_metrics import metrics
from utils.train_loop import pick_device


def train_from_arrays(
    model: nn.Module,
    Xtr: np.ndarray,
    ytr: np.ndarray,
    Xte: np.ndarray,
    yte: np.ndarray,
    *,
    cfg: dict,
    Xval: np.ndarray | None = None,
    yval: np.ndarray | None = None,
    epochs: int | None = None,
    quiet: bool = True,
    build_batch: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[dict, nn.Module]:
    device = pick_device(cfg)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["intent"]["lr"]))
    n0, n1 = max(1, int((ytr == 0).sum())), max(1, int((ytr == 1).sum()))
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n0 / n1], device=device))

    ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32)))
    bs = min(int(cfg["intent"]["batch"]), len(ds))
    loader = DataLoader(ds, batch_size=max(1, bs), shuffle=True)

    def _fwd(x: torch.Tensor) -> torch.Tensor:
        if build_batch is not None:
            x = build_batch(x)
        return model(x)

    n_epochs = int(epochs if epochs is not None else cfg["intent"]["epochs"])
    best_val, best_state = -1.0, None
    use_val = Xval is not None and yval is not None and len(Xval) > 0

    for epoch in range(1, n_epochs + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(_fwd(xb), yb)
            loss.backward()
            opt.step()

        if use_val:
            model.eval()
            with torch.no_grad():
                val_pred = (torch.sigmoid(_fwd(torch.from_numpy(Xval).to(device))) >= 0.5).cpu().numpy().astype(int)
            val_acc = float((val_pred == yval).mean())
            if val_acc >= best_val:
                best_val = val_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        elif not quiet and (epoch == 1 or epoch % 10 == 0):
            print(f"  epoch {epoch:03d}")

    if best_state is not None:
        model.load_state_dict(best_state)
    elif not use_val:
        # keep last epoch weights
        pass

    model.eval()
    with torch.no_grad():
        pred = (torch.sigmoid(_fwd(torch.from_numpy(Xte).to(device))) >= 0.5).cpu().numpy().astype(int)
    tm = metrics(yte, pred)
    tm["n"] = int(len(yte))
    tm["best_val"] = float(best_val) if best_val >= 0 else None
    return tm, model
