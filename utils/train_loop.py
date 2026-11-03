"""Shared train / eval helpers for intent classifiers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from utils.intent_metrics import load_split, metrics


def pick_device(cfg) -> torch.device:
    want_gpu = str(cfg.get("detector", {}).get("device", "cpu")) != "cpu"
    return torch.device("cuda" if want_gpu and torch.cuda.is_available() else "cpu")


def train_classifier(
    model: nn.Module,
    *,
    data_dir: Path,
    model_dir: Path,
    ckpt_name: str,
    history_name: str,
    cfg: dict,
    extra_ckpt: dict | None = None,
    build_batch: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> dict:
    """
    Train binary classifier on intent/dataset splits.
    Model forward(x) -> logits (B,).
    """
    train = load_split(data_dir / "train.npz")
    val = load_split(data_dir / "val.npz")
    test = load_split(data_dir / "test.npz")
    if train is None:
        raise SystemExit("Run scripts/05_build_dataset.py first.")

    Xtr, ytr, _ = train
    device = pick_device(cfg)
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg["intent"]["lr"]))
    n0, n1 = max(1, int((ytr == 0).sum())), max(1, int((ytr == 1).sum()))
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([n0 / n1], device=device))

    ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr.astype(np.float32)))
    loader = DataLoader(ds, batch_size=min(int(cfg["intent"]["batch"]), len(ds)), shuffle=True)
    Xv, yv = (val[0], val[1]) if val and len(val[0]) else (None, None)

    def _fwd(x: torch.Tensor) -> torch.Tensor:
        if build_batch is not None:
            x = build_batch(x)
        return model(x)

    best_val, best_state = -1.0, None
    history = []
    epochs = int(cfg["intent"]["epochs"])
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(_fwd(xb), yb)
            loss.backward()
            opt.step()
            total += float(loss.item()) * len(xb)
        train_loss = total / len(ds)

        model.eval()
        with torch.no_grad():
            train_pred = (torch.sigmoid(_fwd(torch.from_numpy(Xtr).to(device))) >= 0.5).cpu().numpy().astype(int)
        train_acc = float((train_pred == ytr).mean())
        val_acc = None
        if Xv is not None:
            with torch.no_grad():
                val_pred = (torch.sigmoid(_fwd(torch.from_numpy(Xv).to(device))) >= 0.5).cpu().numpy().astype(int)
            val_acc = float((val_pred == yv).mean())
            if val_acc >= best_val:
                best_val = val_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc, "val_acc": val_acc})
        if epoch % 10 == 0 or epoch == 1:
            print(f"epoch {epoch:03d}  loss={train_loss:.4f}  train_acc={train_acc:.3f}  val_acc={val_acc}")

    if best_state:
        model.load_state_dict(best_state)

    model_dir.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "state_dict": model.state_dict(),
        "n_feat": int(Xtr.shape[-1]),
        "T": int(Xtr.shape[1]),
        "hidden": int(cfg["intent"]["hidden"]),
        "model_name": ckpt_name.replace(".pt", "").replace("intent_", ""),
        "meta": json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
        if (data_dir / "meta.json").exists()
        else {},
    }
    if extra_ckpt:
        ckpt.update(extra_ckpt)
    torch.save(ckpt, model_dir / ckpt_name)
    (model_dir / history_name).write_text(json.dumps(history, indent=2), encoding="utf-8")

    result = {"ckpt": str(model_dir / ckpt_name), "best_val": best_val, "history": history}
    if test and len(test[0]):
        model.eval()
        with torch.no_grad():
            pred = (torch.sigmoid(_fwd(torch.from_numpy(test[0]).to(device))) >= 0.5).cpu().numpy().astype(int)
        tm = metrics(test[1], pred)
        result["test"] = tm
        print(f"test: acc={tm['accuracy']:.3f} f1={tm['f1']:.3f}")
    print(f"Saved -> {model_dir / ckpt_name}")
    return result
