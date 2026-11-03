"""
LSTM training curves from intent/models/history_lstm.json.

Usage:
    python scripts/15_plot_lstm_curves.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.common import load_config, resolve


def main() -> None:
    cfg = load_config()
    hist_path = resolve(cfg["paths"]["intent_models"]) / "history_lstm.json"
    if not hist_path.exists():
        raise SystemExit(f"Missing {hist_path}. Train LSTM first (scripts/07_train_lstm.py).")

    history = json.loads(hist_path.read_text(encoding="utf-8"))
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    train_acc = [h["train_acc"] for h in history]
    val_acc = [h["val_acc"] for h in history if h.get("val_acc") is not None]
    val_epochs = [h["epoch"] for h in history if h.get("val_acc") is not None]
    has_val_loss = any(h.get("val_loss") is not None for h in history)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)

    ax0 = axes[0]
    ax0.plot(epochs, train_loss, color="#4C78A8", linewidth=1.8, label="Train loss")
    if has_val_loss:
        ax0.plot(
            [h["epoch"] for h in history if h.get("val_loss") is not None],
            [h["val_loss"] for h in history if h.get("val_loss") is not None],
            color="#F58518",
            linewidth=1.8,
            label="Val loss",
        )
    ax0.set_xlabel("Epoch")
    ax0.set_ylabel("Loss")
    ax0.set_title("LSTM — training loss")
    ax0.legend(frameon=False, loc="upper right")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    ax1 = axes[1]
    ax1.plot(epochs, train_acc, color="#4C78A8", linewidth=1.8, label="Train accuracy")
    ax1.plot(val_epochs, val_acc, color="#F58518", linewidth=1.8, label="Val accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.set_ylim(0.0, 1.05)
    ax1.set_title("LSTM — train / val accuracy")
    ax1.legend(frameon=False, loc="lower right")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    fig.suptitle("LSTM training curves (from history_lstm.json)", y=1.02, fontsize=11)
    fig.tight_layout()

    out = ROOT / "docs" / "figures" / "lstm_train_curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)

    out_models = resolve(cfg["paths"]["intent_models"]) / "lstm_train_curves.png"
    # save a copy next to the history log
    import shutil

    shutil.copy2(out, out_models)
    print(f"Wrote {out}")
    print(f"Wrote {out_models}")
    if not has_val_loss:
        print("Note: val_loss was not logged; accuracy panel shows train vs val.")


if __name__ == "__main__":
    main()
