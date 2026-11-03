"""Train 1D CNN for crossing intent.

Usage:
    python scripts/07c_train_cnn1d.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.common import load_config, resolve
from utils.intent_metrics import load_split
from utils.models.cnn1d import IntentCNN1D
from utils.train_loop import train_classifier


def main() -> None:
    cfg = load_config()
    data_dir = resolve(cfg["paths"]["intent_dataset"])
    train = load_split(data_dir / "train.npz")
    if train is None:
        raise SystemExit("Run scripts/05_build_dataset.py first.")
    Xtr = train[0]
    model = IntentCNN1D(Xtr.shape[-1], hidden=cfg["intent"]["hidden"])
    train_classifier(
        model,
        data_dir=data_dir,
        model_dir=resolve(cfg["paths"]["intent_models"]),
        ckpt_name="intent_cnn1d.pt",
        history_name="history_cnn1d.json",
        cfg=cfg,
        extra_ckpt={"model_name": "cnn1d"},
    )


if __name__ == "__main__":
    main()
