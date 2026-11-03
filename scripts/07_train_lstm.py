"""Train IntentLSTM (baseline deep model).

Usage:
    python scripts/07_train_lstm.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.common import load_config, resolve
from utils.intent_metrics import load_split
from utils.intent_model import IntentLSTM
from utils.train_loop import train_classifier


def main() -> None:
    cfg = load_config()
    data_dir = resolve(cfg["paths"]["intent_dataset"])
    train = load_split(data_dir / "train.npz")
    if train is None:
        raise SystemExit("Run scripts/05_build_dataset.py first.")
    Xtr = train[0]
    model = IntentLSTM(Xtr.shape[-1], hidden=cfg["intent"]["hidden"])
    train_classifier(
        model,
        data_dir=data_dir,
        model_dir=resolve(cfg["paths"]["intent_models"]),
        ckpt_name="intent_lstm.pt",
        history_name="history_lstm.json",
        cfg=cfg,
        extra_ckpt={"model_name": "lstm"},
    )


if __name__ == "__main__":
    main()
