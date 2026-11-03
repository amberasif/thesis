"""Train small Transformer encoder for crossing intent.

Usage:
    python scripts/07d_train_transformer.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.common import load_config, resolve
from utils.intent_metrics import load_split
from utils.models.transformer import IntentTransformer
from utils.train_loop import train_classifier


def main() -> None:
    cfg = load_config()
    data_dir = resolve(cfg["paths"]["intent_dataset"])
    train = load_split(data_dir / "train.npz")
    if train is None:
        raise SystemExit("Run scripts/05_build_dataset.py first.")
    Xtr = train[0]
    model = IntentTransformer(Xtr.shape[-1], T=Xtr.shape[1], hidden=cfg["intent"]["hidden"])
    train_classifier(
        model,
        data_dir=data_dir,
        model_dir=resolve(cfg["paths"]["intent_models"]),
        ckpt_name="intent_transformer.pt",
        history_name="history_transformer.json",
        cfg=cfg,
        extra_ckpt={"model_name": "transformer"},
    )


if __name__ == "__main__":
    main()
