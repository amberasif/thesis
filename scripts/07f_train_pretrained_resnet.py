"""
Train pretrained ResNet18 (ImageNet) transfer model on skeletal feature maps.

Usage:
    python scripts/07f_train_pretrained_resnet.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.common import load_config, resolve
from utils.intent_metrics import load_split
from utils.models.pretrained_resnet import IntentPretrainedResNet
from utils.train_loop import train_classifier


def main() -> None:
    cfg = load_config()
    data_dir = resolve(cfg["paths"]["intent_dataset"])
    train = load_split(data_dir / "train.npz")
    if train is None:
        raise SystemExit("Run scripts/05_build_dataset.py first.")
    Xtr = train[0]
    freeze = bool(cfg.get("models", {}).get("pretrained_freeze", True))
    model = IntentPretrainedResNet(Xtr.shape[-1], T=Xtr.shape[1], freeze_backbone=freeze)
    train_classifier(
        model,
        data_dir=data_dir,
        model_dir=resolve(cfg["paths"]["intent_models"]),
        ckpt_name="intent_pretrained_resnet.pt",
        history_name="history_pretrained_resnet.json",
        cfg=cfg,
        extra_ckpt={"model_name": "pretrained_resnet", "freeze_backbone": freeze},
    )


if __name__ == "__main__":
    main()
