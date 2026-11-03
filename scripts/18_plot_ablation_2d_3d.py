"""
Single-split 2D vs 3D ablation bars (exploratory).

Reads intent/outputs/ablation_2d_3d/ablation.json
(same numbers as ablation.md).

Usage:
    python scripts/18_plot_ablation_2d_3d.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.common import load_config, resolve

DISPLAY = {
    "lstm": "LSTM",
    "dense": "Dense",
    "gru": "GRU",
    "cnn1d": "CNN1D",
    "transformer": "Transformer",
    "bilstm": "BiLSTM",
    "pretrained_resnet": "ResNet18",
}


def main() -> None:
    cfg = load_config()
    src = resolve(cfg["paths"]["intent_outputs"]) / "ablation_2d_3d" / "ablation.json"
    if not src.exists():
        raise SystemExit(f"Missing {src}. Run scripts/12_ablate_2d_vs_3d.py first.")

    rows = json.loads(src.read_text(encoding="utf-8"))
    models = [r["model"] for r in rows]
    labels = [DISPLAY.get(m, m) for m in models]

    f1_2_2d = [float(r["2d"]["horizons_s"]["2.0"]["f1"]) for r in rows]
    f1_2_3d = [float(r["3d"]["horizons_s"]["2.0"]["f1"]) for r in rows]
    f1_3_2d = [float(r["2d"]["horizons_s"]["3.0"]["f1"]) for r in rows]
    f1_3_3d = [float(r["3d"]["horizons_s"]["3.0"]["f1"]) for r in rows]

    x = np.arange(len(models))
    width = 0.2
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), dpi=160, sharey=True)

    ax0 = axes[0]
    ax0.bar(x - width / 2, f1_2_2d, width, label="2D", color="#4C78A8")
    ax0.bar(x + width / 2, f1_2_3d, width, label="3D", color="#F58518")
    ax0.axhline(0.85, color="#B22222", linestyle="--", linewidth=1.0, label="Target 0.85")
    ax0.set_xticks(x)
    ax0.set_xticklabels(labels)
    ax0.set_ylabel("F1")
    ax0.set_ylim(0.0, 1.0)
    ax0.set_title("F1 @ 2 s")
    ax0.legend(frameon=False, loc="upper right")
    ax0.spines["top"].set_visible(False)
    ax0.spines["right"].set_visible(False)

    ax1 = axes[1]
    ax1.bar(x - width / 2, f1_3_2d, width, label="2D", color="#4C78A8")
    ax1.bar(x + width / 2, f1_3_3d, width, label="3D", color="#F58518")
    ax1.axhline(0.85, color="#B22222", linestyle="--", linewidth=1.0, label="Target 0.85")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_title("F1 @ 3 s")
    ax1.legend(frameon=False, loc="upper right")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    fig.suptitle("Single-split 2D vs 3D ablation (exploratory)", y=1.02, fontsize=11)
    fig.tight_layout()

    out_fig = ROOT / "docs" / "figures" / "ablation_2d_3d_f1.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)

    out_abl = src.parent / "ablation_2d_3d_f1.png"
    shutil.copy2(out_fig, out_abl)
    print(f"Wrote {out_fig}")
    print(f"Wrote {out_abl}")
    print(f"Source: {src} (matches ablation.md)")


if __name__ == "__main__":
    main()
