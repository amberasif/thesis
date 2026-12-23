"""
Figure 5.1 — pooled F1 at 2 s, 2D versus 3D, on the 10 independent scenes.

Adapted from scripts/14_plot_cv_f1_2s.py. Those bars are mean ± std over
repeated folds. This figure uses the single pooled F1 (each scene left out once).

Usage:
    python scripts/20_plot_independent_f1_2s.py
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
    src = resolve(cfg["paths"]["intent_outputs"]) / "cv_2d_3d_independent" / "cv_results.json"
    if not src.exists():
        raise SystemExit(f"Missing {src}. Run scripts/13_cv_2d_vs_3d.py --dedupe --loco first.")

    data = json.loads(src.read_text(encoding="utf-8"))
    if "pooled" not in data:
        raise SystemExit(f"{src} has no pooled scores. Re-run with --loco.")
    models = data.get("models") or list(data["pooled"]["2d"].keys())
    f1_2d = [float(data["pooled"]["2d"][m]["h2"]["f1"]) for m in models]
    f1_3d = [float(data["pooled"]["3d"][m]["h2"]["f1"]) for m in models]
    labels = [DISPLAY.get(m, m) for m in models]

    x = np.arange(len(models))
    width = 0.38

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=160)
    bars_2d = ax.bar(
        x - width / 2,
        f1_2d,
        width,
        label="2D",
        color="#4C78A8",
    )
    bars_3d = ax.bar(
        x + width / 2,
        f1_3d,
        width,
        label="3D (lifted)",
        color="#F58518",
    )
    ax.bar_label(bars_2d, fmt="%.2f", padding=2, fontsize=8, color="#333333")
    ax.bar_label(bars_3d, fmt="%.2f", padding=2, fontsize=8, color="#333333")

    ax.set_ylabel("Pooled F1 at 2 s")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0.0, 1.18)
    n = data.get("n_clips", 10)
    ax.set_title(f"Pooled F1 at 2 s on {n} independent scenes")
    ax.legend(loc="upper right", frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    out_fig = ROOT / "docs" / "figures" / "independent_f1_2s_2d_vs_3d.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    out_cv = src.parent / out_fig.name
    shutil.copy2(out_fig, out_cv)
    print(f"Wrote {out_fig}")
    print(f"Wrote {out_cv}")


if __name__ == "__main__":
    main()
