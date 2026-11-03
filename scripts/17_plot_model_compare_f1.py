"""
Bar chart: F1@2s and F1@3s for seven models from comparison.json.

Usage:
    python scripts/17_plot_model_compare_f1.py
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
    "cnn1d": "1D CNN",
    "transformer": "Transformer",
    "bilstm": "BiLSTM",
    "pretrained_resnet": "ResNet18",
}


def main() -> None:
    cfg = load_config()
    src = resolve(cfg["paths"]["intent_outputs"]) / "model_compare" / "comparison.json"
    if not src.exists():
        raise SystemExit(f"Missing {src}. Run scripts/11_compare_models.py first.")

    rows = json.loads(src.read_text(encoding="utf-8"))
    models = [r["model"] for r in rows]
    labels = [DISPLAY.get(m, m) for m in models]
    f1_2 = [float(r.get("horizons_s", {}).get("2.0", {}).get("f1", float("nan"))) for r in rows]
    f1_3 = [float(r.get("horizons_s", {}).get("3.0", {}).get("f1", float("nan"))) for r in rows]

    x = np.arange(len(models))
    width = 0.38
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=160)
    ax.bar(x - width / 2, f1_2, width, label="F1 @ 2 s", color="#4C78A8")
    ax.bar(x + width / 2, f1_3, width, label="F1 @ 3 s", color="#F58518")
    ax.axhline(0.85, color="#B22222", linestyle="--", linewidth=1.0, label="Proposal target (0.85)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("F1")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Seven-model comparison: F1 @ 2 s and F1 @ 3 s (single split)")
    ax.legend(frameon=False, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    out_fig = ROOT / "docs" / "figures" / "model_compare_f1_2s_3s.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)

    out_cmp = src.parent / "model_compare_f1_2s_3s.png"
    shutil.copy2(out_fig, out_cmp)
    print(f"Wrote {out_fig}")
    print(f"Wrote {out_cmp}")
    print(f"Source: {src}")


if __name__ == "__main__":
    main()
