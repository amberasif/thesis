"""
Bar chart: CV mean F1@2s (± std) for 2D vs 3D, all models.

Usage:
    python scripts/14_plot_cv_f1_2s.py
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
    src = resolve(cfg["paths"]["intent_outputs"]) / "cv_2d_3d" / "cv_results.json"
    if not src.exists():
        raise SystemExit(f"Missing {src}. Run scripts/13_cv_2d_vs_3d.py first.")

    data = json.loads(src.read_text(encoding="utf-8"))
    models = data.get("models") or list(data["2d"].keys())

    means_2d = [data["2d"][m]["f1_2s"]["mean"] for m in models]
    stds_2d = [data["2d"][m]["f1_2s"]["std"] for m in models]
    means_3d = [data["3d"][m]["f1_2s"]["mean"] for m in models]
    stds_3d = [data["3d"][m]["f1_2s"]["std"] for m in models]
    labels = [DISPLAY.get(m, m) for m in models]

    x = np.arange(len(models))
    width = 0.38

    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=160)
    ax.bar(
        x - width / 2,
        means_2d,
        width,
        yerr=stds_2d,
        capsize=3,
        label="2D",
        color="#4C78A8",
        ecolor="#333333",
        error_kw={"linewidth": 1.0},
    )
    ax.bar(
        x + width / 2,
        means_3d,
        width,
        yerr=stds_3d,
        capsize=3,
        label="3D (lifted)",
        color="#F58518",
        ecolor="#333333",
        error_kw={"linewidth": 1.0},
    )

    ax.set_ylabel("F1 at 2 s (mean ± std)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.axhline(0.85, color="#B22222", linestyle="--", linewidth=1.0, label="Proposal target (0.85)")
    ax.legend(loc="upper right", frameon=False)
    ax.set_title(
        "Repeated group CV: F1@2s by model and pose\n"
        f"(k={data.get('k')}, repeats={data.get('repeats')}, "
        f"N_clips={data.get('n_clips')}, epochs/fold={data.get('epochs')})"
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()

    out_fig = ROOT / "docs" / "figures" / "cv_f1_2s_2d_vs_3d.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)

    out_cv = resolve(cfg["paths"]["intent_outputs"]) / "cv_2d_3d" / "cv_f1_2s_2d_vs_3d.png"
    shutil.copy2(out_fig, out_cv)

    print(f"Wrote {out_fig}")
    print(f"Wrote {out_cv}")


if __name__ == "__main__":
    main()
