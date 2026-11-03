"""
Plot Accuracy and F1 across prediction horizons from intent/outputs/eval/.

Usage:
    python scripts/16_plot_horizon_metrics.py
    python scripts/16_plot_horizon_metrics.py --json intent/outputs/eval/horizon_metrics_lstm.json
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.common import load_config, resolve


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--json",
        type=str,
        default=None,
        help="Path to horizon_metrics*.json (default: prefer horizon_metrics.json)",
    )
    args = parser.parse_args()

    cfg = load_config()
    eval_dir = resolve(cfg["paths"]["intent_outputs"]) / "eval"
    if args.json:
        src = Path(args.json)
        if not src.is_absolute():
            src = ROOT / src
    else:
        preferred = eval_dir / "horizon_metrics.json"
        alt = eval_dir / "horizon_metrics_lstm.json"
        src = preferred if preferred.exists() else alt

    if not src.exists():
        raise SystemExit(f"Missing {src}. Run scripts/08_evaluate_horizons.py first.")

    data = json.loads(src.read_text(encoding="utf-8"))
    hz = data.get("horizons_s") or {}
    # chronological early → late: 3.0, 2.0, 1.0, 0.5
    order = ["3.0", "2.0", "1.0", "0.5"]
    keys = [k for k in order if k in hz] or sorted(hz.keys(), key=lambda s: -float(s))
    labels = [f"{k} s" for k in keys]
    acc = [float(hz[k]["accuracy"]) for k in keys]
    f1 = [float(hz[k]["f1"]) for k in keys]
    model = data.get("model", "lstm")

    x = range(len(keys))
    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=160)
    ax.plot(x, acc, marker="o", linewidth=2.0, color="#4C78A8", label="Accuracy")
    ax.plot(x, f1, marker="s", linewidth=2.0, color="#F58518", label="F1")
    ax.axhline(0.85, color="#B22222", linestyle="--", linewidth=1.0, label="Proposal target (0.85)")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_xlabel("Prediction horizon (seconds before event)")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.0)
    ax.set_title(f"Accuracy and F1 across prediction horizons ({model})")
    ax.legend(frameon=False, loc="lower right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    # annotate points lightly
    for i, (a, f) in enumerate(zip(acc, f1)):
        ax.annotate(f"{a:.2f}", (i, a), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8, color="#4C78A8")
        ax.annotate(f"{f:.2f}", (i, f), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=8, color="#F58518")
    fig.tight_layout()

    out_fig = ROOT / "docs" / "figures" / "horizon_acc_f1.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)

    out_eval = eval_dir / "horizon_acc_f1.png"
    eval_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_fig, out_eval)

    print(f"Wrote {out_fig}")
    print(f"Wrote {out_eval}")
    print(f"Source: {src}")


if __name__ == "__main__":
    main()
