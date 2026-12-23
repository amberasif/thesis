"""
Figure 3.3 — timeline of one clip.

Shows the crossing event, the 2 s cutoff, and the 2 s input window that ends
at the cutoff. The model never sees the two seconds immediately before the event.

Usage:
    python scripts/19_plot_clip_timeline.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    fig, ax = plt.subplots(figsize=(10.6, 3.6))

    # Axis: seconds relative to the crossing. Window is [-4, -2], gap is [-2, 0].
    y = 0.0
    h = 0.42
    window = FancyBboxPatch(
        (-4.0, y - h / 2),
        2.0,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor="#4C78A8",
        edgecolor="none",
        zorder=2,
    )
    gap = FancyBboxPatch(
        (-2.0, y - h / 2),
        2.0,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        facecolor="#F4F4F4",
        edgecolor="#8A8A8A",
        hatch="///",
        linewidth=0.8,
        zorder=2,
    )
    ax.add_patch(window)
    ax.add_patch(gap)

    # 10 pose samples at 5 fps across the 2 s window, ending at the cutoff.
    frames = np.linspace(-4.0, -2.0, 10)
    ax.scatter(
        frames,
        np.full_like(frames, y),
        s=28,
        color="white",
        edgecolor="#1F4E79",
        linewidths=0.8,
        zorder=3,
    )

    ax.axvline(-2.0, color="#222222", linestyle="--", linewidth=1.0, zorder=1)
    ax.plot(0.0, y, marker="v", color="#B22222", markersize=13, zorder=4)

    ax.text(
        -3.0,
        0.55,
        "2 s input window\nskeleton given to the model",
        ha="center",
        va="bottom",
        fontsize=11,
        color="#1F4E79",
    )
    ax.text(
        -2.0,
        1.22,
        "cutoff\n(decision time)",
        ha="center",
        va="bottom",
        fontsize=11,
        color="#222222",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.15},
        zorder=5,
    )
    ax.annotate(
        "event\ncrossing",
        xy=(0.02, 0.12),
        xytext=(0.45, 0.72),
        ha="left",
        va="bottom",
        fontsize=11,
        color="#B22222",
        arrowprops={"arrowstyle": "-", "color": "#B22222", "lw": 0.8},
    )
    ax.text(
        -1.0,
        -0.48,
        "not used as input",
        ha="center",
        va="top",
        fontsize=10,
        color="#555555",
    )

    horizon = FancyArrowPatch(
        (-2.0, -0.82),
        (0.0, -0.82),
        arrowstyle="<->",
        mutation_scale=10,
        color="#555555",
        linewidth=1.0,
    )
    ax.add_patch(horizon)
    ax.text(-1.0, -0.92, "2 s horizon", ha="center", va="top", fontsize=10, color="#555555")

    ax.set_xlim(-4.7, 1.55)
    ax.set_ylim(-1.35, 1.85)
    ax.set_yticks([])
    ax.set_xticks([-4, -3, -2, -1, 0])
    ax.set_xticklabels(["−4 s", "−3 s", "−2 s", "−1 s", "0  event"])
    ax.set_xlabel("Time relative to the crossing")
    ax.tick_params(axis="x", length=4, labelsize=10)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#444444")
    fig.tight_layout()

    out = ROOT / "docs" / "figures" / "clip_timeline_2s.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
