"""
Phase 6 — Feature analysis: crossing vs non-crossing skeletal cues.

Usage:
    python scripts/06_feature_analysis.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.common import ensure_dirs, load_config, resolve
from utils.intent_features import extract_frame_features, normalize_keypoints

FEATURES = ["head_yaw_proxy", "lean", "shoulder_angle", "hip_angle", "stride", "support_foot"]


def main() -> None:
    cfg = load_config()
    seq_dir = resolve(cfg["paths"]["intent_sequences"])
    out_dir = resolve(cfg["paths"]["intent_outputs"]) / "feature_analysis"
    ensure_dirs(out_dir)

    meta = json.loads((seq_dir / "index.json").read_text(encoding="utf-8"))
    by_class = {0: [], 1: []}
    for m in meta:
        kpts = normalize_keypoints(np.load(seq_dir / f"{m['clip_id']}.npy"))
        start = max(0, int(kpts.shape[0] * 2 / 3))
        for t in range(start, kpts.shape[0]):
            by_class[int(m["label"])].append(extract_frame_features(kpts[t]))

    summary = {}
    for lab, rows in by_class.items():
        summary[str(lab)] = {
            k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows])), "n": len(rows)}
            for k in FEATURES
        } if rows else {}

    (out_dir / "feature_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(FEATURES))
    m0 = [summary.get("0", {}).get(k, {}).get("mean", 0) for k in FEATURES]
    m1 = [summary.get("1", {}).get(k, {}).get("mean", 0) for k in FEATURES]
    ax.bar(x - 0.17, m0, 0.34, label="non-crossing")
    ax.bar(x + 0.17, m1, 0.34, label="crossing")
    ax.set_xticks(x)
    ax.set_xticklabels(FEATURES, rotation=30, ha="right")
    ax.legend()
    ax.set_title("Skeletal features near crossing event")
    fig.tight_layout()
    fig.savefig(out_dir / "feature_means.png", dpi=150)
    plt.close(fig)
    print(json.dumps(summary, indent=2))
    print(f"Plot -> {out_dir / 'feature_means.png'}")


if __name__ == "__main__":
    main()
