"""
Phase 7 — Baselines (trajectory heuristic, head-yaw, majority class).

Usage:
    python scripts/09_baselines.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.common import ensure_dirs, load_config, resolve
from utils.intent_features import extract_frame_features, normalize_keypoints
from utils.intent_metrics import metrics


def main() -> None:
    cfg = load_config()
    seq_dir = resolve(cfg["paths"]["intent_sequences"])
    out_dir = resolve(cfg["paths"]["intent_outputs"]) / "baselines"
    ensure_dirs(out_dir)

    meta = json.loads((seq_dir / "index.json").read_text())
    labels = [int(m["label"]) for m in meta]
    majority = 1 if labels.count(1) >= labels.count(0) else 0
    y_true, p_motion, p_head, p_maj = [], [], [], []

    for m in meta:
        kpts = normalize_keypoints(np.load(seq_dir / f"{m['clip_id']}.npy"))
        feats = [extract_frame_features(kpts[t]) for t in range(kpts.shape[0])]
        dy = feats[-1]["mid_hip_y"] - feats[0]["mid_hip_y"]
        stride = float(np.mean([f["stride"] for f in feats]))
        yaw = float(np.mean([abs(f["head_yaw_proxy"]) for f in feats[-max(1, len(feats)//3):]]))
        y_true.append(int(m["label"]))
        p_motion.append(1 if dy > 0.05 and stride > 0.3 else 0)
        p_head.append(1 if yaw > 0.15 else 0)
        p_maj.append(majority)

    report = {
        "majority_class": {**metrics(np.array(y_true), np.array(p_maj)), "majority": majority},
        "trajectory_heuristic": metrics(np.array(y_true), np.array(p_motion)),
        "head_yaw_heuristic": metrics(np.array(y_true), np.array(p_head)),
        "n": len(y_true),
    }
    (out_dir / "baseline_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
