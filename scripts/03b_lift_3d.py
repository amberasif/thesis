"""
Phase 3b — Lift 2D YOLO-pose keypoints to 3D (Martinez-style residual MLP).

Reads intent/sequences/*.npy (T,17,3) and writes intent/sequences_3d/*.npy (T,17,4).
Trains a synthetic Martinez lifter once if weights are missing.

Usage:
    python scripts/03b_lift_3d.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.common import ensure_dirs, load_config, resolve
from utils.lift3d import ensure_lifter, lift_sequence


def main() -> None:
    cfg = load_config()
    seq2d = resolve(cfg["paths"]["intent_sequences"])
    seq3d = resolve(cfg["paths"].get("intent_sequences_3d", "intent/sequences_3d"))
    ensure_dirs(seq3d)

    index_path = seq2d / "index.json"
    if not index_path.exists():
        raise SystemExit("Run scripts/03_extract_skeleton.py (and 04_augment) first.")

    meta = json.loads(index_path.read_text(encoding="utf-8"))
    model_dir = resolve(cfg["paths"]["intent_models"])
    ensure_dirs(model_dir)
    lifter_path = model_dir / "martinez_lifter.pt"
    lifter = ensure_lifter(lifter_path, cfg)

    out_meta = []
    for m in meta:
        clip_id = m["clip_id"]
        src = seq2d / f"{clip_id}.npy"
        if not src.exists():
            print(f"[skip] missing 2D {clip_id}")
            continue
        k2 = np.load(src)
        k3 = lift_sequence(k2, lifter, device="cpu")
        np.save(seq3d / f"{clip_id}.npy", k3.astype(np.float32))
        info = {
            **m,
            "pose_dim": 4,
            "lift": "martinez_synthetic",
            "source_2d": str(src.relative_to(ROOT)),
        }
        (seq3d / f"{clip_id}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        out_meta.append(info)
        print(f"[ok] {clip_id}: 2D {k2.shape} -> 3D {k3.shape}")

    (seq3d / "index.json").write_text(json.dumps(out_meta, indent=2), encoding="utf-8")
    print(f"Lifted {len(out_meta)} sequences -> {seq3d}")
    print(f"Lifter weights: {lifter_path}")


if __name__ == "__main__":
    main()
