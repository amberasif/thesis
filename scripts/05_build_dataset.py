"""
Phase 5 — Build windowed train/val/test dataset for LSTM.

Augmented clips stay in the same split as their source (no leakage).

Usage:
    python scripts/05_build_dataset.py
    python scripts/05_build_dataset.py --pose 3d
    python scripts/05_build_dataset.py --pose 2d --out intent/dataset
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.common import ensure_dirs, load_config, resolve
from utils.annotations import load_rows
from utils.intent_features import (
    keypoints_before_event,
    sequence_feature_matrix,
    sequence_feature_matrix_3d,
    temporal_deltas,
    window_length_frames,
)


def source_id(m: dict) -> str:
    if m.get("augmented") and m.get("source_clip"):
        return str(m["source_clip"])
    return str(m["clip_id"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pose", choices=["2d", "3d"], default="2d")
    parser.add_argument("--out", type=str, default=None, help="Override output dataset dir")
    args = parser.parse_args()

    cfg = load_config()
    window_s = float(cfg["intent"]["default_window_s"])
    fps = float(cfg["intent"]["fps"])
    horizon_s = float(cfg["intent"].get("train_horizon_s", 2.0))
    t_len = window_length_frames(window_s, fps)
    label_csv = resolve(cfg["paths"]["intent_annotations"])
    label_of = {r["clip_id"]: int(r["label"]) for r in load_rows(label_csv)}
    event_of = {r["clip_id"]: int(r["event_frame"]) for r in load_rows(label_csv)}

    if args.pose == "3d":
        seq_dir = resolve(cfg["paths"].get("intent_sequences_3d", "intent/sequences_3d"))
        default_out = cfg["paths"].get("intent_dataset_3d", "intent/dataset_3d")
        feat_fn = sequence_feature_matrix_3d
    else:
        seq_dir = resolve(cfg["paths"]["intent_sequences"])
        default_out = cfg["paths"]["intent_dataset"]
        feat_fn = sequence_feature_matrix

    out_dir = resolve(args.out) if args.out else resolve(default_out)
    ensure_dirs(out_dir)

    index_path = seq_dir / "index.json"
    if not index_path.exists():
        raise SystemExit(f"Missing {index_path}. Run skeleton extract / 03b_lift_3d.py first.")

    meta = json.loads(index_path.read_text(encoding="utf-8"))
    records = []
    for m in meta:
        path = seq_dir / f"{m['clip_id']}.npy"
        if not path.exists():
            continue
        if m.get("augmented"):
            continue
        clip_id = m["clip_id"]
        event = int(event_of.get(clip_id, m.get("event_frame", 0)))
        y = int(label_of.get(clip_id, m["label"]))
        early = keypoints_before_event(
            np.load(path), m.get("frame_ids"), event, horizon_s, window_s, fps
        )
        if early is None:
            print(f"[skip] {clip_id}: fewer than 2 frames before {horizon_s:.1f}s")
            continue
        feat = temporal_deltas(feat_fn(early)).astype(np.float32)
        records.append(
            {
                "id": clip_id,
                "src": source_id(m),
                "y": y,
                "X": feat,
                "aug": False,
            }
        )

    if not records:
        raise SystemExit("No sequences found.")

    originals = sorted({r["src"] for r in records})
    rng = random.Random(cfg["split"]["seed"])
    rng.shuffle(originals)
    n = len(originals)
    n_train = max(1, int(n * cfg["split"]["train"]))
    n_val = max(1, int(n * cfg["split"]["val"])) if n >= 5 else 0
    src_split = {}
    for i, sid in enumerate(originals):
        if i < n_train:
            src_split[sid] = "train"
        elif i < n_train + n_val:
            src_split[sid] = "val"
        else:
            src_split[sid] = "test"
    if "test" not in src_split.values():
        src_split[originals[-1]] = "test"

    buckets = {"train": [], "val": [], "test": []}
    for r in records:
        split = src_split[r["src"]]
        if r["aug"] and split != "train":
            continue
        if r["aug"] and split == "train":
            buckets["train"].append(r)
        elif not r["aug"]:
            buckets[split].append(r)

    for name, rows in buckets.items():
        if not rows:
            continue
        X = np.stack([r["X"] for r in rows])
        y = np.array([r["y"] for r in rows], dtype=np.int64)
        ids = [r["id"] for r in rows]
        np.savez_compressed(out_dir / f"{name}.npz", X=X, y=y, ids=ids)
        print(f"{name}: {len(rows)} clips")

    n_total = sum(len(v) for v in buckets.values())
    y_all = np.array([r["y"] for rows in buckets.values() for r in rows], dtype=np.int64)
    info = {
        "pose": args.pose,
        "window_s": window_s,
        "train_horizon_s": horizon_s,
        "T": t_len,
        "F": int(records[0]["X"].shape[-1]),
        "n_total": n_total,
        "n_original_clips": n,
        "class_0": int((y_all == 0).sum()) if len(y_all) else 0,
        "class_1": int((y_all == 1).sum()) if len(y_all) else 0,
        "aug_train_only": True,
        "seq_dir": str(seq_dir),
    }
    (out_dir / "meta.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Dataset ({args.pose}) -> {out_dir}  originals={n}  used={n_total}  F={info['F']}")


if __name__ == "__main__":
    main()
