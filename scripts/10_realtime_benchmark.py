"""
Phase 8 — Real-time FPS benchmark (pose + intent).

Usage:
    python scripts/10_realtime_benchmark.py --max_frames 60
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.common import ensure_dirs, list_images, load_config, resolve
from utils.intent_features import sequence_feature_matrix, temporal_deltas, window_length_frames
from utils.intent_model import load_intent_model
from utils.pose import detect_persons, extract_pose_from_box


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_frames", type=int, default=60)
    args = parser.parse_args()

    cfg = load_config()
    frames = list_images(resolve(cfg["paths"]["raw_frames"]))[: args.max_frames]
    out_dir = resolve(cfg["paths"]["intent_outputs"]) / "realtime"
    ensure_dirs(out_dir)

    detector = YOLO(cfg["detector"]["model"])
    model_path = resolve(cfg["paths"]["intent_models"]) / "intent_lstm.pt"
    model = load_intent_model(model_path)[0] if model_path.exists() else None
    t_len = window_length_frames(cfg["intent"]["default_window_s"], cfg["intent"]["fps"])
    hist = []

    t0 = time.perf_counter()
    for p in frames:
        img = cv2.imread(str(p))
        if img is None:
            continue
        persons = detect_persons(img, detector, cfg, max_persons=1)
        if not persons:
            continue
        k = extract_pose_from_box(img, persons[0]["xyxy"], cfg)
        if k is not None:
            hist.append(k)
            if len(hist) > t_len:
                hist = hist[-t_len:]
            if model and len(hist) >= 2:
                arr = np.stack(hist)
                if arr.shape[0] < t_len:
                    arr = np.concatenate([np.repeat(arr[:1], t_len - arr.shape[0], axis=0), arr], axis=0)
                feat = temporal_deltas(sequence_feature_matrix(arr)).astype(np.float32)
                with torch.no_grad():
                    torch.sigmoid(model(torch.from_numpy(feat[None, ...])))

    elapsed = time.perf_counter() - t0
    fps = len(frames) / max(elapsed, 1e-6)
    report = {"frames": len(frames), "seconds": elapsed, "fps": fps, "target_fps": 15,
              "meets_target": fps >= 15, "device": cfg["detector"]["device"]}
    (out_dir / "fps_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
