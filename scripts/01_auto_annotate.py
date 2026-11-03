"""
Phase 1 — Auto-annotate crossing / non-crossing clips from person tracks.

Usage:
    python scripts/01_auto_annotate.py
    python scripts/01_auto_annotate.py --dry_run
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.annotations import HEADER
from utils.common import ensure_dirs, list_images, load_config, resolve
from utils.intent_features import frame_index_from_name


@dataclass
class Det:
    frame_idx: int
    box: list[float]
    cx: float
    cy: float


@dataclass
class Track:
    tid: int
    dets: list[Det] = field(default_factory=list)
    misses: int = 0

    @property
    def last(self) -> Det:
        return self.dets[-1]


def iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (area_a + area_b - inter + 1e-6)


def person_boxes(result, conf: float) -> list[list[float]]:
    boxes = []
    if result.boxes is None:
        return boxes
    names = {int(k): str(v).lower() for k, v in (result.names or {}).items()}
    for box in result.boxes:
        if float(box.conf.item()) < conf:
            continue
        cls_id = int(box.cls.item())
        if names.get(cls_id) == "person" or (len(names) <= 2 and cls_id == 1):
            boxes.append([float(v) for v in box.xyxy[0].tolist()])
    return boxes


def match_score(tr: Track, box: list[float], max_dist: float) -> float:
    cx = 0.5 * (box[0] + box[2])
    cy = 0.5 * (box[1] + box[3])
    dist = float(np.hypot(cx - tr.last.cx, cy - tr.last.cy))
    if dist > max_dist:
        return -1.0
    return iou(tr.last.box, box) * 2.0 + (1.0 - dist / max_dist)


def update_tracks(tracks, frame_idx, boxes, next_id, max_dist, max_misses):
    active = [t for t in tracks if t.misses <= max_misses]
    assigned_t, assigned_b = set(), set()
    pairs = []
    for ti, tr in enumerate(active):
        for bi, b in enumerate(boxes):
            s = match_score(tr, b, max_dist)
            if s >= 0:
                pairs.append((s, ti, bi))
    pairs.sort(reverse=True)
    for _, ti, bi in pairs:
        if ti in assigned_t or bi in assigned_b:
            continue
        tr = active[ti]
        b = boxes[bi]
        cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
        tr.dets.append(Det(frame_idx, b, cx, cy))
        tr.misses = 0
        assigned_t.add(ti)
        assigned_b.add(bi)
    for ti, tr in enumerate(active):
        if ti not in assigned_t:
            tr.misses += 1
    for bi, b in enumerate(boxes):
        if bi in assigned_b:
            continue
        cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
        tracks.append(Track(tid=next_id, dets=[Det(frame_idx, b, cx, cy)]))
        next_id += 1
    return next_id


def classify_track(tr: Track, img_w: int, img_h: int, aa: dict) -> tuple[int, str, int]:
    road_x0 = float(aa["road_x0"]) * img_w
    road_x1 = float(aa["road_x1"]) * img_w
    min_lat = float(aa["min_lateral_px"])
    min_toward = float(aa["min_toward_center_px"])

    xs = np.array([d.cx for d in tr.dets])
    ys = np.array([d.cy for d in tr.dets])
    frames = [d.frame_idx for d in tr.dets]
    in_road = (xs >= road_x0) & (xs <= road_x1)

    event_i = len(tr.dets) - 1
    for i in range(1, len(tr.dets)):
        if (not bool(in_road[i - 1])) and bool(in_road[i]):
            return 1, "entered_road_band", frames[i]

    dx = float(xs[-1] - xs[0])
    dy = float(ys[-1] - ys[0])
    toward = float(abs(xs[0] - img_w * 0.5) - abs(xs[-1] - img_w * 0.5))
    path_len = float(np.sum(np.hypot(np.diff(xs), np.diff(ys)))) if len(xs) > 1 else 0.0

    if bool(in_road[-1]) and (abs(dx) >= min_lat * 0.7 or path_len >= min_lat):
        return 1, f"in_road_motion path={path_len:.1f}", frames[event_i]
    if abs(dx) >= min_lat and toward >= min_toward * 0.4:
        return 1, f"lateral_cross dx={dx:.1f}", frames[event_i]
    if toward >= min_toward and dy > 8:
        return 1, f"toward_center={toward:.1f}", frames[event_i]
    return 0, f"side_path dx={dx:.1f}", frames[-1]


def track_to_row(tr, label, reason, event_frame, fps, window_s):
    first = tr.dets[0].frame_idx
    back = int(round(window_s * fps * 2))
    start = max(first, event_frame - max(back, 4))
    kind = "cross" if label == 1 else "stay"
    return {
        "clip_id": f"auto_{kind}_{tr.tid:03d}",
        "start_frame": int(start),
        "event_frame": int(event_frame),
        "end_frame": int(event_frame),
        "label": int(label),
        "notes": f"auto:{reason}; frames={first}-{tr.dets[-1].frame_idx}",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--min_track", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config()
    aa = cfg["auto_annotate"]
    det_cfg = cfg["detector"]
    min_track = args.min_track or int(aa["min_track_len"])
    window_s = float(cfg["intent"]["default_window_s"])
    fps = float(cfg["intent"]["fps"])

    src = resolve(cfg["paths"]["raw_frames"])
    images = list_images(src)
    sample = cv2.imread(str(images[0]))
    img_h, img_w = sample.shape[:2]

    detector = YOLO(det_cfg["model"])
    tracks, next_id = [], 1
    for img_path in images:
        idx = frame_index_from_name(img_path)
        if idx is None:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        r = detector.predict(
            source=img,
            conf=det_cfg["conf"],
            iou=det_cfg["iou"],
            imgsz=det_cfg["imgsz"],
            device=det_cfg["device"],
            verbose=False,
        )[0]
        next_id = update_tracks(
            tracks, idx, person_boxes(r, det_cfg["conf"]), next_id,
            float(aa.get("max_dist", 120)), int(aa.get("max_misses", 6)),
        )

    rows = []
    for tr in tracks:
        if len(tr.dets) < min_track:
            continue
        label, reason, event = classify_track(tr, img_w, img_h, aa)
        rows.append(track_to_row(tr, label, reason, event, fps, window_s))

    n1 = sum(1 for r in rows if r["label"] == 1)
    print(f"Proposed {len(rows)} clips (cross={n1}, stay={len(rows)-n1})")

    out = resolve(cfg["paths"]["intent_annotations"])
    ensure_dirs(out.parent)
    if args.dry_run:
        for r in rows:
            print(r)
        return

    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
