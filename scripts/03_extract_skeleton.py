"""
Phase 3 — Skeleton ONLY inside person boxes from Phase 2.

Reads intent/detections/<clip>/frame_*.json boxes.
Does NOT run pose on the full image.

Saves:
  intent/sequences/<clip_id>.npy / .json
  intent/outputs/pose/<clip_id>/frame_XXXXXX_pose.png  (box + skeleton)

Usage:
    python scripts/03_extract_skeleton.py
    python scripts/03_extract_skeleton.py --no_viz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.common import ensure_dirs, load_config, resolve
from utils.intent_features import frame_index_from_name
from utils.pose import draw_person_boxes, draw_skeleton, extract_pose_from_box


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no_viz", action="store_true")
    args = parser.parse_args()

    cfg = load_config()
    frames_dir = resolve(cfg["paths"]["raw_frames"])
    det_root = resolve(cfg["paths"]["intent_detections"])
    out_dir = resolve(cfg["paths"]["intent_sequences"])
    viz_dir = resolve(cfg["paths"]["intent_outputs"]) / "pose"
    ensure_dirs(out_dir)
    if not args.no_viz:
        ensure_dirs(viz_dir)

    index_path = det_root / "index.json"
    if not index_path.exists():
        raise SystemExit("Run scripts/02_detect_persons.py first.")

    clips = json.loads(index_path.read_text(encoding="utf-8"))
    meta = []
    n_png = 0

    for c in clips:
        clip_id = c["clip_id"]
        label = int(c["label"])
        clip_det = det_root / clip_id
        json_files = sorted(clip_det.glob("frame_*.json"))
        if not json_files:
            print(f"[skip] {clip_id}: no detection JSON")
            continue

        seq, frame_ids, used_boxes = [], [], []
        clip_viz = viz_dir / clip_id
        if not args.no_viz:
            ensure_dirs(clip_viz)

        for jpath in json_files:
            rec = json.loads(jpath.read_text(encoding="utf-8"))
            persons = rec.get("persons") or []
            if not persons:
                continue  # no human → no skeleton

            fid = int(rec["frame_id"])
            src_name = rec.get("source") or f"frame_{fid:06d}.jpg"
            img_path = frames_dir / src_name
            if not img_path.exists():
                # fallback search by frame id
                matches = list(frames_dir.glob(f"*{fid:06d}*"))
                if not matches:
                    continue
                img_path = matches[0]

            img = cv2.imread(str(img_path))
            if img is None:
                continue

            # Primary person = largest box from Phase 2
            primary = persons[0]
            box = primary["xyxy"]
            k = extract_pose_from_box(img, box, cfg)
            if k is None:
                continue

            seq.append(k)
            frame_ids.append(fid)
            used_boxes.append({"frame_id": fid, "box": box, "det_conf": primary.get("conf")})

            if not args.no_viz:
                # Show detection box first, then skeleton on that person
                vis = draw_person_boxes(img, [primary])
                vis = draw_skeleton(vis, k)
                tag = "cross" if label == 1 else "stay"
                cv2.putText(
                    vis,
                    f"{clip_id}  {tag}  pose-on-box  f={fid}",
                    (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imwrite(str(clip_viz / f"frame_{fid:06d}_pose.png"), vis)
                n_png += 1

        if len(seq) < 2:
            print(f"[skip] {clip_id}: only {len(seq)} posed frames (need person boxes)")
            continue

        arr = np.stack(seq, axis=0)
        np.save(out_dir / f"{clip_id}.npy", arr)
        info = {
            "clip_id": clip_id,
            "label": label,
            "start_frame": int(c["start_frame"]),
            "event_frame": int(c["event_frame"]),
            "n_frames": len(seq),
            "frame_ids": frame_ids,
            "boxes_used": used_boxes,
            "augmented": False,
            "notes": c.get("notes", ""),
            "viz_dir": str(clip_viz.relative_to(ROOT)) if not args.no_viz else None,
        }
        (out_dir / f"{clip_id}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        meta.append(info)
        print(f"[ok] {clip_id}: T={len(seq)} label={label}")

    (out_dir / "index.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {len(meta)} sequences -> {out_dir}")
    if not args.no_viz:
        print(f"Saved {n_png} skeleton PNGs -> {viz_dir}")


if __name__ == "__main__":
    main()
