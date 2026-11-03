"""
Phase 2 — Detect humans first (bounding boxes only).

Saves:
  intent/detections/<clip_id>/frame_XXXXXX_det.png   # image + green boxes
  intent/detections/<clip_id>/frame_XXXXXX.json      # box coords + conf
  intent/detections/index.json

Usage:
    python scripts/02_detect_persons.py
    python scripts/02_detect_persons.py --no_viz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.annotations import load_rows, validate
from utils.common import ensure_dirs, load_config, resolve
from utils.intent_features import frame_index_from_name, list_frames_in_range
from utils.pose import detect_persons, draw_person_boxes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no_viz", action="store_true", help="Skip PNG overlays (JSON only)")
    parser.add_argument(
        "--max_persons",
        type=int,
        default=3,
        help="Max persons kept per frame (largest first)",
    )
    args = parser.parse_args()

    cfg = load_config()
    rows = load_rows(resolve(cfg["paths"]["intent_annotations"]))
    errs = validate(rows)
    if errs:
        raise SystemExit("Fix labels.csv:\n" + "\n".join(errs))
    if not rows:
        raise SystemExit("Run scripts/01_auto_annotate.py first.")

    frames_dir = resolve(cfg["paths"]["raw_frames"])
    out_root = resolve(cfg["paths"]["intent_detections"])
    ensure_dirs(out_root)

    det = YOLO(cfg["detector"]["model"])
    meta = []
    n_png = 0
    n_with_person = 0
    n_frames = 0

    for r in rows:
        clip_id = r["clip_id"]
        start, event = int(r["start_frame"]), int(r["event_frame"])
        label = int(r["label"])
        paths = list_frames_in_range(frames_dir, start, event)
        clip_dir = out_root / clip_id
        ensure_dirs(clip_dir)

        frame_records = []
        for p in paths:
            img = cv2.imread(str(p))
            if img is None:
                continue
            n_frames += 1
            persons = detect_persons(img, det, cfg, max_persons=args.max_persons)
            fid = frame_index_from_name(p)
            rec = {
                "frame_id": fid,
                "source": p.name,
                "n_persons": len(persons),
                "persons": persons,
            }
            (clip_dir / f"frame_{fid:06d}.json").write_text(
                json.dumps(rec, indent=2), encoding="utf-8"
            )
            frame_records.append(rec)
            if persons:
                n_with_person += 1

            if not args.no_viz:
                vis = draw_person_boxes(img, persons)
                tag = "cross" if label == 1 else "stay"
                status = f"{len(persons)} person(s)" if persons else "NO PERSON"
                color = (0, 255, 0) if persons else (0, 0, 255)
                cv2.putText(
                    vis,
                    f"{clip_id}  {tag}  {status}  f={fid}",
                    (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                    cv2.LINE_AA,
                )
                cv2.imwrite(str(clip_dir / f"frame_{fid:06d}_det.png"), vis)
                n_png += 1

        info = {
            "clip_id": clip_id,
            "label": label,
            "start_frame": start,
            "event_frame": event,
            "n_frames": len(frame_records),
            "n_frames_with_person": sum(1 for f in frame_records if f["n_persons"] > 0),
            "notes": r.get("notes", ""),
        }
        (clip_dir / "clip.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        meta.append(info)
        print(
            f"[ok] {clip_id}: frames={info['n_frames']} "
            f"with_person={info['n_frames_with_person']} label={label}"
        )

    (out_root / "index.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    rate = (100.0 * n_with_person / n_frames) if n_frames else 0.0
    print(f"Saved person detections -> {out_root}")
    print(f"Person recall (frames): {n_with_person}/{n_frames} ({rate:.1f}%)")
    if not args.no_viz:
        print(f"Saved {n_png} detection PNGs (bbox only)")


if __name__ == "__main__":
    main()
