"""
Remove burned-in green YOLO overlays (boxes + labels + FPS text) from detections/*.jpg.

Uses HSV green mask + inpainting. Run once after reset or if overlays reappear.

Usage:
    python scripts/00_clean_detections.py
    python scripts/00_clean_detections.py --dry_run
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.common import list_images, load_config, resolve


def green_overlay_mask(image_bgr: np.ndarray) -> np.ndarray:
    """Mask bright green annotation pixels (YOLO-style boxes and text)."""
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    # Campus overlay green — wide range for JPEG compression
    masks = [
        cv2.inRange(hsv, (35, 60, 60), (95, 255, 255)),
        # Extra: pure green channel dominance
    ]
    mask = masks[0]
    b, g, r = cv2.split(image_bgr)
    green_dom = (g.astype(np.int16) - np.maximum(r.astype(np.int16), b.astype(np.int16))) > 40
    mask = cv2.bitwise_or(mask, (green_dom & (g > 100)).astype(np.uint8) * 255)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    mask = cv2.dilate(mask, kernel, iterations=2)
    return mask


def clean_frame(image_bgr: np.ndarray, radius: int = 4) -> np.ndarray:
    mask = green_overlay_mask(image_bgr)
    if int(mask.sum()) == 0:
        return image_bgr
    return cv2.inpaint(image_bgr, mask, inpaintRadius=radius, flags=cv2.INPAINT_TELEA)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry_run", action="store_true", help="Count masked pixels only")
    parser.add_argument("--radius", type=int, default=4)
    args = parser.parse_args()

    cfg = load_config()
    folder = resolve(cfg["paths"]["raw_frames"])
    images = list_images(folder)
    if not images:
        raise SystemExit(f"No images in {folder}")

    total_px = 0
    for p in tqdm(images, desc="Cleaning overlays"):
        img = cv2.imread(str(p))
        if img is None:
            continue
        mask = green_overlay_mask(img)
        px = int((mask > 0).sum())
        total_px += px
        if args.dry_run:
            continue
        if px > 0:
            cleaned = clean_frame(img, radius=args.radius)
            cv2.imwrite(str(p), cleaned, [cv2.IMWRITE_JPEG_QUALITY, 95])

    if args.dry_run:
        print(f"Would clean {len(images)} images (~{total_px} green overlay pixels total)")
    else:
        print(f"Cleaned {len(images)} images in {folder}")
        print("Re-run scripts/02_detect_persons.py then 03_extract_skeleton.py.")


if __name__ == "__main__":
    main()
