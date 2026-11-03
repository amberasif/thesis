"""
Phase 4 — Augment skeleton sequences to grow the training set.

Operates on keypoints (not raw images): flip, noise, time-warp, scale jitter.
Writes extra *.npy under intent/sequences and merges into index.json.

Usage:
    python scripts/04_augment.py
    python scripts/04_augment.py --copies 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.common import load_config, resolve

# COCO-17 left↔right swap for horizontal flip
FLIP_PAIRS = [(1, 2), (3, 4), (5, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16)]


def flip_lr(kpts: np.ndarray, width: float | None = None) -> np.ndarray:
    """Mirror keypoints horizontally. If width unknown, flip around hip midline."""
    out = kpts.copy()
    if width is not None and width > 0:
        out[:, :, 0] = width - out[:, :, 0]
    else:
        # reflect about mean hip x per frame
        for t in range(out.shape[0]):
            mid = 0.5 * (out[t, 11, 0] + out[t, 12, 0])
            out[t, :, 0] = 2 * mid - out[t, :, 0]
    for a, b in FLIP_PAIRS:
        tmp = out[:, a].copy()
        out[:, a] = out[:, b]
        out[:, b] = tmp
    return out


def add_noise(kpts: np.ndarray, rng: np.random.Generator, sigma: float = 1.5) -> np.ndarray:
    out = kpts.copy()
    noise = rng.normal(0.0, sigma, size=out[:, :, :2].shape).astype(np.float32)
    out[:, :, 0] += noise[:, :, 0]
    out[:, :, 1] += noise[:, :, 1]
    return out


def scale_jitter(kpts: np.ndarray, rng: np.random.Generator, lo: float = 0.92, hi: float = 1.08) -> np.ndarray:
    out = kpts.copy()
    s = float(rng.uniform(lo, hi))
    for t in range(out.shape[0]):
        mid = 0.5 * (out[t, 11, :2] + out[t, 12, :2])
        out[t, :, 0] = mid[0] + (out[t, :, 0] - mid[0]) * s
        out[t, :, 1] = mid[1] + (out[t, :, 1] - mid[1]) * s
    return out


def time_warp(kpts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Resample along time with slight speed change, keep length T."""
    t = kpts.shape[0]
    if t < 3:
        return kpts.copy()
    factor = float(rng.uniform(0.85, 1.15))
    src = np.linspace(0, t - 1, t)
    dst = np.clip(src * factor, 0, t - 1)
    # linear interp of x,y,conf
    out = np.zeros_like(kpts)
    for i in range(t):
        f = float(dst[i])
        i0 = int(np.floor(f))
        i1 = min(t - 1, i0 + 1)
        a = f - i0
        out[i] = (1 - a) * kpts[i0] + a * kpts[i1]
    return out.astype(np.float32)


def translate(kpts: np.ndarray, rng: np.random.Generator, max_px: float = 8.0) -> np.ndarray:
    out = kpts.copy()
    dx = float(rng.uniform(-max_px, max_px))
    dy = float(rng.uniform(-max_px, max_px))
    out[:, :, 0] += dx
    out[:, :, 1] += dy
    return out


def augment_one(kpts: np.ndarray, rng: np.random.Generator, kind: str) -> np.ndarray:
    if kind == "flip":
        return flip_lr(kpts)
    if kind == "noise":
        return add_noise(kpts, rng)
    if kind == "scale":
        return scale_jitter(kpts, rng)
    if kind == "warp":
        return time_warp(kpts, rng)
    if kind == "shift":
        return translate(kpts, rng)
    if kind == "flip_noise":
        return add_noise(flip_lr(kpts), rng, sigma=1.0)
    if kind == "combo":
        x = flip_lr(kpts) if rng.random() < 0.5 else kpts.copy()
        x = scale_jitter(x, rng)
        x = add_noise(x, rng, sigma=1.2)
        x = time_warp(x, rng)
        return x
    raise ValueError(kind)


KINDS = ["flip", "noise", "scale", "warp", "shift", "flip_noise", "combo"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--copies", type=int, default=None, help="Augments per original clip")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config()
    seq_dir = resolve(cfg["paths"]["intent_sequences"])
    index_path = seq_dir / "index.json"
    if not index_path.exists():
        raise SystemExit("Run scripts/03_extract_skeleton.py first.")

    aug_cfg = cfg.get("augmentation", {})
    n_copies = int(args.copies if args.copies is not None else aug_cfg.get("copies_per_clip", 4))
    seed = int(args.seed if args.seed is not None else aug_cfg.get("seed", 42))
    rng = np.random.default_rng(seed)

    meta = json.loads(index_path.read_text(encoding="utf-8"))
    # Drop previous augmentations
    originals = [m for m in meta if not m.get("augmented")]
    for old in list(seq_dir.glob("*_aug*.npy")):
        old.unlink(missing_ok=True)
    for old in list(seq_dir.glob("*_aug*.json")):
        old.unlink(missing_ok=True)

    new_meta = list(originals)
    n_new = 0

    for m in originals:
        clip_id = m["clip_id"]
        npy_path = seq_dir / f"{clip_id}.npy"
        if not npy_path.exists():
            continue
        kpts = np.load(npy_path)
        for i in range(n_copies):
            kind = KINDS[i % len(KINDS)]
            aug = augment_one(kpts, rng, kind)
            aug_id = f"{clip_id}_aug{i + 1:02d}"
            np.save(seq_dir / f"{aug_id}.npy", aug.astype(np.float32))
            info = {
                **m,
                "clip_id": aug_id,
                "source_clip": clip_id,
                "augmented": True,
                "aug_kind": kind,
                "viz_dir": None,
            }
            (seq_dir / f"{aug_id}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
            new_meta.append(info)
            n_new += 1

    index_path.write_text(json.dumps(new_meta, indent=2), encoding="utf-8")
    n_orig = len(originals)
    print(f"Originals: {n_orig}")
    print(f"Augmented: {n_new}  ({n_copies} per clip)")
    print(f"Total sequences: {len(new_meta)} -> {seq_dir}")


if __name__ == "__main__":
    main()
