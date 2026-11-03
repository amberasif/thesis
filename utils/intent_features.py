"""Skeleton / intent feature helpers (proposal Phases 2–3)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

# COCO-17 used by YOLO-pose
KP_NAMES = [
    "nose",
    "l_eye",
    "r_eye",
    "l_ear",
    "r_ear",
    "l_shoulder",
    "r_shoulder",
    "l_elbow",
    "r_elbow",
    "l_wrist",
    "r_wrist",
    "l_hip",
    "r_hip",
    "l_knee",
    "r_knee",
    "l_ankle",
    "r_ankle",
]


def frame_index_from_name(path: Path | str) -> int | None:
    m = re.search(r"(\d+)", Path(path).stem)
    return int(m.group(1)) if m else None


def list_frames_in_range(folder: Path, start: int, end: int) -> list[Path]:
    """List image paths whose numeric index is in [start, end], sorted."""
    exts = {".jpg", ".jpeg", ".png"}
    out = []
    for p in folder.iterdir():
        if p.suffix.lower() not in exts:
            continue
        idx = frame_index_from_name(p)
        if idx is not None and start <= idx <= end:
            out.append((idx, p))
    out.sort(key=lambda t: t[0])
    return [p for _, p in out]


def normalize_keypoints(kpts: np.ndarray) -> np.ndarray:
    """
    kpts: (T, 17, 3) x,y,conf → normalize x,y by hip-centered scale.
    Returns (T, 17, 3) with x,y normalized; conf unchanged.
    """
    out = kpts.copy().astype(np.float32)
    for t in range(out.shape[0]):
        lh, rh = out[t, 11, :2], out[t, 12, :2]
        mid = 0.5 * (lh + rh)
        ls, rs = out[t, 5, :2], out[t, 6, :2]
        scale = float(np.linalg.norm(ls - rs) + 1e-6)
        out[t, :, 0] = (out[t, :, 0] - mid[0]) / scale
        out[t, :, 1] = (out[t, :, 1] - mid[1]) / scale
    return out


def extract_frame_features(kpts_t: np.ndarray) -> dict[str, float]:
    """Hand-crafted features from one frame (17, 3)."""
    def xy(i: int) -> np.ndarray:
        return kpts_t[i, :2]

    nose, l_sh, r_sh = xy(0), xy(5), xy(6)
    l_hip, r_hip = xy(11), xy(12)
    l_ank, r_ank = xy(15), xy(16)
    mid_sh = 0.5 * (l_sh + r_sh)
    mid_hip = 0.5 * (l_hip + r_hip)

    shoulder_vec = r_sh - l_sh
    hip_vec = r_hip - l_hip
    torso = mid_sh - mid_hip

    # Head approx yaw proxy: nose offset relative to shoulders (image plane)
    head_yaw_proxy = float((nose[0] - mid_sh[0]) / (np.linalg.norm(shoulder_vec) + 1e-6))
    # Lean: torso tilt from vertical
    lean = float(np.arctan2(torso[0], -torso[1] + 1e-6))
    shoulder_angle = float(np.arctan2(shoulder_vec[1], shoulder_vec[0]))
    hip_angle = float(np.arctan2(hip_vec[1], hip_vec[0]))
    stride = float(np.linalg.norm(l_ank - r_ank))
    support = 0.0 if l_ank[1] >= r_ank[1] else 1.0  # 0=left lower

    return {
        "head_yaw_proxy": head_yaw_proxy,
        "lean": lean,
        "shoulder_angle": shoulder_angle,
        "hip_angle": hip_angle,
        "stride": stride,
        "support_foot": support,
        "mid_hip_x": float(mid_hip[0]),
        "mid_hip_y": float(mid_hip[1]),
    }


def sequence_feature_matrix(kpts: np.ndarray) -> np.ndarray:
    """(T, 17, 3) → (T, F) engineered features + flattened normalized pose (2D)."""
    norm = normalize_keypoints(kpts)
    rows = []
    for t in range(norm.shape[0]):
        feats = extract_frame_features(norm[t])
        flat = norm[t, :, :2].reshape(-1)  # 34
        eng = np.array(list(feats.values()), dtype=np.float32)
        rows.append(np.concatenate([eng, flat]))
    return np.stack(rows, axis=0)


def normalize_keypoints_3d(kpts: np.ndarray) -> np.ndarray:
    """
    kpts: (T, 17, 4) x,y,z,conf — already root-relative from lifter, keep xyz;
    re-center mid-hip and re-scale by shoulder width for safety.
    """
    out = kpts.copy().astype(np.float32)
    for t in range(out.shape[0]):
        mid = 0.5 * (out[t, 11, :3] + out[t, 12, :3])
        scale = float(np.linalg.norm(out[t, 5, :3] - out[t, 6, :3]) + 1e-6)
        out[t, :, 0] = (out[t, :, 0] - mid[0]) / scale
        out[t, :, 1] = (out[t, :, 1] - mid[1]) / scale
        out[t, :, 2] = (out[t, :, 2] - mid[2]) / scale
    return out


def extract_frame_features_3d(kpts_t: np.ndarray) -> dict[str, float]:
    """Hand-crafted 3D cues from one frame (17, 4) or (17, 3)."""
    def xyz(i: int) -> np.ndarray:
        return kpts_t[i, :3]

    nose, l_sh, r_sh = xyz(0), xyz(5), xyz(6)
    l_hip, r_hip = xyz(11), xyz(12)
    l_ank, r_ank = xyz(15), xyz(16)
    mid_sh = 0.5 * (l_sh + r_sh)
    mid_hip = 0.5 * (l_hip + r_hip)
    shoulder_vec = r_sh - l_sh
    hip_vec = r_hip - l_hip
    torso = mid_sh - mid_hip

    # 3D head yaw: nose offset in the shoulder plane (x relative to shoulder width)
    sh_len = float(np.linalg.norm(shoulder_vec) + 1e-6)
    head_yaw_3d = float((nose[0] - mid_sh[0]) / sh_len)
    # torso lean from vertical in 3D
    lean_3d = float(np.arctan2(np.linalg.norm(torso[[0, 2]]), -torso[1] + 1e-6))
    # facing: approx torso normal from hip×shoulder cross → z component (toward camera)
    normal = np.cross(hip_vec, shoulder_vec)
    facing = float(normal[2] / (np.linalg.norm(normal) + 1e-6))
    shoulder_angle_3d = float(np.arctan2(shoulder_vec[1], shoulder_vec[0]))
    hip_angle_3d = float(np.arctan2(hip_vec[1], hip_vec[0]))
    # shoulder twist: relative z of L/R shoulders
    shoulder_twist = float((l_sh[2] - r_sh[2]) / sh_len)
    stride_3d = float(np.linalg.norm(l_ank - r_ank))
    support = 0.0 if l_ank[1] >= r_ank[1] else 1.0
    depth_span = float(np.max(kpts_t[:, 2]) - np.min(kpts_t[:, 2]))

    return {
        "head_yaw_3d": head_yaw_3d,
        "lean_3d": lean_3d,
        "facing": facing,
        "shoulder_angle_3d": shoulder_angle_3d,
        "hip_angle_3d": hip_angle_3d,
        "shoulder_twist": shoulder_twist,
        "stride_3d": stride_3d,
        "support_foot": support,
        "depth_span": depth_span,
        "mid_hip_z": float(mid_hip[2]),
    }


def sequence_feature_matrix_3d(kpts: np.ndarray) -> np.ndarray:
    """(T, 17, 4) → (T, F) engineered 3D features + flattened xyz (51)."""
    norm = normalize_keypoints_3d(kpts)
    rows = []
    for t in range(norm.shape[0]):
        feats = extract_frame_features_3d(norm[t])
        flat = norm[t, :, :3].reshape(-1)  # 51
        eng = np.array(list(feats.values()), dtype=np.float32)
        rows.append(np.concatenate([eng, flat]))
    return np.stack(rows, axis=0)


def temporal_deltas(feat: np.ndarray) -> np.ndarray:
    """Append first-order diffs; pad first row with zeros. (T,F)→(T,2F)."""
    d = np.zeros_like(feat)
    d[1:] = feat[1:] - feat[:-1]
    return np.concatenate([feat, d], axis=1)


def window_length_frames(window_s: float, fps: float) -> int:
    return max(2, int(round(window_s * fps)))


def keypoints_before_event(
    kpts: np.ndarray,
    frame_ids: list | None,
    event_frame: int,
    horizon_s: float,
    window_s: float,
    fps: float,
) -> np.ndarray | None:
    """
    Keypoints whose frame id is at or before event_frame - horizon_s * fps.
    Returns a fixed-length window ending at that cutoff, or None when fewer
    than two real frames exist (no repeated pose is invented from nothing).
    Short windows are left-padded by repeating the earliest real pose so the
    network still sees a length-T tensor.
    """
    if not frame_ids:
        return None
    cutoff = float(event_frame) - float(horizon_s) * float(fps)
    keep = [i for i, fid in enumerate(frame_ids) if fid is not None and float(fid) <= cutoff]
    if len(keep) < 2:
        return None
    sub = np.asarray(kpts)[keep]
    t_len = window_length_frames(window_s, fps)
    if sub.shape[0] < t_len:
        pad = np.repeat(sub[:1], t_len - sub.shape[0], axis=0)
        sub = np.concatenate([pad, sub], axis=0)
    else:
        sub = sub[-t_len:]
    return sub
