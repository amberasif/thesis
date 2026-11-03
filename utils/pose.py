"""Pose extraction: detect person, enhance dark frames, YOLO-pose, draw skeleton."""

from __future__ import annotations

import cv2
import numpy as np
from ultralytics import YOLO

# COCO-17 skeleton edges (joint index pairs)
SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]
# Bright colors so skeleton stays visible on dark / patterned clothing
BONE_COLOR = (0, 255, 255)      # cyan
JOINT_COLOR = (0, 140, 255)     # orange
BOX_COLOR = (0, 255, 0)


def enhance_for_pose(image_bgr: np.ndarray) -> np.ndarray:
    """
    Brighten / equalize dark campus frames so pose works better on
    low light and loose / patterned Asian clothing (silhouette contrast).
    """
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2BGR)
    # Mild gamma lift for underexposed frames
    mean_l = float(l.mean())
    if mean_l < 90:
        gamma = 0.65
        table = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype("uint8")
        enhanced = cv2.LUT(enhanced, table)
    return enhanced


def _is_person(names: dict[int, str], cls_id: int) -> bool:
    label = names.get(cls_id, "")
    if label == "person":
        return True
    # Some custom 2-class checkpoints use cls 1 = person
    return len(names) <= 2 and cls_id == 1


def all_person_boxes_with_conf(result, conf: float) -> list[dict]:
    """Return person detections as {xyxy, conf, area}, largest first."""
    out: list[dict] = []
    if result.boxes is None:
        return out
    names = {int(k): str(v).lower() for k, v in (result.names or {}).items()}
    for box in result.boxes:
        score = float(box.conf.item())
        if score < conf:
            continue
        cls_id = int(box.cls.item())
        if not _is_person(names, cls_id):
            continue
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        out.append({"xyxy": [x1, y1, x2, y2], "conf": score, "area": area})
    out.sort(key=lambda d: d["area"], reverse=True)
    return out


def all_person_boxes(result, conf: float) -> list[list[float]]:
    return [d["xyxy"] for d in all_person_boxes_with_conf(result, conf)]


def largest_person_box(result, conf: float) -> list[float] | None:
    boxes = all_person_boxes(result, conf)
    return boxes[0] if boxes else None


def detect_persons(
    image_bgr: np.ndarray,
    detector: YOLO,
    cfg,
    *,
    max_persons: int | None = None,
) -> list[dict]:
    """
    Step 1 only: find humans. No pose.
    Tries enhanced + original frame for dark campus scenes.
    Returns list of {xyxy, conf, area}.
    """
    det_conf = float(cfg["detector"]["conf"])
    device = cfg["detector"]["device"]
    imgsz = int(cfg["detector"].get("imgsz", 640))
    enhance = bool(cfg.get("pose", {}).get("enhance_dark", True))
    enhanced = enhance_for_pose(image_bgr) if enhance else image_bgr

    found: list[dict] = []
    for src, conf in (
        (enhanced, det_conf),
        (image_bgr, det_conf),
        (enhanced, max(0.08, det_conf * 0.55)),
    ):
        det = detector.predict(
            source=src, conf=conf, imgsz=imgsz, device=device, verbose=False
        )[0]
        found.extend(all_person_boxes_with_conf(det, conf))

    # NMS-ish: keep unique boxes by IoU
    found = _nms_boxes(found, iou_thr=0.55)
    if max_persons is not None:
        found = found[:max_persons]
    return found


def _iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (area_a + area_b - inter + 1e-6)


def _nms_boxes(boxes: list[dict], iou_thr: float = 0.55) -> list[dict]:
    boxes = sorted(boxes, key=lambda d: d["conf"], reverse=True)
    keep: list[dict] = []
    for b in boxes:
        if all(_iou(b["xyxy"], k["xyxy"]) < iou_thr for k in keep):
            keep.append(b)
    keep.sort(key=lambda d: d["area"], reverse=True)
    return keep


def draw_person_boxes(image_bgr: np.ndarray, persons: list[dict]) -> np.ndarray:
    """Draw green person boxes + conf (detection-only visualization)."""
    out = image_bgr.copy()
    for i, p in enumerate(persons):
        x1, y1, x2, y2 = [int(v) for v in p["xyxy"]]
        cv2.rectangle(out, (x1, y1), (x2, y2), BOX_COLOR, 2)
        label = f"person {p['conf']:.2f}"
        if i == 0:
            label = f"person* {p['conf']:.2f}"  # primary (largest)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        y0 = max(0, y1 - th - 6)
        cv2.rectangle(out, (x1, y0), (x1 + tw + 4, y1), BOX_COLOR, -1)
        cv2.putText(
            out, label, (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA,
        )
    return out


def crop_box(image, box, pad=0.40):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    # Extra vertical pad helps with long dresses / shalwar kameez lower limbs
    x1 = max(0, int(x1 - pad * bw))
    y1 = max(0, int(y1 - pad * bh * 0.8))
    x2 = min(w, int(x2 + pad * bw))
    y2 = min(h, int(y2 + pad * bh * 1.2))
    if x2 <= x1 or y2 <= y1:
        return None, (0, 0)
    return image[y1:y2, x1:x2].copy(), (x1, y1)


_pose_model: YOLO | None = None


def get_pose_model(cfg) -> YOLO:
    global _pose_model
    if _pose_model is None:
        _pose_model = YOLO(cfg["pose"]["model"])
    return _pose_model


def _run_pose_on(img, pose, pose_conf, imgsz, device, ox, oy):
    r = pose.predict(source=img, conf=pose_conf, imgsz=imgsz, device=device, verbose=False)[0]
    if r.keypoints is None or r.keypoints.data is None or r.keypoints.data.numel() == 0:
        return None, -1.0
    data = r.keypoints.data
    scores = data[:, :, 2].mean(dim=1)
    idx = int(scores.argmax().item())
    score = float(scores[idx].item())
    k = data[idx].cpu().numpy().astype(np.float32).copy()
    k[:, 0] += ox
    k[:, 1] += oy
    return k, score


def extract_pose_from_box(
    image_bgr: np.ndarray,
    box: list[float],
    cfg,
) -> np.ndarray | None:
    """
    Step 2 only: run pose INSIDE a person box. Never on the full frame.
    Keypoints are returned in full-image coordinates.
    """
    min_kp = float(cfg["intent"]["min_kp_conf"])
    pose = get_pose_model(cfg)
    pose_conf = float(cfg["pose"]["conf"])
    device = cfg["detector"]["device"]
    imgsz = int(cfg["pose"]["imgsz"])
    enhance = bool(cfg.get("pose", {}).get("enhance_dark", True))
    enhanced = enhance_for_pose(image_bgr) if enhance else image_bgr

    candidates = []
    for pad in (0.25, 0.40, 0.55):
        for base in (enhanced, image_bgr):
            crop, origin = crop_box(base, box, pad=pad)
            if crop is None or crop.size == 0:
                continue
            ch, cw = crop.shape[:2]
            if max(ch, cw) < 160:
                scale = 160 / max(ch, cw)
                crop = cv2.resize(
                    crop, (int(cw * scale), int(ch * scale)),
                    interpolation=cv2.INTER_CUBIC,
                )
                candidates.append((crop, origin, scale))
            else:
                candidates.append((crop, origin, 1.0))

    best, best_score = None, -1.0
    for img, (ox, oy), scale in candidates:
        k, score = _run_pose_on(img, pose, pose_conf, imgsz, device, 0, 0)
        if k is None or score <= best_score:
            continue
        if scale != 1.0:
            k[:, 0] /= scale
            k[:, 1] /= scale
        k[:, 0] += ox
        k[:, 1] += oy
        best, best_score = k, score

    return best if best is not None and best_score >= min_kp else None


def extract_pose_from_frame(image_bgr, detector: YOLO, cfg) -> np.ndarray | None:
    """
    Convenience: detect persons first, then pose on the largest box only.
    Prefer the two-step pipeline (02 detect → 03 skeleton) for datasets.
    """
    persons = detect_persons(image_bgr, detector, cfg, max_persons=1)
    if not persons:
        return None
    return extract_pose_from_box(image_bgr, persons[0]["xyxy"], cfg)


def draw_skeleton(image_bgr: np.ndarray, kpts: np.ndarray, conf_thr: float = 0.25) -> np.ndarray:
    """Draw COCO-17 skeleton; high-contrast colors for dark backgrounds."""
    out = image_bgr.copy()
    # Subtle dark overlay so cyan lines pop on dark/busy clothes
    overlay = out.copy()

    for i, j in SKELETON:
        if kpts[i, 2] < conf_thr or kpts[j, 2] < conf_thr:
            continue
        p1 = (int(kpts[i, 0]), int(kpts[i, 1]))
        p2 = (int(kpts[j, 0]), int(kpts[j, 1]))
        cv2.line(overlay, p1, p2, BONE_COLOR, 2, cv2.LINE_AA)

    for i in range(min(17, kpts.shape[0])):
        if kpts[i, 2] < conf_thr:
            continue
        cx, cy = int(kpts[i, 0]), int(kpts[i, 1])
        cv2.circle(overlay, (cx, cy), 4, JOINT_COLOR, -1, cv2.LINE_AA)
        cv2.circle(overlay, (cx, cy), 5, (255, 255, 255), 1, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.85, out, 0.15, 0, out)
    return out
