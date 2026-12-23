# Methodology Checklist

## Libraries
| Task | Library |
|------|---------|
| Person detection | Ultralytics YOLOv8 (`detector.device: mps` on this Mac) |
| Pose / skeleton (2D) | Ultralytics YOLOv8-pose, on the person crop only |
| 2D→3D lift | Martinez-style residual MLP (`utils/lift3d.py`, synthetic train) |
| Temporal models | LSTM, Dense MLP, GRU, 1D-CNN, Transformer, BiLSTM, pretrained ResNet18 |
| Features | NumPy + hand-crafted 2D/3D skeletal cues |

### ResNet18 on skeleton windows (thesis §3.7)
ImageNet ResNet18 is not fed RGB video. Each `(T, F)` skeletal feature window is treated as a single-channel map, bilinearly resized to `64×64`, repeated to three channels, and ImageNet-normalized (`utils/models/pretrained_resnet.py`). The backbone (mostly frozen; `layer4` + a small head fine-tuned) then classifies that map. This is a transfer-learning ablation: pretrained spatial filters may still pick up local time–feature patterns even though the “image” is not a natural photograph.

## Labels
- Auto proposal: `scripts/01_auto_annotate.py`
- Manual review: `scripts/01b_review_labels.py` (do not re-run `01` after edits)
- Current file: `intent/annotations/labels.csv` — 53 clips, stay=39, cross=14

## Features per frame
- **2D:** head yaw proxy, lean, shoulder/hip angles, stride, support foot + 34 xy → F=84 with deltas
- **3D:** head yaw, lean, facing, twist, stride, depth span + 51 xyz → F=122 with deltas
- Head yaw is the nose offset from the shoulder midpoint, not measured yaw/pitch/roll

## Training window
- `intent.train_horizon_s: 2.0` and `intent.default_window_s: 2.0` at `fps: 5`
- Each example is the pose window that **ends 2 s before the event** (`keypoints_before_event`)
- Clips with fewer than two real frames before that cutoff are dropped (22 of 53)
- Short windows that still have two real frames are left-padded by repeating the earliest pose to T=10
- Augmentation is not used in the current comparison

## Metrics (proposal Phase 6)
- Accuracy, precision, recall, F1 at **3 s and 2 s** before crossing (1 s and 0.5 s remain in `08_evaluate_horizons.py`)
- **Primary:** `--dedupe --loco` — one clip per overlapping time span, each scene left out once, **pooled** confusion counts  
  → `intent/outputs/cv_2d_3d_independent/cv_results.md`
- **Not primary:** 3×5-fold on overlapping clips (`cv_2d_3d/`) and the auto-label archive in `docs/REPORT.md` §4b–§6
- Majority-class accuracy on the 10 independent scenes is 0.80; cite F1 beside accuracy

## Current primary numbers (10 scenes, 2 crossings)
| Model | Pose | Acc | F1 @ 2 s | F1 @ 3 s |
|-------|------|-----|----------|----------|
| 1D CNN | 3D | 1.00 | 1.00 | 0.67 |
| LSTM | 3D | 0.90 | 0.80 | 0.67 |
| GRU | 3D | 0.90 | 0.80 | 0.67 |
| Every model | 2D | 0.60–0.80 | 0.00 | — |

3D 1D CNN at 2 s: tp=2, fp=0, fn=0, tn=8. Two events only.

## Pipeline order (required)
1. **Person detection** — YOLO boxes only → `intent/detections/`
2. **Skeleton on boxes** — YOLO-pose on crops only → `intent/sequences/`
3. **2D→3D lift** — Martinez MLP → `intent/sequences_3d/`
4. **Review labels** — `01b_review_labels.py`
5. `python scripts/13_cv_2d_vs_3d.py --dedupe --loco`

## Figures for thesis
1. System diagram (detect → pose-on-box → **lift 3D** → early window → models)
2. Pipeline strip: raw / bbox / skeleton — `docs/figures/pipeline_sample.png`
2b. Clip timeline (Figure 3.3) — `docs/figures/clip_timeline_2s.png`
3. Feature comparison plot (`docs/figures/feature_means.png`) — from the earlier feature run
4. **Figure 5.1** pooled F1 at 2 s — `docs/figures/independent_f1_2s_2d_vs_3d.png`
5. Archive plots, labeled as the auto-label run: `lstm_train_curves.png`, `horizon_acc_f1.png`, `model_compare_f1_2s_3s.png`, `cv_f1_2s_2d_vs_3d.png`, `ablation_2d_3d_f1.png`
6. Limitations: two crossings after dedupe, short 3 s history, monocular depth, FPS not re-measured on MPS
