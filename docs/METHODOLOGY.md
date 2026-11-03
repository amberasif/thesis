# Methodology Checklist

## Libraries
| Task | Library |
|------|---------|
| Person detection | Ultralytics YOLOv8 |
| Pose / skeleton (2D) | Ultralytics YOLOv8-pose |
| 2D→3D lift | Martinez-style residual MLP (`utils/lift3d.py`, synthetic train) |
| Temporal models | LSTM, Dense MLP, GRU, 1D-CNN, Transformer, BiLSTM, pretrained ResNet18 |
| Features | NumPy + hand-crafted 2D/3D skeletal cues |

### ResNet18 on skeleton windows (thesis §3.7)
ImageNet ResNet18 is not fed RGB video. Each `(T, F)` skeletal feature window is treated as a single-channel map, bilinearly resized to `64×64`, repeated to three channels, and ImageNet-normalized (`utils/models/pretrained_resnet.py`). The backbone (mostly frozen; `layer4` + a small head fine-tuned) then classifies that map. This is a transfer-learning ablation: pretrained spatial filters may still pick up local time–feature patterns even though the “image” is not a natural photograph.

## Features per frame
- **2D:** head yaw proxy, lean, shoulder/hip angles, stride, support foot + 34 xy → F=84 with deltas
- **3D:** head yaw, lean, facing, twist, stride, depth span + 51 xyz → F=122 with deltas

## Metrics (proposal Phase 6)
- Accuracy, precision, recall, F1 at **3s, 2s, 1s, 0.5s** before crossing
- **Repeated stratified group k-fold** (k=5 × 3) for 2D vs 3D → **mean ± std**
- Classical baselines; single-split ablation only exploratory

## Pipeline order (required)
1. **Person detection** — YOLO boxes only → `intent/detections/` PNGs
2. **Skeleton on boxes** — YOLO-pose on crops only → `intent/sequences/`
3. **2D→3D lift** — Martinez MLP → `intent/sequences_3d/`
4. **Augmentation** — keypoint augs; groups = source clip (no test leakage)
5. `13_cv_2d_vs_3d.py` for defensible 2D/3D comparison

## Figures for thesis
1. System diagram (detect → pose-on-box → **lift 3D** → augment → models)
2. Pipeline strip: raw / bbox / skeleton — `docs/figures/pipeline_sample.png`
3. Feature comparison plot (`docs/figures/feature_means.png`)
4. LSTM train/val curves (`docs/figures/lstm_train_curves.png` from `history_lstm.json`)
5. Horizon Acc/F1 plot (`docs/figures/horizon_acc_f1.png` from `intent/outputs/eval/horizon_metrics.json`)
6. Seven-model F1@2s/3s bars (`docs/figures/model_compare_f1_2s_3s.png` from `model_compare/comparison.json`)
7. **CV mean±std 2D vs 3D** (`cv_2d_3d/cv_results.md`) + F1@2s bar chart `docs/figures/cv_f1_2s_2d_vs_3d.png`
8. Single-split 2D/3D ablation (exploratory) `docs/figures/ablation_2d_3d_f1.png`
9. Baseline comparison table
10. Limitations: noisy labels, small N, noisy monocular depth, CPU FPS
