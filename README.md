# Pedestrian Crossing Intent Recognition

Thesis pipeline: **detect person → skeleton on box → augment → predict crossing intent 2–3 s early**.

## Setup

```bash
cd thesis
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python scripts/run_all.py
python scripts/run_all.py --skip_annotate   # after manual label review
```

Or step by step:

| Phase | Script | Output |
|-------|--------|--------|
| 1 | `01_auto_annotate.py` | `intent/annotations/labels.csv` |
| 1b | `01b_review_labels.py` | edit CSV + contact sheets in `outputs/review/` |
| 2 | `02_detect_persons.py` | `intent/detections/<clip>/*_det.png` + box JSON |
| 3 | `03_extract_skeleton.py` | pose **only inside boxes** → `intent/sequences/` + `outputs/pose/` |
| 3b | `03b_lift_3d.py` | Martinez-style 2D→3D lift → `intent/sequences_3d/` |
| 4 | `04_augment.py` | more sequences (`*_aug*.npy`) |
| 5 | `05_build_dataset.py [--pose 2d\|3d]` | `intent/dataset/` or `dataset_3d/` |
| 6 | `06_feature_analysis.py` | `intent/outputs/feature_analysis/` |
| 7 | `07_train_lstm.py` | `intent/models/intent_lstm.pt` |
| 7a–7f | `07a_train_dense.py` … `07f_train_pretrained_resnet.py` | other NN checkpoints |
| 8 | `08_evaluate_horizons.py [--model lstm]` | horizon metrics JSON |
| 9 | `09_baselines.py` | baseline metrics |
| 10 | `10_realtime_benchmark.py` | FPS report |
| 11 | `11_compare_models.py` | train+eval all models → `outputs/model_compare/` |
| 12 | `12_ablate_2d_vs_3d.py` | single-split 2D vs 3D ablation |
| 13 | `13_cv_2d_vs_3d.py` | **repeated group CV** mean±std → `outputs/cv_2d_3d/` |

### 2D vs 3D (defensible CV)

```bash
python scripts/03b_lift_3d.py          # if needed
python scripts/13_cv_2d_vs_3d.py       # 3×5-fold group CV, mean ± std
# or leave-one-clip-out (slow):
python scripts/13_cv_2d_vs_3d.py --loco --epochs 20
```

### Compare neural networks

```bash
python scripts/11_compare_models.py
# or one model:
python scripts/07a_train_dense.py
python scripts/08_evaluate_horizons.py --model dense
```

| Script | Model |
|--------|--------|
| `07_train_lstm.py` | LSTM |
| `07a_train_dense.py` | Dense MLP |
| `07b_train_gru.py` | GRU |
| `07c_train_cnn1d.py` | 1D CNN |
| `07d_train_transformer.py` | Transformer |
| `07e_train_bilstm.py` | BiLSTM |
| `07f_train_pretrained_resnet.py` | ImageNet ResNet18 (transfer) |

**Important:** skeleton is never applied to the full frame. Phase 2 must find a person box first; Phase 3 poses that crop only.

## Data kept in repo

- **`detections/`** — raw campus frames (cleaned of burned-in YOLO overlays).

## Config

Edit `config.yaml` for detector confidence, pose settings, `augmentation.copies_per_clip`, GPU (`detector.device: 0`).

## Docs

- `docs/REPORT.md` — thesis write-up guide
- `docs/METHODOLOGY.md` — methods and metrics checklist
