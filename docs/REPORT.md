# Crossing Intent Recognition — Progress Report

**Dataset:** campus `detections/` frames (374 JPGs, ~640×360)  
**Labels:** manually reviewed (`labels.csv`, 53 clips: stay=39, cross=14). Do not re-run `01_auto_annotate.py`.  
**Detector device:** `mps` (Apple M4 Pro)  
**Latest run:** `python scripts/13_cv_2d_vs_3d.py --dedupe --loco`  
**Primary table:** `intent/outputs/cv_2d_3d_independent/cv_results.md`

---

## 1. Problem

Predict whether a pedestrian **will cross** the road **2–3 seconds before** the event, using **skeletal motion** from campus video — not collision detection.

---

## 2. Pipeline (current)

| Step | Script | Output |
|------|--------|--------|
| Annotate | `01_auto_annotate.py` | `intent/annotations/labels.csv` |
| **Review labels** | `01b_review_labels.py` | edited CSV; sheets in `intent/outputs/review/` |
| **Detect humans** | `02_detect_persons.py` | bbox PNGs + JSON in `intent/detections/` |
| **Skeleton on boxes only** | `03_extract_skeleton.py` | pose PNGs + `intent/sequences/*.npy` (2D) |
| **2D→3D lift** | `03b_lift_3d.py` | Martinez-style residual MLP → `intent/sequences_3d/` |
| Augment | `04_augment.py` | 4× keypoint augs per clip (train only) |
| Dataset / features | `05` (`--pose 2d\|3d`)–`06` | `intent/dataset` / `dataset_3d` |
| Train / compare NNs | `07*` + `11_compare_models.py` | 7 architectures |
| **2D vs 3D CV** | `13_cv_2d_vs_3d.py` | early-window CV → `outputs/cv_2d_3d/` |
| **Independent scenes** | `13_cv_2d_vs_3d.py --dedupe --loco` | one clip per overlap → `outputs/cv_2d_3d_independent/` |
| Single-split ablation | `12_ablate_2d_vs_3d.py` | exploratory only |
| Horizons / baselines / FPS | `08`–`10` | eval JSON |

Skeleton is **never** applied to the full frame: a person box must exist first.

Training and the 2 s test use the same cutoff. `intent.train_horizon_s` is **2.0**, so each example is the 2 s pose window that **ends 2 s before the event** (`keypoints_before_event` in `utils/intent_features.py`). Clips with fewer than two real frames before that cutoff are skipped. The window is not the last frames of the clip. Augmentation was not used in the current runs.

![Clip timeline](figures/clip_timeline_2s.png)

*Figure 3.3. Timeline of a clip, showing the event, the 2 s cutoff, and the 2 s input window that ends at the cutoff. White dots are the 10 pose samples at 5 fps. Regenerate with `python scripts/19_plot_clip_timeline.py`.*

### Sample: image processing stages

**(a) raw frame → (b) person bounding box → (c) skeleton inside that box**

![Pipeline sample — auto_cross_003](figures/pipeline_sample.png)

*Figure 1. Processing chain on clip `auto_cross_003`, frame 24: raw → person box → skeleton on box.*

Source folders for thesis figures:
- Boxes: `intent/detections/<clip>/frame_*_det.png`
- Skeletons: `intent/outputs/pose/<clip>/frame_*_pose.png`
- Review sheets: `intent/outputs/review/<clip>_review.jpg`

---

## 3. Dataset used in the current runs

| Item | Value |
|------|--------|
| Raw frames | 374 |
| Reviewed clips | **53** (stay=39, cross=14) |
| Frames with person box | 420 / 430 (**97.7%**) |
| Clips with ≥2 real frames before the 2 s cutoff | **31** (stay=23, cross=8) |
| After `--dedupe` (one clip per overlapping span) | **10** (stay=8, cross=2) |
| Augmentation | not used |
| Feature window | ends at event − 2.0 s; T=10; **F=84** (2D), **F=122** (3D) |

The two crossings kept after dedupe are `auto_cross_048` and `auto_cross_054`. The other six crossings around frames 716–748 were extra views of that same moment. Stay scenes around frames 72–96, 220–248, 386–422, and 450–492 were collapsed the same way. A scene that contains a crossing keeps the crossing clip and drops the overlapping stays (`auto_stay_045`, `auto_stay_046` overlap `auto_cross_048`).

Kept clips: `auto_stay_001`, `auto_stay_007`, `auto_stay_014`, `auto_stay_020`, `auto_cross_025` (reviewed as stay), `auto_stay_028`, `auto_stay_032`, `auto_cross_035` (reviewed as stay), `auto_cross_048` (cross), `auto_cross_054` (cross).

### 3.7 Pretrained ResNet18 on skeletal features

ImageNet ResNet18 is included as a transfer-learning ablation, not as a video CNN on RGB frames. Each `(T, F)` skeletal window is reshaped into a single-channel “image,” bilinearly upsampled to `64×64`, repeated across three channels, and ImageNet-normalized before the ResNet backbone (`utils/models/pretrained_resnet.py`). Most of the backbone stays frozen; `layer4` and a small classification head are fine-tuned. The rationale is that pretrained spatial filters can still respond to local structure in a time×feature map even when that map is not a natural photograph — useful as a strong non-recurrent baseline alongside LSTM/GRU/CNN1D.

Feature class means:

![Feature means](figures/feature_means.png)

*Figure 2. Mean skeletal cues by class (0=stay, 1=cross).*

---

## 4. Current results — independent scenes (cite this)

Command: `python scripts/13_cv_2d_vs_3d.py --dedupe --loco`  
Protocol: leave-one-scene-out on the 10 clips above. Each clip is tested once. **Cite the pooled row**, not the mean of single-clip F1 (that mean is near 0 whenever a left-out stay clip has no positive class).  
Source: `intent/outputs/cv_2d_3d_independent/cv_results.md`

Always predicting stay scores **0.80 accuracy** and **0 F1** (8 stay / 2 cross).

### 4.1 Pooled accuracy and F1

| Model | Pose | Acc | F1 at 2 s | F1 at 3 s | Crossings at 2 s |
|-------|------|-----|-----------|-----------|------------------|
| **1D CNN** | **3D** | **1.00** | **1.00** | 0.67 | both found, 0 false alarms (tp=2, fp=0, fn=0, tn=8) |
| LSTM | 3D | 0.90 | 0.80 | 0.67 | both found, 1 false alarm |
| GRU | 3D | 0.90 | 0.80 | 0.67 | both found, 1 false alarm |
| Dense | 3D | 0.80 | 0.50 | 0.50 | one found, one missed, one false alarm |
| BiLSTM | 3D | 0.80 | 0.50 | 0.67 | one found, one missed, one false alarm |
| Transformer | 3D | 0.70 | 0.00 | 0.67 | neither crossing found |
| Pretrained ResNet | 3D | 0.60 | 0.00 | 0.50 | neither crossing found |
| All seven | 2D | 0.60–0.80 | **0.00** | 0.00–0.67 | no 2D model found a crossing |

![Pooled F1 at 2 s](figures/independent_f1_2s_2d_vs_3d.png)

*Figure 5.1. Pooled F1 at 2 s for the seven models, 2D versus 3D, on the 10 independent scenes. Source: `intent/outputs/cv_2d_3d_independent/cv_results.json`. Regenerate with `python scripts/20_plot_independent_f1_2s.py`.*

### 4.2 How to read this

1. **3D vs 2D.** Once duplicate views of the same moment are removed, lifted 3D is what separates crossing from stay at 2 s. Every 2D model has F1 0 at 2 s on these 10 scenes.
2. **85% line.** The 3D 1D CNN is above 85% accuracy **on these 10 scenes**. That is two crossing events. It is the best current number, not a claim about new campus video.
3. **3 s horizon.** Only 8 of the 10 clips have two real frames before the 3 s cutoff (`auto_cross_048` does not). Pooled F1 at 3 s for the best 3D models is **0.67** (the one scoreable crossing is found, with one false alarm).
4. **Earlier 31-clip CV** (reviewed labels, early window, overlaps still present) is in `intent/outputs/cv_2d_3d/cv_results.md`. Best stable 2 s F1 there was GRU 2D **0.74 ± 0.17** (accuracy 0.88 ± 0.09). Seven of its eight crossings were one moment, so that table is **not** the primary result.

## 4b. Prior results (auto labels; window included the crossing)

These numbers are from the run **before** label review and **before** `train_horizon_s: 2.0`. Train accuracy near 98% with test accuracy 0.22 was overfitting on augmented auto-labels. Do not cite them as the current system. Figures 5.3–5.6 were generated from that run.

### Archive 4.1 LSTM (this run only)

| Metric | Value |
|--------|--------|
| Epochs | 40 |
| Train accuracy | **~98.4%** |
| Val accuracy | **~57%** |
| **Test accuracy** | **0.222** |
| **Test F1** | **0.364** |

![LSTM training curves](figures/lstm_train_curves.png)

*Figure. LSTM training curves from `intent/models/history_lstm.json` (40 epochs). Left: train loss (validation loss was not logged in this run). Right: train vs validation accuracy — train Acc rises to ~0.98 while val Acc stalls near ~0.57, matching the overfitting pattern below. Regenerate with `python scripts/15_plot_lstm_curves.py`.*

Strong train / weak val–test gap → **overfitting** on a tiny, noisy auto-labeled set. Augmentation enlarges train (185 clips) but does not remove this gap.

### 4.2 LSTM horizon evaluation (early intent)

From `08_evaluate_horizons.py` on the latest LSTM checkpoint (includes all sequences in horizon loop):

| Horizon before event | Accuracy | Precision | Recall | F1 | N |
|----------------------|----------|-----------|--------|-----|---|
| **3.0 s** | 0.552 | 0.303 | 0.667 | 0.417 | 125 |
| **2.0 s** | 0.456 | 0.340 | 0.618 | 0.439 | 160 |
| **1.0 s** | 0.563 | 0.449 | 0.775 | 0.569 | 215 |
| **0.5 s** | **0.671** | **0.573** | **0.820** | **0.675** | 240 |

![Horizon Acc and F1](figures/horizon_acc_f1.png)

*Figure 5.3. Accuracy and F1 across prediction horizons (3.0, 2.0, 1.0, 0.5 s) for the LSTM checkpoint. Source: `intent/outputs/eval/horizon_metrics.json`. Dashed line = proposal 0.85 target. Regenerate with `python scripts/16_plot_horizon_metrics.py`.*

- Proposal hypothesis (~85% at **2 s**) is **not** met.
- Closer horizons are stronger (0.5 s best F1) — weaker for true early warning.

JSON: `intent/outputs/eval/horizon_metrics.json` (also `horizon_metrics_lstm.json`)

### 4.3 Classical baselines

| Method | Accuracy | F1 |
|--------|----------|-----|
| Majority class (always stay) | 0.566 | 0.00 |
| Trajectory heuristic | 0.566 | 0.00 |
| Head-yaw heuristic | 0.449 | **0.541** |

Head-yaw F1 remains competitive with several neural nets on this pilot set.

### 4.4 Real-time speed

| Item | Value |
|------|--------|
| Device | CPU |
| Measured FPS | **~1.89** |
| Target | 15 FPS |
| Meets target? | **No** |

Bottleneck: YOLO detect + YOLO-pose per frame on CPU.

---

## 5. Neural network comparison (7 models) — single-split (exploratory)

Trained after **keypoint augmentation** (53 → 265 sequences; train uses augs only).  
**Primary architecture + pose comparison is §6 (same 7 models under repeated group CV).**  
Command: `python scripts/11_compare_models.py`  
Source: `intent/outputs/model_compare/comparison.md`

### 5.1 Held-out test (9 clips — unstable)

| Model | Test Acc | Test F1 |
|-------|----------|---------|
| **Dense MLP** | **0.556** | **0.667** |
| 1D CNN | 0.444 | 0.545 |
| GRU | 0.333 | 0.500 |
| Transformer | 0.333 | 0.500 |
| Pretrained ResNet18 | 0.333 | 0.400 |
| LSTM | 0.222 | 0.364 |
| BiLSTM | 0.222 | 0.364 |

### 5.2 Early-intent horizons (original clips; single split)

| Model | Acc@2s | F1@2s | Acc@3s | F1@3s |
|-------|--------|-------|--------|-------|
| LSTM | 0.562 | 0.300 | 0.720 | 0.364 |
| Dense | 0.531 | 0.286 | 0.720 | 0.364 |
| GRU | 0.438 | 0.250 | 0.720 | 0.364 |
| **1D CNN** | **0.688** | **0.545** | 0.640 | **0.400** |
| Transformer | 0.562 | 0.300 | 0.640 | 0.308 |
| BiLSTM | 0.594 | 0.316 | **0.760** | **0.400** |
| Pretrained ResNet18 | 0.594 | 0.381 | **0.760** | **0.400** |

![Seven-model F1 @ 2s and 3s](figures/model_compare_f1_2s_3s.png)

*Figure 5.4. Bar chart of F1 @ 2 s and F1 @ 3 s for the seven models (single-split horizon eval). Source: `intent/outputs/model_compare/comparison.json`. Dashed line = proposal 0.85 target. Regenerate with `python scripts/17_plot_model_compare_f1.py`.*

### 5.3 Interpretation (exploratory only)

1. Rankings on N_test=9 move between runs; do **not** cite as primary evidence.
2. Single-split best F1@2s was 1D CNN (0.545); under CV (§6) the best 3D F1@2s is **GRU (0.533 ± 0.182)**.
3. No model reaches the proposal ~85% @ 2 s; report **F1@2s / F1@3s** as primary metrics.
4. Scripts / checkpoints: `07*` → `intent/models/intent_*.pt`; compare via `python scripts/11_compare_models.py`.

---

## 6. 2D vs 3D — repeated group cross-validation (archive, auto labels)

The table below is the **auto-label** run, kept for the record. The file `intent/outputs/cv_2d_3d/cv_results.md` was later overwritten by the reviewed-label early-window CV (31 clips; see §4.2). Do not match these rows against that file. Figure 5.5 is from this archive.

Archive protocol for **all seven models** × 2D/3D:

- **Groups** = source clip IDs (53 clips); augmented copies never appear in the test fold  
- **Protocol:** k=5, repeats=3 → **15 folds** per model × pose  
- **Epochs/fold:** 25  
- Models: LSTM, Dense, GRU, CNN1D, Transformer, BiLSTM, Pretrained ResNet18  
- Lift: Martinez-style residual MLP (`intent/models/martinez_lifter.pt`)  
- Command that produced the table: `python scripts/13_cv_2d_vs_3d.py` (before label review)
- The JSON/Markdown at `intent/outputs/cv_2d_3d/` is the **later** 31-clip run, not this table
- Figure: `docs/figures/cv_f1_2s_2d_vs_3d.png` (archive)

![CV F1@2s 2D vs 3D](figures/cv_f1_2s_2d_vs_3d.png)

*Figure 5.5. Cross-validated F1 @ 2 s by model and pose (mean ± std), with the 0.85 proposal target as a dashed line. Source: `intent/outputs/cv_2d_3d/cv_results.json` via `scripts/14_plot_cv_f1_2s.py` → `docs/figures/cv_f1_2s_2d_vs_3d.png`.*

### 6.1 Mean ± standard deviation

| Model | Pose | Acc | F1 | F1@2s | F1@3s |
|-------|------|-----|-----|-------|-------|
| LSTM | 2D | 0.616 ± 0.097 | 0.539 ± 0.151 | 0.314 ± 0.214 | 0.354 ± 0.327 |
| LSTM | 3D | 0.558 ± 0.137 | 0.470 ± 0.203 | **0.519 ± 0.185** | 0.352 ± 0.271 |
| Dense | 2D | 0.561 ± 0.129 | 0.510 ± 0.239 | 0.307 ± 0.253 | 0.356 ± 0.339 |
| Dense | 3D | 0.503 ± 0.118 | 0.436 ± 0.190 | **0.425 ± 0.279** | 0.227 ± 0.267 |
| GRU | 2D | **0.619 ± 0.141** | 0.511 ± 0.226 | 0.204 ± 0.241 | **0.418 ± 0.339** |
| GRU | 3D | 0.522 ± 0.154 | 0.475 ± 0.195 | **0.533 ± 0.182** | 0.339 ± 0.230 |
| CNN1D | 2D | 0.591 ± 0.157 | 0.540 ± 0.207 | 0.375 ± 0.264 | 0.347 ± 0.288 |
| CNN1D | 3D | 0.573 ± 0.126 | 0.462 ± 0.249 | **0.501 ± 0.176** | 0.337 ± 0.265 |
| Transformer | 2D | 0.586 ± 0.150 | 0.520 ± 0.189 | 0.225 ± 0.267 | 0.224 ± 0.264 |
| Transformer | 3D | 0.572 ± 0.112 | 0.510 ± 0.208 | **0.366 ± 0.259** | **0.327 ± 0.289** |
| BiLSTM | 2D | 0.599 ± 0.124 | 0.548 ± 0.133 | 0.216 ± 0.257 | 0.269 ± 0.311 |
| BiLSTM | 3D | 0.562 ± 0.107 | 0.487 ± 0.163 | **0.446 ± 0.295** | **0.348 ± 0.318** |
| Pretrained ResNet | 2D | 0.581 ± 0.177 | 0.549 ± 0.224 | 0.298 ± 0.202 | 0.407 ± 0.331 |
| Pretrained ResNet | 3D | **0.636 ± 0.122** | **0.615 ± 0.138** | **0.466 ± 0.222** | 0.393 ± 0.328 |

### 6.2 Mean difference (3D − 2D)

| Model | ΔF1 | ΔF1@2s | ΔF1@3s | ΔPosRate@2s | ΔRec@2s | ΔPrec@2s |
|-------|-----|--------|--------|-------------|---------|----------|
| LSTM | −0.068 | **+0.205** | −0.002 | +0.162 | +0.322 | +0.150 |
| Dense | −0.074 | **+0.119** | −0.130 | +0.157 | +0.256 | +0.042 |
| GRU | −0.036 | **+0.328** | −0.079 | +0.385 | +0.600 | +0.214 |
| CNN1D | −0.077 | **+0.125** | −0.009 | +0.204 | +0.333 | +0.072 |
| Transformer | −0.010 | **+0.141** | **+0.103** | +0.182 | +0.300 | +0.066 |
| BiLSTM | −0.061 | **+0.230** | **+0.079** | +0.101 | +0.322 | +0.188 |
| Pretrained ResNet | **+0.066** | **+0.168** | −0.014 | +0.125 | +0.300 | +0.113 |

### 6.3 Precision / recall / positive rate at 2 s

| Model | Pose | Prec@2s | Rec@2s | PosRate@2s |
|-------|------|---------|--------|------------|
| LSTM | 2D | 0.246 ± 0.170 | 0.467 ± 0.357 | 0.538 ± 0.281 |
| LSTM | 3D | 0.396 ± 0.146 | 0.789 ± 0.305 | 0.701 ± 0.232 |
| Dense | 2D | 0.311 ± 0.293 | 0.344 ± 0.299 | 0.414 ± 0.165 |
| Dense | 3D | 0.353 ± 0.257 | 0.600 ± 0.392 | 0.571 ± 0.295 |
| GRU | 2D | 0.194 ± 0.241 | 0.233 ± 0.266 | 0.358 ± 0.174 |
| GRU | 3D | 0.409 ± 0.190 | 0.833 ± 0.252 | 0.743 ± 0.215 |
| CNN1D | 2D | 0.328 ± 0.241 | 0.467 ± 0.335 | 0.484 ± 0.255 |
| CNN1D | 3D | 0.400 ± 0.211 | 0.800 ± 0.316 | 0.688 ± 0.303 |
| Transformer | 2D | 0.212 ± 0.298 | 0.289 ± 0.312 | 0.442 ± 0.248 |
| Transformer | 3D | 0.278 ± 0.198 | 0.589 ± 0.436 | 0.624 ± 0.308 |
| BiLSTM | 2D | 0.172 ± 0.204 | 0.300 ± 0.374 | 0.490 ± 0.221 |
| BiLSTM | 3D | 0.360 ± 0.260 | 0.622 ± 0.406 | 0.591 ± 0.238 |
| Pretrained ResNet | 2D | 0.247 ± 0.178 | 0.411 ± 0.295 | 0.555 ± 0.190 |
| Pretrained ResNet | 3D | 0.359 ± 0.178 | 0.711 ± 0.364 | 0.680 ± 0.254 |

### 6.4 Paired tests on fold-aligned F1@2s (3D vs 2D)

Folds from repeated CV are **not fully independent**; p-values are descriptive support, not confirmatory.

| Model | mean ΔF1@2s | Wilcoxon p | Bootstrap 95% CI | Bootstrap p |
|-------|-------------|------------|------------------|-------------|
| LSTM | +0.205 | **0.012** | [+0.053, +0.354] | **0.013** |
| Dense | +0.119 | 0.154 | [−0.019, +0.263] | 0.086 |
| GRU | +0.328 | **0.005** | [+0.184, +0.462] | **&lt;0.001** |
| CNN1D | +0.125 | 0.146 | [−0.003, +0.259] | 0.054 |
| Transformer | +0.141 | 0.053 | [+0.011, +0.277] | **0.034** |
| BiLSTM | +0.230 | **0.007** | [+0.115, +0.352] | **&lt;0.001** |
| Pretrained ResNet | +0.168 | **0.011** | [+0.062, +0.270] | **0.001** |

PosRate@2s paired tests: only **GRU** clearly raises positive rate (Wilcoxon p≈0.002; CI excludes 0). For LSTM/CNN1D/others, PosRate CIs often include 0 or are marginal — the F1@2s gain is **not** explained by “always predict cross” alone; mean Prec@2s also rises for every model.

### 6.5 Interpretation (archive CV — do not use as the current thesis result)

1. **F1@2s direction:** lifted 3D raises **mean** F1@2s for **all seven** models (+0.12 to +0.33). Best 3D F1@2s: **GRU 0.533 ± 0.182**; CNN1D 3D 0.501 ± 0.176; LSTM 3D 0.519 ± 0.185.
2. **Paired tests:** Wilcoxon/bootstrap reach conventional α=0.05 for LSTM, GRU, BiLSTM, Pretrained ResNet (and Transformer on bootstrap). Dense and CNN1D stay non-significant / borderline. Given fold dependence, call these **supportive paired effects**, not independent confirmatory tests.
3. **Accuracy / clip F1:** Acc is slightly **lower** with 3D for six of seven models (ResNet is the exception: Acc and clip F1 both rise). Clip-level ΔF1 is mixed/negative except ResNet — early-horizon gain ≠ overall F1 gain.
4. **Mechanism check:** 3D raises Rec@2s and PosRate@2s, but also Prec@2s; so the 2 s F1 lift is partly more “cross” predictions, not *only* a bias trade.
5. **F1@3s / overall F1:** mixed; std often 0.15–0.34, as large as many gaps.
6. **85% @ 2 s unmet** — CV F1@2s stays ~0.4–0.5 even for the best 3D models.
7. Optional LOCO: `python scripts/13_cv_2d_vs_3d.py --loco` (slow; 53 folds).

### 6.6 Single-split 2D vs 3D ablation (exploratory)

Command: `python scripts/12_ablate_2d_vs_3d.py`  
Source: `intent/outputs/ablation_2d_3d/ablation.md` (+ `ablation.json`)

| Model | Pose | Test Acc | Test F1 | Acc@2s | F1@2s | Acc@3s | F1@3s |
|-------|------|----------|---------|--------|-------|--------|-------|
| LSTM | 2D | 0.222 | 0.364 | 0.562 | 0.300 | 0.720 | 0.462 |
| LSTM | 3D | 0.556 | 0.714 | 0.562 | 0.588 | 0.280 | 0.308 |
| Dense | 2D | 0.111 | 0.000 | 0.562 | 0.000 | 0.760 | 0.000 |
| Dense | 3D | 0.556 | 0.600 | 0.531 | 0.348 | 0.720 | 0.364 |
| CNN1D | 2D | 0.222 | 0.222 | 0.750 | 0.556 | 0.760 | 0.500 |
| CNN1D | 3D | 0.444 | 0.545 | 0.531 | 0.595 | 0.320 | 0.414 |
| GRU | 2D | 0.222 | 0.364 | 0.625 | 0.500 | 0.640 | 0.471 |
| GRU | 3D | 0.222 | 0.364 | 0.625 | 0.600 | 0.520 | 0.455 |

![Single-split 2D vs 3D ablation](figures/ablation_2d_3d_f1.png)

*Figure 5.6. Single-split 2D versus 3D results (exploratory). Left: F1 @ 2 s; right: F1 @ 3 s. Source: `intent/outputs/ablation_2d_3d/ablation.md` / `ablation.json`. N_test=9 — rankings are unstable; prefer §6.1–6.5 CV. Regenerate with `python scripts/18_plot_ablation_2d_3d.py`.*

Single-split tables (§5 and this ablation) remain exploratory only.

## 7. Issues on this dataset (honest limitations)

1. **Two crossing events after dedupe.** The 3D 1D CNN score of 1.00 is leave-one-scene-out on 10 clips and 2 crossings. It can change when another crossing is added.
2. **Short history.** 22 of 53 reviewed clips have fewer than two frames before the 2 s cutoff and are excluded. `auto_cross_048` itself has only two such frames, so the 3 s test cannot use it.
3. **Class imbalance.** On the 10 scenes, stay is 8/10. Accuracy of 0.80 is the majority-class floor. Cite F1 with the confusion counts.
4. **Manual labels still follow auto clip boundaries.** Review flipped many auto-cross clips to stay and a cluster around frames 716–748 to cross. Overlapping boxes in one span can be different people; `--dedupe` keeps one track per span.
5. **Hard visual conditions** — dark campus frames, clothing, distance → pose jitter.
6. **Inpainted overlays** — residual artifacts after removing burned-in YOLO drawings.
7. **Monocular 3D lift** — Martinez MLP trained on synthetic poses. Depth from 640×360 is noisy, but on the deduped set it is the representation that finds the crossings.
8. **Head yaw is a proxy** — nose offset from the shoulder midpoint, not measured yaw/pitch/roll.
9. **Realtime** — the earlier FPS report was ~1.9 FPS on CPU. `detector.device` is now `mps`. Intent networks still train on CPU (`pick_device` selects CUDA, otherwise CPU). The 15 FPS target has not been re-measured on the M4.
10. **Archive figures** — `docs/figures/horizon_acc_f1.png`, `cv_f1_2s_2d_vs_3d.png`, `lstm_train_curves.png`, and `ablation_2d_3d_f1.png` belong to §4b, not §4.

---

## 8. What works already

- End-to-end pipeline: detect → pose-on-box → **2D→3D lift** → early-window features → seven intent models.
- Person detection recall **97.7%** (420/430 clip frames) on the M4 (`device: mps`).
- Reviewed labels, with contact sheets in `intent/outputs/review/`.
- Training matches the 2 s research question: the input ends 2 s before the event.
- On non-overlapping scenes, **3D 1D CNN** pooled accuracy **1.00** and F1 **1.00** at 2 s; **2D F1 is 0** for every model. LSTM and GRU in 3D find both crossings at F1 0.80.

---

## 9. Next steps (recommended)

1. Cite **§4** (`cv_2d_3d_independent`) as the primary 2D vs 3D result. Keep §4b and the old figures labeled as the auto-label run.
2. Add more **independent** crossings. Two events cannot support a stable 85% claim.
3. Re-measure FPS with `detector.device: mps` (`scripts/10_realtime_benchmark.py`).
4. Optional: a real head-pose estimator (eyes/ears) and a skeleton graph model, compared with the 3D 1D CNN under the same `--dedupe --loco` protocol.

---

## 10. Paths for examiners / write-up

| Artifact | Path |
|----------|------|
| Pipeline figure | `docs/figures/pipeline_sample.png` (`auto_cross_003`) |
| Feature plot | `docs/figures/feature_means.png` |
| LSTM horizons | `intent/outputs/eval/horizon_metrics.json` |
| Horizon Acc/F1 plot (Fig. 5.3) | `docs/figures/horizon_acc_f1.png` (copy in `intent/outputs/eval/`) |
| LSTM train curves | `docs/figures/lstm_train_curves.png` (`history_lstm.json`) |
| Model comparison | `intent/outputs/model_compare/comparison.md` |
| Seven-model F1@2s/3s (Fig. 5.4) | `docs/figures/model_compare_f1_2s_3s.png` |
| **Primary: independent scenes** | `intent/outputs/cv_2d_3d_independent/cv_results.md` |
| Primary JSON | `intent/outputs/cv_2d_3d_independent/cv_results.json` |
| Early-window CV, overlaps kept (not primary) | `intent/outputs/cv_2d_3d/cv_results.md` |
| CV JSON (overlaps kept) | `intent/outputs/cv_2d_3d/cv_results.json` |
| CV F1@2s plot (archive, Fig. 5.5) | `docs/figures/cv_f1_2s_2d_vs_3d.png` |
| Single-split ablation (Fig. 5.6) | `docs/figures/ablation_2d_3d_f1.png` (`ablation_2d_3d/`) |
| 3D sequences | `intent/sequences_3d/` |
| Martinez lifter | `intent/models/martinez_lifter.pt` |
| Baselines | `intent/outputs/baselines/baseline_metrics.json` |
| FPS | `intent/outputs/realtime/fps_report.json` |
| Labels (reviewed) | `intent/annotations/labels.csv` |
| Review sheets | `intent/outputs/review/<clip>_review.jpg` |
