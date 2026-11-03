"""
2D vs 3D skeletal feature ablation for crossing intent.

1) Lift sequences to 3D (if needed)
2) Build intent/dataset (2D) and intent/dataset_3d
3) Train the same model family on both
4) Write comparison table (test + F1@2s / F1@3s)

Usage:
    python scripts/12_ablate_2d_vs_3d.py
    python scripts/12_ablate_2d_vs_3d.py --models lstm,dense,cnn1d
    python scripts/12_ablate_2d_vs_3d.py --skip_lift
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PY = sys.executable

from utils.common import ensure_dirs, load_config, resolve
from utils.intent_features import (
    sequence_feature_matrix,
    sequence_feature_matrix_3d,
    temporal_deltas,
    window_length_frames,
)
from utils.intent_metrics import load_split, metrics
from utils.intent_model import build_model
from utils.train_loop import train_classifier

MODELS = ["lstm", "dense", "gru", "cnn1d", "transformer", "bilstm"]


def window_before_event(kpts, frame_ids, event_frame, horizon_s, window_s, fps, pose: str):
    cutoff = event_frame - horizon_s * fps
    keep = [i for i, fid in enumerate(frame_ids) if fid is not None and fid <= cutoff]
    if not keep:
        return None
    sub = kpts[keep]
    t_len = window_length_frames(window_s, fps)
    if sub.shape[0] < 2:
        return None
    if sub.shape[0] < t_len:
        sub = np.concatenate([np.repeat(sub[:1], t_len - sub.shape[0], axis=0), sub], axis=0)
    else:
        sub = sub[-t_len:]
    feat_fn = sequence_feature_matrix_3d if pose == "3d" else sequence_feature_matrix
    return temporal_deltas(feat_fn(sub)).astype(np.float32)


def eval_horizons(model, seq_dir: Path, cfg: dict, pose: str) -> dict:
    meta = json.loads((seq_dir / "index.json").read_text(encoding="utf-8"))
    originals = [m for m in meta if not m.get("augmented")]
    fps = float(cfg["intent"]["fps"])
    window_s = float(cfg["intent"]["default_window_s"])
    out = {}
    device = next(model.parameters()).device
    for h in cfg["intent"]["eval_horizons_s"]:
        ys, ps = [], []
        for m in originals:
            npy = seq_dir / f"{m['clip_id']}.npy"
            jpath = seq_dir / f"{m['clip_id']}.json"
            if not npy.exists() or not jpath.exists():
                continue
            kpts = np.load(npy)
            info = json.loads(jpath.read_text(encoding="utf-8"))
            feat = window_before_event(
                kpts, info.get("frame_ids", []), int(m["event_frame"]),
                float(h), window_s, fps, pose,
            )
            if feat is None:
                continue
            with torch.no_grad():
                prob = float(torch.sigmoid(model(torch.from_numpy(feat[None, ...]).to(device))).item())
            ys.append(int(m["label"]))
            ps.append(1 if prob >= 0.5 else 0)
        out[str(h)] = {**metrics(np.array(ys), np.array(ps)), "n": len(ys)} if ys else {"n": 0}
    return out


def train_one(name: str, data_dir: Path, model_dir: Path, tag: str, cfg: dict) -> dict:
    train = load_split(data_dir / "train.npz")
    if train is None:
        raise SystemExit(f"Missing {data_dir / 'train.npz'}")
    Xtr = train[0]
    n_feat, T = int(Xtr.shape[-1]), int(Xtr.shape[1])
    hidden = int(cfg["intent"]["hidden"])
    model = build_model(name, n_feat, T=T, hidden=hidden)
    ckpt = f"intent_{name}_{tag}.pt"
    hist = f"history_{name}_{tag}.json"
    result = train_classifier(
        model,
        data_dir=data_dir,
        model_dir=model_dir,
        ckpt_name=ckpt,
        history_name=hist,
        cfg=cfg,
        extra_ckpt={"model_name": name, "pose": tag},
    )
    # reload best for horizon eval
    from utils.intent_model import load_intent_model

    m, _ = load_intent_model(model_dir / ckpt)
    return {"train_result": {k: v for k, v in result.items() if k != "history"}, "model": m, "ckpt": ckpt}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="lstm,dense,cnn1d,gru")
    parser.add_argument("--skip_lift", action="store_true")
    parser.add_argument("--skip_build", action="store_true")
    args = parser.parse_args()
    names = [m.strip() for m in args.models.split(",") if m.strip()]

    cfg = load_config()
    out_dir = resolve(cfg["paths"]["intent_outputs"]) / "ablation_2d_3d"
    ensure_dirs(out_dir)
    model_dir = resolve(cfg["paths"]["intent_models"])

    if not args.skip_lift:
        print("\n>>> Lifting 2D -> 3D")
        subprocess.check_call([PY, str(ROOT / "scripts" / "03b_lift_3d.py")], cwd=str(ROOT))

    if not args.skip_build:
        print("\n>>> Building 2D dataset")
        subprocess.check_call([PY, str(ROOT / "scripts" / "05_build_dataset.py"), "--pose", "2d"], cwd=str(ROOT))
        print("\n>>> Building 3D dataset")
        subprocess.check_call([PY, str(ROOT / "scripts" / "05_build_dataset.py"), "--pose", "3d"], cwd=str(ROOT))

    data_2d = resolve(cfg["paths"]["intent_dataset"])
    data_3d = resolve(cfg["paths"].get("intent_dataset_3d", "intent/dataset_3d"))
    seq_2d = resolve(cfg["paths"]["intent_sequences"])
    seq_3d = resolve(cfg["paths"].get("intent_sequences_3d", "intent/sequences_3d"))

    rows = []
    for name in names:
        if name not in MODELS and name != "transformer":
            # allow listed models via build_model
            pass
        print(f"\n===== {name} / 2D =====")
        r2 = train_one(name, data_2d, model_dir, "2d", cfg)
        h2 = eval_horizons(r2["model"], seq_2d, cfg, "2d")
        print(f"\n===== {name} / 3D =====")
        r3 = train_one(name, data_3d, model_dir, "3d", cfg)
        h3 = eval_horizons(r3["model"], seq_3d, cfg, "3d")

        t2 = r2["train_result"].get("test", {})
        t3 = r3["train_result"].get("test", {})
        rows.append(
            {
                "model": name,
                "2d": {
                    "test": t2,
                    "horizons_s": h2,
                    "ckpt": r2["ckpt"],
                },
                "3d": {
                    "test": t3,
                    "horizons_s": h3,
                    "ckpt": r3["ckpt"],
                },
            }
        )

    (out_dir / "ablation.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    lines = [
        "# 2D vs 3D ablation",
        "",
        "Lift: Martinez-style residual MLP trained on synthetic COCO-topology poses",
        "(monocular depth is noisy on low-res campus video).",
        "",
        "| Model | Pose | Test Acc | Test F1 | Acc@2s | F1@2s | Acc@3s | F1@3s |",
        "|-------|------|----------|---------|--------|-------|--------|-------|",
    ]
    for r in rows:
        for pose in ("2d", "3d"):
            t = r[pose].get("test", {})
            h2 = r[pose].get("horizons_s", {}).get("2.0", {})
            h3 = r[pose].get("horizons_s", {}).get("3.0", {})
            lines.append(
                f"| {r['model']} | {pose.upper()} | "
                f"{t.get('accuracy', float('nan')):.3f} | {t.get('f1', float('nan')):.3f} | "
                f"{h2.get('accuracy', float('nan')):.3f} | {h2.get('f1', float('nan')):.3f} | "
                f"{h3.get('accuracy', float('nan')):.3f} | {h3.get('f1', float('nan')):.3f} |"
            )
    md = "\n".join(lines) + "\n"
    (out_dir / "ablation.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"Wrote {out_dir / 'ablation.md'}")


if __name__ == "__main__":
    main()
