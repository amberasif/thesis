"""
Train + evaluate all intent models and write a comparison table.

Usage:
    python scripts/11_compare_models.py
    python scripts/11_compare_models.py --skip_train   # eval existing ckpts only
    python scripts/11_compare_models.py --models lstm,dense,gru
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
from utils.intent_features import sequence_feature_matrix, temporal_deltas, window_length_frames
from utils.intent_metrics import load_split, metrics
from utils.intent_model import load_intent_model

TRAIN_SCRIPTS = {
    "lstm": "07_train_lstm.py",
    "dense": "07a_train_dense.py",
    "gru": "07b_train_gru.py",
    "cnn1d": "07c_train_cnn1d.py",
    "transformer": "07d_train_transformer.py",
    "bilstm": "07e_train_bilstm.py",
    "pretrained_resnet": "07f_train_pretrained_resnet.py",
}

CKPTS = {
    "lstm": "intent_lstm.pt",
    "dense": "intent_dense.pt",
    "gru": "intent_gru.pt",
    "cnn1d": "intent_cnn1d.pt",
    "transformer": "intent_transformer.pt",
    "bilstm": "intent_bilstm.pt",
    "pretrained_resnet": "intent_pretrained_resnet.pt",
}


def window_before_event(kpts, frame_ids, event_frame, horizon_s, window_s, fps):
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
    return temporal_deltas(sequence_feature_matrix(sub)).astype(np.float32)


def eval_model(name: str, ckpt_path: Path, cfg: dict) -> dict:
    model, _ = load_intent_model(ckpt_path)
    device = next(model.parameters()).device
    data_dir = resolve(cfg["paths"]["intent_dataset"])
    seq_dir = resolve(cfg["paths"]["intent_sequences"])
    out = {"model": name, "ckpt": str(ckpt_path)}

    test = load_split(data_dir / "test.npz")
    if test and len(test[0]):
        with torch.no_grad():
            logits = model(torch.from_numpy(test[0]).to(device))
            pred = (torch.sigmoid(logits) >= 0.5).cpu().numpy().astype(int)
        out["test"] = metrics(test[1], pred)

    # Horizon eval on original (non-aug) clips only
    meta = json.loads((seq_dir / "index.json").read_text(encoding="utf-8"))
    originals = [m for m in meta if not m.get("augmented")]
    fps = float(cfg["intent"]["fps"])
    window_s = float(cfg["intent"]["default_window_s"])
    out["horizons_s"] = {}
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
                kpts, info.get("frame_ids", []), int(m["event_frame"]), float(h), window_s, fps
            )
            if feat is None:
                continue
            with torch.no_grad():
                prob = float(torch.sigmoid(model(torch.from_numpy(feat[None, ...]).to(device))).item())
            ys.append(int(m["label"]))
            ps.append(1 if prob >= 0.5 else 0)
        out["horizons_s"][str(h)] = {**metrics(np.array(ys), np.array(ps)), "n": len(ys)} if ys else {"n": 0}
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(TRAIN_SCRIPTS.keys()),
        help="Comma-separated model names",
    )
    args = parser.parse_args()
    names = [m.strip() for m in args.models.split(",") if m.strip()]

    cfg = load_config()
    model_dir = resolve(cfg["paths"]["intent_models"])
    out_dir = resolve(cfg["paths"]["intent_outputs"]) / "model_compare"
    ensure_dirs(out_dir)

    results = []
    for name in names:
        if name not in TRAIN_SCRIPTS:
            print(f"[skip] unknown model: {name}")
            continue
        if not args.skip_train:
            script = TRAIN_SCRIPTS[name]
            print(f"\n>>> Training {name} ({script})")
            subprocess.check_call([PY, str(ROOT / "scripts" / script)], cwd=str(ROOT))
        ckpt = model_dir / CKPTS[name]
        if not ckpt.exists():
            print(f"[skip] missing checkpoint {ckpt}")
            continue
        print(f"\n>>> Evaluating {name}")
        results.append(eval_model(name, ckpt, cfg))

    (out_dir / "comparison.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Markdown table
    lines = [
        "# Model comparison",
        "",
        "| Model | Test Acc | Test F1 | Acc@2s | F1@2s | Acc@3s | F1@3s |",
        "|-------|----------|---------|--------|-------|--------|-------|",
    ]
    for r in results:
        t = r.get("test", {})
        h2 = r.get("horizons_s", {}).get("2.0", {})
        h3 = r.get("horizons_s", {}).get("3.0", {})
        lines.append(
            f"| {r['model']} | "
            f"{t.get('accuracy', float('nan')):.3f} | {t.get('f1', float('nan')):.3f} | "
            f"{h2.get('accuracy', float('nan')):.3f} | {h2.get('f1', float('nan')):.3f} | "
            f"{h3.get('accuracy', float('nan')):.3f} | {h3.get('f1', float('nan')):.3f} |"
        )
    md = "\n".join(lines) + "\n"
    (out_dir / "comparison.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"Wrote {out_dir / 'comparison.json'}")
    print(f"Wrote {out_dir / 'comparison.md'}")


if __name__ == "__main__":
    main()
