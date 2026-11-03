"""
Phase 6 — Evaluate intent at 3s / 2s / 1s / 0.5s before crossing.

Usage:
    python scripts/08_evaluate_horizons.py
    python scripts/08_evaluate_horizons.py --model dense
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.common import ensure_dirs, load_config, resolve
from utils.intent_features import sequence_feature_matrix, temporal_deltas, window_length_frames
from utils.intent_metrics import metrics
from utils.intent_model import load_intent_model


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


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        default="lstm",
        help="Model name or checkpoint filename (lstm, dense, gru, cnn1d, transformer, bilstm, pretrained_resnet)",
    )
    args = parser.parse_args()

    cfg = load_config()
    seq_dir = resolve(cfg["paths"]["intent_sequences"])
    model_dir = resolve(cfg["paths"]["intent_models"])
    name = args.model.lower().replace("-", "_")
    if name.endswith(".pt"):
        model_path = model_dir / name if not Path(name).is_file() else Path(name)
        stem = model_path.stem
    else:
        model_path = model_dir / f"intent_{name}.pt"
        stem = f"intent_{name}"
    out_dir = resolve(cfg["paths"]["intent_outputs"]) / "eval"
    ensure_dirs(out_dir)

    if not model_path.exists():
        raise SystemExit(f"Missing {model_path}. Train first (scripts/07*.py).")

    model, _ = load_intent_model(model_path)
    meta = json.loads((seq_dir / "index.json").read_text())
    fps = float(cfg["intent"]["fps"])
    window_s = float(cfg["intent"]["default_window_s"])
    report = {"horizons_s": {}}

    for h in cfg["intent"]["eval_horizons_s"]:
        ys, ps = [], []
        for m in meta:
            kpts = np.load(seq_dir / f"{m['clip_id']}.npy")
            info = json.loads((seq_dir / f"{m['clip_id']}.json").read_text())
            feat = window_before_event(kpts, info["frame_ids"], int(m["event_frame"]), float(h), window_s, fps)
            if feat is None:
                continue
            with torch.no_grad():
                prob = float(torch.sigmoid(model(torch.from_numpy(feat[None, ...]))).item())
            ys.append(int(m["label"]))
            ps.append(1 if prob >= 0.5 else 0)
        report["horizons_s"][str(h)] = {**metrics(np.array(ys), np.array(ps)), "n": len(ys)} if ys else {"n": 0}

    test_path = resolve(cfg["paths"]["intent_dataset"]) / "test.npz"
    if test_path.exists():
        d = np.load(test_path, allow_pickle=True)
        with torch.no_grad():
            pred = (torch.sigmoid(model(torch.from_numpy(d["X"].astype(np.float32)))) >= 0.5).numpy().astype(int)
        report["test_split"] = metrics(d["y"], pred)

    report["model"] = stem
    tag = name if not name.endswith(".pt") else Path(stem).name.replace("intent_", "")
    out_named = out_dir / f"horizon_metrics_{tag}.json"
    out_named.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if tag == "lstm":
        (out_dir / "horizon_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved -> {out_named}")


if __name__ == "__main__":
    main()
