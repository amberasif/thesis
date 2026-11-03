"""
Repeated group k-fold CV for 2D vs 3D skeletal features (mean ± std).

Groups = source clip IDs (augmented copies never leak into the test fold).
Test fold uses original clips only; train uses originals + their augmentations.

Usage:
    python scripts/13_cv_2d_vs_3d.py
    python scripts/13_cv_2d_vs_3d.py --k 5 --repeats 3 --models lstm,dense,cnn1d,gru
    python scripts/13_cv_2d_vs_3d.py --loco   # leave-one-clip-out (slow)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.common import ensure_dirs, load_config, resolve
from utils.cv_train import train_from_arrays
from utils.intent_features import (
    sequence_feature_matrix,
    sequence_feature_matrix_3d,
    temporal_deltas,
    window_length_frames,
)
from utils.intent_metrics import metrics
from utils.intent_model import build_model
from utils.paired_tests import align_fold_metric, paired_bootstrap_ci, wilcoxon_signed_rank

import torch


def take_last_t(arr, t):
    if arr.shape[0] <= t:
        pad = np.repeat(arr[:1], t - arr.shape[0], axis=0)
        return np.concatenate([pad, arr], axis=0)
    return arr[-t:]


def source_id(m: dict) -> str:
    if m.get("augmented") and m.get("source_clip"):
        return str(m["source_clip"])
    return str(m["clip_id"])


def load_records(seq_dir: Path, pose: str, t_len: int) -> list[dict]:
    index = json.loads((seq_dir / "index.json").read_text(encoding="utf-8"))
    feat_fn = sequence_feature_matrix_3d if pose == "3d" else sequence_feature_matrix
    records = []
    for m in index:
        path = seq_dir / f"{m['clip_id']}.npy"
        if not path.exists():
            continue
        kpts = take_last_t(np.load(path), t_len)
        feat = temporal_deltas(feat_fn(kpts)).astype(np.float32)
        records.append(
            {
                "id": m["clip_id"],
                "src": source_id(m),
                "y": int(m["label"]),
                "X": feat,
                "aug": bool(m.get("augmented")),
                "event_frame": int(m.get("event_frame", 0)),
                "frame_ids": m.get("frame_ids"),  # may be missing on augs
            }
        )
    return records


def window_before_event(kpts, frame_ids, event_frame, horizon_s, window_s, fps, pose: str):
    if not frame_ids:
        return None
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


def eval_horizon_on_clips(
    model,
    test_src: set[str],
    seq_dir: Path,
    cfg: dict,
    pose: str,
    horizons: list[float],
) -> dict[str, dict]:
    """Horizon metrics on original clips whose source id is in test_src."""
    meta = json.loads((seq_dir / "index.json").read_text(encoding="utf-8"))
    fps = float(cfg["intent"]["fps"])
    window_s = float(cfg["intent"]["default_window_s"])
    device = next(model.parameters()).device
    out = {}
    for h in horizons:
        ys, ps = [], []
        for m in meta:
            if m.get("augmented"):
                continue
            sid = source_id(m)
            if sid not in test_src:
                continue
            npy = seq_dir / f"{m['clip_id']}.npy"
            jpath = seq_dir / f"{m['clip_id']}.json"
            if not npy.exists() or not jpath.exists():
                continue
            info = json.loads(jpath.read_text(encoding="utf-8"))
            feat = window_before_event(
                np.load(npy),
                info.get("frame_ids", []),
                int(m["event_frame"]),
                float(h),
                window_s,
                fps,
                pose,
            )
            if feat is None:
                continue
            with torch.no_grad():
                prob = float(torch.sigmoid(model(torch.from_numpy(feat[None, ...]).to(device))).item())
            ys.append(int(m["label"]))
            ps.append(1 if prob >= 0.5 else 0)
        out[str(h)] = {**metrics(np.array(ys), np.array(ps)), "n": len(ys)} if ys else {"n": 0}
    return out


def group_label_map(records: list[dict]) -> dict[str, int]:
    """Label of each source clip (from its original, non-aug row)."""
    labels = {}
    for r in records:
        if not r["aug"]:
            labels[r["src"]] = r["y"]
    # fallback if only augs exist
    for r in records:
        labels.setdefault(r["src"], r["y"])
    return labels


def stratified_group_folds(groups: list[str], labels: dict[str, int], k: int, rng: random.Random) -> list[list[str]]:
    """Split group IDs into k folds, roughly balanced by binary label."""
    by_class = defaultdict(list)
    for g in groups:
        by_class[labels[g]].append(g)
    for c in by_class:
        rng.shuffle(by_class[c])
    folds: list[list[str]] = [[] for _ in range(k)]
    # round-robin each class into folds
    for c, items in by_class.items():
        for i, g in enumerate(items):
            folds[i % k].append(g)
    for f in folds:
        rng.shuffle(f)
    return folds


def loco_folds(groups: list[str]) -> list[list[str]]:
    return [[g] for g in groups]


def mean_std(vals: list[float]) -> dict:
    a = np.array(vals, dtype=np.float64)
    if len(a) == 0:
        return {"mean": float("nan"), "std": float("nan"), "n": 0}
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "n": int(len(a))}


def fmt_ms(ms: dict) -> str:
    return f"{ms['mean']:.3f} +/- {ms['std']:.3f}"


def _append_metric(bucket: dict, key: str, val: float) -> None:
    if val == val:  # not nan
        bucket[key].append(float(val))


def run_cv_for_pose(
    *,
    pose: str,
    records: list[dict],
    seq_dir: Path,
    model_names: list[str],
    folds_plan: list[tuple[int, list[list[str]]]],
    cfg: dict,
    epochs: int,
    horizons: list[float],
) -> dict:
    """
    folds_plan: list of (repeat_idx, folds) where each folds is list of test-group lists.
    """
    label_of = group_label_map(records)
    metric_keys = [
        "acc", "f1", "precision", "recall", "pos_rate",
        "f1_2s", "prec_2s", "rec_2s", "pos_rate_2s",
        "f1_3s", "prec_3s", "rec_3s",
    ]
    results = {m: {k: [] for k in metric_keys} | {"folds": []} for m in model_names}

    for rep, folds in folds_plan:
        for fi, test_groups in enumerate(folds):
            test_src = set(test_groups)
            train_src = {g for g in label_of if g not in test_src}
            if not test_src or not train_src:
                continue

            train_groups = sorted(train_src)
            rng_val = random.Random(1000 * rep + fi)
            rng_val.shuffle(train_groups)
            n_val_g = max(1, int(0.15 * len(train_groups))) if len(train_groups) >= 5 else 0
            val_src = set(train_groups[:n_val_g]) if n_val_g else set()
            fit_src = train_src - val_src

            Xtr, ytr = [], []
            for r in records:
                if r["src"] not in fit_src:
                    continue
                Xtr.append(r["X"])
                ytr.append(r["y"])
            Xtr = np.stack(Xtr)
            ytr = np.array(ytr, dtype=np.int64)

            Xva, yva = None, None
            if val_src:
                Xva, yva = [], []
                for r in records:
                    if r["src"] in val_src and not r["aug"]:
                        Xva.append(r["X"])
                        yva.append(r["y"])
                if Xva:
                    Xva = np.stack(Xva)
                    yva = np.array(yva, dtype=np.int64)
                else:
                    Xva, yva = None, None

            Xte, yte = [], []
            for r in records:
                if r["src"] in test_src and not r["aug"]:
                    Xte.append(r["X"])
                    yte.append(r["y"])
            if not Xte:
                continue
            Xte = np.stack(Xte)
            yte = np.array(yte, dtype=np.int64)

            n_feat, T = int(Xtr.shape[-1]), int(Xtr.shape[1])
            hidden = int(cfg["intent"]["hidden"])

            for name in model_names:
                kw = {}
                if name == "pretrained_resnet":
                    kw["freeze_backbone"] = bool(cfg.get("models", {}).get("pretrained_freeze", True))
                model = build_model(name, n_feat, T=T, hidden=hidden, **kw)
                tm, fitted = train_from_arrays(
                    model, Xtr, ytr, Xte, yte, cfg=cfg, Xval=Xva, yval=yva, epochs=epochs, quiet=True
                )
                # clip-level positive rate from predictions
                with torch.no_grad():
                    device = next(fitted.parameters()).device
                    pred = (torch.sigmoid(fitted(torch.from_numpy(Xte).to(device))) >= 0.5).cpu().numpy().astype(int)
                pos_rate = float(pred.mean()) if len(pred) else float("nan")

                hz = eval_horizon_on_clips(fitted, test_src, seq_dir, cfg, pose, horizons)
                h2 = hz.get("2.0", {})
                h3 = hz.get("3.0", {})
                f2 = h2.get("f1", float("nan"))
                f3 = h3.get("f1", float("nan"))
                # reconstruct pos rate @2s from tp+fp / n
                n2 = int(h2.get("n", 0) or 0)
                pos2 = float((h2.get("tp", 0) + h2.get("fp", 0)) / n2) if n2 else float("nan")

                _append_metric(results[name], "acc", tm["accuracy"])
                _append_metric(results[name], "f1", tm["f1"])
                _append_metric(results[name], "precision", tm["precision"])
                _append_metric(results[name], "recall", tm["recall"])
                _append_metric(results[name], "pos_rate", pos_rate)
                _append_metric(results[name], "f1_2s", f2)
                _append_metric(results[name], "prec_2s", h2.get("precision", float("nan")))
                _append_metric(results[name], "rec_2s", h2.get("recall", float("nan")))
                _append_metric(results[name], "pos_rate_2s", pos2)
                _append_metric(results[name], "f1_3s", f3)
                _append_metric(results[name], "prec_3s", h3.get("precision", float("nan")))
                _append_metric(results[name], "rec_3s", h3.get("recall", float("nan")))

                results[name]["folds"].append(
                    {
                        "repeat": rep,
                        "fold": fi,
                        "n_test": tm["n"],
                        "accuracy": tm["accuracy"],
                        "f1": tm["f1"],
                        "precision": tm["precision"],
                        "recall": tm["recall"],
                        "pos_rate": pos_rate,
                        "f1_2s": f2,
                        "prec_2s": h2.get("precision", float("nan")),
                        "rec_2s": h2.get("recall", float("nan")),
                        "pos_rate_2s": pos2,
                        "f1_3s": f3,
                        "prec_3s": h3.get("precision", float("nan")),
                        "rec_3s": h3.get("recall", float("nan")),
                        "n_2s": n2,
                        "test_clips": sorted(test_src),
                    }
                )
                print(
                    f"[{pose}] {name} rep{rep} fold{fi}: "
                    f"acc={tm['accuracy']:.3f} f1={tm['f1']:.3f} "
                    f"f1@2s={f2 if f2 == f2 else float('nan'):.3f} "
                    f"prec@2s={h2.get('precision', float('nan')):.3f} "
                    f"rec@2s={h2.get('recall', float('nan')):.3f} "
                    f"pos@2s={pos2 if pos2 == pos2 else float('nan'):.3f}"
                )

    summary = {}
    for name in model_names:
        summary[name] = {
            "accuracy": mean_std(results[name]["acc"]),
            "f1": mean_std(results[name]["f1"]),
            "precision": mean_std(results[name]["precision"]),
            "recall": mean_std(results[name]["recall"]),
            "pos_rate": mean_std(results[name]["pos_rate"]),
            "f1_2s": mean_std(results[name]["f1_2s"]),
            "prec_2s": mean_std(results[name]["prec_2s"]),
            "rec_2s": mean_std(results[name]["rec_2s"]),
            "pos_rate_2s": mean_std(results[name]["pos_rate_2s"]),
            "f1_3s": mean_std(results[name]["f1_3s"]),
            "prec_3s": mean_std(results[name]["prec_3s"]),
            "rec_3s": mean_std(results[name]["rec_3s"]),
            "folds": results[name]["folds"],
        }
    return summary


DEFAULT_MODELS = "lstm,dense,gru,cnn1d,transformer,bilstm,pretrained_resnet"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default=DEFAULT_MODELS)
    parser.add_argument("--k", type=int, default=None, help="Folds (default from config or 5)")
    parser.add_argument("--repeats", type=int, default=None, help="Repeat count (default 3)")
    parser.add_argument("--epochs", type=int, default=None, help="Epochs per fold (default 25)")
    parser.add_argument("--loco", action="store_true", help="Leave-one-clip-out (slow)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config()
    cv_cfg = cfg.get("cv", {})
    k = int(args.k if args.k is not None else cv_cfg.get("k", 5))
    repeats = int(args.repeats if args.repeats is not None else cv_cfg.get("repeats", 3))
    epochs = int(args.epochs if args.epochs is not None else cv_cfg.get("epochs", 25))
    names = [m.strip() for m in args.models.split(",") if m.strip()]
    horizons = [2.0, 3.0]

    t_len = window_length_frames(cfg["intent"]["default_window_s"], cfg["intent"]["fps"])
    seq_2d = resolve(cfg["paths"]["intent_sequences"])
    seq_3d = resolve(cfg["paths"].get("intent_sequences_3d", "intent/sequences_3d"))
    if not (seq_2d / "index.json").exists():
        raise SystemExit("Missing 2D sequences. Run 03 + 04 first.")
    if not (seq_3d / "index.json").exists():
        raise SystemExit("Missing 3D sequences. Run scripts/03b_lift_3d.py first.")

    rec_2d = load_records(seq_2d, "2d", t_len)
    rec_3d = load_records(seq_3d, "3d", t_len)
    labels = group_label_map(rec_2d)
    groups = sorted(labels.keys())
    print(f"Clips: {len(groups)}  (stay={sum(1 for g in groups if labels[g]==0)}, "
          f"cross={sum(1 for g in groups if labels[g]==1)})")
    print(f"CV: {'LOCO' if args.loco else f'{repeats}x{k}-fold'}  epochs={epochs}  models={names}")

    folds_plan: list[tuple[int, list[list[str]]]] = []
    if args.loco:
        folds_plan.append((0, loco_folds(groups)))
    else:
        for rep in range(repeats):
            rng = random.Random(args.seed + rep * 17)
            folds_plan.append((rep, stratified_group_folds(groups, labels, k, rng)))

    out_dir = resolve(cfg["paths"]["intent_outputs"]) / "cv_2d_3d"
    ensure_dirs(out_dir)

    report = {
        "protocol": "leave_one_clip_out" if args.loco else "repeated_stratified_group_kfold",
        "k": None if args.loco else k,
        "repeats": 1 if args.loco else repeats,
        "epochs": epochs,
        "n_clips": len(groups),
        "models": names,
        "2d": run_cv_for_pose(
            pose="2d", records=rec_2d, seq_dir=seq_2d, model_names=names,
            folds_plan=folds_plan, cfg=cfg, epochs=epochs, horizons=horizons,
        ),
        "3d": run_cv_for_pose(
            pose="3d", records=rec_3d, seq_dir=seq_3d, model_names=names,
            folds_plan=folds_plan, cfg=cfg, epochs=epochs, horizons=horizons,
        ),
        "paired_tests": {},
    }

    # Paired tests on F1@2s (and pos_rate@2s) per model
    for name in names:
        a, b = align_fold_metric(report["2d"][name]["folds"], report["3d"][name]["folds"], "f1_2s")
        pa, pb = align_fold_metric(report["2d"][name]["folds"], report["3d"][name]["folds"], "pos_rate_2s")
        report["paired_tests"][name] = {
            "f1_2s": {
                "wilcoxon": wilcoxon_signed_rank(a, b),
                "bootstrap": paired_bootstrap_ci(a, b, seed=args.seed),
            },
            "pos_rate_2s": {
                "wilcoxon": wilcoxon_signed_rank(pa, pb),
                "bootstrap": paired_bootstrap_ci(pa, pb, seed=args.seed + 1),
            },
        }

    (out_dir / "cv_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# 2D vs 3D - repeated group CV (mean +/- std)",
        "",
        f"Protocol: **{report['protocol']}**"
        + (f", k={k}, repeats={repeats}" if not args.loco else f", N={len(groups)} clips"),
        f"Epochs/fold: {epochs}. Groups = source clips; augs only in train.",
        "",
        "## Main metrics",
        "",
        "| Model | Pose | Acc | F1 | F1@2s | F1@3s |",
        "|-------|------|-----|----|-------|-------|",
    ]
    for name in names:
        for pose in ("2d", "3d"):
            s = report[pose][name]
            lines.append(
                f"| {name} | {pose.upper()} | "
                f"{fmt_ms(s['accuracy'])} | {fmt_ms(s['f1'])} | "
                f"{fmt_ms(s['f1_2s'])} | {fmt_ms(s['f1_3s'])} |"
            )

    lines.extend([
        "",
        "## Precision / recall / positive rate at 2 s (mean +/- std)",
        "",
        "| Model | Pose | Prec@2s | Rec@2s | PosRate@2s | Prec (clip) | Rec (clip) | PosRate (clip) |",
        "|-------|------|---------|--------|------------|-------------|------------|----------------|",
    ])
    for name in names:
        for pose in ("2d", "3d"):
            s = report[pose][name]
            lines.append(
                f"| {name} | {pose.upper()} | "
                f"{fmt_ms(s['prec_2s'])} | {fmt_ms(s['rec_2s'])} | {fmt_ms(s['pos_rate_2s'])} | "
                f"{fmt_ms(s['precision'])} | {fmt_ms(s['recall'])} | {fmt_ms(s['pos_rate'])} |"
            )

    lines.extend(["", "## Pairwise 3D - 2D (mean)", ""])
    lines.append("| Model | dF1 | dF1@2s | dF1@3s | dPosRate@2s | dRec@2s | dPrec@2s |")
    lines.append("|-------|-----|--------|--------|-------------|---------|----------|")
    for name in names:
        d_f1 = report["3d"][name]["f1"]["mean"] - report["2d"][name]["f1"]["mean"]
        d_2 = report["3d"][name]["f1_2s"]["mean"] - report["2d"][name]["f1_2s"]["mean"]
        d_3 = report["3d"][name]["f1_3s"]["mean"] - report["2d"][name]["f1_3s"]["mean"]
        d_pos = report["3d"][name]["pos_rate_2s"]["mean"] - report["2d"][name]["pos_rate_2s"]["mean"]
        d_rec = report["3d"][name]["rec_2s"]["mean"] - report["2d"][name]["rec_2s"]["mean"]
        d_pr = report["3d"][name]["prec_2s"]["mean"] - report["2d"][name]["prec_2s"]["mean"]
        lines.append(f"| {name} | {d_f1:+.3f} | {d_2:+.3f} | {d_3:+.3f} | {d_pos:+.3f} | {d_rec:+.3f} | {d_pr:+.3f} |")

    lines.extend([
        "",
        "## Paired tests on F1@2s (3D vs 2D, fold-aligned)",
        "",
        "Folds from repeated CV are not fully independent; p-values are descriptive, not confirmatory.",
        "",
        "| Model | mean dF1@2s | Wilcoxon p | Bootstrap 95% CI | Bootstrap p |",
        "|-------|-------------|------------|------------------|-------------|",
    ])
    for name in names:
        wt = report["paired_tests"][name]["f1_2s"]["wilcoxon"]
        bt = report["paired_tests"][name]["f1_2s"]["bootstrap"]
        lines.append(
            f"| {name} | {wt.get('mean_diff', float('nan')):+.3f} | "
            f"{wt.get('p_approx', float('nan')):.4f} | "
            f"[{bt.get('ci_low', float('nan')):+.3f}, {bt.get('ci_high', float('nan')):+.3f}] | "
            f"{bt.get('p_approx', float('nan')):.4f} |"
        )

    lines.extend([
        "",
        "## Paired tests on PosRate@2s (does 3D just predict cross more often?)",
        "",
        "| Model | mean dPosRate@2s | Wilcoxon p | Bootstrap 95% CI |",
        "|-------|------------------|------------|------------------|",
    ])
    for name in names:
        wt = report["paired_tests"][name]["pos_rate_2s"]["wilcoxon"]
        bt = report["paired_tests"][name]["pos_rate_2s"]["bootstrap"]
        lines.append(
            f"| {name} | {wt.get('mean_diff', float('nan')):+.3f} | "
            f"{wt.get('p_approx', float('nan')):.4f} | "
            f"[{bt.get('ci_low', float('nan')):+.3f}, {bt.get('ci_high', float('nan')):+.3f}] |"
        )

    md = "\n".join(lines) + "\n"
    (out_dir / "cv_results.md").write_text(md, encoding="utf-8")
    try:
        print("\n" + md)
    except UnicodeEncodeError:
        print("\n" + md.encode("ascii", errors="replace").decode("ascii"))
    print(f"Wrote {out_dir / 'cv_results.md'}")
    print(f"Wrote {out_dir / 'cv_results.json'}")


if __name__ == "__main__":
    main()
