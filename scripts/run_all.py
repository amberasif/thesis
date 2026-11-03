"""
Run full proposal pipeline (Phases 1-10).

  01 annotate → 02 detect persons (bbox PNGs) → 03 skeleton on boxes
  → 04 augment → 05 build dataset → … train / eval / baselines / realtime

Usage:
    python scripts/run_all.py
    python scripts/run_all.py --skip_annotate   # keep manual labels.csv
    python scripts/run_all.py --skip_train
    python scripts/run_all.py --no_viz
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(script: str, extra: list[str] | None = None) -> None:
    cmd = [PY, str(ROOT / "scripts" / script)] + (extra or [])
    print("\n>>>", " ".join(cmd))
    subprocess.check_call(cmd, cwd=str(ROOT))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument(
        "--skip_annotate",
        action="store_true",
        help="Skip 01_auto_annotate (keep manual labels.csv)",
    )
    parser.add_argument("--no_viz", action="store_true", help="Skip detection/pose PNG dumps")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="After LSTM, train/eval all models (Dense, GRU, CNN, Transformer, BiLSTM, pretrained ResNet)",
    )
    args = parser.parse_args()
    viz = ["--no_viz"] if args.no_viz else []

    if not args.skip_annotate:
        run("01_auto_annotate.py")
    else:
        print("\n>>> Skipping 01_auto_annotate.py (using existing labels.csv)")
    run("02_detect_persons.py", viz)
    run("03_extract_skeleton.py", viz)
    run("04_augment.py")
    run("05_build_dataset.py")
    run("06_feature_analysis.py")
    if not args.skip_train:
        run("07_train_lstm.py")
    run("08_evaluate_horizons.py")
    run("09_baselines.py")
    run("10_realtime_benchmark.py")
    if args.compare:
        run("11_compare_models.py")
    print("\nDone. See intent/detections/ (boxes), intent/outputs/pose/ (skeletons).")
    if args.compare:
        print("Model comparison -> intent/outputs/model_compare/")


if __name__ == "__main__":
    main()
