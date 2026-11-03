"""Load / validate / save intent annotation CSV."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

HEADER = ["clip_id", "start_frame", "event_frame", "end_frame", "label", "notes"]


def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(
            line for line in f if line.strip() and not line.lstrip().startswith("#")
        )
        for row in reader:
            if not row.get("clip_id"):
                continue
            if str(row["clip_id"]).startswith("example_"):
                continue
            rows.append(row)
    return rows


def save_rows(path: Path, rows: list[dict], *, backup: bool = True) -> None:
    """Write labels.csv; optional .bak copy of previous file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if backup and path.exists():
        shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in HEADER})


def validate(rows: list[dict]) -> list[str]:
    errs = []
    for r in rows:
        try:
            s, e, lab = int(r["start_frame"]), int(r["event_frame"]), int(r["label"])
            end = int(r["end_frame"] or e)
        except (KeyError, ValueError) as ex:
            errs.append(f"{r.get('clip_id')}: bad fields ({ex})")
            continue
        if s > e:
            errs.append(f"{r['clip_id']}: start_frame > event_frame")
        if lab not in (0, 1):
            errs.append(f"{r['clip_id']}: label must be 0 or 1")
        if end < e:
            errs.append(f"{r['clip_id']}: end_frame < event_frame")
    return errs
