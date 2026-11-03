"""
Review and edit intent/annotations/labels.csv without re-running auto-annotate.

Shows each clip's CSV row, builds a contact sheet (start / mid / event frames),
and lets you flip labels or fix frame ranges interactively.

Usage:
    python scripts/01b_review_labels.py              # walk all clips
    python scripts/01b_review_labels.py --list     # table only
    python scripts/01b_review_labels.py --clip auto_cross_048 --open
    python scripts/01b_review_labels.py --sheets   # build all contact sheets
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.annotations import HEADER, load_rows, save_rows, validate
from utils.common import load_config, resolve


def open_path(path: Path) -> None:
    """Open file or folder with OS default app."""
    path = path.resolve()
    if not path.exists():
        print(f"  (missing) {path}")
        return
    if sys.platform == "win32":
        os.startfile(str(path))  # noqa: S606
    elif sys.platform == "darwin":
        os.system(f'open "{path}"')
    else:
        os.system(f'xdg-open "{path}"')


def clip_paths(cfg, clip_id: str) -> dict[str, Path]:
    root = resolve(cfg["paths"]["intent_root"])
    return {
        "det": root / "detections" / clip_id,
        "pose": root / "outputs" / "pose" / clip_id,
        "review": root / "outputs" / "review",
        "raw": resolve(cfg["paths"]["raw_frames"]),
    }


def pick_frame_png(folder: Path, frame_id: int, suffix: str) -> Path | None:
    if not folder.exists():
        return None
    exact = folder / f"frame_{frame_id:06d}_{suffix}.png"
    if exact.exists():
        return exact
    matches = sorted(folder.glob(f"frame_{frame_id:06d}*"))
    return matches[0] if matches else None


def load_panel(path: Path | None, title: str, w: int = 320) -> np.ndarray:
    h = 200
    blank = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.putText(blank, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)
    if path is None or not path.exists():
        cv2.putText(blank, "no image", (8, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 255), 1)
        return blank
    img = cv2.imread(str(path))
    if img is None:
        return blank
    scale = w / max(img.shape[1], 1)
    nh = max(1, int(img.shape[0] * scale))
    img = cv2.resize(img, (w, nh))
    if nh < h:
        pad = np.zeros((h - nh, w, 3), dtype=np.uint8)
        img = np.vstack([img, pad])
    else:
        img = img[:h]
    cv2.putText(img, title, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    return img


def build_contact_sheet(row: dict, cfg, out_dir: Path) -> Path | None:
    clip_id = row["clip_id"]
    start = int(row["start_frame"])
    event = int(row["event_frame"])
    mid = start + (event - start) // 2
    paths = clip_paths(cfg, clip_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    panels = []
    for fid, tag in ((start, "start"), (mid, "mid"), (event, "event")):
        pose = pick_frame_png(paths["pose"], fid, "pose")
        det = pick_frame_png(paths["det"], fid, "det")
        panels.append(load_panel(det, f"{tag} det f={fid}"))
        panels.append(load_panel(pose, f"{tag} pose f={fid}"))

    if all(p.mean() < 1 for p in panels):
        return None

    sheet = np.hstack(panels)
    tag = "CROSS" if int(row["label"]) == 1 else "STAY"
    cv2.rectangle(sheet, (0, 0), (sheet.shape[1], 28), (40, 40, 40), -1)
    cv2.putText(
        sheet,
        f"{clip_id}  {tag}  frames {start}-{event}  |  {row.get('notes', '')[:80]}",
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0) if int(row["label"]) == 1 else (255, 200, 0),
        1,
        cv2.LINE_AA,
    )
    out = out_dir / f"{clip_id}_review.jpg"
    cv2.imwrite(str(out), sheet)
    return out


def print_row(i: int, n: int, row: dict) -> None:
    lab = "cross" if int(row["label"]) == 1 else "stay"
    print(
        f"\n[{i + 1}/{n}] {row['clip_id']}  label={row['label']} ({lab})  "
        f"frames {row['start_frame']}-{row['event_frame']}"
    )
    print(f"  notes: {row.get('notes', '')}")


def print_table(rows: list[dict]) -> None:
    print(f"{'clip_id':<18} {'label':>5} {'start':>6} {'event':>6}  notes")
    print("-" * 72)
    for r in rows:
        print(
            f"{r['clip_id']:<18} {r['label']:>5} {r['start_frame']:>6} "
            f"{r['event_frame']:>6}  {str(r.get('notes', ''))[:40]}"
        )
    n0 = sum(1 for r in rows if int(r["label"]) == 0)
    n1 = len(rows) - n0
    print(f"\nTotal: {len(rows)}  stay={n0}  cross={n1}")


def read_key(prompt: str = "  > ") -> str:
    """Read one line; works better than input() in some PowerShell / Cursor terminals."""
    sys.stdout.write(prompt)
    sys.stdout.flush()
    line = sys.stdin.readline()
    if line == "":
        # EOF / closed stdin
        return "q"
    return line.replace("\r", "").replace("\n", "").strip().lower()


def prompt_edit(row: dict) -> tuple[dict, str]:
    """
    Interactive edit. Returns (row, action) where action is keep|flip|delete|quit|save|open.
    Empty Enter or 'n' = next clip.
    """
    print(
        "\n  Keys:  Enter or n = NEXT   f = flip   s = start   e = event"
        "\n         t = notes   d = delete   o = open sheet   q = quit"
    )
    choice = read_key("  > ")

    # Next clip (Enter often fails as input() in Cursor terminal — also accept n / .)
    if choice in ("", "n", "next", ".", " ", "keep"):
        print("  → next")
        return row, "keep"
    if choice in ("q", "quit"):
        return row, "quit"
    if choice in ("d", "delete"):
        confirm = read_key(f"  Delete {row['clip_id']}? [y/N] ")
        return row, "delete" if confirm == "y" else "keep"
    if choice in ("f", "flip"):
        row = dict(row)
        row["label"] = "0" if int(row["label"]) == 1 else "1"
        row["notes"] = f"manual:flipped; {row.get('notes', '')}"
        print(f"  -> label now {row['label']}")
        return row, "save"
    if choice in ("s", "start"):
        val = read_key(f"  start_frame [{row['start_frame']}] (integer, Enter keeps it): ")
        if not val:
            return row, "retry"
        if not val.isdigit():
            print(f"  start_frame must be an integer, not '{val}'")
            return row, "retry"
        row = dict(row)
        row["start_frame"] = val
        row["notes"] = f"manual:start; {row.get('notes', '')}"
        return row, "save"
    if choice in ("e", "event"):
        val = read_key(f"  event_frame [{row['event_frame']}] (integer, Enter keeps it): ")
        if not val:
            return row, "retry"
        if not val.isdigit():
            print(f"  event_frame must be an integer, not '{val}'")
            return row, "retry"
        row = dict(row)
        row["event_frame"] = val
        row["end_frame"] = val
        row["notes"] = f"manual:event; {row.get('notes', '')}"
        return row, "save"
    if choice in ("t", "notes", "text"):
        val = read_key(f"  notes [{row.get('notes', '')}]: ")
        if val:
            row = dict(row)
            row["notes"] = val
        return row, "save"
    if choice in ("o", "open"):
        return row, "open"
    print(f"  (unknown '{choice}' — type n or press Enter for next)")
    return row, "retry"


def main() -> None:
    parser = argparse.ArgumentParser(description="Review / edit labels.csv")
    parser.add_argument("--list", action="store_true", help="Print table and exit")
    parser.add_argument("--clip", type=str, help="Review one clip id")
    parser.add_argument("--open", action="store_true", help="Open contact sheet (with --clip)")
    parser.add_argument("--sheets", action="store_true", help="Build all contact sheets")
    parser.add_argument("--from", dest="from_idx", type=int, default=0, help="Start index in interactive mode")
    args = parser.parse_args()

    cfg = load_config()
    csv_path = resolve(cfg["paths"]["intent_annotations"])
    rows = load_rows(csv_path)
    if not rows:
        raise SystemExit(f"No rows in {csv_path}. Run 01_auto_annotate.py first.")

    review_dir = resolve(cfg["paths"]["intent_outputs"]) / "review"

    if args.list:
        print_table(rows)
        return

    if args.sheets:
        n = 0
        for r in rows:
            p = build_contact_sheet(r, cfg, review_dir)
            if p:
                n += 1
        print(f"Built {n} contact sheets -> {review_dir}")
        return

    if args.clip:
        matches = [r for r in rows if r["clip_id"] == args.clip]
        if not matches:
            raise SystemExit(f"Unknown clip: {args.clip}")
        row = matches[0]
        print_row(0, 1, row)
        sheet = build_contact_sheet(row, cfg, review_dir)
        if sheet:
            print(f"  sheet: {sheet}")
            if args.open:
                open_path(sheet)
        paths = clip_paths(cfg, args.clip)
        print(f"  det:  {paths['det']}")
        print(f"  pose: {paths['pose']}")
        if args.open and paths["pose"].exists():
            open_path(paths["pose"])
        return

    # Interactive walkthrough
    print(f"Reviewing {csv_path} ({len(rows)} clips)")
    print("Contact sheets -> intent/outputs/review/<clip_id>_review.jpg")
    print("After editing, re-run: python scripts/run_all.py --skip_annotate\n")

    changed = False
    i = max(0, args.from_idx)
    while i < len(rows):
        row = rows[i]
        print_row(i, len(rows), row)
        try:
            sheet = build_contact_sheet(row, cfg, review_dir)
        except (TypeError, ValueError) as exc:
            print(f"  sheet skipped: {exc}")
            sheet = None
        if sheet:
            print(f"  sheet: {sheet}")

        while True:
            row, action = prompt_edit(row)
            if action == "retry":
                continue
            if action == "open":
                if sheet:
                    open_path(sheet)
                    print(f"  opened {sheet.name}")
                continue
            break

        if action == "quit":
            break
        if action == "delete":
            rows.pop(i)
            changed = True
            save_rows(csv_path, rows)
            print("  deleted + saved")
            continue
        if action == "save":
            rows[i] = row
            changed = True
            save_rows(csv_path, rows)
            errs = validate(rows)
            if errs:
                print("  WARNING:", errs[0])
            else:
                print("  saved")
            # stay on same clip after edit so you can check again, then n/Enter
            continue
        i += 1

    if changed:
        errs = validate(rows)
        if errs:
            print("\nValidation warnings:")
            for e in errs:
                print(" ", e)
        else:
            print(f"\nSaved {len(rows)} rows -> {csv_path}")
            print("Backup: labels.csv.bak")
        print("\nRe-run pipeline without overwriting labels:")
        print("  python scripts/run_all.py --skip_annotate")
    else:
        print("\nNo changes.")


if __name__ == "__main__":
    main()
