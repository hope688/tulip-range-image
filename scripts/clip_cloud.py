#!/usr/bin/env python3
"""Clip KITTI velodyne .bin files to a Euclidean range (default 80 m).

The range-image variants are capped at 80 m (the training maximum), while the
raw KITTI cloud extends to about 120 m. Comparing detection on clouds with
different support is unfair, so the GT_RAW reference is clipped to the same
range before evaluation.

Usage (one file):
    python3 clip_cloud.py --src 000123.bin --out 000123.bin --max_range 80
Usage (a directory, optionally restricted to a frame list):
    python3 clip_cloud.py --src velodyne --out velodyne_clipped \
        --frames ../ImageSets/val.txt --max_range 80
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def clip_file(src: Path, dst: Path, max_range: float) -> int:
    pts = np.fromfile(src, dtype=np.float32)
    if pts.size % 4 != 0:
        raise ValueError(f"{src}: size {pts.size} is not a multiple of 4")
    pts = pts.reshape(-1, 4)
    keep = np.linalg.norm(pts[:, :3], axis=1) <= max_range
    dst.parent.mkdir(parents=True, exist_ok=True)
    pts[keep].astype(np.float32).tofile(dst)
    return int(keep.sum())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, type=Path, help=".bin file or directory")
    ap.add_argument("--out", required=True, type=Path, help=".bin file or directory")
    ap.add_argument("--frames", type=Path, help="optional frame list (stems without .bin)")
    ap.add_argument("--max_range", type=float, default=80.0)
    args = ap.parse_args()

    if args.src.is_file():
        n = clip_file(args.src, args.out, args.max_range)
        print(f"{args.src.name}: {n} points kept")
        return 0

    ids = [p.stem for p in sorted(args.src.glob("*.bin"))]
    if args.frames:
        ids = [line.strip() for line in args.frames.read_text().splitlines() if line.strip()]
    kept = 0
    for stem in ids:
        src = args.src / f"{stem}.bin"
        if not src.exists():
            print(f"skip {stem}: missing", file=sys.stderr)
            continue
        kept += clip_file(src, args.out / f"{stem}.bin", args.max_range)
    print(f"wrote {len(ids)} clipped files to {args.out} ({kept} points total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
