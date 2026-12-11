#!/usr/bin/env python3
"""Convert TULIP range images (npy, normalized to [0, 1]) to KITTI velodyne .bin.

The inverse projection mirrors tulip/util/evaluation.py::img_to_pcd_kitti
(ang_start_y = 24.8, ang_res_y = 26.8/(rows-1), ang_res_x = 360/cols,
horizon = 90 - (col + 1 - cols/2) * ang_res_x), with maximum_range matching
the dataset used for training/evaluation (80 m in this project, E1 §六).

Only 64-row images are accepted: the 16-row protocol input is a row-slice of
the 64-row grid, not a uniformly spaced 16-beam scan, so converting it with a
16-row formula would place every return at the wrong elevation.

Usage (on the cloud, one variant at a time):
    python3 range2bin.py --src ~/TULIP/pred/A --out $OUT/kitti_det/A/velodyne \
        --limit 200 --maximum_range 80
    python3 range2bin.py --src ~/TULIP/rimg/08 --out $OUT/kitti_det/GT/velodyne \
        --limit 200 --maximum_range 80 --gt

Checks: shapes, finite values, range in [0,1], and optionally agreement with
the official function (--verify-official, needs PYTHONPATH=$HOME/TULIP/tulip).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

COLS = 1024
ROWS = 64
ANG_START_Y = 24.8
ANG_SPAN_Y = 26.8


def img_to_points(img: np.ndarray, maximum_range: float) -> np.ndarray:
    """(64, 1024) normalized range image -> (N, 3) xyz in KITTI lidar frame."""
    img = np.asarray(img, dtype=np.float32)
    if img.ndim == 3:
        img = img.squeeze()
    if img.shape != (ROWS, COLS):
        raise ValueError(
            f"expected ({ROWS}, {COLS}) range image, got {img.shape}; "
            "16-row protocol inputs cannot be inverted without their grid offset"
        )
    if not np.isfinite(img).all():
        raise ValueError("range image contains NaN/Inf")

    rows = np.arange(ROWS, dtype=np.float32)[:, None]
    cols = np.arange(COLS, dtype=np.float32)[None, :]
    elev = np.deg2rad(rows * (ANG_SPAN_Y / (ROWS - 1)) - ANG_START_Y)
    azim = np.deg2rad(-(cols + 1 - COLS / 2) * (360.0 / COLS) + 90.0)
    r = img * maximum_range

    x = np.sin(azim) * np.cos(elev) * r
    y = np.cos(azim) * np.cos(elev) * r
    z = np.sin(elev) * r
    pts = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    keep = (r.reshape(-1) > 1e-6) & np.isfinite(pts).all(axis=1)
    return pts[keep].astype(np.float32)


def verify_against_official(img: np.ndarray, maximum_range: float) -> None:
    """Compare with tulip/util/evaluation.py::img_to_pcd_kitti when importable."""
    official = None
    for mod in ("tulip.util.evaluation", "util.evaluation"):
        try:
            official = __import__(mod, fromlist=["img_to_pcd_kitti"]).img_to_pcd_kitti
            break
        except Exception as exc:  # noqa: BLE001
            last = exc
    if official is None:
        print(f"[verify] skipped: official function not importable ({last})")
        return
    ref = np.asarray(official(np.asarray(img, dtype=np.float32), maximum_range))
    ours = img_to_points(img, maximum_range)
    # official returns all 64x1024 points, including r=0; compare only kept ones
    r = (np.asarray(img, dtype=np.float32) * maximum_range).reshape(-1)
    mask = r > 1e-6
    err = np.abs(ref[mask].reshape(-1, 3) - ours).max()
    print(f"[verify] max |ours - official| = {err:.3e} over {ours.shape[0]} points")
    if err > 1e-4:
        raise SystemExit("[verify] FAILED: projection differs from official code")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, type=Path, help="directory of *.npy range images")
    ap.add_argument("--out", required=True, type=Path, help="output velodyne/*.bin directory")
    ap.add_argument("--limit", type=int, default=0, help="max frames (0 = all)")
    ap.add_argument("--maximum_range", type=float, default=80.0)
    ap.add_argument("--verify-official", action="store_true")
    args = ap.parse_args()

    files = sorted(args.src.glob("*.npy"))
    if args.limit:
        files = files[: args.limit]
    if not files:
        print(f"no .npy files in {args.src}", file=sys.stderr)
        return 2

    args.out.mkdir(parents=True, exist_ok=True)
    total = 0
    for i, f in enumerate(files):
        img = np.load(f)
        if i == 0:
            print(f"[check] {f.name}: shape={img.shape}, dtype={img.dtype}, "
                  f"min={img.min():.4f}, max={img.max():.4f}")
            if args.verify_official:
                verify_against_official(img, args.maximum_range)
            if img.min() < -1e-6 or img.max() > 1.0 + 1e-6:
                print("[check] WARNING: values outside [0, 1]; expected normalized range",
                      file=sys.stderr)
        pts = img_to_points(img, args.maximum_range)
        xyzi = np.zeros((pts.shape[0], 4), dtype=np.float32)
        xyzi[:, :3] = pts
        xyzi.tofile(args.out / f"{f.stem}.bin")
        total += pts.shape[0]
    print(f"wrote {len(files)} .bin files to {args.out} ({total} points total)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
