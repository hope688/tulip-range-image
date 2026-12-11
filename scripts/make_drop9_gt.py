# -*- coding: utf-8 -*-
"""make_drop9_gt.py — E6 §二b: GT-slice drop9 (same pipeline as A)

Slices the 64-row GT range image at rows 0, 4, ..., 60 (the protocol input)
and zeroes slots 0,1,3,4,6,7,8. This is the GT-slice counterpart of drop9:
same construction family as A, only seven rows removed.

Usage:
    python make_drop9_gt.py --gt_dir rimg/08 --out rimg16/drop9_gt --limit 200

--out is REQUIRED (no default). Its former default was rimg16/drop9_gt, the
sequence-08 directory: a caller that forgot --out silently overwrote the
sequence-08 input while building sequence 00 (2026-12-02, see E13 §六).
"""
import argparse
import glob
import os

import numpy as np

DROP = [0, 1, 3, 4, 6, 7, 8]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt_dir", default="rimg/08", help="64x1024 GT range images")
    ap.add_argument("--out", required=True,
                    help="输出目录，必须显式给出（不要再默认到序列 08 的 rimg16/drop9_gt）")
    ap.add_argument("--limit", type=int, default=200)
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.gt_dir, "*.npy")))[: a.limit]
    os.makedirs(a.out, exist_ok=True)
    for i, f in enumerate(files):
        gt = np.load(f)
        if gt.ndim == 3:
            gt = gt[..., 0]
        if gt.shape[0] != 64:
            raise ValueError(f"{f}: expected 64 rows, got {gt.shape}")
        lr = gt[0::4][:16].copy()          # protocol rows 0,4,...,60 -> slots 0..15
        lr[DROP] = 0.0                      # same slots as drop9
        np.save(os.path.join(a.out, f"{i:06d}.npy"), lr)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(files)}", flush=True)
    print(f"完成 -> {a.out}  {len(files)} 帧  缺行槽位 {DROP}")


if __name__ == "__main__":
    main()
