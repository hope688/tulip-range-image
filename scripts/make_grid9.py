# -*- coding: utf-8 -*-
"""make_grid9.py — D 组（grid9）输入构造：9 条线，吸附到协议网格行

来源：2026-12-01 云端 ~/TULIP/make_grid9.py（产出 rimg16/grid9 的正是此文件）。
用途：E6 的稀疏对照 —— 9 条 VLP-16 视内线束逐条吸附到最近的网格槽位，
      与 E3b（同一条重投影管线、真实仰角）配对，构成"只差角度"的对照。

注意：本脚本与 make_beam_input.py（E3b 输入构造）使用**同一套最近线束重投影逻辑**，
      差异仅在 beam 仰角（网格 vs 真实）与容差（0.85° vs 1.0°）。

用法：
    python make_grid9.py --bin_dir data/kitti08 --out rimg16/grid9 --limit 200
"""
import argparse
import glob
import os

import numpy as np

ELEV_MIN, ELEV_MAX, ROWS = -24.8, 2.0, 64
RES = (ELEV_MAX - ELEV_MIN) / (ROWS - 1)
COLS, MAX_RANGE, SLOTS = 1024, 80.0, 16


def load_bin(p):
    return np.fromfile(p, dtype=np.float32).reshape(-1, 4)


def elev_azim_range(pts):
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    r = np.sqrt(x * x + y * y + z * z)
    elev = np.degrees(np.arctan2(z, np.sqrt(x * x + y * y)))
    azim = np.degrees(np.arctan2(x, y))
    return elev, azim, r


def beams_grid9():
    """9 条 VLP-16 视内线束各吸附到最近的网格槽位（槽位 6,7,8,9,10,12,13,14,15）"""
    grid = np.array([ELEV_MIN + 4 * i * RES for i in range(SLOTS)])
    vlp = np.array([-15.0 + 2.0 * i for i in range(16)])
    inview = vlp[(vlp >= ELEV_MIN) & (vlp <= ELEV_MAX)]
    slots = sorted({int(np.abs(grid - v).argmin()) for v in inview})
    return slots, grid[slots]


def project(pts, slots, beams):
    elev, azim, rng = elev_azim_range(pts)
    d = np.abs(elev[:, None] - beams[None, :])
    k = d.argmin(1)
    md = d[np.arange(len(elev)), k]
    gap = np.diff(np.sort(beams))
    tol = float(gap.min()) / 2.0 if len(gap) else 1.0
    keep = md <= tol
    k, azim, rng = k[keep], azim[keep], rng[keep]
    az_res = 360.0 / COLS
    col = np.mod((-np.trunc((azim - 90.0) / az_res)).astype(np.int64) + COLS // 2, COLS)
    rng = np.where(rng <= MAX_RANGE, rng, 0.0).astype(np.float32)
    sub = np.zeros((len(beams), COLS), np.float32)
    sub[k, col] = rng
    img = np.zeros((SLOTS, COLS), np.float32)
    for j, s in enumerate(slots):
        img[s] = sub[j]
    return img


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    slots, beams = beams_grid9()
    print("槽位:", slots)
    print("仰角:", np.round(beams, 2).tolist())

    files = sorted(glob.glob(os.path.join(a.bin_dir, "*.bin")))
    if a.limit:
        files = files[: a.limit]
    os.makedirs(a.out, exist_ok=True)
    for i, f in enumerate(files):
        np.save(os.path.join(a.out, f"{i:06d}.npy"), project(load_bin(f), slots, beams))
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(files)}", flush=True)
    print("完成 ->", a.out)
