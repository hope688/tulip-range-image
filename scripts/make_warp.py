# -*- coding: utf-8 -*-
"""make_warp.py — E8 角度感知重采样：真实线束 → 最近网格槽位

来源：2026-12-01 云端 ~/TULIP/make_warp.py（产出 rimg16/warp，得到 0.0019 → 0.0649 的那次）。
用途：不改模型、不重训，仅把 9 条真实线束按仰角搬到最近的网格槽位。

用法：
    python make_warp.py --src rimg16/vlp16 --out rimg16/warp --limit 200

--out 必须显式给出：它的默认值曾是序列 08 的 rimg16/warp，忘了传就会静默覆盖
论文序列的输入（2026-12-02 的跨序列覆盖事故，见 E13 §六）。
"""
import argparse
import glob
import os

import numpy as np

ELEV_MIN, ELEV_MAX, ROWS, SLOTS = -24.8, 2.0, 64, 16
RES = (ELEV_MAX - ELEV_MIN) / (ROWS - 1)
BEAMS = np.array([-15.0 + 2.0 * i for i in range(16)])
GRID_ANG = np.array([ELEV_MIN + 4 * s * RES for s in range(SLOTS)])


def build_map(tol=0.9):
    """返回 [(源行, 目标槽位, 角度误差)]；冲突保留误差最小者"""
    cand = []
    for i, a in enumerate(BEAMS):
        s = int(np.argmin(np.abs(GRID_ANG - a)))
        d = float(abs(GRID_ANG[s] - a))
        if d <= tol:
            cand.append((i, s, d))
    cand.sort(key=lambda t: t[2])
    used, out = set(), []
    for i, s, d in cand:
        if s in used:
            continue
        used.add(s)
        out.append((i, s, d))
    return sorted(out, key=lambda t: t[1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="rimg16/vlp16")
    ap.add_argument("--out", required=True,
                    help="输出目录，必须显式给出（默认值曾是序列 08 的 rimg16/warp）")
    ap.add_argument("--limit", type=int, default=200)
    a = ap.parse_args()

    mp = build_map()
    print("源行 -> 槽位   真实仰角 -> 网格仰角   误差")
    for i, s, d in mp:
        print(f"  {i:2d} -> {s:2d}     {BEAMS[i]:+6.2f} -> {GRID_ANG[s]:+6.2f}   {d:.2f}")
    print(f"保留 {len(mp)} 条，丢弃 {16 - len(mp)} 条（视场外）")

    files = sorted(glob.glob(os.path.join(a.src, "*.npy")))[: a.limit]
    os.makedirs(a.out, exist_ok=True)
    for k, f in enumerate(files):
        img = np.load(f)
        out = np.zeros((SLOTS, img.shape[1]), np.float32)
        for i, s, _ in mp:
            out[s] = img[i]
        np.save(os.path.join(a.out, f"{k:06d}.npy"), out)
    print(f"完成 -> {a.out}  {len(files)} 帧")
