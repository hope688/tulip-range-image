# -*- coding: utf-8 -*-
"""make_drop9.py — E6c 随机缺行对照：16 行输入随机置零 7 行

来源：2026-12-01 云端 ~/TULIP/make_drop9.py（产出 rimg16/drop9，缺行槽位 0,1,3,4,6,7,8）。
用途：与 grid9（结构化缺行）对照，证明"缺哪几行"无关、只有"缺几行"有关。

用法：
    python make_drop9.py --src rimg16/uniform --out rimg16/drop9 --limit 200
"""
import argparse
import glob
import os

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="rimg16/uniform")
    ap.add_argument("--out", default="rimg16/drop9")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ndrop", type=int, default=7)
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    drop = np.sort(rng.choice(16, a.ndrop, replace=False))
    print("缺行槽位:", drop.tolist())
    print("保留槽位:", [i for i in range(16) if i not in drop])

    files = sorted(glob.glob(os.path.join(a.src, "*.npy")))[: a.limit]
    os.makedirs(a.out, exist_ok=True)
    for i, f in enumerate(files):
        img = np.load(f).copy()
        img[drop] = 0.0
        np.save(os.path.join(a.out, f"{i:06d}.npy"), img)
    print(f"完成 -> {a.out}  {len(files)} 帧")


if __name__ == "__main__":
    main()
