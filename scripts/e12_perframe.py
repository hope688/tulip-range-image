# -*- coding: utf-8 -*-
"""e12_perframe.py — 逐帧计算 IoU / CD / MAE，供多种子与置信区间统计

为什么需要它：metrics.py 只输出 200 帧的平均值，无法回答
"这个均值是不是挑了好看的帧"、"换一批帧结论是否成立"。
本脚本把每一帧的指标落盘，再由 e12_aggregate.py 做子集与 bootstrap 统计。

在云端运行（依赖 ~/tools/metrics.py 与 points2range.py）：

    cd ~/tools
    python e12_perframe.py --out ~/TULIP/results/e12_perframe.csv \
        --groups A:~/TULIP/pred/A grid9:~/TULIP/pred/D E3b:~/TULIP/pred/E3b \
                 warp:~/TULIP/pred/base_warp \
        --gt ~/TULIP/rimg/08 --limit 200

输出列：group, frame, iou, cd, mae
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metrics as M  # noqa: E402  云端 ~/tools/metrics.py


def per_frame(pred_dir, gt_dir, limit, max_range=80.0, backfill=False):
    preds = sorted(glob.glob(os.path.join(os.path.expanduser(pred_dir), "*.npy")))
    gts = sorted(glob.glob(os.path.join(os.path.expanduser(gt_dir), "*.npy")))
    n = min(len(preds), len(gts))
    if limit:
        n = min(n, limit)
    if n == 0:
        raise SystemExit(f"没有 .npy：{pred_dir} / {gt_dir}")

    rows = []
    for i in range(n):
        p = np.load(preds[i]).astype(np.float32)
        g = np.load(gts[i]).astype(np.float32)
        if p.ndim == 3:
            p = p[..., 0]
        if g.ndim == 3:
            g = g[..., 0]
        low = None if not backfill else np.arange(0, p.shape[0], 4)
        d = M.evaluate_pair(p, g, None, max_range, None, low)
        rows.append((i, d["iou"], d["cd"], d["mae"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", nargs="+", required=True,
                    help="name:pred_dir 形式，例如 A:~/TULIP/pred/A")
    ap.add_argument("--gt", default="~/TULIP/rimg/08")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--max_range", type=float, default=80.0)
    ap.add_argument("--backfill", action="store_true",
                    help="默认关闭（与论文 E2–E6 口径一致）")
    ap.add_argument("--out", default="e12_perframe.csv")
    a = ap.parse_args()

    out = os.path.expanduser(a.out)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write("group,frame,iou,cd,mae\n")
        for spec in a.groups:
            name, pred_dir = spec.split(":", 1)
            rows = per_frame(pred_dir, a.gt, a.limit, a.max_range, a.backfill)
            for i, iou, cd, mae in rows:
                f.write(f"{name},{i},{iou:.6f},{cd:.6f},{mae:.6f}\n")
            m = np.mean([r[1] for r in rows])
            print(f"{name:<10} 帧数={len(rows):>4}  IoU均值={m:.4f}", flush=True)
    print("完成 ->", out)


if __name__ == "__main__":
    main()
