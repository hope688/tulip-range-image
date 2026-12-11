# -*- coding: utf-8 -*-
"""e12_aggregate.py — 由逐帧指标生成 mean±std、子集划分与 bootstrap 置信区间

输入：e12_perframe.py 产出的 CSV（group,frame,iou,cd,mae）
输出：
  1) 结果数据/e12_seeds.csv      —— 每组的 mean / std / 95% CI / 三个子集的均值
  2) 控制台表格           —— 可直接粘进论文

统计口径：
  · mean±std：对 200 帧
  · bootstrap：1000 次有放回重采样，取 2.5% 与 97.5% 分位
  · 子集：奇数帧 / 偶数帧 / 每 3 帧取 1（三种不相交划分），检验"选帧"敏感性

用法：
    python e12_aggregate.py --csv ~/TULIP/results/e12_perframe.csv \
        --out 结果数据/e12_seeds.csv
"""
import argparse
import csv
import os

import numpy as np


def load(path):
    data = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            data.setdefault(row["group"], []).append(
                (int(row["frame"]), float(row["iou"]), float(row["cd"]), float(row["mae"])))
    for k in data:
        data[k].sort()
    return data


def boot_ci(x, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, np.float64)
    means = np.array([rng.choice(x, len(x), replace=True).mean() for _ in range(n)])
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_diff(vals_a, vals_b, n=5000, seed=0):
    """配对 bootstrap：逐帧差值的均值、95% CI 与双侧 p（百分位法）

    用途：回答"warp 是否真的高于 grid9"。两组的 95% CI 不重叠只是描述性证据；
    配对检验利用同一帧的相关性，功效更高，也是审稿人真正接受的判据。
    """
    d = np.asarray(vals_a, np.float64) - np.asarray(vals_b, np.float64)
    rng = np.random.default_rng(seed)
    boot = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(n)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = 2.0 * min((boot <= 0).mean(), (boot >= 0).mean())
    return float(d.mean()), float(lo), float(hi), float(min(p, 1.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="e12_seeds.csv")
    ap.add_argument("--metric", default="iou", choices=["iou", "cd", "mae"])
    ap.add_argument("--paired", nargs=2, metavar=("A", "B"), default=None,
                    help="配对 bootstrap：给出 A、B 两组逐帧均值差、95%% CI 与双侧 p")
    a = ap.parse_args()

    data = load(os.path.expanduser(a.csv))

    if a.paired:
        idx = {"iou": 1, "cd": 2, "mae": 3}[a.metric]
        ga, gb = a.paired
        fa = {r[0]: r[idx] for r in data[ga]}
        fb = {r[0]: r[idx] for r in data[gb]}
        common = sorted(set(fa) & set(fb))
        va = np.array([fa[f] for f in common])
        vb = np.array([fb[f] for f in common])
        m, lo, hi, p = paired_diff(va, vb)
        print(f"配对 bootstrap（{ga} - {gb}，n={len(common)} 帧，metric={a.metric}）")
        print(f"  均值差 = {m:+.4f}   95% CI [{lo:+.4f}, {hi:+.4f}]   双侧 p = {p:.4f}")
        print(f"  判定：{'差值显著（CI 不含 0）' if lo > 0 or hi < 0 else '差值不显著（CI 含 0）'}")
        # 调用方常传 .csv：保留它给的扩展名，别悄悄变成 .txt（E13/E14 的 ci 步骤按名取文件）
        base, ext = os.path.splitext(os.path.expanduser(a.out))
        out = base + "_paired" + (ext or ".txt")
        with open(out, "w", encoding="utf-8") as f:
            f.write(f"{ga}\t{gb}\tn={len(common)}\tmetric={a.metric}\t"
                    f"mean_diff={m:+.6f}\tCI=[{lo:+.6f},{hi:+.6f}]\tp={p:.6f}\n")
        print("完成 ->", out)
        return

    rows = []
    print(f"{'group':<10}{'n':>5}{'mean':>9}{'std':>9}{'95% CI':>18}"
          f"{'odd':>9}{'even':>9}{'mod3':>9}")
    for g, recs in data.items():
        frames = np.array([r[0] for r in recs])
        vals = np.array([r[{"iou": 1, "cd": 2, "mae": 3}[a.metric]] for r in recs])
        lo, hi = boot_ci(vals)
        odd = vals[frames % 2 == 1].mean()
        even = vals[frames % 2 == 0].mean()
        mod3 = vals[frames % 3 == 0].mean()
        rows.append(dict(group=g, n=len(vals), mean=vals.mean(), std=vals.std(ddof=1),
                         ci_lo=lo, ci_hi=hi, subset_odd=odd, subset_even=even,
                         subset_mod3=mod3, metric=a.metric))
        print(f"{g:<10}{len(vals):>5}{vals.mean():>9.4f}{vals.std(ddof=1):>9.4f}"
              f"   [{lo:.4f}, {hi:.4f}]{odd:>9.4f}{even:>9.4f}{mod3:>9.4f}")

    out = os.path.expanduser(a.out)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, (float, np.floating)) else v)
                        for k, v in r.items()})
    print("完成 ->", out)


if __name__ == "__main__":
    main()
