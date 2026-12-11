# -*- coding: utf-8 -*-
"""make_warp_eps.py — E14：仰角标定误差 ε 下的角度感知重采样（warp）

在 make_warp.py 的映射逻辑上只改一处：把每条线束的**标定仰角**加上系统误差 ε。
    真实线束仰角 a_i  →  （标定认为）a_i + ε  →  吸附到最近网格槽位
其余全部不变：容差 0.9°、冲突时保留角度误差最小者、只搬整行不改数值、输出仍是
16×1024 的米制距离图。ε = 0 时输出与 make_warp.py 逐帧一致（用 --compare 可验证）。

为什么要报"实现错位"而不只报 ε：网格一行是 1.70°（26.8°/15.75 行），吸附必然量化，
所以 ε 小时内**归属槽位可能根本不变**。脚本因此同时打印
    realized = grid(slot) - a_i        （每行真正被放错的度数）
以及映射哈希 map_hash 与数据哈希 data_hash：ε 不同但三者相同 ⇒ 输入逐字节相同，
IoU 必须完全相同（可以用它做确定性回归）。论文里的横轴应当同时给 ε 与 realized。

用法（在 ~/tools 或 ~/TULIP 下；--out 必须显式给出并带序列标记）：
    python make_warp_eps.py --src rimg16/vlp16 --out rimg16/warp_eps_s08_+0.20 --eps 0.2 --limit 200
    python make_warp_eps.py --src rimg16/vlp16 --out rimg16/warp_eps_s08_+0.00 --eps 0 --limit 200 \
        --compare rimg16/warp          # 与现有 warp 逐帧比对（回归锚点）
    python make_warp_eps.py --eps -0.5 --out /tmp/x --dry_run    # 只看映射表，不写文件

--out 没有默认值：默认值会按"不带序列"的名字写作，容易跨序列互相覆盖
（2026-12-02 已发生过一次同类事故，见 E13 §六）。

已知基线（E6 §七 / E12）：ε = 0 时 IoU 0.0649，95% CI [0.0631, 0.0666]。
本脚本不产生任何指标，只产生输入；数值只能由 batch_infer.py + metrics.py 给出。
"""
import argparse
import csv
import glob
import hashlib
import os
import sys

import numpy as np

ELEV_MIN, ELEV_MAX, ROWS, SLOTS = -24.8, 2.0, 64, 16
RES = (ELEV_MAX - ELEV_MIN) / (ROWS - 1)
BEAMS = np.array([-15.0 + 2.0 * i for i in range(16)])
GRID_ANG = np.array([ELEV_MIN + 4 * s * RES for s in range(SLOTS)])
TOL = 0.9


def slot_of(angle):
    return int(np.argmin(np.abs(GRID_ANG - angle)))


def build_map(eps, tol=TOL):
    """[(源行, 目标槽位, 标定距离)]；冲突保留标定距离最小者（与 make_warp.py 相同）"""
    cand = []
    for i, a in enumerate(BEAMS):
        b = a + eps
        s = slot_of(b)
        d = float(abs(GRID_ANG[s] - b))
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


def show_map(mp, eps):
    print(f"ε = {eps:+.3f}°   映射（源行 ← 真实仰角 → 标定仰角 → 槽位 → 网格仰角 → 实现错位）")
    print(f"  {'row':>3} {'true':>7} {'believed':>9} {'slot':>5} {'grid':>7} "
          f"{'realized':>9} {'|err|':>7}")
    for i, s, d in mp:
        err = GRID_ANG[s] - BEAMS[i]
        print(f"  {i:3d} {BEAMS[i]:+7.2f} {BEAMS[i] + eps:+9.2f} {s:5d} "
              f"{GRID_ANG[s]:+7.2f} {err:+9.2f} {abs(err):7.2f}")
    dropped = [i for i in range(len(BEAMS)) if i not in {m[0] for m in mp}]
    print(f"  保留 {len(mp)} 条，丢弃 {len(dropped)} 条（视场外或冲突）："
          f"源行 {dropped}")


def main():
    ap = argparse.ArgumentParser(description="warp with a systematic elevation error")
    ap.add_argument("--eps", type=float, required=True,
                    help="标定仰角系统误差（度）；正 = 以为线束比实际更高")
    ap.add_argument("--src", default="rimg16/vlp16", help="16×1024 真实线束输入目录")
    ap.add_argument("--out", required=True,
                    help="输出目录，必须显式给出并带序列标记，例如 rimg16/warp_eps_s08_+0.20")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--tol", type=float, default=TOL, help="吸附容差（度），默认 0.9，与 make_warp 一致")
    ap.add_argument("--compare", default=None,
                    help="参考目录：逐帧比对（ε=0 应与 rimg16/warp 完全一致）")
    ap.add_argument("--strict", action="store_true",
                    help="与 --compare 有差异时以非零码退出")
    ap.add_argument("--csv", default=None,
                    help="把本行映射/哈希追加到该 CSV（首行自动写表头）")
    ap.add_argument("--dry_run", action="store_true", help="只打印映射，不写文件")
    a = ap.parse_args()

    eps = float(a.eps)
    tag = f"{eps:+.2f}"
    out_dir = os.path.expanduser(a.out)

    mp = build_map(eps, a.tol)
    if not mp:
        raise SystemExit(f"ε={tag}: 没有任何线束落在容差 {a.tol}° 内，映射为空")
    show_map(mp, eps)

    errs = np.array([abs(GRID_ANG[s] - BEAMS[i]) for i, s, _ in mp])
    map_str = ";".join(f"{i}>{s}" for i, s, _ in mp)
    map_hash = hashlib.md5(map_str.encode()).hexdigest()[:12]

    files = sorted(glob.glob(os.path.join(os.path.expanduser(a.src), "*.npy")))[: a.limit]
    if not files:
        raise SystemExit(f"源目录没有 .npy：{a.src}")
    if not a.dry_run:
        os.makedirs(os.path.expanduser(out_dir), exist_ok=True)

    data_hash = hashlib.md5()
    ref = os.path.expanduser(a.compare) if a.compare else None
    worst, n_diff, n_ref = 0.0, 0, 0
    for k, f in enumerate(files):
        img = np.load(f)
        if img.ndim == 3:
            img = img[..., 0]
        if img.shape[0] != SLOTS:
            raise SystemExit(f"{f}: 期望 {SLOTS} 行输入，实际 {img.shape[0]} 行"
                             "（源应是 rimg16/vlp16，不是 64 行 GT）")
        out = np.zeros((SLOTS, img.shape[1]), np.float32)
        for i, s, _ in mp:
            out[s] = img[i]
        data_hash.update(np.ascontiguousarray(out).tobytes())
        if ref:
            rp = os.path.join(ref, os.path.basename(f))
            if os.path.isfile(rp):
                r = np.load(rp)
                r = r[..., 0] if r.ndim == 3 else r
                if r.shape == out.shape:
                    n_ref += 1
                    d = float(np.abs(r.astype(np.float32) - out).max())
                    worst = max(worst, d)
                    if d > 1e-6:
                        n_diff += 1
        if not a.dry_run:
            np.save(os.path.join(os.path.expanduser(out_dir), f"{k:06d}.npy"), out)
        if (k + 1) % 50 == 0:
            print(f"  {k + 1}/{len(files)}", flush=True)

    if not a.dry_run:
        print(f"完成 -> {out_dir}  {len(files)} 帧")
    else:
        print(f"[dry_run] 未写文件；将写入 {out_dir}（{len(files)} 帧）")

    if ref:
        # 锚点的唯一意义是"比过且一致"。0 帧可比 = 锚点没验证，必须失败（不能空过）。
        print(f"[compare] {n_ref}/{len(files)} 帧比对，不一致 {n_diff} 帧，"
              f"最大绝对差 {worst:.3e}（参考 {ref}）")
        if n_ref == 0:
            print("[compare] REF_EMPTY: 参考目录里没有同名/同形状的帧，锚点未被验证", file=sys.stderr)
            raise SystemExit(2)
        if a.strict and (n_ref != len(files) or n_diff):
            raise SystemExit(f"[compare] 与参考目录不一致（--strict）："
                             f"比对 {n_ref}/{len(files)} 帧，{n_diff} 帧不同")

    print(f"SUMMARY eps={tag} kept={len(mp)} dropped={len(BEAMS) - len(mp)} "
          f"slots={','.join(str(s) for _, s, _ in mp)} "
          f"mean_abs_err={errs.mean():.3f} max_abs_err={errs.max():.3f} "
          f"map_hash={map_hash} data_hash={data_hash.hexdigest()[:12]} "
          f"frames={len(files)}")

    if a.csv:
        row = dict(eps=tag, kept=len(mp), dropped=len(BEAMS) - len(mp),
                   slots=";".join(str(s) for _, s, _ in mp),
                   realized_deg=";".join(f"{GRID_ANG[s] - BEAMS[i]:+.2f}" for i, s, _ in mp),
                   mean_abs_err=f"{errs.mean():.3f}", max_abs_err=f"{errs.max():.3f}",
                   map_hash=map_hash, data_hash=data_hash.hexdigest()[:12],
                   frames=len(files))
        path = os.path.expanduser(a.csv)
        new = (not os.path.isfile(path)) or os.path.getsize(path) == 0
        with open(path, "a", encoding="utf-8", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        print(f"[csv] 追加一行 -> {path}")


if __name__ == "__main__":
    main()
