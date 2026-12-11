# -*- coding: utf-8 -*-
"""e14_selftest.py — 离线自测 E14 的输入构造工具（make_warp_eps.py）

E14 的全部结论都建立在"映射"上，而映射是确定性的，所以可以完全离线验证：

1. ε = 0 必须与 make_warp.py 逐帧一致（E6 §七 的 0.0649 就是这个输入）；
2. 各 ε 的槽位归属与实现错位必须与手推一致（网格 1.70° 一格，量化效应）；
3. 量化导致的"平台"必须可证：不同 ε 若 data_hash 相同，输入逐字节相同，
   推理结果必须相同；
4. --csv 落表（列、行数、不重复表头），供 e14_warp_eps.sh 直接使用。

用法（在 源代码 下）： python e14_selftest.py [--keep]
"""
import argparse
import csv
import glob
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# 手推：网格角 GRID[s] = -24.8 + 1.70159*s，线束 -15+2i，容差 0.9°，冲突留误差小者。
# realized = GRID[slot] - true_beam。ε 小于 ~0.85° 时多数线束仍落在同一槽位。
# tag -> (槽位, 保留行数, mean|Δ|, max|Δ|)
EXPECT = {
    "0.00":   ([6, 7, 8, 9, 10, 12, 13, 14, 15], 9, 0.357, 0.784),
    "+0.05":  ([6, 7, 8, 9, 10, 12, 13, 14, 15], 9, 0.357, 0.784),
    "-0.05":  ([6, 7, 8, 9, 10, 12, 13, 14, 15], 9, 0.357, 0.784),
    "+0.10":  ([6, 7, 8, 9, 11, 12, 13, 14, 15], 9, 0.372, 0.917),
    "-0.10":  ([6, 7, 8, 9, 10, 12, 13, 14, 15], 9, 0.357, 0.784),
    "+0.20":  ([6, 7, 8, 9, 11, 12, 13, 14, 15], 9, 0.372, 0.917),
    "-0.20":  ([6, 7, 8, 9, 10, 12, 13, 14, 15], 9, 0.357, 0.784),
    "+0.50":  ([6, 7, 8, 10, 11, 12, 13, 14, 15], 9, 0.453, 1.216),
    "-0.50":  ([5, 7, 8, 9, 10, 11, 13, 14, 15], 9, 0.507, 1.292),
    # 上界档（2026-12-02 并入）：这里开始跨槽、保留行数变化
    "+0.85":  ([6, 7, 9, 10, 11, 12, 13, 14], 8, 0.641, 1.514),
    "+1.00":  ([6, 8, 9, 10, 11, 12, 13, 15], 8, 1.067, 1.813),
    "-0.85":  ([5, 6, 8, 9, 10, 11, 12, 13, 15], 9, 0.973, 1.679),
    "-1.00":  ([5, 6, 8, 9, 10, 11, 12, 13, 15], 9, 0.973, 1.679),
}
# 相同输入的分组（量化平台）：13 个 ε 只有 7 种输入
EXPECT_GROUPS = [
    {"0.00", "+0.05", "-0.05", "-0.10", "-0.20"},
    {"+0.10", "+0.20"},
    {"+0.50"},
    {"-0.50"},
    {"+0.85"},
    {"+1.00"},
    {"-0.85", "-1.00"},
]


def make_src(d, n=3):
    os.makedirs(d, exist_ok=True)
    rng = np.random.default_rng(0)
    for k in range(n):
        img = np.zeros((16, 1024), np.float32)
        for row in range(9):                     # warp 保留的 9 行
            img[row] = rng.uniform(0, 80, 1024) * (rng.random(1024) > 0.2)
        np.save(os.path.join(d, f"{k:06d}.npy"), img)


def run(args):
    return subprocess.run([sys.executable] + args, capture_output=True, text=True)


def parse_summary(out):
    m = re.search(r"^SUMMARY (.*)$", out, re.M)
    if not m:
        return None
    d = dict(kv.split("=", 1) for kv in m.group(1).split())
    return dict(slots=[int(s) for s in d["slots"].split(",")], kept=int(d["kept"]),
                mean=float(d["mean_abs_err"]), mx=float(d["max_abs_err"]),
                data_hash=d["data_hash"])


def make_root():
    """临时根目录：优先系统 temp，写不进去就退回脚本同级（受限沙箱里常见）。"""
    try:
        root = tempfile.mkdtemp(prefix="e14_selftest_")
        os.makedirs(os.path.join(root, "probe"), exist_ok=True)
        return root
    except OSError:
        root = os.path.join(HERE, "_e14_selftest")
        shutil.rmtree(root, ignore_errors=True)
        os.makedirs(root)
        print(f"[note] 系统临时目录不可写，改用 {root}\n")
        return root


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    for n in ("make_warp_eps.py", "make_warp.py"):
        if not os.path.isfile(os.path.join(HERE, n)):
            raise SystemExit(f"缺少 {n}：请与 make_warp_eps.py 放在同一目录")

    root = make_root()
    src = os.path.join(root, "src16")
    fails = []

    def check(ok, label, detail=""):
        print(f"[{'ok ' if ok else 'FAIL'}] {label}  {detail}")
        if not ok:
            fails.append(label)

    try:
        make_src(src)
        warp0 = os.path.join(root, "warp")
        r = run([os.path.join(HERE, "make_warp.py"), "--src", src,
                 "--out", warp0, "--limit", "3"])
        check(r.returncode == 0, "make_warp.py 参照输出", "3 帧")

        r = run([os.path.join(HERE, "make_warp_eps.py"), "--src", src, "--out",
                 os.path.join(root, "eps0"), "--eps", "0", "--limit", "3",
                 "--compare", warp0, "--strict"])
        check(r.returncode == 0 and "不一致 0 帧" in r.stdout,
              "ε=0 与 make_warp.py 逐帧一致", "这就是 E6 §七 的输入")

        # M1：参考目录"一帧都没比到"时必须失败，不能打印一行字就过
        empty_ref = os.path.join(root, "empty_ref")
        os.makedirs(empty_ref, exist_ok=True)
        r = run([os.path.join(HERE, "make_warp_eps.py"), "--src", src, "--out",
                 os.path.join(root, "eps0b"), "--eps", "0", "--limit", "3",
                 "--compare", empty_ref, "--strict"])
        check(r.returncode == 2 and "REF_EMPTY" in (r.stdout + r.stderr),
              "空参考目录 -> REF_EMPTY + exit 2",
              (r.stdout + r.stderr).strip().splitlines()[-1][:60] if (r.stdout + r.stderr).strip() else "")
        # 参考目录里有帧但名字对不上，同样不许空过
        wrong = os.path.join(root, "wrong_names")
        os.makedirs(wrong, exist_ok=True)
        for i, f in enumerate(sorted(glob.glob(os.path.join(warp0, "*.npy")))):
            shutil.copy(f, os.path.join(wrong, f"9{i:05d}.npy"))
        r = run([os.path.join(HERE, "make_warp_eps.py"), "--src", src, "--out",
                 os.path.join(root, "eps0c"), "--eps", "0", "--limit", "3",
                 "--compare", wrong, "--strict"])
        check(r.returncode == 2, "参考帧名对不上 -> exit 2", f"rc={r.returncode}")
        # 真的不一致（ε=+0.5 vs ε=0 的参考）也必须失败
        r = run([os.path.join(HERE, "make_warp_eps.py"), "--src", src, "--out",
                 os.path.join(root, "eps50"), "--eps", "0.50", "--limit", "3",
                 "--compare", warp0, "--strict"])
        check(r.returncode != 0, "ε=+0.50 与 warp 参考不一致 -> 非零退出", f"rc={r.returncode}")

        print("\n== 映射与实现错位（手推对照）==")
        groups = {}
        for tag, (slots, kept, mean, mx) in EXPECT.items():
            r = run([os.path.join(HERE, "make_warp_eps.py"), "--src", src,
                     "--out", os.path.join(root, "dryrun_" + tag.replace("+", "p").replace("-", "m")),
                     "--eps", tag, "--dry_run", "--limit", "1"])
            s = parse_summary(r.stdout)
            if s is None:
                check(False, f"ε={tag}", "无 SUMMARY")
                continue
            ok = (s["slots"] == slots and s["kept"] == kept
                  and abs(s["mean"] - mean) < 0.01 and abs(s["mx"] - mx) < 0.01)
            check(ok, f"ε={tag}", f"slots={s['slots']} kept={s['kept']} "
                                  f"mean|Δ|={s['mean']:.3f} max|Δ|={s['mx']:.3f}")
            groups.setdefault(s["data_hash"], set()).add(tag)

        print("\n== 量化平台（相同 data_hash 即输入逐字节相同）==")
        got = sorted((sorted(v) for v in groups.values()))
        want = sorted(sorted(g) for g in EXPECT_GROUPS)
        check(got == want, "分组与手推一致", f"{len(groups)} 种不同输入")
        for h, tags in groups.items():
            print(f"       {h} <- {', '.join(sorted(tags))}")

        print("\n== --csv 落表 ==")
        csv_path = os.path.join(root, "mapping.csv")
        for tag in ("0", "+0.1", "+0.5"):
            r = run([os.path.join(HERE, "make_warp_eps.py"), "--src", src,
                     "--out", os.path.join(root, "dryrun_" + tag.replace("+", "p")),
                     "--eps", tag, "--dry_run", "--limit", "1", "--csv", csv_path])
            if r.returncode != 0:
                check(False, f"csv ε={tag}", r.stderr.strip()[-120:])
        rows = list(csv.DictReader(open(csv_path, encoding="utf-8"))) if os.path.isfile(csv_path) else []
        cols = ["eps", "kept", "dropped", "slots", "realized_deg", "mean_abs_err",
                "max_abs_err", "map_hash", "data_hash", "frames"]
        check(len(rows) == 3 and list(rows[0]) == cols if rows else False,
              "--csv 三行、列顺序正确", f"{len(rows)} 行")

        print()
        if fails:
            print(f"FAILED: {', '.join(fails)}")
            return 1
        print("ALL CHECKS PASSED")
        return 0
    finally:
        if a.keep:
            print(f"临时目录保留在 {root}")
        else:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
