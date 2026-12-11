# -*- coding: utf-8 -*-
"""validate_summary_selftest.py — 离线自测 结果数据/validate_summary.py 的新规则

背景（review_round5 M6）：原来的校验把行数写死 31、组集合要求完全相等，
所以 E13/E14 一出数、按记录 §七 加行，校验立刻从 PASS 变 FAIL。
改完之后允许追加新行，但要用白名单 + 来源日志 + 记录对账三条挡住乱加。
这些规则本身也要被测试，否则"加行即红"会变成"加什么都绿"。

每个用例都把真实 summary.csv 复制到临时文件再改，**不会改动交付的 CSV**。

用法： python validate_summary_selftest.py [--keep]
"""
import argparse
import contextlib
import importlib.util
import io
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
VALIDATOR = HERE / "validate_summary.py"
CSV = HERE / "summary.csv"
fails: list[str] = []


def load_module():
    spec = importlib.util.spec_from_file_location("vs_under_test", VALIDATOR)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def add_row(df, name, src, iou, cd=0.3, mae=1.0):
    """Append a row; if the group already exists, replace it (no duplicates)."""
    df = df[df["组别"] != name]
    row = {"组别": name, "线数": 16, "角度": "grid", "IoU": iou, "CD": cd,
           "MAE": mae, "来源日志": src, "备注": "test"}
    return pd.concat([df, pd.DataFrame([row])], ignore_index=True)


def restate(df, name, src):
    """Re-emit an existing row unchanged except for the source log."""
    old = df[df["组别"] == name].iloc[0]
    return add_row(df, name, src, old["IoU"], old["CD"], old["MAE"])


def dup_row(df):
    return pd.concat([df, df.iloc[[0]]], ignore_index=True)


def run_case(case_dir, label, mutate, want_pass):
    work = case_dir / re.sub(r"[^A-Za-z0-9]+", "_", label)[:40]
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    tmp = work / "summary.csv"
    shutil.copy(CSV, tmp)
    mutate(pd.read_csv(tmp, encoding="utf-8-sig")).to_csv(tmp, index=False, encoding="utf-8-sig")

    mod = load_module()
    mod.CSV = tmp
    mod.failures = []
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            rc = mod.main()
    except Exception as exc:                      # noqa: BLE001
        rc = f"EXC {type(exc).__name__}"
    ok = (rc == 0) == want_pass
    print(f"[{'ok ' if ok else 'FAIL'}] {label}: rc={rc} want_pass={want_pass}")
    if not ok:
        print("   " + buf.getvalue().strip().replace("\n", "\n   ")[:400])
        fails.append(label)
    shutil.rmtree(work, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    case_dir = HERE / "_vs_selftest"
    shutil.rmtree(case_dir, ignore_errors=True)
    case_dir.mkdir(parents=True)
    try:
        run_case(case_dir, "baseline (all rows as shipped)", lambda d: d, True)
        run_case(case_dir, "drop a required row -> fail", lambda d: d.iloc[1:], False)
        run_case(case_dir, "duplicate a 组别 -> fail", dup_row, False)
        run_case(case_dir, "re-state an existing E13 row -> pass",
                 lambda d: restate(d, "A_00", "E13 §三；E13_A_00.log"), True)
        run_case(case_dir, "re-state an existing E14 row -> pass",
                 lambda d: restate(d, "warp_eps_s08_+0.50", "E14 §四；E14_eps_s08_+0.50.log"), True)
        run_case(case_dir, "add unknown group -> fail",
                 lambda d: add_row(d, "X_bogus", "E13 §三", 0.2), False)
        run_case(case_dir, "allowed row with empty source log -> fail",
                 lambda d: add_row(d, "A_00", "", 0.2), False)
        run_case(case_dir, "allowed row with NA IoU -> fail",
                 lambda d: add_row(d, "A_00", "E13 §三；E13_A_00.log", None), False)
        run_case(case_dir, "source log points at a missing record -> fail",
                 lambda d: add_row(d, "A_00", "E15 §三；E15.log", 0.2), False)
        run_case(case_dir, "name absent from that record -> fail",
                 lambda d: add_row(d, "warp_eps_s08_+9.99", "E14 §四；x.log", 0.05), False)

        print()
        if fails:
            print(f"FAILED: {', '.join(fails)}")
            return 1
        print("ALL CHECKS PASSED")
        return 0
    finally:
        if a.keep:
            print(f"用例目录保留在 {case_dir}")
        else:
            shutil.rmtree(case_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
