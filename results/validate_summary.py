#!/usr/bin/env python3
"""Validate 结果数据/summary.csv against the source records, and check that every
4-decimal number quoted in draft §4 exists in the table.

Run:  python 结果数据/validate_summary.py   (from the 期刊论文 folder)
Exits non-zero on any mismatch.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CSV = HERE / "summary.csv"
RECORDS = ROOT / "实验记录"
# 2026-12-10：结果表迁到顶层 实验数据/，稿件仍在 期刊论文/ 下
DRAFTS = ROOT.parent / "期刊论文" / "稿件"


def latest_draft() -> Path | None:
    """稿件 下版本号最大的 draft_vN.md（v7 出现后自动切过去）。"""
    cands = []
    for p in DRAFTS.glob("draft_v*.md"):
        m = re.search(r"draft_v(\d+)\.md$", p.name)
        if m:
            cands.append((int(m.group(1)), p))
    return max(cands)[1] if cands else None


DRAFT = latest_draft()

# E13/E14 的行会在出数后追加：新组名必须显式允许，且能在对应记录里找到
ALLOWED_NEW = {"A_00", "drop9_gt_00", "grid9_00", "E3b_00", "warp_00"}
ALLOWED_NEW_RE = [re.compile(r"^warp_eps_s\d\d_[+-]\d+\.\d\d$")]

# Values transcribed from 实验记录/E6_解耦实验.md and 实验原始记录_E2/E5/E1.
EXPECTED = {
    "A": (0.2480, 0.3484, 1.747), "D_grid9": (0.0573, 0.7616, 4.052),
    "drop9": (0.0571, 0.6750, 3.795), "drop9_gt": (0.1577, 0.5751, 3.052), "offset16": (0.1662, 0.3879, 2.479),
    "E3b": (0.0019, 4.8178, 16.402), "E3a": (0.0908, 0.4778, 2.837),
    "A1": (0.1126, 0.4160, 2.618), "B": (0.0632, 0.5071, 3.227),
    "A3": (0.0415, 0.6165, 3.979), "C_random16": (0.0553, 0.6258, 3.556),
    "e4b_k0": (0.1807, 0.3953, 1.751), "e4b_k3": (0.1494, 0.4084, 1.828),
    "e4b_grid9": (0.0344, 0.7654, 3.924), "e4b_real": (0.0027, 4.1169, 15.554),
    "e4b_drop9": (0.0405, None, None), "e4d_k0": (0.1614, None, None),
    "e4d_k3": (0.1490, None, None), "e4d_grid9": (0.0430, None, None),
    "e4d_real": (0.0028, None, None), "e4d_drop9": (0.0659, None, None),
    "warp_real": (0.0649, 0.7415, 4.25), "e4b_warp": (0.0359, 0.7725, 4.10),
    "e4d_warp": (0.0399, 0.6740, 3.47),
    "baseline_avg": (0.1163, None, None), "mask_avg": (0.1407, None, None),
    "elev_avg": (0.1487, None, None), "full_avg": (0.1565, None, None),
    "elev_k3": (0.1533, None, None), "E1_official_500f": (0.2747, 0.2352, None),
    "E1_published": (0.4174, 0.1207, None),
}

failures: list[str] = []


def check(cond: bool, msg: str) -> None:
    if not cond:
        failures.append(msg)


def main() -> int:
    df = pd.read_csv(CSV, encoding="utf-8-sig")
    check(list(df.columns[:7]) == ["组别", "线数", "角度", "IoU", "CD", "MAE", "来源日志"],
          f"unexpected columns: {list(df.columns)}")

    # 行数下限 + 必需组子集：E13/E14 出数后会追加行（记录 §七 的指令），
    # 所以不能再要求"恰好 31 行 / 组集合完全相等"。
    check(len(df) >= len(EXPECTED), f"expected at least {len(EXPECTED)} rows, got {len(df)}")
    got = set(df["组别"])
    missing = set(EXPECTED) - got
    check(not missing, f"missing required groups: {sorted(missing)}")

    extra = sorted(got - set(EXPECTED))
    dups = df["组别"][df["组别"].duplicated()].unique().tolist()
    check(not dups, f"duplicate 组别 rows: {dups}")
    df = df.drop_duplicates(subset="组别", keep="first")
    idx = df.set_index("组别")
    for name in extra:
        allowed = name in ALLOWED_NEW or any(r.match(name) for r in ALLOWED_NEW_RE)
        check(allowed, f"unexpected new group '{name}' (add it to ALLOWED_NEW if intended)")
        src = str(idx.loc[name, "来源日志"]) if "来源日志" in df.columns else ""
        check(bool(src) and src != "nan",
              f"{name}: 来源日志 为空——新行必须写实验记录与日志名")
        check(not pd.isna(idx.loc[name, "IoU"]),
              f"{name}: IoU 为 NA——没测出来的行不许进 summary.csv")
        rec = None
        for tag, fname in (("E13", "E13_序列00.md"), ("E14", "E14_标定敏感性.md")):
            if tag in src:
                rec = RECORDS / fname
        if rec is None:
            check(False, f"{name}: 来源日志 必须指向 E13 或 E14（现在指向 {src!r}）")
        else:
            check(rec.exists(), f"{name}: 来源日志 指向 {rec.name}，但文件不存在")
            if rec.exists():
                check(name in rec.read_text(encoding="utf-8"),
                      f"{name}: 在 {rec.name} 里找不到这个组名（CSV 与记录对不上）")

    for name, (iou, cd, mae) in EXPECTED.items():
        if name not in idx.index:
            continue
        row = idx.loc[name]
        for col, want in (("IoU", iou), ("CD", cd), ("MAE", mae)):
            got = row[col]
            if want is None:
                check(pd.isna(got), f"{name}.{col}: expected NA, got {got}")
            else:
                check(abs(float(got) - want) <= 1e-9, f"{name}.{col}: {got} != {want}")

    # every 4-decimal number in the results section must exist in the table,
    # or be a documented E12/regression value or a stated difference
    if DRAFT is None:
        print("note: no 稿件/draft_v*.md found, draft-number tracing skipped")
    elif DRAFT.exists():
        text = DRAFT.read_text(encoding="utf-8")
        if "## IV. Results" in text:
            sec = text.split("## IV. Results")[1].split("## V. Discussion")[0]
        elif "## 4. Experiments" in text:
            sec = text.split("## 4. Experiments")[1].split("## 5. 图表清单")[0]
        else:
            print(f"note: no results-section marker in {DRAFT.name}, tracing the whole file")
            sec = text
        allowed = {"0.0002", "0.0008", "0.004", "0.0005"}
        allowed |= {"0.2453", "0.2506", "0.0552", "0.0591", "0.0553", "0.0594",
                    "0.0017", "0.0021", "0.0631", "0.0666",
                    "0.0201", "0.0151", "0.0145", "0.0015", "0.0134",
                    "0.1555", "0.1601", "0.0076", "0.0071", "0.0081"}
        allowed |= {"1.7469", "3.2271", "3.5561", "16.4020"}
        # geometric constants quoted in §IV (grid slot = 4 x 26.8/63, Section I-B);
        # derived, not measured, so they are not summary.csv values
        allowed |= {"1.7016"}
        # per-beam margins to the nearest slot boundary at eps=0 (0.0667..0.8286),
        # recomputed by 图表/make_fig_calib.py --margins from the mapping
        allowed |= {"0.0667", "0.8286"}
        # official-evaluator IoU on sequence 00 (500 frames), from the E1 record
        # (挑战杯材料/实验原始记录/实验原始记录_E1复现.md:37): a different pipeline and frame
        # count, so it is deliberately not a summary.csv row
        allowed |= {"0.3605"}
        values = set()
        for col in ("IoU", "CD", "MAE"):
            for v in df[col].dropna():
                values |= {f"{float(v):.4f}", f"{float(v):.3f}", f"{float(v):.2f}"}
        unknown = sorted(n for n in set(re.findall(r"\b\d\.\d{4}\b", sec))
                         if n not in values and n not in allowed)
        check(not unknown, f"numbers in draft results not in summary.csv: {unknown}")

        # headline ratios recompute（缺必需组时跳过，别用 KeyError 崩掉）
        if missing:
            print("note: ratios skipped because required groups are missing")
        else:
            p = lambda a, b: float(idx.loc[a, "IoU"]) / float(idx.loc[b, "IoU"]) - 1
            for stated, got, tol in [
                (36.4, -p("drop9_gt", "A") * 100, 0.15),
                (37.1, -p("drop9", "E3a") * 100, 0.15),
                (36.9, -p("D_grid9", "E3a") * 100, 0.15),
                (63.4, -p("E3a", "A") * 100, 0.15),
                (74.5, -p("B", "A") * 100, 0.15),
                (54.6, -p("A1", "A") * 100, 0.15),
                (83.3, -p("A3", "A") * 100, 0.15),
                (96.7, -p("E3b", "D_grid9") * 100, 0.15),
                (99.2, -p("E3b", "A") * 100, 0.15),
                (27.1, -p("e4b_k0", "A") * 100, 0.15),
                (10.7, -p("e4d_k0", "e4b_k0") * 100, 0.15),
                (260.0, p("e4b_k3", "A3") * 100, 1.0),
                (62.7, p("e4d_drop9", "e4b_drop9") * 100, 0.15),
                (15.4, p("e4d_drop9", "drop9") * 100, 0.15),
                (25.0, -p("e4d_grid9", "D_grid9") * 100, 0.15),
                (84.6, -(float(idx.loc["warp_real", "CD"]) / float(idx.loc["E3b", "CD"]) - 1) * 100, 0.15),
                (44.7, -p("e4b_warp", "warp_real") * 100, 0.15),
                (38.5, -p("e4d_warp", "warp_real") * 100, 0.15),
            ]:
                check(abs(got - stated) <= tol, f"ratio {stated} recomputes to {got:.3f}")
            ratio = float(idx.loc["warp_real", "IoU"]) / float(idx.loc["E3b", "IoU"])
            check(abs(ratio - 34.2) <= 0.2, f"34.2x recomputes to {ratio:.3f}")

    if failures:
        print("FAILED:")
        for f in failures:
            print(" -", f)
        return 1
    extra_note = f" + {len(extra)} new row(s) traced to records" if extra else ""
    print(f"PASS: {len(EXPECTED)} required rows present ({len(df)} total){extra_note}; "
          f"all §4 numbers trace to summary.csv; ratios recompute.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

