"""Rebuild Table V and audit paired E31 results and the E32 threshold grid."""
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "results"


def joint_rows(verbose=False):
    rows = []
    wins = np.zeros(3, dtype=int)
    for model, seq in product(("TULIP", "ILN"), ("08", "00")):
        base = DATA / "E31" / (model + "_" + seq)
        ref = json.loads(base.with_suffix(".json").read_text())
        df = pd.read_csv(base.with_suffix(".csv"))
        frames = list(range(20 if seq == "08" else 0, 200))
        np.testing.assert_equal(ref["n"], len(frames))
        np.testing.assert_equal(ref["shifts"], [6, -2])
        arrays = []
        for arm, offset, keys in [
            ("packed", 6, ("baseline", "output_only")),
            ("placed", -2, ("input_only", "joint")),
        ]:
            if seq == "08":
                cal = df.query("split == 'cal' and arm == @arm")
                grid = cal.pivot(index="frame", columns="shift", values="iou10")
                np.testing.assert_equal(grid.index.tolist(), list(range(10)))
                np.testing.assert_equal(grid.columns.tolist(), list(range(-6, 7)))
                np.testing.assert_equal(grid.isna().sum().sum(), 0)
                np.testing.assert_equal(grid.mean().idxmax(), offset)
            for shift, key in zip((0, offset), keys):
                selected = df.query("split == 'test' and arm == @arm and shift == @shift")
                selected = selected.sort_values("frame")
                np.testing.assert_equal(selected.frame.tolist(), frames)
                vals = selected[["iou10", "mae_m", "cd_m"]].to_numpy()
                np.testing.assert_allclose(vals.mean(0), ref[key])
                arrays.append(vals)
        delta = arrays[3] - arrays[2]
        count = (delta * [1, -1, -1] > 0).sum(0)
        np.testing.assert_array_equal(count, ref["wins"])
        wins += count
        blocks = delta.reshape(-1, 20, 3).mean(1)
        rng = np.random.default_rng(3100)
        indices = rng.integers(len(blocks), size=(10000, len(blocks)))
        ci = np.percentile(blocks[indices].mean(1), [2.5, 97.5], axis=0)
        np.testing.assert_allclose(ci, ref["block_ci95"])
        means = np.array([a.mean(0) for a in arrays])
        if verbose:
            print(model, seq, "relative change (%)", 100 * (means[3] / means[2] - 1))
            print("95% intervals (IoU, MAE, CD)", ci)
        fields = [model + " " + seq] + [f"{v:.4f}" for v in means[:, 0]]
        fields.extend(f"{v:.3f}" for v in means[2:, 1:].T.flatten())
        rows.append(" & ".join(fields) + " " + chr(92)*2)
    np.testing.assert_array_equal(wins, [760, 752, 760])
    return rows


def sensitivity():
    data = pd.read_csv(DATA / "E32/results.csv")
    base = pd.read_csv(DATA / "e21-e30/means.csv").set_index(["seq", "method"])
    expected = list(product((0.25, 0.5, 1.0), (0.1, 0.15, 0.2)))
    np.testing.assert_equal(len(data), 27)
    result = {}
    for seq in ("early", "late", "kitti"):
        group = data[data.seq == seq].set_index(["jump", "tol"]).sort_index()
        np.testing.assert_equal(group.index.tolist(), expected)
        fields = ["cov", "hit10", "hit50", "mae"]
        np.testing.assert_allclose(group.loc[(0.5, 0.15), fields],
                                   base.loc[(seq, "edge"), fields], atol=1e-9)
        result[seq] = (group.hit10.min(), group.hit10.max(), base.loc[(seq, "plane"), "hit10"])
    return result


if __name__ == "__main__":
    joint_rows(verbose=True)
    print("Hit@10cm (minimum, maximum, Plane)", sensitivity())
