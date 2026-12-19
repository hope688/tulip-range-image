"""Evaluate one frozen 64 x 1024 range prediction over seven output shifts."""
import argparse
import csv
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evaluation_metrics import chamfer, iou_voxel
from range_projection import unproject
from geometry import register


def load(path):
    a = np.load(path, allow_pickle=False)
    if a.shape == (64, 1024, 1):
        a = a[..., 0]
    if a.shape != (64, 1024) or not np.isfinite(a).all():
        raise ValueError(f"Invalid range image {path}")
    return a.astype(np.float32)


def sweep(prediction, reference, margin):
    reference = register(reference, 0, margin)
    target = unproject(reference)
    pred = np.where((prediction >= 2) & (prediction <= 80), prediction, 0)
    for shift in range(-3, 4):
        aligned = register(pred, shift, margin)
        cloud = unproject(aligned)
        if not len(cloud) or not len(target):
            raise ValueError("No valid points on the selected support")
        overlap = [iou_voxel(cloud, target, width)[0] for width in (.05, .1, .2)]
        mae = float(np.abs(aligned-reference).sum()) / (1024 * (64-2*margin))
        yield [shift, *overlap, mae, chamfer(cloud, target)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--margin", type=int, choices=[3, 6], default=3)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["shift", "iou05", "iou10", "iou20", "mae_m", "cd_sum_m"])
    writer.writerows(sweep(load(args.prediction), load(args.reference), args.margin))

