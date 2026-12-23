"""Recompute E30 from user-supplied NSH and/or KITTI inputs."""
import argparse
from collections import deque
from pathlib import Path
import numpy as np
from bag import scans
from method import predict
from metrics import measure, project

HERE = Path(__file__).resolve().parent

def sequences(args):
    if args.bag:
        first, last = [], deque(maxlen=200)
        count = 0
        for _, xyz, ring in scans(args.bag):
            if ring.max() != 15 or not np.isfinite(xyz).all():
                raise ValueError("Expected a finite 16-ring scan")
            frame = project(xyz, ring)[:9]
            if count < 200:
                first.append(frame)
            last.append(frame)
            count += 1
        if count < 400:
            raise ValueError("Need two non-overlapping sets of 200 scans")
        yield 'early', np.stack(first)
        yield 'late', np.stack(last)
    if args.kitti:
        with np.load(args.kitti, allow_pickle=False) as data:
            yield 'kitti', data['ranges']

def evaluate(frames, jump=0.5, tol=0.15):
    if frames.shape != (200, 9, 1024) or not np.isfinite(frames).all():
        raise ValueError("Expected 200 finite 9 x 1024 arrays")
    results = {}
    for ring in range(1, 8):
        visible = {j: frames[:, j] for j in range(9) if j != ring}
        for method, prediction in predict(visible, ring, jump, tol).items():
            for pred, target in zip(prediction, frames[:, ring]):
                n, valid, hit10, hit50, err, _, extra = measure(pred, target)
                if n == 0:
                    raise ValueError("Empty reference ring")
                results.setdefault(method, []).append(
                    [valid/n, hit10/n, hit50/n, err/n, extra])
    return {key: np.mean(v, axis=0) for key, v in results.items()}

if __name__ == '__main__':
    import csv
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bag', type=Path)
    parser.add_argument('--kitti', type=Path)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--sweep', action='store_true', help='E32 threshold grid')
    args = parser.parse_args()
    if not (args.bag or args.kitti):
        parser.error('supply --bag or --kitti or both')
    if args.sweep:
        from itertools import product
        with (HERE.parent / 'results/E32/results.csv').open(encoding='utf-8-sig') as f:
            grid = {(s, float(j), float(t)): np.array(v, float)
                    for s, j, t, *v in list(csv.reader(f))[1:]}
        print('seq,jump,tol,cov,hit10,hit50,mae')
        for seq, frames in sequences(args):
            for jump, tol in product((0.25, 0.5, 1.0), (0.1, 0.15, 0.2)):
                row = evaluate(frames, jump, tol)['edge'][:4]
                if args.check:
                    np.testing.assert_allclose(row, grid[seq, jump, tol], atol=1e-7, rtol=0)
                print(seq, jump, tol, *row, sep=',')
        raise SystemExit(0)
    with (HERE.parent / 'results/e21-e30/means.csv').open(encoding='utf-8-sig') as f:
        expected = {(s, m): np.array(v, float) for s, m, *v in list(csv.reader(f))[1:]}
    print('seq,method,cov,hit10,hit50,mae,false_returns')
    for seq, frames in sequences(args):
        for method, row in evaluate(frames).items():
            if args.check:
                np.testing.assert_allclose(row, expected[seq, method], atol=1e-7, rtol=0)
            print(seq, method, *row, sep=',')
