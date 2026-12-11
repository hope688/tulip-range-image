#!/usr/bin/env python3
"""Draw a reproducible frame subset from a sorted frame-id list.

Used by e12_seeds.sh to build the three 200-frame subsets of KITTI sequence 08.
The draw is without replacement and deterministic given the seed, so the same
seed reproduces the same subset on any machine.

Usage:
    python3 sample_frames.py --index all_frames.txt --n 200 --seed 0 \
        --out frames_s0.txt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", required=True, type=Path)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    ids = sorted(line.strip() for line in args.index.read_text().splitlines() if line.strip())
    if len(ids) < args.n:
        raise SystemExit(f"only {len(ids)} frames in {args.index}, need {args.n}")
    rng = np.random.default_rng(args.seed)
    pick = np.sort(rng.choice(len(ids), size=args.n, replace=False))
    chosen = [ids[i] for i in pick]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(chosen) + "\n")
    print(f"seed {args.seed}: {len(chosen)} frames from {len(ids)} -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
