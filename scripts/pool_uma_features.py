#!/usr/bin/env python3
"""Pool per-atom UMA features into one vector per molecule (TASK-380).

Reads the output of scripts/extract_uma_features.py (<prefix>.features.npy, <prefix>.meta.npz) and writes
--out with `molecule_key` and `features`: the per-molecule mean and standard deviation of the per-atom features,
concatenated (the same pooling as scripts/fewshot_baselines.py: pooled_features). --delete removes the per-atom
file afterwards: a conformer pool of 80,000 molecules needs about 2 GB of it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def pool(features: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """[molecules, 2 * dim] float32: mean and standard deviation over each molecule's atoms."""
    out = np.empty((len(offsets) - 1, 2 * features.shape[1]), dtype=np.float32)
    for i in range(len(offsets) - 1):
        block = np.asarray(features[offsets[i]:offsets[i + 1]], dtype=np.float64)
        out[i] = np.concatenate([block.mean(axis=0), block.std(axis=0)])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prefix", required=True, help="output prefix of scripts/extract_uma_features.py")
    parser.add_argument("--out", required=True, help="pooled .npz")
    parser.add_argument("--delete", action="store_true", help="remove <prefix>.features.npy after pooling")
    args = parser.parse_args()
    meta = np.load(f"{args.prefix}.meta.npz", allow_pickle=False)
    features = np.load(f"{args.prefix}.features.npy", mmap_mode="r")
    pooled = pool(features, meta["atom_offsets"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, molecule_key=meta["molecule_key"], features=pooled)
    print(f"{args.out}: {pooled.shape[0]} molecules, {pooled.shape[1]} features")
    del features
    if args.delete:
        Path(f"{args.prefix}.features.npy").unlink()


if __name__ == "__main__":
    main()
