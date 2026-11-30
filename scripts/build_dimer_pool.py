#!/usr/bin/env python3
"""Non-interacting dimers of QM9GWBSE test molecules for the separability test (TASK-344, DOC-327 D3 step 1).

For two molecules far apart, the excitation spectrum is the sorted union of their spectra. A readout that
pools all atoms into one vector cannot represent that in general. This builds the inputs of a label-free
test: each pair (A, B) as one "molecule" with B shifted so the centroids are --distance Angstrom apart,
plus every monomer that appears, so the same inference path gives the model's own A, B and A+B predictions.
--self-pairs adds A+A dimers: with mean/std pooling the pooled features of A+A equal those of A, so any
change there comes from the backbone.

Writes --out (pool .npz; keys "m:<key>" for monomers, "d:<a>+<b>" for dimers) and --pairs-csv.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from cheap_geometry import pack


def make_dimer(numbers_a, pos_a, numbers_b, pos_b, distance: float) -> tuple[np.ndarray, np.ndarray, float]:
    """A and a copy of B whose centroid is `distance` from A's along x. Returns numbers, positions, closest contact."""
    pos_a, pos_b = np.asarray(pos_a, dtype=np.float64), np.asarray(pos_b, dtype=np.float64)
    shifted = pos_b - pos_b.mean(axis=0) + pos_a.mean(axis=0) + np.array([distance, 0.0, 0.0])
    closest = float(np.linalg.norm(pos_a[:, None, :] - shifted[None, :, :], axis=-1).min())
    return np.concatenate([numbers_a, numbers_b]), np.concatenate([pos_a, shifted]), closest


def choose_pairs(rows: np.ndarray, pairs: int, self_pairs: int, seed: int) -> tuple[list[tuple[int, int]], list[int]]:
    """`pairs` ordered pairs of distinct rows and `self_pairs` distinct rows, from one seeded generator."""
    rng = np.random.default_rng(seed)
    chosen: list[tuple[int, int]] = []
    seen = set()
    while len(chosen) < pairs:
        a, b = (int(v) for v in rng.choice(rows, 2, replace=False))
        if (a, b) not in seen and (b, a) not in seen:
            seen.add((a, b))
            chosen.append((a, b))
    return chosen, [int(v) for v in rng.choice(rows, min(self_pairs, rows.size), replace=False)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--packed", default="data/processed/qm9gwbse/qm9gwbse_packed.npz")
    parser.add_argument("--split", default="test")
    parser.add_argument("--pairs", type=int, default=2000)
    parser.add_argument("--self-pairs", type=int, default=300)
    parser.add_argument("--distance", type=float, default=50.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="data/processed/separability/pool.npz")
    parser.add_argument("--pairs-csv", default="data/processed/separability/pairs.csv")
    args = parser.parse_args()
    q = np.load(args.packed, allow_pickle=False)
    keys = [str(k) for k in q["molecule_key"]]
    off = q["atom_offsets"]
    rows = np.flatnonzero(q["split"].astype(str) == args.split)
    pairs, selfs = choose_pairs(rows, args.pairs, args.self_pairs, args.seed)

    def geometry(r: int):
        return q["numbers"][off[r]:off[r + 1]].astype(np.uint8), q["positions"][off[r]:off[r + 1]].astype(np.float64)

    records, table, closest = [], [], []
    monomers = sorted({r for pair in pairs for r in pair} | set(selfs))
    for r in monomers:
        records.append((f"m:{keys[r]}", *geometry(r)))
    for kind, a, b in [("pair", a, b) for a, b in pairs] + [("self", r, r) for r in selfs]:
        (za, pa), (zb, pb) = geometry(a), geometry(b)
        z, pos, contact = make_dimer(za, pa, zb, pb, args.distance)
        key = f"d:{keys[a]}+{keys[b]}"
        records.append((key, z, pos))
        table.append([key, kind, keys[a], keys[b], za.size, zb.size, f"{contact:.3f}"])
        closest.append(contact)
    pack(records, args.out)
    Path(args.pairs_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.pairs_csv, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["pair_key", "kind", "key_a", "key_b", "natoms_a", "natoms_b", "closest_contact_A"])
        writer.writerows(table)
    report = {"split": args.split, "pairs": len(pairs), "self_pairs": len(selfs), "monomers": len(monomers),
              "pool_molecules": len(records), "distance_A": args.distance, "closest_contact_A": float(min(closest)),
              "seed": args.seed}
    Path(args.out).with_suffix(".report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
