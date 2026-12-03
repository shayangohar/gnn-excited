#!/usr/bin/env python3
"""Per-molecule check of the QM8 SDF geometries against the packed QM9GWBSE geometries (TASK-365).

The QM8 CC2 labels were computed at the QM8 SDF geometry; the model sees the packed QM9GWBSE geometry.
scripts/build_qm8_shots.py reports only the totals (36 of 21,786 above 0.05 A best-fit RMSD). This writes
the molecules behind them, so a report can show its numbers without them:

  <out>   molecule_key, role, status, rmsd_A for every matched molecule that is not `ok`
          status: rmsd_above (same atoms and order, best-fit RMSD above --threshold)
                  atom_order (same composition, different atom order: RMSD not computed)
                  composition (different atoms) | missing (no SDF block)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from build_qm8_shots import read_qm8
from build_xtb_packed import kabsch_rmsd


def classify(z: np.ndarray, pos: np.ndarray, pz: np.ndarray, ppos: np.ndarray, threshold: float) -> tuple[str, float | None]:
    """Status and best-fit RMSD of one SDF geometry (z, pos) against the packed one (pz, ppos)."""
    if sorted(z.tolist()) != sorted(pz.tolist()):
        return "composition", None
    if not np.array_equal(z, pz):
        return "atom_order", None
    rmsd = kabsch_rmsd(ppos, pos)
    return ("rmsd_above" if rmsd > threshold else "ok"), rmsd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qm8", default="data/raw/qm8/gdb8.tar.gz")
    parser.add_argument("--packed", default="data/processed/qm9gwbse/qm9gwbse_packed.npz")
    parser.add_argument("--labels", default="data/processed/qm8_fewshot/labels.csv")
    parser.add_argument("--threshold", type=float, default=0.05)
    parser.add_argument("--out", default="data/processed/qm8_fewshot/geometry_mismatch.csv")
    args = parser.parse_args()
    _, sdf = read_qm8(args.qm8)
    packed = dict(np.load(args.packed, allow_pickle=False))
    index = {str(k): i for i, k in enumerate(packed["molecule_key"])}
    off = packed["atom_offsets"]
    with open(args.labels, newline="", encoding="utf-8") as stream:
        roles = {r["molecule_key"]: r["role"] for r in csv.DictReader(stream)}
    counts: dict[str, dict[str, int]] = {}
    rows = []
    for key, role in roles.items():
        if key not in sdf:
            status, rmsd = "missing", None
        else:
            r = index[key]
            status, rmsd = classify(sdf[key][0], sdf[key][1], packed["numbers"][off[r]:off[r + 1]],
                                    packed["positions"][off[r]:off[r + 1]].astype(np.float64), args.threshold)
        counts.setdefault(status, {}).setdefault(role, 0)
        counts[status][role] += 1
        if status != "ok":
            rows.append([key, role, status, "" if rmsd is None else f"{rmsd:.4f}"])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["molecule_key", "role", "status", "rmsd_A"])
        writer.writerows(rows)
    print(json.dumps({"threshold_A": args.threshold, "molecules": len(roles), "by_status_and_role": counts, "out": args.out}, indent=1))


if __name__ == "__main__":
    main()
