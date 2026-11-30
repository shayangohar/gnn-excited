#!/usr/bin/env python3
"""QM9GWBSE rebuilt on GFN2-xTB geometries, for training on cheap geometries (TASK-310, TASK-344).

The wave E geometry test (KNOW-308) showed that models trained on B3LYP geometries lose most of their
accuracy on geometries built from SMILES. This writes a packed dataset with the same molecule keys,
labels and train/val/test split as --packed, but with each molecule's geometry replaced.

  --start smiles (default, TASK-310)  rebuild from the QM9 SMILES exactly as scripts/build_cheap_geometries.py
        does (ETKDGv3 seed 0 + MMFF94, then GFN2-xTB), so the E3 test pools are reproduced for the test
        molecules. The result is usually another conformer than the one the label belongs to (KNOW-331).
  --start b3lyp (TASK-344, DOC-327 D2)  relax the dataset B3LYP geometry itself with GFN2-xTB. This keeps
        the label's conformer and the atom order, so only the geometry level changes. A molecule whose
        connectivity changes during the relaxation is dropped. Adds the per-molecule array
        rmsd_to_source (all-atom best-fit RMSD to the B3LYP geometry, Angstrom).

Molecules whose SMILES fails to embed, whose composition disagrees with the dataset, or where xTB fails
are dropped (counted in the report). --pool-keys/--pool-out also write the kept molecules that appear in
an existing pool file as a pool .npz in the same key order (e.g. the E3 molecules).
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cheap_geometry import embed, heavy_atom_rmsd, pack, xtb_optimize

XTB = None


def _build(item):
    row, smiles, numbers = item
    if smiles is None:
        return row, "no_smiles", None, None
    etkdg = embed(smiles, seed=0, forcefield="MMFF")
    if etkdg is None:
        return row, "embed_failed", None, None
    z, pos = etkdg
    if sorted(z.tolist()) != sorted(numbers.tolist()):
        return row, "composition_mismatch", None, None
    xtb_pos = xtb_optimize(z, pos, XTB)
    if xtb_pos is None:
        return row, "xtb_failed", None, None
    return row, "ok", (z, xtb_pos), None


def kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    """All-atom RMSD of b onto a after the best rigid fit (same atom order in both)."""
    a = np.asarray(a, dtype=np.float64) - np.mean(a, axis=0)
    b = np.asarray(b, dtype=np.float64) - np.mean(b, axis=0)
    u, _, vt = np.linalg.svd(b.T @ a)
    d = np.sign(np.linalg.det(u @ vt))
    rotation = u @ np.diag([1.0, 1.0, d]) @ vt
    return float(np.sqrt(((b @ rotation - a) ** 2).sum() / a.shape[0]))


def _relax(item):
    """Relax the dataset geometry itself: same conformer, same atom order."""
    row, numbers, positions = item
    xtb_pos = xtb_optimize(numbers, positions, XTB)
    if xtb_pos is None:
        return row, "xtb_failed", None, None
    if numbers.size > 1 and (numbers > 1).sum() > 1 and heavy_atom_rmsd(numbers, positions, numbers, xtb_pos) is None:
        return row, "connectivity_changed", None, None
    return row, "ok", (numbers, xtb_pos), kabsch_rmsd(positions, xtb_pos)


def per_molecule(name: str, value: np.ndarray, n_mol: int) -> bool:
    """True for a per-molecule array (first axis = molecules); target_columns is never one."""
    return name != "target_columns" and value.ndim > 0 and value.shape[0] == n_mol


def assemble(arrays: dict[str, np.ndarray], built: dict[int, tuple[np.ndarray, np.ndarray]],
             rmsd: dict[int, float] | None = None) -> dict[str, np.ndarray]:
    """Packed arrays for the kept rows (ascending), per-molecule fields subset, geometry replaced."""
    rows = np.array(sorted(built), dtype=np.int64)
    n_mol = arrays["molecule_key"].shape[0]
    counts = np.array([built[r][0].size for r in rows], dtype=np.int64)
    out = {"numbers": np.concatenate([built[r][0] for r in rows]).astype(np.uint8),
           "positions": np.concatenate([built[r][1] for r in rows]).astype(np.float32),
           "atom_offsets": np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
           "source_row": rows}
    if rmsd:
        out["rmsd_to_source"] = np.array([rmsd[r] for r in rows], dtype=np.float32)
    for name, value in arrays.items():
        if name in out or name in ("numbers", "positions", "atom_offsets"):
            continue
        out[name] = value[rows] if per_molecule(name, value, n_mol) else value
    return out


def pool_subset(packed: dict[str, np.ndarray], keys: list[str]) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(key, numbers, positions) records of the packed molecules named in keys, in the order of keys."""
    index = {str(k): i for i, k in enumerate(packed["molecule_key"])}
    off = packed["atom_offsets"]
    return [(k, packed["numbers"][off[index[k]]:off[index[k] + 1]], packed["positions"][off[index[k]]:off[index[k] + 1]])
            for k in keys if k in index]


def main() -> None:
    global XTB
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--packed", default="data/processed/qm9gwbse/qm9gwbse_packed.npz")
    parser.add_argument("--identities", default="data/raw/qm9gwbse/qm9_identities.csv")
    parser.add_argument("--xtb", required=True, help="path to the xtb binary")
    parser.add_argument("--start", choices=["smiles", "b3lyp"], default="smiles",
                        help="smiles: rebuild from SMILES; b3lyp: relax the packed geometry (same conformer)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None, help="first N molecules only (smoke tests)")
    parser.add_argument("--out", default="data/processed/qm9gwbse_xtb/qm9gwbse_xtb_packed.npz")
    parser.add_argument("--pool-keys", default=None, help="a pool .npz whose molecule keys select --pool-out")
    parser.add_argument("--pool-out", default=None, help="pool .npz of the rebuilt geometries of those keys")
    args = parser.parse_args()
    XTB = args.xtb
    arrays = dict(np.load(args.packed, allow_pickle=False))
    keys = [str(k) for k in arrays["molecule_key"]]
    offsets = arrays["atom_offsets"]
    n = len(keys) if args.limit is None else min(args.limit, len(keys))
    if args.limit is not None:
        arrays = {k: (v[:n] if per_molecule(k, v, len(keys)) else v) for k, v in arrays.items()}
        arrays["atom_offsets"] = offsets[:n + 1]
        arrays["numbers"] = arrays["numbers"][:offsets[n]]
        arrays["positions"] = arrays["positions"][:offsets[n]]
    if args.start == "smiles":
        with open(args.identities, newline="", encoding="utf-8") as stream:
            smiles = {row["qm9_id"]: row["smiles"] for row in csv.DictReader(stream)}
        worker = _build
        items = [(r, smiles.get(keys[r]), arrays["numbers"][offsets[r]:offsets[r + 1]].astype(np.uint8)) for r in range(n)]
    else:
        worker = _relax
        items = [(r, arrays["numbers"][offsets[r]:offsets[r + 1]].astype(np.uint8),
                  arrays["positions"][offsets[r]:offsets[r + 1]].astype(np.float64)) for r in range(n)]

    built, rmsd, status = {}, {}, Counter()
    started = time.perf_counter()
    with Pool(args.workers) as pool:
        for done, (row, state, geometry, value) in enumerate(pool.imap_unordered(worker, items, chunksize=16), start=1):
            status[state] += 1
            if geometry is not None:
                built[row] = geometry
                if value is not None:
                    rmsd[row] = value
            if done % 5000 == 0:
                print(f"{done}/{n} molecules, {dict(status)}, {time.perf_counter() - started:.0f}s", flush=True)

    out = assemble(arrays, built, rmsd)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **out)
    split = out["split"].astype(str)
    report = {"source": args.packed, "start": args.start, "molecules": n, "kept": int(len(built)), "status": dict(status),
              "kept_by_split": {s: int((split == s).sum()) for s in ("train", "val", "test")},
              "seconds": time.perf_counter() - started}
    if rmsd:
        values = out["rmsd_to_source"]
        report["rmsd_to_source_A"] = {"median": float(np.median(values)), "p90": float(np.quantile(values, 0.9)),
                                      "p99": float(np.quantile(values, 0.99)), "max": float(values.max()),
                                      "above_0.3": int((values > 0.3).sum())}
    if args.pool_out:
        wanted = [str(k) for k in np.load(args.pool_keys, allow_pickle=False)["molecule_key"]]
        records = pool_subset(out, wanted)
        pack(records, args.pool_out)
        report["pool"] = {"path": args.pool_out, "keys_from": args.pool_keys, "wanted": len(wanted), "written": len(records)}
    Path(args.out).with_suffix(".report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
