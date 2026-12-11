#!/usr/bin/env python3
"""Data for the conformer selector (TASK-380): which SMILES-built conformer is the label conformer?

  sample   draws the selector's molecules from QM9GWBSE and writes <out-dir>/sel_train.csv (train split) and
           <out-dir>/sel_dev.csv (val split) as molecule_key, smiles: the input of scripts/build_conformer_pool.py.
           No test-split molecule is drawn; the selector is tested on the E3 molecules of the wave G study.
  rmsd     for a pool built by scripts/build_conformer_pool.py, the all-atom RMSD of every conformer to the
           molecule's label conformer relaxed with GFN2-xTB (scripts/conformer_precision_report.py: matched_rmsd,
           mirror image allowed), written as molecule_key, conf, rmsd_all_A, ... ; and a coverage summary: the
           share of molecules with a conformer within --close of the label among the first 10, 20, 30 conformers.
"""
from __future__ import annotations

import argparse
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from conformer_precision_report import matched_rmsd, unpack

CLOSE = 0.1  # Angstrom: a conformer this close to the label conformer counts as the label conformer


def sample_keys(keys: np.ndarray, split: np.ndarray, has_smiles: set[str], sizes: dict[str, int], seed: int = 0) -> dict[str, list[str]]:
    """Seeded draws without replacement: `sizes` maps a QM9GWBSE split name to the number of molecules wanted."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, n in sizes.items():
        pool = np.array(sorted(str(k) for k, s in zip(keys, split) if str(s) == name and str(k) in has_smiles))
        if n > pool.size:
            raise SystemExit(f"split {name} has {pool.size} molecules with SMILES, fewer than {n}")
        out[name] = sorted(rng.choice(pool, size=n, replace=False).tolist())
    return out


def coverage(rows: list[tuple[str, int, float | None]], close: float = CLOSE, counts: tuple[int, ...] = (10, 20, 30)) -> dict:
    """Share of molecules whose label conformer is among their first n conformers, for each n."""
    best: dict[str, dict[int, float]] = {}
    for key, j, rmsd in rows:
        if rmsd is None:
            continue
        slot = best.setdefault(key, {})
        for n in counts:
            if j < n:
                slot[n] = min(slot.get(n, np.inf), rmsd)
    molecules = len({key for key, _, _ in rows})
    return {"molecules": molecules, "close_A": close,
            "share_with_label_conformer": {str(n): float(np.mean([slot.get(n, np.inf) < close for slot in best.values()]) *
                                                         len(best) / molecules) if molecules else None for n in counts}}


def _task(task):
    key, j, reference, probe = task
    return key, j, matched_rmsd(*reference, *probe)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sample = sub.add_parser("sample")
    sample.add_argument("--packed", default="data/processed/qm9gwbse/qm9gwbse_packed.npz")
    sample.add_argument("--identities", default="data/raw/qm9gwbse/qm9_identities.csv")
    sample.add_argument("--train", type=int, default=8000)
    sample.add_argument("--dev", type=int, default=2000)
    sample.add_argument("--seed", type=int, default=0)
    sample.add_argument("--out-dir", default="data/processed/conformer_selector")
    rmsd = sub.add_parser("rmsd")
    rmsd.add_argument("--pool", required=True, help="conformer pool .npz with keys <molecule_key>:c<j>")
    rmsd.add_argument("--label-packed", default="data/processed/qm9gwbse_xtbsc/qm9gwbse_xtbsc_packed.npz")
    rmsd.add_argument("--out", required=True, help="output CSV")
    rmsd.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    if args.command == "sample":
        q = np.load(args.packed, allow_pickle=False)
        with open(args.identities, newline="", encoding="utf-8") as stream:
            smiles = {row["qm9_id"]: row["smiles"] for row in csv.DictReader(stream)}
        drawn = sample_keys(q["molecule_key"], q["split"], set(smiles), {"train": args.train, "val": args.dev}, args.seed)
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for name, split in (("sel_train", "train"), ("sel_dev", "val")):
            with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["molecule_key", "smiles"])
                writer.writerows([key, smiles[key]] for key in drawn[split])
            print(f"{out / (name + '.csv')}: {len(drawn[split])} molecules of the {split} split")
        return

    conformers = unpack(args.pool)
    wanted = {ck.split(":c")[0] for ck in conformers}
    label = np.load(args.label_packed, allow_pickle=False)
    off, numbers, positions = label["atom_offsets"], label["numbers"], label["positions"]  # read once (see unpack)
    reference = {str(k): (numbers[off[i]:off[i + 1]].copy(), positions[off[i]:off[i + 1]].astype(np.float64))
                 for i, k in enumerate(label["molecule_key"]) if str(k) in wanted}
    del numbers, positions
    tasks = [(ck.split(":c")[0], int(ck.split(":c")[1]), reference[ck.split(":c")[0]], geo)
             for ck, geo in conformers.items() if ck.split(":c")[0] in reference]
    with Pool(args.workers) as pool:
        measured = pool.map(_task, tasks, chunksize=64)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as stream:
        stream.write("molecule_key,conf,rmsd_all_A,rmsd_all_proper_A,rmsd_heavy_A,rmsd_heavy_proper_A\n")
        for key, j, r in measured:
            stream.write(f"{key},{j}," + (",".join(f"{r[k]:.4f}" for k in ("all", "all_proper", "heavy", "heavy_proper")) if r else ",,,") + "\n")
    summary = {"pool": args.pool, "conformers": len(measured), "unmatched": int(sum(r is None for _, _, r in measured)),
               "without_label_geometry": len(wanted) - len(reference),
               **coverage([(key, j, r["all"] if r else None) for key, j, r in measured])}
    Path(str(Path(args.out).with_suffix("")) + ".summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
