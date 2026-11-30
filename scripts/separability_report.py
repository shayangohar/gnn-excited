#!/usr/bin/env python3
"""Label-free separability test of the production blend (TASK-344, DOC-327 D3 step 1).

For two molecules A and B far apart, the excitation spectrum is the sorted union of the two spectra. This
compares each model's prediction for the non-interacting dimer A+B (scripts/build_dimer_pool.py) with the
sorted union of ITS OWN predictions for A and B, so no label is involved. Reported for the production blend
(configs/production.yaml, guarded and sorted as in production) and for each family alone:

  vs_union            mean |dimer - lowest five of union(A, B)|: the separability error
  vs_weighted_mean    the same against the atom-count-weighted mean of the A and B predictions, which is what
                      mean pooling of unchanged per-atom features would roughly give
  self dimers (A+A)   |dimer - A|: zero for mean/std pooling unless the backbone changes its features

For scale it also scores the monomers against the QM9GWBSE labels, and the dimers against the union of the
labels (the true spectrum of a non-interacting pair, ignoring charge-transfer states between the two).
The control compares each member's monomer predictions with its stored QM9GWBSE test predictions.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from head_to_head_report import ENERGY, blend_sorted, guarded_blend, load_production, read_csv_columns

PRED = [f"prediction_{c}" for c in ENERGY]


def sorted_union(a: np.ndarray, b: np.ndarray, n: int = 5) -> np.ndarray:
    """Lowest n of the union of two sets of energies, per row."""
    return np.sort(np.concatenate([a, b], axis=1), axis=1)[:, :n]


def bootstrap_mean(values: np.ndarray, n_boot: int = 2000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    means = np.array([values[rng.integers(0, values.size, values.size)].mean() for _ in range(n_boot)])
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def separability(dimer: np.ndarray, mono_a: np.ndarray, mono_b: np.ndarray, natoms_a: np.ndarray, natoms_b: np.ndarray) -> dict:
    """Dimer predictions against the sorted union and against the atom-weighted mean of the monomer predictions."""
    union = sorted_union(mono_a, mono_b)
    err = np.abs(dimer - union)
    w = (natoms_a / (natoms_a + natoms_b))[:, None]
    weighted = np.sort(w * mono_a + (1.0 - w) * mono_b, axis=1)
    return {"n": int(dimer.shape[0]),
            "vs_union_S_agg_eV": float(err.mean()), "vs_union_S_agg_ci95": bootstrap_mean(err.mean(axis=1)),
            "vs_union_per_state_eV": err.mean(axis=0).round(5).tolist(),
            "vs_union_S1_signed_eV": float((dimer[:, 0] - union[:, 0]).mean()),
            "vs_union_S1_above_0.1_eV_fraction": float((err[:, 0] > 0.1).mean()),
            "vs_weighted_mean_S_agg_eV": float(np.abs(dimer - weighted).mean()),
            "union_vs_weighted_mean_S_agg_eV": float(np.abs(union - weighted).mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--production", default="configs/production.yaml")
    parser.add_argument("--pairs", default="data/processed/separability/pairs.csv")
    parser.add_argument("--pred-pattern", default="runs/separability/{family}_s{seed}.csv")
    parser.add_argument("--packed", default="data/processed/qm9gwbse/qm9gwbse_packed.npz")
    parser.add_argument("--report", default="runs/separability_report.json")
    args = parser.parse_args()
    families = load_production(args.production)
    weights = [float(f["weight"]) for f in families]
    groups = [[read_csv_columns(args.pred_pattern.format(family=f["family"], seed=s), PRED) for s in f["seeds"]] for f in families]
    with open(args.pairs, newline="", encoding="utf-8") as stream:
        table = list(csv.DictReader(stream))
    q = np.load(args.packed, allow_pickle=False)
    cols = [str(c) for c in q["target_columns"]]
    labels = dict(zip([str(k) for k in q["molecule_key"]], q["targets"][:, [cols.index(c) for c in ENERGY]].astype(float)))

    report = {"production": args.production, "weights": {f["family"]: w for f, w in zip(families, weights)}, "control": {}}
    monomers = sorted({r[c] for r in table for c in ("key_a", "key_b")})
    for family, group in zip(families, groups):
        for seed, pool_pred in zip(family["seeds"], group):
            stored = read_csv_columns(family["test"].format(seed=seed), PRED)
            diff = np.abs(np.array([pool_pred[f"m:{k}"] for k in monomers]) - np.array([stored[k] for k in monomers]))
            report["control"][f"{family['family']}_s{seed}"] = {"max_abs_diff_eV": float(diff.max()), "mean_abs_diff_eV": float(diff.mean())}

    def predictions(name: str, keys: list[str]) -> np.ndarray:
        if name == "production":
            return guarded_blend(groups, weights, keys)[0]
        return blend_sorted([groups[[f["family"] for f in families].index(name)]], [1.0], keys)

    names = ["production"] + [f["family"] for f in families]
    for kind in ("pair", "self"):
        rows = [r for r in table if r["kind"] == kind]
        if not rows:
            continue
        na, nb = (np.array([float(r[c]) for r in rows]) for c in ("natoms_a", "natoms_b"))
        section = {}
        for name in names:
            dimer = predictions(name, [r["pair_key"] for r in rows])
            mono_a = predictions(name, [f"m:{r['key_a']}" for r in rows])
            mono_b = predictions(name, [f"m:{r['key_b']}" for r in rows])
            row = separability(dimer, mono_a, mono_b, na, nb)
            if kind == "self":
                row["dimer_vs_monomer_S_agg_eV"] = float(np.abs(dimer - mono_a).mean())
                row["dimer_vs_monomer_max_eV"] = float(np.abs(dimer - mono_a).max())
            label_a = np.array([labels[r["key_a"]] for r in rows])
            label_b = np.array([labels[r["key_b"]] for r in rows])
            row["monomer_vs_labels_S_agg_eV"] = float(np.abs(np.concatenate([mono_a - label_a, mono_b - label_b])).mean())
            row["dimer_vs_label_union_S_agg_eV"] = float(np.abs(dimer - sorted_union(label_a, label_b)).mean())
            row["own_union_vs_label_union_S_agg_eV"] = float(np.abs(sorted_union(mono_a, mono_b) - sorted_union(label_a, label_b)).mean())
            section[name] = row
        report[kind] = section
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("control max |pool - stored| (eV):", {k: round(v["max_abs_diff_eV"], 5) for k, v in report["control"].items()})
    for kind in ("pair", "self"):
        if kind in report:
            print(f"{kind} dimers")
            for name, row in report[kind].items():
                ci = row["vs_union_S_agg_ci95"]
                extra = f"  dimer-vs-monomer {row['dimer_vs_monomer_S_agg_eV']:.4f}" if kind == "self" else ""
                print(f"  {name:14s} vs union {row['vs_union_S_agg_eV']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]  S1 signed {row['vs_union_S1_signed_eV']:+.4f}"
                      f"  vs weighted mean {row['vs_weighted_mean_S_agg_eV']:.4f}  monomer vs labels {row['monomer_vs_labels_S_agg_eV']:.4f}"
                      f"  dimer vs label union {row['dimer_vs_label_union_S_agg_eV']:.4f}{extra}")


if __name__ == "__main__":
    main()
