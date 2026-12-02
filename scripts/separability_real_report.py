#!/usr/bin/env python3
"""Does production's S1 error grow on real molecules with separate pi-systems? (TASK-351, DOC-327 D3)

H3 (KNOW-346) put two molecules 50 A apart and found the pooled readout blends their spectra: S1 comes out
0.50 eV too high. A real molecule can hold two chromophores joined by a saturated linker. If the readout
blends them the same way, its S1 error should be larger and too high there. This script checks that on the
external dev half (configs/splits/external_dev_test.csv; the test half stays locked, KNOW-330), with the
predictions that already exist (runs/head_to_head/ext_*.csv). No training.

  pi-system    a connected component over double, triple, aromatic and conjugated bonds (heavy atoms),
               from RDKit DetermineBonds on the pool geometry (charge 0); failures are counted and dropped
  chromophore  a pi-system with at least --min-atoms atoms (6; --sensitivity-atoms 4 is also reported)
  groups       0, 1 or 2+ chromophores

Primary model: the he5 singlet blend (guarded, as in head_to_head_report.py). Secondary: distill alone
(pure mean pooling) and he_heads alone. The pre-registered rule (TASK-351): pooled over PC9, OE62L and
OE62H, among molecules with at least one chromophore, regress S1 |error| on [2+ chromophores, heavy atoms,
set dummies]. Fund D3 step 2 only if the 2+ coefficient is at least 0.02 eV with a bootstrap 95% CI above 0
and the same regression on the signed S1 error gives a positive coefficient. Otherwise close D3 as a
reported limitation.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

from head_to_head_report import ENERGY, blend_sorted, family_predictions, guarded_blend, load_production

PRIMARY_SETS = ("PC9", "OE62L", "OE62H")
THRESHOLD_EV = 0.02


def components(n_atoms: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    """Connected components (atom index lists, largest first) of the graph made by `edges`; isolated atoms
    are not components."""
    adj: dict[int, set[int]] = {}
    for i, j in edges:
        adj.setdefault(i, set()).add(j)
        adj.setdefault(j, set()).add(i)
    seen, out = set(), []
    for start in sorted(adj):
        if start in seen:
            continue
        stack, comp = [start], []
        seen.add(start)
        while stack:
            a = stack.pop()
            comp.append(a)
            for b in adj[a]:
                if b not in seen:
                    seen.add(b)
                    stack.append(b)
        out.append(sorted(comp))
    return sorted(out, key=len, reverse=True)


def pi_systems(numbers: np.ndarray, positions: np.ndarray) -> list[list[int]]:
    """pi-systems of one molecule from its geometry. Raises if RDKit cannot assign bond orders."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds

    table = Chem.GetPeriodicTable()
    block = f"{len(numbers)}\n\n" + "\n".join(
        f"{table.GetElementSymbol(int(z))} {x:.6f} {y:.6f} {w:.6f}" for z, (x, y, w) in zip(numbers, positions))
    mol = Chem.MolFromXYZBlock(block)
    if mol is None:
        raise ValueError("MolFromXYZBlock failed")
    rdDetermineBonds.DetermineBonds(mol, charge=0)
    Chem.SanitizeMol(mol)
    pi_types = {Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC}
    edges = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()
             if b.GetBondType() in pi_types or b.GetIsAromatic() or b.GetIsConjugated()]
    return components(mol.GetNumAtoms(), edges)


def _perceive(args):
    key, numbers, positions = args
    try:
        return key, [len(c) for c in pi_systems(numbers, positions)], None
    except Exception as exc:  # noqa: BLE001 - any RDKit failure drops the molecule
        return key, None, f"{type(exc).__name__}: {exc}"[:200]


def perceive_all(items: list[tuple[str, np.ndarray, np.ndarray]], workers: int, timeout: float) -> dict[str, dict]:
    """molecule_key -> {"sizes": [...]} or {"error": ...}; a molecule that takes longer than `timeout` s fails."""
    out = {}
    with mp.Pool(workers) as pool:
        pending = [(item[0], pool.apply_async(_perceive, (item,))) for item in items]
        for key, result in pending:
            try:
                _, sizes, error = result.get(timeout=timeout)
            except mp.TimeoutError:
                sizes, error = None, f"timeout {timeout}s"
            out[key] = {"sizes": sizes} if sizes is not None else {"error": error}
        pool.terminate()
    return out


def ols_coef(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(x, y, rcond=None)[0]


def adjusted_effect(y: np.ndarray, multi: np.ndarray, heavy: np.ndarray, sets: list[str], n_boot: int = 2000,
                    seed: int = 0) -> dict:
    """Coefficient of `multi` in y ~ 1 + multi + heavy atoms + set dummies, with a molecule bootstrap 95% CI."""
    names = sorted(set(sets))
    x = np.column_stack([np.ones_like(y), multi.astype(float), heavy.astype(float)]
                        + [np.array([s == n for s in sets], dtype=float) for n in names[1:]])
    coef = float(ols_coef(y, x)[1])
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, y.size, y.size)
        if multi[idx].all() or not multi[idx].any():
            continue
        boots.append(float(ols_coef(y[idx], x[idx])[1]))
    return {"coef_eV": coef, "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "n": int(y.size), "n_multi": int(multi.sum())}


def group_rows(err: np.ndarray, n_chrom: np.ndarray, mask: np.ndarray) -> dict:
    rows = {}
    for name, sel in (("0", n_chrom == 0), ("1", n_chrom == 1), ("2+", n_chrom >= 2)):
        m = sel & mask
        rows[name] = {"n": int(m.sum()), "S1_mae_eV": float(np.abs(err[m]).mean()) if m.any() else None,
                      "S1_signed_eV": float(err[m].mean()) if m.any() else None}
    return rows


def analyse(err: np.ndarray, n_chrom: np.ndarray, heavy: np.ndarray, sets: list[str], largest_frac: np.ndarray) -> dict:
    sets_arr = np.array(sets)
    out = {"by_set": {s: group_rows(err, n_chrom, sets_arr == s) for s in sorted(set(sets))}}
    primary = np.isin(sets_arr, PRIMARY_SETS)
    out["pooled_primary"] = group_rows(err, n_chrom, primary)
    m = primary & (n_chrom >= 1)
    multi = n_chrom[m] >= 2
    if multi.any() and not multi.all():
        out["adjusted_abs"] = adjusted_effect(np.abs(err[m]), multi, heavy[m], list(sets_arr[m]))
        out["adjusted_signed"] = adjusted_effect(err[m], multi, heavy[m], list(sets_arr[m]))
        out["unadjusted_abs_diff_eV"] = float(np.abs(err[m][multi]).mean() - np.abs(err[m][~multi]).mean())
    ok = primary & np.isfinite(largest_frac)
    if ok.sum() > 10:
        ranks = [np.argsort(np.argsort(v)) for v in (largest_frac[ok], err[ok])]
        out["spearman_signed_err_vs_largest_pi_fraction"] = float(np.corrcoef(*ranks)[0, 1])
    return out


def verdict(result: dict) -> dict:
    a, s = result.get("adjusted_abs"), result.get("adjusted_signed")
    if not a or not s:
        return {"decision": "undetermined", "reason": "too few molecules in a group"}
    fund = a["coef_eV"] >= THRESHOLD_EV and a["ci95"][0] > 0 and s["coef_eV"] > 0
    return {"decision": "fund_d3_step2" if fund else "close_d3_as_limitation",
            "abs_coef_eV": a["coef_eV"], "abs_ci95": a["ci95"], "signed_coef_eV": s["coef_eV"], "threshold_eV": THRESHOLD_EV}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", default="data/processed/external_testsets/labels.csv")
    parser.add_argument("--pool", default="data/processed/external_testsets/pool.npz")
    parser.add_argument("--split", default="configs/splits/external_dev_test.csv")
    parser.add_argument("--production", default="configs/production.yaml")
    parser.add_argument("--min-atoms", type=int, default=6)
    parser.add_argument("--sensitivity-atoms", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--report", default="runs/separability_real_report.json")
    parser.add_argument("--molecules-csv", default="runs/separability_real_molecules.csv")
    args = parser.parse_args()

    with open(args.split, newline="", encoding="utf-8") as stream:
        dev = {r["molecule_key"] for r in csv.DictReader(stream) if r["half"] == "dev"}
    with open(args.labels, newline="", encoding="utf-8") as stream:
        labels = {r["molecule_key"]: r for r in csv.DictReader(stream) if r["molecule_key"] in dev}
    keys = sorted(labels)
    pool = np.load(args.pool, allow_pickle=False)
    pool_index = {str(k): i for i, k in enumerate(pool["molecule_key"])}
    off = pool["atom_offsets"]
    items = []
    for k in keys:
        i = pool_index[k]
        items.append((k, pool["numbers"][off[i]:off[i + 1]], pool["positions"][off[i]:off[i + 1]].astype(np.float64)))
    perceived = perceive_all(items, args.workers, args.timeout)
    ok_keys = [k for k in keys if "sizes" in perceived[k]]
    failures = {k: perceived[k]["error"] for k in keys if "error" in perceived[k]}

    families = load_production(args.production)
    pred_cols = [f"prediction_{c}" for c in ENERGY]
    groups = [family_predictions(f, "external", pred_cols) for f in families]
    production, guarded = guarded_blend(groups, [float(f["weight"]) for f in families], ok_keys)
    by_family = {f["family"]: g for f, g in zip(families, groups)}
    preds = {"production": production[:, 0],
             "distill": blend_sorted([by_family["distill"]], [1.0], ok_keys)[:, 0],
             "he_heads": blend_sorted([by_family["he_heads"]], [1.0], ok_keys)[:, 0]}

    s1 = np.array([float(labels[k]["S1_eV"]) for k in ok_keys])
    heavy = np.array([int(labels[k]["heavy_atoms"]) for k in ok_keys])
    sets = [labels[k]["set"] for k in ok_keys]
    sizes = [perceived[k]["sizes"] for k in ok_keys]
    largest_frac = np.array([s[0] / h if s else 0.0 for s, h in zip(sizes, heavy)])

    report = {"half": "dev", "molecules": len(keys), "perceived": len(ok_keys), "failures": len(failures),
              "failures_by_set": {s: sum(k.split(":")[0] == s for k in failures) for s in sorted({k.split(":")[0] for k in failures})},
              "failure_examples": dict(list(failures.items())[:10]), "guarded_molecules": guarded,
              "min_atoms": args.min_atoms, "sensitivity_atoms": args.sensitivity_atoms, "results": {}}
    for threshold in (args.min_atoms, args.sensitivity_atoms):
        n_chrom = np.array([sum(n >= threshold for n in s) for s in sizes])
        for model, pred in preds.items():
            res = analyse(pred - s1, n_chrom, heavy, sets, largest_frac)
            if model == "production":
                res["verdict"] = verdict(res)
            report["results"][f"min{threshold}/{model}"] = res
    report["decision"] = report["results"][f"min{args.min_atoms}/production"]["verdict"]

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with open(args.molecules_csv, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["molecule_key", "set", "heavy_atoms", "pi_system_sizes", f"chromophores_min{args.min_atoms}",
                         "S1_eV", "production_S1_eV", "distill_S1_eV", "he_heads_S1_eV"])
        for i, k in enumerate(ok_keys):
            writer.writerow([k, sets[i], heavy[i], "-".join(map(str, sizes[i])), sum(n >= args.min_atoms for n in sizes[i]),
                             f"{s1[i]:.4f}", *(f"{preds[m][i]:.4f}" for m in ("production", "distill", "he_heads"))])

    print(f"dev molecules {len(keys)}, perceived {len(ok_keys)}, failures {len(failures)} {report['failures_by_set']}")
    for name, res in report["results"].items():
        pooled = res["pooled_primary"]
        cells = "  ".join(f"{g}: n={r['n']} mae={r['S1_mae_eV'] if r['S1_mae_eV'] is None else round(r['S1_mae_eV'], 4)} "
                          f"signed={r['S1_signed_eV'] if r['S1_signed_eV'] is None else round(r['S1_signed_eV'], 4)}"
                          for g, r in pooled.items())
        adj = res.get("adjusted_abs")
        sgn = res.get("adjusted_signed")
        print(f"{name:22s} {cells}"
              + (f"  adj|err| {adj['coef_eV']:+.4f} [{adj['ci95'][0]:+.4f}, {adj['ci95'][1]:+.4f}]" if adj else "")
              + (f"  adj signed {sgn['coef_eV']:+.4f} [{sgn['ci95'][0]:+.4f}, {sgn['ci95'][1]:+.4f}]" if sgn else "")
              + (f"  rho(frac) {res['spearman_signed_err_vs_largest_pi_fraction']:+.3f}"
                 if "spearman_signed_err_vs_largest_pi_fraction" in res else ""))
    print("DECISION", json.dumps(report["decision"]))


if __name__ == "__main__":
    main()
