#!/usr/bin/env python3
"""How close to the label conformer must a generated geometry be? (TASK-377, conformer step 1)

The same-conformer model (trained on label conformers relaxed with GFN2-xTB) reaches S-agg 0.0595 when it is
given the label conformer, and the current SMILES pipeline (xTB-trained model, mean over the built conformers)
reaches 0.0846. A geometry generator would sit in between. This report uses the SMILES-built conformers that
already exist as stand-ins for generator outputs of different quality: each has a known distance to the label
conformer.

Per conformer: the all-atom RMSD to the label conformer (data/processed/cheap_geometry/pool_xtbsc.npz). Atoms
are matched through the symmetries of the heavy-atom graph, with the best assignment of the hydrogens on each
heavy atom. The primary RMSD allows a mirror image (a mirror image has the same spectrum); the proper-rotation
RMSD is reported too.

Per RMSD bin and per molecule with a conformer in the bin:
  target     the --target model's S-agg on those conformers (mean over them)
  label      the --target model's S-agg on the label conformer (--label-pred)
  pipeline   the --pipeline model's S-agg with its prediction averaged over all the molecule's conformers
with paired bootstrap intervals over molecules for target - label and target - pipeline. `decision` applies
the rule written in TASK-377 before the run.
"""
from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from head_to_head_report import ENERGY, paired_bootstrap, read_csv_columns

PRED = [f"prediction_{c}" for c in ENERGY]
EDGES = (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, np.inf)
MIN_MOLECULES = 30     # a bin with fewer molecules does not count for R*
GO_RSTAR, GO_GAIN, STOP_RSTAR = 0.2, 0.0085, 0.1
MAX_MATCHES = 2000


def bin_label(i: int) -> str:
    return f"{EDGES[i]:g}+" if np.isinf(EDGES[i + 1]) else f"{EDGES[i]:g}-{EDGES[i + 1]:g}"


def kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(mirror-allowed, proper-rotation) best-fit RMSD of two matched coordinate sets."""
    a, b = a - a.mean(axis=0), b - b.mean(axis=0)
    u, s, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    base = (a ** 2).sum() + (b ** 2).sum()
    mirror = base - 2 * (s[0] + s[1] + s[2])
    proper = base - 2 * (s[0] + s[1] + d * s[2])
    return float(np.sqrt(max(mirror, 0.0) / len(a))), float(np.sqrt(max(proper, 0.0) / len(a)))


def _graph(numbers: np.ndarray, positions: np.ndarray):
    """(heavy-atom RDKit mol, original index of each heavy atom, hydrogens on each heavy atom) from distances."""
    from rdkit import Chem
    from rdkit.Chem import rdDetermineBonds

    table = Chem.GetPeriodicTable()
    block = f"{len(numbers)}\n\n" + "\n".join(f"{table.GetElementSymbol(int(z))} {x:.6f} {y:.6f} {w:.6f}"
                                              for z, (x, y, w) in zip(numbers, positions))
    mol = Chem.MolFromXYZBlock(block)
    rdDetermineBonds.DetermineConnectivity(mol)
    heavy = [i for i, z in enumerate(numbers) if z > 1]
    position = {i: n for n, i in enumerate(heavy)}
    hydrogens: list[list[int]] = [[] for _ in heavy]
    for i, z in enumerate(numbers):
        if z == 1:
            parents = [n.GetIdx() for n in mol.GetAtomWithIdx(i).GetNeighbors() if n.GetAtomicNum() > 1]
            if len(parents) != 1:
                return None  # a free or bridging hydrogen: no unique parent
            hydrogens[position[parents[0]]].append(i)
    editable = Chem.RWMol(mol)
    for i in sorted((i for i, z in enumerate(numbers) if z == 1), reverse=True):
        editable.RemoveAtom(i)
    core = editable.GetMol()
    core.UpdatePropertyCache(strict=False)
    return core, heavy, hydrogens


def matched_rmsd(numbers_ref, positions_ref, numbers_prb, positions_prb, max_matches: int = MAX_MATCHES) -> dict | None:
    """All-atom and heavy-atom RMSD of a probe geometry to a reference geometry of the same molecule.

    The atom orders may differ. Returns None if the two connectivity graphs differ. Every symmetry of the
    heavy-atom graph is tried; for each, the hydrogens on a heavy atom are assigned to minimise their squared
    distance after the heavy-atom fit, and the full set is then refitted.
    """
    if sorted(np.asarray(numbers_ref).tolist()) != sorted(np.asarray(numbers_prb).tolist()):
        return None
    try:
        ref, prb = _graph(numbers_ref, positions_ref), _graph(numbers_prb, positions_prb)
    except Exception:
        return None
    if ref is None or prb is None:
        return None
    (ref_mol, ref_heavy, ref_h), (prb_mol, prb_heavy, prb_h) = ref, prb
    if ref_mol.GetNumAtoms() != prb_mol.GetNumAtoms():
        return None
    matches = ref_mol.GetSubstructMatches(prb_mol, uniquify=False, useChirality=False, maxMatches=max_matches)
    pr, pp = np.asarray(positions_ref, dtype=np.float64), np.asarray(positions_prb, dtype=np.float64)
    best = None
    for match in matches:  # match[i] = index in the reference heavy mol of probe heavy atom i
        if any(len(prb_h[i]) != len(ref_h[j]) for i, j in enumerate(match)):
            continue
        ref_idx = [ref_heavy[j] for j in match]
        a, b = pp[prb_heavy], pr[ref_idx]
        groups = [(prb_h[i], ref_h[j]) for i, j in enumerate(match) if prb_h[i]]
        ca, cb = a.mean(axis=0), b.mean(axis=0)
        spread = np.linalg.svd(a - ca, compute_uv=False) if len(a) >= 3 else np.zeros(3)
        orders = []  # candidate (probe order, reference order) of the hydrogens
        if spread[1] < 0.05:
            # Fewer than three heavy atoms, or all on a line: the heavy atoms do not fix the orientation, so every
            # combination of per-atom hydrogen assignments is tried (methane 24, ethane 36).
            choices = [list(itertools.permutations(range(len(hr)))) for _, hr in groups]
            if int(np.prod([len(c) for c in choices], dtype=np.float64)) > 5000:
                continue
            for combo in itertools.product(*choices):
                orders.append(([h for hp, _ in groups for h in hp], [hr[n] for (_, hr), perm in zip(groups, combo) for n in perm]))
        else:
            u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
            sign = np.sign(np.linalg.det(u @ vt))
            for flip in (sign, -sign):  # the proper fit of the heavy atoms, then the mirrored one
                rotation = u @ np.diag([1.0, 1.0, flip]) @ vt
                order_p, order_r = [], []
                for hp, hr in groups:
                    moved = (pp[hp] - ca) @ rotation + cb
                    cost = ((moved[:, None, :] - pr[hr][None, :, :]) ** 2).sum(axis=2)
                    perm = min(itertools.permutations(range(len(hr))), key=lambda p: sum(cost[n, p[n]] for n in range(len(hp))))
                    order_p += hp
                    order_r += [hr[n] for n in perm]
                orders.append((order_p, order_r))
        mirror_heavy, proper_heavy = kabsch_rmsd(a, b) if len(a) >= 2 else (0.0, 0.0)
        for order_p, order_r in orders:
            mirror_all, proper_all = kabsch_rmsd(pp[list(prb_heavy) + order_p], pr[ref_idx + order_r])
            row = {"all": mirror_all, "all_proper": proper_all, "heavy": mirror_heavy, "heavy_proper": proper_heavy}
            best = row if best is None else {k: min(best[k], row[k]) for k in row}
    return best


def _rmsd_task(task):
    key, j, reference, probe = task
    return key, j, matched_rmsd(*reference, *probe)


def decide(rows: list[dict]) -> dict:
    """The TASK-377 rule on the bin rows (each: upper_A, molecules, target_minus_pipeline, its ci95)."""
    r_star, gain = 0.0, None
    for row in rows:
        if row["molecules"] < MIN_MOLECULES or not np.isfinite(row["upper_A"]):
            continue
        if not row["target_minus_pipeline_ci95"][1] < 0:
            break
        r_star = row["upper_A"]
    for row in rows:
        if row["upper_A"] == GO_RSTAR and row["molecules"] >= MIN_MOLECULES:
            gain = -row["target_minus_pipeline_eV"]
    if r_star >= GO_RSTAR and gain is not None and gain >= GO_GAIN:
        verdict = "go_build_generator"
    elif r_star < STOP_RSTAR:
        verdict = "stop_cheap_path"
    else:
        verdict = "between_decide_with_user"
    return {"r_star_A": r_star, "gain_at_0.1_0.2_eV": gain, "go_needs": {"r_star_A": GO_RSTAR, "gain_eV": GO_GAIN},
            "stop_below_A": STOP_RSTAR, "decision": verdict}


def unpack(path: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    pool = np.load(path, allow_pickle=False)
    # Each array is read once and each slice is copied. Indexing the archive inside the loop re-reads the whole
    # array per molecule, and a slice of it keeps that whole array alive (the selector build ran out of memory).
    off, numbers, positions = pool["atom_offsets"], pool["numbers"], pool["positions"]
    return {str(k): (numbers[off[i]:off[i + 1]].copy(), positions[off[i]:off[i + 1]].astype(np.float64))
            for i, k in enumerate(pool["molecule_key"])}


def named(items: list[str]) -> dict[str, str]:
    return dict(item.split("=", 1) for item in items)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conformers", default="data/processed/conformers/pool_xtb_conf.npz")
    parser.add_argument("--label-pool", default="data/processed/cheap_geometry/pool_xtbsc.npz")
    parser.add_argument("--packed", default="data/processed/qm9gwbse/qm9gwbse_packed.npz")
    parser.add_argument("--pred", action="append", required=True, help="name=csv of a model's predictions on the conformer pool")
    parser.add_argument("--label-pred", action="append", default=[], help="name=csv of the same model on the label pool")
    parser.add_argument("--target", default="xtbsc_trained", help="the model that would read generated geometries")
    parser.add_argument("--pipeline", default="xtb_trained", help="the model of the current pipeline (mean over conformers)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rmsd-csv", default="data/processed/conformers/rmsd_to_label.csv")
    parser.add_argument("--report", default="runs/conformer_precision_report.json")
    args = parser.parse_args()

    conformers, label_geo = unpack(args.conformers), unpack(args.label_pool)
    q = np.load(args.packed, allow_pickle=False)
    cols = [str(c) for c in q["target_columns"]]
    wanted = set(label_geo)
    labels = {str(k): t for k, t in zip(q["molecule_key"], q["targets"][:, [cols.index(c) for c in ENERGY]].astype(float))
              if str(k) in wanted}
    preds = {name: read_csv_columns(path, PRED) for name, path in named(args.pred).items()}
    label_preds = {name: read_csv_columns(path, PRED) for name, path in named(args.label_pred).items()}
    if args.target not in preds or args.pipeline not in preds or args.target not in label_preds:
        raise SystemExit("--target needs --pred and --label-pred entries, --pipeline needs a --pred entry")

    tasks = [(ck.split(":c")[0], int(ck.split(":c")[1]), label_geo[ck.split(":c")[0]], geo)
             for ck, geo in conformers.items() if ck.split(":c")[0] in label_geo and all(ck in p for p in preds.values())]
    with Pool(args.workers) as pool:
        measured = pool.map(_rmsd_task, tasks, chunksize=64)
    Path(args.rmsd_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.rmsd_csv, "w", encoding="utf-8") as stream:
        stream.write("molecule_key,conf,rmsd_all_A,rmsd_all_proper_A,rmsd_heavy_A,rmsd_heavy_proper_A\n")
        for key, j, r in measured:
            stream.write(f"{key},{j}," + (",".join(f"{r[k]:.4f}" for k in ("all", "all_proper", "heavy", "heavy_proper")) if r else ",,,") + "\n")

    def error(pred: np.ndarray, key: str) -> float:
        return float(np.abs(np.sort(pred) - labels[key]).mean())

    per: dict[str, list[dict]] = defaultdict(list)
    for key, j, r in measured:
        if r is None or key not in labels:
            continue
        per[key].append({"j": j, **r, **{name: error(p[f"{key}:c{j}"], key) for name, p in preds.items()}})
    keys = sorted(k for k in per if k in label_preds[args.target])
    label_err = {k: error(label_preds[args.target][k], k) for k in keys}
    pipeline_err = {k: error(np.mean([np.sort(preds[args.pipeline][f"{k}:c{c['j']}"]) for c in per[k]], axis=0), k) for k in keys}
    n_conf = sum(len(per[k]) for k in keys)

    def table(metric: str) -> list[dict]:
        rows = []
        for b in range(len(EDGES) - 1):
            members = {k: [c for c in per[k] if EDGES[b] <= c[metric] < EDGES[b + 1]] for k in keys}
            members = {k: v for k, v in members.items() if v}
            if not members:
                continue
            ks = sorted(members)
            target = np.array([np.mean([c[args.target] for c in members[k]]) for k in ks])
            label = np.array([label_err[k] for k in ks])
            pipeline = np.array([pipeline_err[k] for k in ks])
            row = {"rmsd_A": bin_label(b), "upper_A": float(EDGES[b + 1]), "molecules": len(ks),
                   "conformers": int(sum(len(v) for v in members.values())),
                   "target_eV": float(target.mean()), "label_conformer_eV": float(label.mean()), "pipeline_eV": float(pipeline.mean()),
                   "target_minus_label_eV": float((target - label).mean()),
                   "target_minus_label_ci95": paired_bootstrap(target, label) if len(ks) > 1 else [float("nan")] * 2,
                   "target_minus_pipeline_eV": float((target - pipeline).mean()),
                   "target_minus_pipeline_ci95": paired_bootstrap(target, pipeline) if len(ks) > 1 else [float("nan")] * 2,
                   "other_models_eV": {name: float(np.mean([np.mean([c[name] for c in members[k]]) for k in ks]))
                                       for name in preds if name != args.target}}
            rows.append(row)
        return rows

    closest = {k: min(per[k], key=lambda c: c["all"]) for k in keys}
    oracle = {"target_on_closest_conformer_eV": float(np.mean([closest[k][args.target] for k in keys])),
              "median_closest_rmsd_A": float(np.median([closest[k]["all"] for k in keys])), "within": {}}
    for limit in (0.05, 0.1, 0.2, 0.3, 0.5):
        ks = [k for k in keys if closest[k]["all"] < limit]
        if ks:
            oracle["within"][f"{limit:g}"] = {
                "share_of_molecules": len(ks) / len(keys),
                "target_on_closest_eV": float(np.mean([closest[k][args.target] for k in ks])),
                "label_conformer_eV": float(np.mean([label_err[k] for k in ks])),
                "pipeline_eV": float(np.mean([pipeline_err[k] for k in ks]))}
    c0 = {k: next((c for c in per[k] if c["j"] == 0), None) for k in keys}
    with_c0 = [k for k in keys if c0[k] is not None]
    rows = table("all")
    report = {"task": "TASK-377", "target": args.target, "pipeline": args.pipeline, "molecules": len(keys), "conformers": n_conf,
              "unmatched_conformers": int(sum(r is None for _, _, r in measured)),
              "reference": {"target_on_label_conformer_eV": float(np.mean(list(label_err.values()))),
                            "pipeline_eV": float(np.mean(list(pipeline_err.values()))),
                            "target_on_conformer_0_eV": float(np.mean([c0[k][args.target] for k in with_c0])),
                            "median_rmsd_conformer_0_A": float(np.median([c0[k]["all"] for k in with_c0])),
                            "median_rmsd_all_conformers_A": float(np.median([c["all"] for k in keys for c in per[k]])),
                            "mirror_changes_rmsd_share": float(np.mean([c["all_proper"] - c["all"] > 0.05 for k in keys for c in per[k]]))},
              "by_all_atom_rmsd": rows, "by_all_atom_rmsd_proper": table("all_proper"), "by_heavy_atom_rmsd": table("heavy"),
              "oracle": oracle, "decision": decide(rows)}
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{len(keys)} molecules, {n_conf} conformers ({report['unmatched_conformers']} unmatched); reference {json.dumps(report['reference'])}")
    for title, section in (("all-atom RMSD, mirror allowed", "by_all_atom_rmsd"), ("all-atom RMSD, proper", "by_all_atom_rmsd_proper"),
                           ("heavy-atom RMSD", "by_heavy_atom_rmsd")):
        print(title)
        for row in report[section]:
            a, b = row["target_minus_label_ci95"], row["target_minus_pipeline_ci95"]
            print(f"  {row['rmsd_A']:>9s} A  mol {row['molecules']:4d} conf {row['conformers']:5d}  target {row['target_eV']:.4f}  "
                  f"label {row['label_conformer_eV']:.4f}  pipeline {row['pipeline_eV']:.4f}  "
                  f"t-label {row['target_minus_label_eV']:+.4f} [{a[0]:+.4f}, {a[1]:+.4f}]  "
                  f"t-pipe {row['target_minus_pipeline_eV']:+.4f} [{b[0]:+.4f}, {b[1]:+.4f}]  others {json.dumps({k: round(v, 4) for k, v in row['other_models_eV'].items()})}")
    print("oracle " + json.dumps(oracle))
    print("DECISION " + json.dumps(report["decision"]))


if __name__ == "__main__":
    main()
