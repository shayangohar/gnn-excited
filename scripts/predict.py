#!/usr/bin/env python3
"""Predict excited states of new molecules with the production models: the one inference entry point (TASK-365).

Every input is routed to the recipe validated for its geometry, and the output names the recipe used.

  he5             --xyz at DFT quality (--geometry dft, the default for XYZ). The production ensemble of
                  configs/production.yaml on the supplied geometry. Singlets: the guarded weighted blend of four
                  model families x three seeds. Triplets: the equal blend of the two S+T families.
                  QM9GWBSE test at B3LYP geometries: S-agg 0.045 eV, T-agg 0.046 eV.
  xtb_conformers  --smiles / --smiles-file. --conformers (10) RDKit ETKDGv3 + MMFF94 conformers (seeds 0..N-1),
                  each optimised with GFN2-xTB, predicted by the three UMA models trained on such geometries
                  (checkpoints/uma_qm9gwbse_richind_xtb_s{17,18,19}.pt) and averaged over the conformers.
                  1,973 QM9GWBSE test molecules from SMILES: S-agg about 0.085 eV (KNOW-331, KNOW-338).
  xtb_supplied    --xyz --geometry xtb. The same three models on a supplied GFN2-xTB geometry, one conformer.

Models trained on B3LYP geometries lose most of their accuracy on SMILES-built xTB geometries (the production
blend before he5: S-agg 0.046 -> 0.115 eV, KNOW-308), so SMILES never go to he5. The xTB recipes have no
triplet model: triplets come back as null with the reason, not from a model trained on other geometries.
Inputs are taken as neutral closed-shell molecules.

States are blended per state index first (over seeds, families and conformers); only then are the
(energy, oscillator strength) pairs sorted together by energy. The models predict log1p(f); the output is
f = expm1, clipped at 0. Every input molecule appears in the output: one that cannot be predicted (unreadable
XYZ, unsupported element, short contact, RDKit or xTB failure, every family outside the 0-30 eV guard) has
status "abstained" and a reason.

Steps and their environments on Delta. Run this script in envs/gnn-excited-delta (numpy, RDKit, torch_geometric):
  conformers      RDKit + the xtb binary, in this process (cheap_geometry.embed / xtb_optimize)
  UMA members     scripts/train_uma_qm9gwbse.py in its inference mode (config from
                  make_inference_config.inference_config), started in envs/uma-fairchem the way the sbatch files
                  activate it. The trainer rebuilds each model from its training config, so the packed training
                  files named there must exist.
  ViSNet members  scripts/predict_packed_visnet.py, started with this interpreter
  blend           head_to_head_report.guarded_blend's rule, in this process

Fast path for testing: --device cpu --max-seeds 1 --conformers 2 (a reduced ensemble, flagged in the output).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timezone
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from cheap_geometry import charge_and_multiplicity, embed, pack, xtb_optimize
from head_to_head_report import ENERGY, VALID_EV, guarded_blend, load_production, read_csv_columns

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "gnn-excited-predict-v1"
STRENGTH = [f"log1p_S{i}_f" for i in range(1, 6)]
TRIPLET = [f"T{i}_eV" for i in range(1, 6)]
SINGLET_STATES = [f"S{i}" for i in range(1, 6)]
TRIPLET_STATES = [f"T{i}" for i in range(1, 6)]
SYMBOLS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
           "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu "
           "Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn").split()
ATOMIC_NUMBER = {s: z for z, s in enumerate(SYMBOLS, start=1)}
GW_ELEMENTS = (1, 6, 7, 8, 9)            # QM9GWBSE: the only elements with GW-BSE labels
AUX_ELEMENTS = (5, 14, 15, 16, 17, 35)   # seen only through the TD-DFT aux data of the he families (TASK-287)
MIN_DISTANCE = 0.9   # Angstrom. QM9GWBSE has no contact below 0.96; the distilled ViSNet diverges at 0.75 (KNOW-283)
MAX_HEAVY = 9        # QM9 size: the largest molecule with a GW-BSE training label
CONFORMERS = 10      # the conformer count of the wave G study (KNOW-331)

TRIPLETS_NOT_TRAINED = ("no triplet model was trained on GFN2-xTB geometries; the he5 triplet families were "
                        "trained on B3LYP geometries and are not applied to xTB geometries")
RECIPES = {
    "he5": {
        "models": "he5", "triplets": True, "elements": GW_ELEMENTS + AUX_ELEMENTS,
        "geometry_method": "supplied XYZ used as given (declared DFT quality)",
        "description": "production ensemble he5 (configs/production.yaml): singlets from the guarded weighted blend "
                       "of four model families x three seeds, triplets from the equal blend of the two S+T families",
        "accuracy": "QM9GWBSE test at B3LYP geometries: S-agg 0.045 eV, T-agg 0.046 eV. S1 MAE 0.12 eV on larger "
                    "molecules (OE62L) and 0.18 eV on heavy-element molecules (OE62H)",
    },
    "xtb_conformers": {
        "models": "xtb", "triplets": False, "elements": GW_ELEMENTS,
        "geometry_method": "RDKit ETKDGv3 + MMFF94 conformers (seeds 0..N-1), each optimised with GFN2-xTB",
        "description": "three UMA models trained on SMILES-built GFN2-xTB geometries, averaged over seeds and "
                       "over the conformers",
        "accuracy": "1,973 QM9GWBSE test molecules from SMILES: S-agg about 0.085 eV (one model with 10 conformers "
                    "0.0846; three seeds with one conformer 0.0843; the two together were not measured)",
    },
    "xtb_supplied": {
        "models": "xtb", "triplets": False, "elements": GW_ELEMENTS,
        "geometry_method": "supplied XYZ used as given (declared GFN2-xTB), one conformer",
        "description": "three UMA models trained on SMILES-built GFN2-xTB geometries, averaged over seeds",
        "accuracy": "SMILES-built GFN2-xTB geometries of 1,973 QM9GWBSE test molecules, one conformer: S-agg 0.084 eV",
    },
}

# How each model family predicts a new pool: kind, the trainer config its model is rebuilt from, checkpoints.
# The commands are those of scripts/run_wave_h_infer.sbatch, which ran the twelve he5 singlet members on a pool.
MEMBERS = {
    "he_heads": ("uma", "configs/uma_qm9gwbse_richind_he_heads_s17.yaml", "checkpoints/uma_qm9gwbse_richind_he_heads_s{seed}.pt"),
    "st_he_heads": ("uma", "configs/uma_qm9gwbse_richind_st_he_heads_s17.yaml", "checkpoints/uma_qm9gwbse_richind_st_he_heads_s{seed}.pt"),
    "he_delta": ("uma", "configs/uma_qm9gwbse_richind_he_delta_s17.yaml", "checkpoints/uma_qm9gwbse_richind_he_delta_s{seed}.pt"),
    "uma_richind_st": ("uma", "configs/uma_qm9gwbse_richind_st_s17.yaml", "checkpoints/uma_qm9gwbse_richind_st_s{seed}.pt"),
    "distill": ("visnet", None, "checkpoints/distill_enc_qm9gwbse_finetune_s{seed}.pt"),
    "uma_richind_xtb": ("uma", "configs/uma_qm9gwbse_richind_xtb_s17.yaml", "checkpoints/uma_qm9gwbse_richind_xtb_s{seed}.pt"),
}
XTB_FAMILY = {"family": "uma_richind_xtb", "weight": 1.0, "seeds": [17, 18, 19]}

# scripts/run_wave_i_prep.sbatch use_uma: without $CONDA_PREFIX/lib first, torch loads the system libstdc++ and
# fairchem fails to import (KNOW-219).
UMA_ACTIVATE = """set -eo pipefail
args=("$@"); set --
source /etc/profile.d/modules.sh
module load miniforge3-python
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$UMA_ENV"
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
exec "$CONDA_PREFIX/bin/python" "${args[@]}"
"""


def route(input_type: str, geometry: str = "dft") -> str:
    """Recipe for an input: SMILES always go through xTB conformers, XYZ follows its declared geometry level."""
    if input_type == "smiles":
        return "xtb_conformers"
    return {"dft": "he5", "xtb": "xtb_supplied"}[geometry]


def member_plan(models: str, production: str | Path = ROOT / "configs/production.yaml", max_seeds: int | None = None) -> dict:
    """Families of a model set ('he5' or 'xtb') per part, each with weight, kind, config, seeds and checkpoints.

    max_seeds keeps only the first seeds of every family: a faster ensemble for testing, not the validated one.
    """
    if models == "he5":
        parts = {part: load_production(production, part) for part in ("singlets", "triplets")}
    else:
        parts = {"singlets": [XTB_FAMILY], "triplets": []}
    plan = {}
    for part, families in parts.items():
        plan[part] = []
        for family in families:
            name = family["family"]
            if name not in MEMBERS:
                raise ValueError(f"{production} names family {name!r}, which MEMBERS in scripts/predict.py cannot run")
            kind, config, checkpoint = MEMBERS[name]
            seeds = [int(s) for s in family["seeds"]]
            used = seeds[:max_seeds]
            plan[part].append({"family": name, "weight": float(family["weight"]), "kind": kind, "config": config,
                               "seeds": used, "seeds_available": len(seeds),
                               "checkpoints": [checkpoint.format(seed=s) for s in used]})
    return plan


def recipe_info(name: str, plan: dict, conformers: int = CONFORMERS) -> dict:
    """The recipe as it ran: models, checkpoints, geometry method, measured accuracy, departures from it."""
    recipe = RECIPES[name]

    def members(part):
        return [{k: f[k] for k in ("family", "weight", "kind", "seeds", "checkpoints")} for f in plan[part]]

    notes = []
    if any(len(f["seeds"]) < f["seeds_available"] for part in plan.values() for f in part):
        notes.append("reduced ensemble (--max-seeds): fewer seeds than the validated recipe; for testing only")
    info = {"name": name, "description": recipe["description"], "geometry_method": recipe["geometry_method"],
            "validated_accuracy": recipe["accuracy"], "elements": [symbol(z) for z in sorted(recipe["elements"])],
            "guard_eV": list(VALID_EV), "singlet_members": members("singlets"), "triplet_members": members("triplets"),
            "triplets_note": None if recipe["triplets"] else TRIPLETS_NOT_TRAINED}
    if name == "xtb_conformers":
        info["conformers_requested"] = int(conformers)
        if conformers != CONFORMERS:
            notes.append(f"--conformers {conformers}: the recipe was validated with {CONFORMERS} conformers")
    info["notes"] = notes
    return info


def symbol(z: int) -> str:
    return SYMBOLS[z - 1] if 1 <= z <= len(SYMBOLS) else f"Z={z}"


def parse_xyz(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Atomic numbers and positions (Angstrom) from plain or extended XYZ text holding one molecule.

    Stricter than build_external_testsets.read_xyz: ValueError on a wrong atom count, an unknown element, a
    non-finite coordinate or anything after the first frame, so a damaged file is reported, not half-read.
    """
    lines = text.splitlines()
    try:
        n = int(lines[0].split()[0])
    except (IndexError, ValueError):
        raise ValueError("the first line is not an atom count") from None
    rows = [line.split() for line in lines[2:2 + n]]
    if n < 1 or len(rows) != n or any(len(r) < 4 for r in rows):
        raise ValueError(f"expected {n} atom lines of 'element x y z'")
    if any(line.strip() for line in lines[2 + n:]):
        raise ValueError("text after the first frame (give one molecule per file)")
    numbers = []
    for r in rows:
        z = int(r[0]) if r[0].isdigit() else ATOMIC_NUMBER.get(r[0].capitalize(), 0)
        if not 1 <= z <= len(SYMBOLS):
            raise ValueError(f"unknown element {r[0]!r}")
        numbers.append(z)
    try:
        positions = np.array([[float(v) for v in r[1:4]] for r in rows], dtype=np.float64)
    except ValueError:
        raise ValueError("a coordinate is not a number") from None
    if not np.isfinite(positions).all():
        raise ValueError("a coordinate is not finite")
    return np.array(numbers, dtype=np.uint8), positions


def element_problem(numbers, elements) -> str | None:
    bad = sorted({int(z) for z in numbers} - set(elements))
    if not bad:
        return None
    return (f"unsupported element {' '.join(symbol(z) for z in bad)}: this recipe covers "
            f"{' '.join(symbol(z) for z in sorted(elements))}")


def geometry_problem(numbers: np.ndarray, positions: np.ndarray, elements, min_distance: float = MIN_DISTANCE) -> str | None:
    """Why a supplied geometry is outside what the models were trained on (the abstention reason), or None."""
    reason = element_problem(numbers, elements)
    if reason:
        return reason
    if numbers.size < 2:
        return "a single atom is not a molecule the models were trained on"
    if int(numbers.astype(np.int64).sum()) % 2:
        return "odd electron count: the models were trained on neutral closed-shell molecules"
    delta = positions[:, None, :] - positions[None, :, :]
    shortest = float(np.sqrt((delta ** 2).sum(axis=-1))[np.triu_indices(numbers.size, k=1)].min())
    if shortest < min_distance:
        return (f"shortest interatomic distance {shortest:.2f} A is below {min_distance:g} A; the training data has "
                "none below 0.96 A (KNOW-283)")
    return None


def smiles_problem(smiles: str, elements) -> str | None:
    """Why a SMILES cannot go through the conformer recipe (the abstention reason), or None. Needs RDKit."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return "invalid SMILES: RDKit could not parse it"
    if len(Chem.GetMolFrags(mol)) > 1:
        return "disconnected SMILES: the conformer recipe needs one connected molecule"
    charge, multiplicity = charge_and_multiplicity(smiles)
    if charge != 0 or multiplicity != 1:
        return (f"net charge {charge:+d}, multiplicity {multiplicity}: the models were trained on neutral "
                "closed-shell molecules")
    return element_problem([a.GetAtomicNum() for a in mol.GetAtoms()], elements)


def domain_warnings(numbers: np.ndarray, recipe: str) -> list[str]:
    """Where a molecule leaves the range the recipe's accuracy was measured on."""
    out = []
    heavy = int((numbers > 1).sum())
    if heavy > MAX_HEAVY:
        tail = ("expect larger errors (OE62L S1 MAE 0.12 eV)" if recipe == "he5"
                else "the xTB recipes were validated on QM9-size molecules only")
        out.append(f"{heavy} heavy atoms: the GW-BSE training molecules have at most {MAX_HEAVY}; {tail}")
    aux = sorted({int(z) for z in numbers} & set(AUX_ELEMENTS))
    if aux:
        out.append(f"contains {' '.join(symbol(z) for z in aux)}: no GW-BSE training label has these elements, only "
                   "TD-DFT auxiliary data; expect larger errors (OE62H S1 MAE 0.18 eV)")
    return out


def collect_inputs(xyz: list[str], smiles: list[str], smiles_file: str | None = None) -> list[dict]:
    """Input molecules in command-line order (XYZ files, SMILES, then the SMILES file) with unique ids.

    The SMILES file has one SMILES per line with an optional name after whitespace; lines starting with #
    and a `smiles` header line are skipped.
    """
    items = [{"id": Path(p).stem, "input": {"type": "xyz", "value": str(p)}} for p in xyz]
    items += [{"id": s, "input": {"type": "smiles", "value": s}} for s in smiles]
    if smiles_file:
        for n, line in enumerate(Path(smiles_file).read_text(encoding="utf-8").splitlines()):
            fields = line.split()
            if not fields or fields[0].startswith("#") or (n == 0 and fields[0].lower() == "smiles"):
                continue
            items.append({"id": " ".join(fields[1:]) or fields[0], "input": {"type": "smiles", "value": fields[0]}})
    seen: Counter = Counter()
    for item in items:
        base = item["id"]
        seen[base] += 1
        if seen[base] > 1:
            item["id"] = f"{base}#{seen[base]}"
    return items


def _conformer(task):
    """One ETKDGv3 + MMFF94 conformer optimised with GFN2-xTB: the protocol of scripts/build_conformer_pool.py."""
    index, smiles, seed, xtb = task
    built = embed(smiles, seed=seed, forcefield="MMFF")
    if built is None:
        return index, seed, "embed_failed", None
    numbers, positions = built
    optimised = xtb_optimize(numbers, positions, xtb)
    if optimised is None:
        return index, seed, "xtb_failed", None
    return index, seed, "ok", (numbers, optimised)


def build_conformers(jobs: list[tuple[int, str]], n_conf: int, xtb: str, workers: int = 1) -> dict[int, list[tuple]]:
    """(seed, state, geometry) for conformers 0..n_conf-1 of every (index, smiles) job, keyed by index."""
    tasks = [(index, smiles, seed, xtb) for index, smiles in jobs for seed in range(n_conf)]
    if workers > 1 and len(tasks) > 1:
        with Pool(min(workers, len(tasks))) as pool:
            results = pool.map(_conformer, tasks, chunksize=1)
    else:
        results = [_conformer(task) for task in tasks]
    out: dict[int, list[tuple]] = {index: [] for index, _ in jobs}
    for index, seed, state, geometry in results:
        out[index].append((seed, state, geometry))
    return out


def conformer_outcome(results: list[tuple], requested: int) -> tuple[list[tuple], dict, str | None]:
    """Built conformers [(seed, numbers, positions)], their counts for the output, and why none was built."""
    status = Counter(state for _, state, _ in results)
    built = [(seed, geometry[0], geometry[1]) for seed, state, geometry in sorted(results, key=lambda r: r[0]) if state == "ok"]
    info = {"conformers_requested": int(requested), "conformers_built": len(built),
            "embed_failures": status["embed_failed"], "xtb_failures": status["xtb_failed"]}
    reason = None
    if not built and status["xtb_failed"]:
        reason = (f"GFN2-xTB optimisation failed or did not converge for all {status['xtb_failed']} embedded conformers"
                  + (f" (RDKit embedding failed for the other {status['embed_failed']})" if status["embed_failed"] else ""))
    elif not built:
        reason = f"RDKit could not embed a 3D conformer (ETKDGv3, {requested} seeds)"
    return built, info, reason


def member_arrays(paths: list[Path], columns: list[str], keys: list[str]) -> np.ndarray:
    """(seeds, pool rows, columns): one family's predictions, rows in pool order."""
    tables = [read_csv_columns(path, [f"prediction_{c}" for c in columns]) for path in paths]
    for path, table in zip(paths, tables):
        missing = [k for k in keys if k not in table]
        if missing:
            raise RuntimeError(f"{path} has no prediction for {len(missing)} pool molecules (first: {missing[0]})")
    return np.stack([np.stack([table[k] for k in keys]) for table in tables])


def blend_rows(energy: list[np.ndarray], weights: list[float], strength: list[np.ndarray] | None = None,
               valid_ev: tuple[float, float] = VALID_EV) -> dict[str, np.ndarray]:
    """Guarded weighted blend per pool row and per state index. Nothing is sorted here.

    energy[f] is (seeds, rows, states) for family f; strength[f] the matching log1p oscillator strengths.
    The rule is head_to_head_report.guarded_blend's: a family whose seed-mean energies for a row are non-finite
    or outside valid_ev is dropped for that row and the other weights renormalised. The strengths get the
    weights of the energies, so a pair stays the blend of one state index. Returns energy and strength
    (rows, states; NaN where every family was dropped), kept (families, rows), family_energy (the unguarded
    family means) and members (every seed of every family, rows, states; NaN where its family was dropped).
    """
    means = np.stack([np.mean(e, axis=0) for e in energy])
    kept = np.all(np.isfinite(means) & (means >= valid_ev[0]) & (means <= valid_ev[1]), axis=2)
    w = np.asarray(weights, dtype=float)[:, None] * kept
    total = w.sum(axis=0)
    w = w / np.where(total > 0, total, np.nan)
    out = {"energy": np.einsum("fr,frs->rs", w, np.where(kept[..., None], means, 0.0)), "kept": kept,
           "family_energy": means,
           "members": np.concatenate([np.where(kept[f][None, :, None], e, np.nan) for f, e in enumerate(energy)])}
    if strength is not None:
        strength_means = np.stack([np.mean(s, axis=0) for s in strength])
        out["strength"] = np.einsum("fr,frs->rs", w, np.where(kept[..., None], strength_means, 0.0))
    return out


def assert_matches_guarded_blend(energy: list[np.ndarray], weights: list[float], blended: np.ndarray,
                                 valid_ev: tuple[float, float] = VALID_EV) -> None:
    """The validated blend is head_to_head_report.guarded_blend, which sorts the energies on their own.
    The paired blend, once sorted, must be the same numbers; fail loudly if the two ever drift apart."""
    rows = list(range(blended.shape[0]))
    groups = [[dict(zip(rows, seed)) for seed in family] for family in energy]
    reference, _ = guarded_blend(groups, list(weights), rows, valid_ev)
    if not np.allclose(np.sort(blended, axis=1), reference, equal_nan=True):
        raise RuntimeError("paired blend disagrees with head_to_head_report.guarded_blend")


def _floats(values) -> list[float | None]:
    return [round(float(v), 6) if np.isfinite(v) else None for v in values]


def empty_part(status: str, reason: str | None, states: list[str], strengths: bool) -> dict:
    """A part (singlets or triplets) without values: abstained, or not offered by the recipe."""
    part = {"status": status, "reason": reason, "states": list(states), "energy_eV": None}
    if strengths:
        part["oscillator_strength"] = None
    part.update(ensemble_std_eV=None, conformer_std_eV=None, members=0, conformers_used=0, families_dropped=[])
    return part


def part_record(blend: dict[str, np.ndarray], rows: list[int], families: list[str], states: list[str],
                valid_ev: tuple[float, float] = VALID_EV) -> dict:
    """One molecule's states from its pool rows (one row per conformer).

    Rows where every family failed the guard are left out. The rest are averaged per state index, and only
    then are the (energy, strength) pairs sorted together by energy; the spreads follow the same order.
    conformer_std_eV is the spread of each energy over the conformers used. ensemble_std_eV is its spread over
    the member models (every seed of every family kept; a member's value is its mean over the conformers).
    A spread over fewer than two values is None.
    """
    rows = np.asarray(rows, dtype=np.int64)
    energy = blend["energy"][rows]
    used = np.isfinite(energy).all(axis=1)
    if not used.any():
        raw = blend["family_energy"][:, rows, :]
        finite = raw[np.isfinite(raw)]
        span = f"family means span {finite.min():.2f} to {finite.max():.2f} eV" if finite.size else "no finite prediction"
        return empty_part("abstained", f"every model family failed the {valid_ev[0]:g}-{valid_ev[1]:g} eV energy guard "
                                       f"({span})", states, "strength" in blend)
    energy = energy[used]
    mean = energy.mean(axis=0)
    order = np.argsort(mean, kind="stable")
    part = empty_part("ok", None, states, "strength" in blend)
    part["energy_eV"] = _floats(mean[order])
    if "strength" in blend:
        part["oscillator_strength"] = _floats(np.clip(np.expm1(blend["strength"][rows][used].mean(axis=0)), 0.0, None)[order])
    members = blend["members"][:, rows[used], :]                 # (members, conformers used, states)
    present = np.isfinite(members).all(axis=2)
    counts = present.sum(axis=1)
    member_mean = np.where(present[..., None], members, 0.0).sum(axis=1)[counts > 0] / counts[counts > 0][:, None]
    part["ensemble_std_eV"] = _floats(member_mean.std(axis=0)[order]) if member_mean.shape[0] > 1 else None
    part["conformer_std_eV"] = _floats(energy.std(axis=0)[order]) if energy.shape[0] > 1 else None
    part["members"] = int(member_mean.shape[0])
    part["conformers_used"] = int(energy.shape[0])
    part["families_dropped"] = [name for name, ok in zip(families, blend["kept"][:, rows[used]].all(axis=1)) if not ok]
    return part


def molecule_record(mol: dict) -> dict:
    """The output entry of one molecule. A molecule without a prediction still appears, with the reason."""
    recipe = RECIPES[mol["recipe"]]
    reason = mol.get("reason") or "no prediction was produced"
    singlets = mol.get("singlets") or empty_part("abstained", reason, SINGLET_STATES, True)
    if recipe["triplets"]:
        triplets = mol.get("triplets") or empty_part("abstained", reason, TRIPLET_STATES, False)
    else:
        triplets = empty_part("not_available", TRIPLETS_NOT_TRAINED, TRIPLET_STATES, False)
    warnings = list(mol.get("warnings", []))
    built = len(mol.get("conformers", []))
    ok = singlets["status"] == "ok"
    for name, part in (("singlets", singlets), ("triplets", triplets)):
        if part["status"] == "abstained" and ok:
            warnings.append(f"{name}: {part['reason']}")
        if part["status"] != "ok":
            continue
        if part["families_dropped"]:
            warnings.append(f"{name}: {', '.join(part['families_dropped'])} failed the energy guard and was left out of the blend")
        if part["conformers_used"] < built:
            warnings.append(f"{name}: {built - part['conformers_used']} of {built} conformers failed the energy guard")
    return {"id": mol["id"], "input": mol["input"], "status": "ok" if ok else "abstained",
            "reason": None if ok else singlets["reason"], "recipe": mol["recipe"],
            "geometry": {**mol["geometry"], "conformers": singlets["conformers_used"]},
            "singlets": singlets, "triplets": triplets, "warnings": warnings}


def build_document(molecules: list[dict], recipes: dict[str, dict], arguments: dict) -> dict:
    records = [molecule_record(mol) for mol in molecules]
    predicted = sum(r["status"] == "ok" for r in records)
    return {"schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "arguments": arguments, "recipes": recipes, "molecules": records,
            "summary": {"molecules": len(records), "predicted": predicted, "abstained": len(records) - predicted,
                        "triplets_predicted": sum(r["triplets"]["status"] == "ok" for r in records),
                        "by_recipe": dict(Counter(r["recipe"] for r in records))}}


def csv_table(document: dict) -> tuple[list[str], list[list]]:
    """One row per molecule: the JSON's states and spreads as flat columns, empty where there is no value."""
    def cells(values):
        return ["" if v is None else v for v in (values or [None] * 5)]

    n = range(1, 6)
    header = ["id", "input_type", "input", "status", "reason", "recipe", "geometry_method", "conformers",
              *[f"S{i}_eV" for i in n], *[f"S{i}_f" for i in n], *[f"S{i}_ensemble_std_eV" for i in n],
              *[f"S{i}_conformer_std_eV" for i in n], "triplet_status", "triplet_reason",
              *[f"T{i}_eV" for i in n], *[f"T{i}_ensemble_std_eV" for i in n], "warnings"]
    rows = []
    for m in document["molecules"]:
        s, t = m["singlets"], m["triplets"]
        rows.append([m["id"], m["input"]["type"], m["input"]["value"], m["status"], m["reason"] or "", m["recipe"],
                     m["geometry"]["method"], m["geometry"]["conformers"],
                     *cells(s["energy_eV"]), *cells(s["oscillator_strength"]), *cells(s["ensemble_std_eV"]),
                     *cells(s["conformer_std_eV"]), t["status"], t["reason"] or "",
                     *cells(t["energy_eV"]), *cells(t["ensemble_std_eV"]), " | ".join(m["warnings"])])
    return header, rows


def _outside_venv() -> dict[str, str]:
    """os.environ without the calling virtual environment (as after `deactivate`), for a step run in another one."""
    env = dict(os.environ)
    roots = {env.pop("VIRTUAL_ENV", None), sys.prefix if sys.prefix != sys.base_prefix else None} - {None}
    drop = {str(Path(root) / "bin") for root in roots}
    env["PATH"] = os.pathsep.join(p for p in env.get("PATH", "").split(os.pathsep) if p.rstrip("/") not in drop)
    return env


def uma_command(args) -> tuple[list[str], dict[str, str]]:
    """Command prefix and environment that run a Python script in the UMA environment (torch + fairchem)."""
    env = _outside_venv()
    if args.uma_python:
        lib = str(Path(os.path.abspath(args.uma_python)).parents[1] / "lib")
        env["LD_LIBRARY_PATH"] = lib + (os.pathsep + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        return [args.uma_python], env
    env["UMA_ENV"] = str(args.uma_env)
    return ["bash", "-c", UMA_ACTIVATE, "uma_env"], env


def run_step(label: str, command: list[str], env: dict[str, str]) -> None:
    """Run one pipeline step from the repository root; its output goes to stderr, a failure stops the run."""
    print(f"[predict] {label}", file=sys.stderr, flush=True)
    result = subprocess.run(command, cwd=ROOT, env=env, stdout=sys.stderr)
    if result.returncode != 0:
        raise SystemExit(f"[predict] {label} failed with exit code {result.returncode}")


def run_family(family: dict, pool: Path, out_dir: Path, args) -> list[Path]:
    """One family's seeds predict the pool with the existing batch scripts; one prediction CSV per seed.

    uma     scripts/train_uma_qm9gwbse.py in its inference mode, in the UMA environment
    visnet  scripts/predict_packed_visnet.py with --visnet-python (this interpreter by default)
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    outs = [out_dir / f"{family['family']}_s{seed}.csv" for seed in family["seeds"]]
    for out in outs:
        out.unlink(missing_ok=True)   # never read a file left by an earlier run
    if family["kind"] == "uma":
        import yaml

        from make_inference_config import inference_config

        config = yaml.safe_load((ROOT / family["config"]).read_text(encoding="utf-8"))
        config = inference_config(config, str(pool), list(family["checkpoints"]), [str(o) for o in outs], args.batch_size)
        config["training"].update(device=args.device, num_workers=args.num_workers)
        config_path = out_dir / f"{family['family']}.inference.yaml"
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        command, env = uma_command(args)
        command = [*command, "scripts/train_uma_qm9gwbse.py", "--config", str(config_path)]
    else:
        command = [args.visnet_python, "scripts/predict_packed_visnet.py", "--pool", str(pool),
                   "--batch-size", str(args.batch_size), "--num-workers", str(args.num_workers)]
        for checkpoint, out in zip(family["checkpoints"], outs):
            command += ["--checkpoint", checkpoint, "--out", str(out)]
        env = dict(os.environ)
        if args.device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""   # predict_packed_visnet.py takes a GPU whenever one is visible
    run_step(f"{family['family']} ({family['kind']}, seeds {family['seeds']}, {args.device})", command, env)
    missing = [str(out) for out in outs if not out.exists()]
    if missing:
        raise SystemExit(f"[predict] {family['family']} wrote no predictions: {missing}")
    return outs


def available_cpus() -> int:
    return len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1


def find_xtb(path: str | None) -> str | None:
    """The xtb binary: --xtb, $XTB, PATH, then ~/software/xtb/bin/xtb (where the Delta sbatch files find it)."""
    for candidate in (path, os.environ.get("XTB"), shutil.which("xtb"), str(Path.home() / "software/xtb/bin/xtb")):
        if candidate and os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def preflight(model_sets: set[str], smiles: bool, args) -> None:
    """Stop before any work if a piece of an environment is missing. Resolves args.xtb for SMILES inputs."""
    if smiles:
        if importlib.util.find_spec("rdkit") is None:
            raise SystemExit("[predict] SMILES inputs need RDKit: run this script in envs/gnn-excited-delta")
        args.xtb = find_xtb(args.xtb)
        if args.xtb is None:
            raise SystemExit("[predict] SMILES inputs need the xtb binary: pass --xtb or set $XTB")
    if importlib.util.find_spec("yaml") is None:
        raise SystemExit("[predict] PyYAML is missing: run this script in envs/gnn-excited-delta")
    if args.uma_python:
        if not Path(args.uma_python).exists():
            raise SystemExit(f"[predict] --uma-python {args.uma_python} does not exist")
    elif not Path("/etc/profile.d/modules.sh").exists() or not Path(args.uma_env).is_dir():
        raise SystemExit(f"[predict] cannot activate the UMA environment {args.uma_env} (no environment modules or "
                         "no such directory): pass --uma-python, the interpreter of an environment with fairchem")
    own = os.path.abspath(args.visnet_python) == os.path.abspath(sys.executable)
    if "he5" in model_sets and own and importlib.util.find_spec("torch_geometric") is None:
        raise SystemExit("[predict] he5 needs torch_geometric for its ViSNet family: run this script in "
                         "envs/gnn-excited-delta or pass --visnet-python")


def predict_model_set(models: str, plan: dict, members: list[dict], work: Path, args) -> None:
    """Pack the geometries of one model set into a pool, run its families and fill each molecule's parts."""
    entries, rows_of = [], {}
    for n, mol in enumerate(members):
        for seed, numbers, positions in mol["conformers"]:
            rows_of.setdefault(n, []).append(len(entries))
            entries.append((f"m{n}:c{seed}", numbers, positions))
    keys = [entry[0] for entry in entries]
    pool = work / f"{models}_pool.npz"
    pack(entries, pool)
    families = {}
    for family in (f for part in ("singlets", "triplets") for f in plan[part]):
        if families.setdefault(family["family"], family)["checkpoints"] != family["checkpoints"]:
            raise ValueError(f"{family['family']} has different seeds for singlets and triplets; it is run once for both")
    print(f"[predict] {models}: {len(rows_of)} molecules, {len(keys)} geometries, "
          f"{sum(len(f['seeds']) for f in families.values())} member models", file=sys.stderr, flush=True)
    csvs = {name: run_family(family, pool, work / models, args) for name, family in families.items()}
    for part, columns, states in (("singlets", ENERGY, SINGLET_STATES), ("triplets", TRIPLET, TRIPLET_STATES)):
        if not plan[part]:
            continue
        names = [f["family"] for f in plan[part]]
        weights = [f["weight"] for f in plan[part]]
        energy = [member_arrays(csvs[name], columns, keys) for name in names]
        strength = [member_arrays(csvs[name], STRENGTH, keys) for name in names] if part == "singlets" else None
        blend = blend_rows(energy, weights, strength)
        assert_matches_guarded_blend(energy, weights, blend["energy"])
        for n, rows in rows_of.items():
            members[n][part] = part_record(blend, rows, names, states)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--xyz", nargs="+", action="extend", default=[], help="XYZ files, one molecule each")
    parser.add_argument("--smiles", nargs="+", action="extend", default=[], help="SMILES strings")
    parser.add_argument("--smiles-file", help="one SMILES per line, an optional name after whitespace")
    parser.add_argument("--geometry", choices=["dft", "xtb"], default="dft",
                        help="level of the --xyz geometries: dft -> he5, xtb -> the xTB-trained models")
    parser.add_argument("--out", help="output JSON (default: stdout)")
    parser.add_argument("--csv", help="also write one row per molecule to this CSV")
    parser.add_argument("--conformers", type=int, default=CONFORMERS, help="conformers per SMILES (validated: 10)")
    parser.add_argument("--max-seeds", type=int, default=None, help="first N seeds of each family only (testing)")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--production", default=str(ROOT / "configs/production.yaml"), help="he5 spec")
    parser.add_argument("--xtb", default=None, help="xtb binary (default: $XTB, PATH, ~/software/xtb/bin/xtb)")
    parser.add_argument("--workers", type=int, default=None, help="processes for the conformer builds (default: all cores)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4, help="DataLoader workers of each member run")
    parser.add_argument("--min-distance", type=float, default=MIN_DISTANCE,
                        help="abstain on an XYZ with a shorter interatomic distance (Angstrom); 0 disables")
    parser.add_argument("--work-dir", help="keep the pools, inference configs and member CSVs here (default: a temp dir)")
    parser.add_argument("--uma-env", default=str(ROOT / "envs/uma-fairchem"), help="conda prefix of the UMA environment")
    parser.add_argument("--uma-python", help="run the UMA members with this interpreter instead of activating --uma-env")
    parser.add_argument("--visnet-python", default=sys.executable, help="interpreter with torch_geometric (default: this one)")
    args = parser.parse_args(argv)
    if args.conformers < 1 or (args.max_seeds is not None and args.max_seeds < 1):
        parser.error("--conformers and --max-seeds must be at least 1")
    molecules = collect_inputs(args.xyz, args.smiles, args.smiles_file)
    if not molecules:
        parser.error("give --xyz, --smiles or --smiles-file")
    args.visnet_python = os.path.abspath(args.visnet_python)   # the steps run from the repository root
    args.uma_python = os.path.abspath(args.uma_python) if args.uma_python else None
    for mol in molecules:
        mol["recipe"] = route(mol["input"]["type"], args.geometry)
        mol["geometry"] = {"method": RECIPES[mol["recipe"]]["geometry_method"], "atoms": None, "heavy_atoms": None}
        mol.update(reason=None, warnings=[], conformers=[])
    model_sets = {RECIPES[mol["recipe"]]["models"] for mol in molecules}
    preflight(model_sets, any(mol["input"]["type"] == "smiles" for mol in molecules), args)

    jobs = []
    for n, mol in enumerate(molecules):
        elements = RECIPES[mol["recipe"]]["elements"]
        if mol["input"]["type"] == "smiles":
            mol["reason"] = smiles_problem(mol["input"]["value"], elements)
            if mol["reason"] is None:
                jobs.append((n, mol["input"]["value"]))
            continue
        try:
            numbers, positions = parse_xyz(Path(mol["input"]["value"]).read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError) as exc:
            mol["reason"] = f"could not read the XYZ file: {exc}"
            continue
        mol["geometry"].update(atoms=int(numbers.size), heavy_atoms=int((numbers > 1).sum()))
        mol["reason"] = geometry_problem(numbers, positions, elements, args.min_distance)
        if mol["reason"] is None:
            mol["conformers"] = [(0, numbers, positions)]
            mol["warnings"] += domain_warnings(numbers, mol["recipe"])
    if jobs:
        workers = args.workers or available_cpus()
        print(f"[predict] building {args.conformers} conformers for {len(jobs)} SMILES ({workers} processes)",
              file=sys.stderr, flush=True)
        for n, results in build_conformers(jobs, args.conformers, args.xtb, workers).items():
            mol = molecules[n]
            mol["conformers"], info, mol["reason"] = conformer_outcome(results, args.conformers)
            mol["geometry"].update(info)
            if mol["conformers"]:
                numbers = mol["conformers"][0][1]
                mol["geometry"].update(atoms=int(numbers.size), heavy_atoms=int((numbers > 1).sum()))
                mol["warnings"] += domain_warnings(numbers, mol["recipe"])
                if len(mol["conformers"]) < args.conformers:
                    mol["warnings"].append(f"{len(mol['conformers'])} of {args.conformers} conformers were built "
                                           f"(RDKit failures {info['embed_failures']}, xTB failures {info['xtb_failures']})")

    to_run = {RECIPES[mol["recipe"]]["models"] for mol in molecules if mol["conformers"]}
    work = Path(args.work_dir or tempfile.mkdtemp(prefix="predict_")).resolve()
    work.mkdir(parents=True, exist_ok=True)
    try:
        plans = {models: member_plan(models, args.production, args.max_seeds) for models in sorted(model_sets)}
        for models in sorted(to_run):
            members = [mol for mol in molecules if RECIPES[mol["recipe"]]["models"] == models and mol["conformers"]]
            predict_model_set(models, plans[models], members, work, args)
    finally:
        if not args.work_dir:
            shutil.rmtree(work, ignore_errors=True)

    recipes = {name: recipe_info(name, plans[RECIPES[name]["models"]], args.conformers)
               for name in sorted({mol["recipe"] for mol in molecules})}
    arguments = {"geometry": args.geometry, "conformers": args.conformers, "max_seeds": args.max_seeds,
                 "device": args.device, "min_distance": args.min_distance}
    document = build_document(molecules, recipes, arguments)
    text = json.dumps(document, indent=2, allow_nan=False) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    if args.csv:
        header, rows = csv_table(document)
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
    for record in document["molecules"]:
        s = record["singlets"]
        detail = (f"S1 {s['energy_eV'][0]:.3f} eV, f {s['oscillator_strength'][0]}" if record["status"] == "ok"
                  else record["reason"])
        print(f"[predict] {record['id']}: {record['recipe']}, {record['status']}: {detail}", file=sys.stderr)
    print(f"[predict] {json.dumps(document['summary'])}" + (f" -> {args.out}" if args.out else ""), file=sys.stderr)


if __name__ == "__main__":
    main()
