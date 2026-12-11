#!/usr/bin/env python3
"""Fresh benchmarks, locked before any scoring (TASK-367, KNOW-366): QUEST 2025 and BenchmarkSet1500.

  build   writes configs/benchmarks/<name>.lock.json from the raw data in data/raw/benchmarks: the molecule
          list, each molecule's group or split, the reference state each metric uses, the rules, the checksums
          of the raw files and a sha256 over all of it. It reads no model prediction.
  verify  recomputes a lock's sha256 and the checksums of the raw files it names.
  score   compares scripts/predict.py output with the reference values by the locked rules. The final scoring
          (QUEST; the BenchmarkSet1500 test split) needs --confirm-final, is run once per reported result and
          refuses to overwrite its report.

QUEST 2025 (arXiv 2506.11590, github.com/pfloos/QUESTDB; reference TBE/AVTZ, vertical absorption)
  kept       MAIN, CHROM and BIO entries that are neutral closed-shell (even electron count) at the registry's
             default geometry, with elements scripts/predict.py accepts for he5 and a geometry it does not refuse
  groups     primary: 10 or more heavy atoms (larger than any QM9GWBSE molecule)
             small_heavy_element: fewer, with an element beyond H C N O F
             small_chonf: fewer, H C N O F only; `qm9gwbse` says whether the molecule is in QM9GWBSE
  S1, T1     the lowest listed singlet / triplet by TBE/AVTZ (by the Spin field, not the State label), scored only
             if its V/R tag is V. Fluorescence records are not used.
  secondary  the lowest listed valence singlets (at most 5) assigned one-to-one to the predicted S1-S5 at the
             least total error (an optimistic bound); f of S1 where QUEST has it; the Safe = Y subset
BenchmarkSet1500 (doi 10.1039/d6ta04292a, PSDI record ffxg4-z2e65; reference SC-NEVPT2(8,8)/def2-TZVPP)
  kept       molecules with he5 elements and a geometry predict.py does not refuse, outside the project's external
             pools (no OE62 pool molecule of the same CSD refcode family) and outside QM9GWBSE
  split      by sha256 of the refcode family: shot_pool 1/2, dev 1/4, test 1/4 (locked). Three nested few-shot
             draws of the shot pool at k = 25, 100, 400 are stored in the lock.
  metrics    S1 and T1 (also S2, T2) MAE, signed error and Spearman rank correlation
Route for both: scripts/predict.py --xyz (he5) on the benchmark's own geometries.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from build_oe62h_shots import nested_shots
from predict import AUX_ELEMENTS, GW_ELEMENTS, MIN_DISTANCE, geometry_problem, parse_xyz, symbol

ELEMENTS = tuple(sorted(GW_ELEMENTS + AUX_ELEMENTS))
CHONF = set(GW_ELEMENTS)
PRIMARY_HEAVY = 10
QUEST_SUBSETS = ("MAIN", "CHROM", "BIO")
QUEST_TBE = "TBE/AVTZ"
# Entry label -> xyz stem where they differ (as data, from the QUESTDB website build's alias table).
QUEST_ALIASES = {
    "Carbon dioxyde": "carbon_dioxide", "Criegee Interm.": "Criegee_intermediate", "Napthoquinone": "naphthoquinone",
    "Nitrodimethylaniline": "nitrodimethylaniniline", "Dimethylaminobenzonitrile": "dimethylaminobenzonitrile_1",
    "Dimethylaminobenzonitrile (twisted)": "dimethylaminobenzonitrile_2", "Indacene (C2h)": "indacene_1",
    "Indacene (D2h)": "indacene_2", "Pentalene": "pentalene_1", "Pentalene (D2h)": "pentalene_2",
    "Phenyl-pyrrole": "phenyl-pyrrole_1", "Phenyl-pyrrole (twisted)": "phenyl-pyrrole_2",
}
BS1500_REFERENCE = {"S1": "NEVPT2_E(S1)", "S2": "NEVPT2_E(S2)", "T1": "NEVPT2_E(T1)", "T2": "NEVPT2_E(T2)"}
BS1500_KS = (25, 100, 400)
BS1500_DRAWS = 3
SPLITS = ("shot_pool", "shot_pool", "dev", "test")


def sha256_file(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def lock_sha256(lock: dict) -> str:
    """sha256 of the lock without its own `sha256` and `locked_utc` fields, as canonical JSON."""
    body = {k: v for k, v in lock.items() if k not in ("sha256", "locked_utc")}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def formula(numbers) -> str:
    counts = Counter(symbol(int(z)) for z in numbers)
    order = (["C"] + (["H"] if "H" in counts else []) + sorted(k for k in counts if k not in ("C", "H"))) if "C" in counts else sorted(counts)
    return "".join(k + (str(counts[k]) if counts[k] > 1 else "") for k in order)


def group_of(numbers) -> str:
    heavy = int((np.asarray(numbers) > 1).sum())
    if heavy >= PRIMARY_HEAVY:
        return "primary"
    return "small_chonf" if {int(z) for z in numbers} <= CHONF else "small_heavy_element"


def reason_class(reason: str) -> str:
    """A reason without its molecule-specific detail, for the exclusion counts."""
    for prefix, name in (("unsupported element", "unsupported element"), ("shortest interatomic distance", "short contact"),
                         ("unreadable xyz", "unreadable xyz"), ("non-default geometry", "non-default geometry")):
        if reason.startswith(prefix):
            return name
    return reason.split(":")[0].split(" (")[0]


def strip_stereo(inchi: str) -> str:
    """An InChI without its stereo layers (/b /t /m /s): the identity used for overlap checks."""
    return "/".join(part for part in inchi.strip().split("/") if part[:1] not in ("b", "t", "m", "s"))


# ---------------------------------------------------------------- QUEST

def _norm(label: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", label).lower() if c.isalnum())


def is_fluorescence(record: dict) -> bool:
    return "FL" in str(record.get("Special ?", "")).split() or "[F]" in str(record.get("State", ""))


def quest_geometries(registry: dict) -> list[dict]:
    """Registry entries with a neutral-molecule xyz file: id, species, xyz path, stem, variant, default flag."""
    return [{"id": gid, "species": e["species"], "xyz": e["xyz"], "stem": Path(e["xyz"]).stem,
             "variant": e.get("variant") or "", "default": bool(e.get("default"))}
            for gid, e in registry["geometries"].items() if e["xyz"].startswith("geometries/xyz/")]


def quest_geometry_for(label: str, geometries: list[dict]) -> dict:
    """The ground-state geometry of an entry label (excited-state variants, ES*, are for fluorescence)."""
    label = label.strip()
    if label in QUEST_ALIASES:
        found = [g for g in geometries if _norm(g["stem"]) == _norm(QUEST_ALIASES[label])]
    else:
        found = [g for g in geometries if _norm(label) in (_norm(g["stem"]), _norm(g["species"]))]
        exact = {g["species"] for g in found if g["stem"].casefold() == label.casefold()}
        if exact:
            found = [g for g in found if g["species"] in exact]
    found = [g for g in found if not g["variant"].startswith("ES")]
    if len(found) != 1:
        raise ValueError(f"QUEST entry {label!r} maps to {len(found)} geometries: {[g['stem'] for g in found]}")
    return found[0]


def lowest_state(records: list[dict], spin: int) -> tuple[int, dict] | None:
    """(index in the entry's JSON array, record) of the lowest TBE/AVTZ absorption state of one spin."""
    states = [(i, r) for i, r in enumerate(records)
              if r.get("Spin") == spin and not is_fluorescence(r) and isinstance(r.get(QUEST_TBE), (int, float))]
    return min(states, key=lambda item: (item[1][QUEST_TBE], item[0])) if states else None


def valence_singlets(records: list[dict], limit: int = 5) -> list[int]:
    """Indices of the lowest `limit` listed valence singlets, by TBE/AVTZ."""
    states = [(r[QUEST_TBE], i) for i, r in enumerate(records)
              if r.get("Spin") == 1 and r.get("V/R") == "V" and not is_fluorescence(r) and isinstance(r.get(QUEST_TBE), (int, float))]
    return [i for _, i in sorted(states)[:limit]]


def _reference(found: tuple[int, dict] | None) -> dict | None:
    if found is None:
        return None
    index, record = found
    return {"index": index, "state": str(record["State"]).strip(), "character": record.get("V/R", ""),
            "scored": record.get("V/R") == "V"}


def quest_entry(label: str, subset: str, records: list[dict], geometry: dict, numbers, positions) -> tuple[dict | None, str | None]:
    """(lock entry, None) for a kept QUEST entry, or (None, reason) for an excluded one."""
    if int(np.asarray(numbers, dtype=np.int64).sum()) % 2:
        return None, "charged (odd electron count as a neutral molecule)"
    if geometry["variant"] and not geometry["default"]:
        return None, f"non-default geometry ({geometry['variant']})"
    problem = geometry_problem(np.asarray(numbers), np.asarray(positions), ELEMENTS, MIN_DISTANCE)
    if problem:
        return None, problem
    s1, t1 = _reference(lowest_state(records, 1)), _reference(lowest_state(records, 3))
    if s1 is None and t1 is None:
        return None, "no singlet or triplet absorption state listed"
    return {"id": geometry["stem"], "name": label.strip(), "subset": subset, "formula": formula(numbers),
            "heavy_atoms": int((np.asarray(numbers) > 1).sum()), "elements": sorted({symbol(int(z)) for z in numbers}),
            "group": group_of(numbers), "xyz": geometry["xyz"], "S1": s1, "T1": t1,
            "valence_singlets": valence_singlets(records)}, None


def xyz_inchi(numbers, positions) -> str | None:
    """Stereo-free InChI perceived from a neutral geometry with RDKit, or None if perception fails."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdDetermineBonds

    RDLogger.DisableLog("rdApp.*")
    block = f"{len(numbers)}\n\n" + "\n".join(f"{symbol(int(z))} {x:.6f} {y:.6f} {w:.6f}" for z, (x, y, w) in zip(numbers, positions))
    try:
        mol = Chem.MolFromXYZBlock(block)
        rdDetermineBonds.DetermineBonds(mol, charge=0)
        inchi = Chem.MolToInchi(mol)
    except Exception:  # RDKit raises several types when a bond order cannot be assigned
        return None
    return strip_stereo(inchi) if inchi else None


def qm9gwbse_inchi_index(identities_csv: str, packed_path: str) -> dict[str, str]:
    """Stereo-free InChI -> QM9GWBSE molecule key, for the QM9 molecules that are in the packed QM9GWBSE file."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    keys = {str(k) for k in np.load(packed_path, allow_pickle=False)["molecule_key"]}
    index = {}
    with open(identities_csv, newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["qm9_id"] not in keys:
                continue
            mol = Chem.MolFromSmiles(row["smiles"])
            inchi = Chem.MolToInchi(mol) if mol is not None else None
            if inchi:
                index.setdefault(strip_stereo(inchi), row["qm9_id"])
    return index


def build_quest(raw: Path, identity: dict[str, str] | None) -> dict:
    repo = raw / "QUESTDB"
    geometries = quest_geometries(json.loads((repo / "geometries/registry.json").read_text(encoding="utf-8")))
    molecules, excluded, files = [], [], {}
    for subset in QUEST_SUBSETS:
        for path in sorted((repo / "data/json" / subset).glob("*.json")):
            records = json.loads(path.read_text(encoding="utf-8"))
            labels = {r["Molecule"] for r in records}
            if len(labels) != 1:
                raise ValueError(f"{path} holds {len(labels)} molecule labels")
            label = labels.pop()
            geometry = quest_geometry_for(label, geometries)
            numbers, positions = parse_xyz((repo / geometry["xyz"]).read_text(encoding="utf-8"))
            entry, reason = quest_entry(label, subset, records, geometry, numbers, positions)
            if entry is None:
                excluded.append({"name": label.strip(), "subset": subset, "reason": reason})
                continue
            entry["data"] = str(path.relative_to(repo).as_posix())
            if entry["group"] == "small_chonf" and identity is not None:
                inchi = xyz_inchi(numbers, positions)
                entry["qm9gwbse"] = "unresolved" if inchi is None else (f"member:{identity[inchi]}" if inchi in identity else "not_member")
            for rel in (entry["xyz"], entry["data"]):
                files[rel] = sha256_file(repo / rel)
            molecules.append(entry)
    ids = [m["id"] for m in molecules]
    if len(set(ids)) != len(ids):
        raise ValueError("QUEST lock ids repeat")
    counts = {"kept": len(molecules), "excluded": dict(Counter(reason_class(e["reason"]) for e in excluded)),
              "groups": {g: {"molecules": sum(m["group"] == g for m in molecules),
                             "S1_scored": sum(m["group"] == g and bool(m["S1"]) and m["S1"]["scored"] for m in molecules),
                             "T1_scored": sum(m["group"] == g and bool(m["T1"]) and m["T1"]["scored"] for m in molecules)}
                         for g in ("primary", "small_heavy_element", "small_chonf")},
              "small_chonf_qm9gwbse": dict(Counter(m.get("qm9gwbse", "not_checked").split(":")[0] for m in molecules if m["group"] == "small_chonf"))}
    return {"benchmark": "quest2025",
            "source": {"repository": "https://github.com/pfloos/QUESTDB", "paper": "arXiv:2506.11590", "licence": "CC BY-SA 4.0",
                       "raw_dir": "QUESTDB", "reference_field": QUEST_TBE},
            "rules": {"subsets": list(QUEST_SUBSETS), "elements": [symbol(z) for z in ELEMENTS], "min_distance_A": MIN_DISTANCE,
                      "primary_group": f"{PRIMARY_HEAVY} or more heavy atoms",
                      "S1_T1": "lowest listed absorption state of the spin by TBE/AVTZ (Spin field); scored only if V/R is V",
                      "secondary": ["assignment bound over the lowest 5 listed valence singlets", "f of S1", "Safe = Y subset"],
                      "route": "scripts/predict.py --xyz --geometry dft (he5) on the QUEST geometry; id = xyz file stem",
                      "scoring": "once, with --confirm-final, after the method choices are frozen"},
            "counts": counts, "molecules": molecules, "excluded": excluded, "files": files}


# ---------------------------------------------------------------- BenchmarkSet1500

def refcode_family(refcode: str) -> str:
    """The six-letter CSD refcode family (redeterminations add two digits)."""
    return refcode.strip().upper()[:6]


def split_of(family: str) -> str:
    return SPLITS[int(hashlib.sha256(f"bs1500:{family}".encode()).hexdigest()[:8], 16) % 4]


def formula_elements(text: str) -> set[str]:
    return set(re.findall(r"[A-Z][a-z]?", text))


def build_bs1500(raw: Path, external_families: set[str], identity: dict[str, str] | None) -> dict:
    base = raw / "bs1500"
    table = base / "ffxg4-z2e65/BenchmarkSet1500.csv"
    with open(table, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    molecules, excluded = [], []
    for row in rows:
        refcode, family = row["ID"].strip(), refcode_family(row["ID"])
        xyz = base / "xyz" / f"{refcode}.xyz"
        reason = None
        try:
            numbers, positions = parse_xyz(xyz.read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError) as exc:
            reason = f"unreadable xyz: {exc}"
        else:
            reason = geometry_problem(numbers, positions, ELEMENTS, MIN_DISTANCE)
            if reason is None and {symbol(int(z)) for z in numbers} != formula_elements(row["formula"]):
                reason = "xyz elements differ from the table's formula"
        if reason is None and family in external_families:
            reason = "in the project's external pools (same CSD refcode family)"
        if reason is None and identity is not None and strip_stereo(row["InChI"]) in identity:
            reason = "in QM9GWBSE"
        if reason is None and any(not row[column].strip() for column in BS1500_REFERENCE.values()):
            reason = "a reference energy is missing"
        if reason is not None:
            excluded.append({"id": refcode, "reason": reason})
            continue
        molecules.append({"id": refcode, "family": family, "formula": formula(numbers),
                          "heavy_atoms": int((numbers > 1).sum()), "elements": sorted({symbol(int(z)) for z in numbers}),
                          "split": split_of(family), "xyz": f"xyz/{refcode}.xyz", "xyz_sha256": sha256_file(xyz)})
    pool = sorted(m["id"] for m in molecules if m["split"] == "shot_pool")
    draws = [{str(k): keys for k, keys in nested_shots(pool, list(BS1500_KS), seed=d + 1).items()} for d in range(BS1500_DRAWS)]
    counts = {"table_rows": len(rows), "kept": len(molecules),
              "excluded": dict(Counter(reason_class(e["reason"]) for e in excluded)),
              "splits": dict(Counter(m["split"] for m in molecules)),
              "beyond_chonf": sum(not set(m["elements"]) <= {"H", "C", "N", "O", "F"} for m in molecules)}
    return {"benchmark": "bs1500",
            "source": {"record": "https://data-collections.psdi.ac.uk/records/ffxg4-z2e65", "paper": "doi:10.1039/d6ta04292a",
                       "licence": "CC BY 4.0", "raw_dir": "bs1500", "table": "ffxg4-z2e65/BenchmarkSet1500.csv",
                       "table_sha256": sha256_file(table), "geometries": "per-molecule PSDI records, B3LYP/6-31G*"},
            "rules": {"elements": [symbol(z) for z in ELEMENTS], "min_distance_A": MIN_DISTANCE,
                      "overlap": "dropped if an OE62 pool molecule has the same refcode family, or if in QM9GWBSE",
                      "split": "sha256('bs1500:' + refcode family) mod 4: 0, 1 shot_pool; 2 dev; 3 test",
                      "reference": BS1500_REFERENCE, "metrics": "S1, T1, S2, T2: MAE, signed error, Spearman rank correlation",
                      "few_shot": {"ks": list(BS1500_KS), "draws": BS1500_DRAWS, "seeds": "draw d uses seed d + 1"},
                      "route": "scripts/predict.py --xyz --geometry dft (he5) on the supplied geometry; id = refcode",
                      "scoring": "dev and shot_pool are open; test once, with --confirm-final, after the method choices are frozen"},
            "counts": counts, "molecules": molecules, "excluded": excluded, "few_shot_draws": draws}


def external_refcode_families(labels_csv: str, sets: tuple[str, ...] = ("OE62L", "OE62H")) -> set[str]:
    """Refcode families of the OE62 molecules in the project's external pools (keys like 'OE62H:ABAQOL')."""
    families = set()
    with open(labels_csv, newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            prefix, _, name = row["molecule_key"].partition(":")
            if prefix in sets:
                families.add(refcode_family(name))
    return families


# ---------------------------------------------------------------- scoring (by the locked rules)

def spearman(a, b) -> float | None:
    """Spearman rank correlation with average ranks for ties; None for fewer than 3 points."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.size < 3:
        return None

    def ranks(v):
        order = np.argsort(v, kind="stable")
        r = np.empty(v.size)
        r[order] = np.arange(v.size, dtype=float)
        for value in np.unique(v):
            same = v == value
            r[same] = r[same].mean()
        return r

    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return None
    return float(np.corrcoef(ra, rb)[0, 1])


def assignment_bound(predicted: list[float], reference: list[float]) -> float:
    """Least mean |error| over one-to-one assignments of the reference states to distinct predicted states."""
    best = min(sum(abs(predicted[p] - r) for p, r in zip(choice, reference))
               for choice in itertools.permutations(range(len(predicted)), len(reference)))
    return best / len(reference)


def error_summary(predicted: list[float], reference: list[float]) -> dict:
    if not predicted:
        return {"n": 0, "mae_eV": None, "signed_eV": None, "spearman": None}
    diff = np.asarray(predicted) - np.asarray(reference)
    return {"n": int(diff.size), "mae_eV": float(np.abs(diff).mean()), "signed_eV": float(diff.mean()),
            "spearman": spearman(predicted, reference)}


def read_predictions(path: str | Path) -> dict[str, dict]:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    return {m["id"]: m for m in document["molecules"]}


def _energies(prediction: dict | None, part: str) -> list[float] | None:
    if prediction is None or prediction[part]["status"] != "ok":
        return None
    return prediction[part]["energy_eV"]


def score_quest(lock: dict, predictions: dict[str, dict], raw: Path) -> dict:
    repo = raw / lock["source"]["raw_dir"]
    report = {"benchmark": lock["benchmark"], "lock_sha256": lock["sha256"], "groups": {}, "molecules": []}
    per_group: dict[str, dict[str, list]] = {}
    for entry in lock["molecules"]:
        records = json.loads((repo / entry["data"]).read_text(encoding="utf-8"))
        prediction = predictions.get(entry["id"])
        singlets, triplets = _energies(prediction, "singlets"), _energies(prediction, "triplets")
        row = {"id": entry["id"], "group": entry["group"], "qm9gwbse": entry.get("qm9gwbse"),
               "abstained": None if singlets else (prediction["reason"] if prediction else "no prediction")}
        bucket = per_group.setdefault(entry["group"], {"S1": [], "T1": [], "S1_safe": [], "bound": [], "f": [], "abstained": 0, "molecules": 0})
        bucket["molecules"] += 1
        bucket["abstained"] += singlets is None
        for name, energies in (("S1", singlets), ("T1", triplets)):
            ref = entry[name]
            if ref is None or not ref["scored"] or energies is None:
                continue
            record = records[ref["index"]]
            row[f"{name}_pred"], row[f"{name}_ref"] = energies[0], record[QUEST_TBE]
            bucket[name].append((energies[0], record[QUEST_TBE]))
            if name == "S1":
                if record.get("Safe ? (~50 meV)") == "Y":
                    bucket["S1_safe"].append((energies[0], record[QUEST_TBE]))
                f_ref = next((v for k, v in record.items() if k.startswith("f [") and isinstance(v, (int, float))), None)
                if f_ref is not None:
                    bucket["f"].append((prediction["singlets"]["oscillator_strength"][0], f_ref))
        if singlets is not None and entry["valence_singlets"]:
            reference = [records[i][QUEST_TBE] for i in entry["valence_singlets"]]
            row["assignment_bound_eV"] = assignment_bound(singlets, reference)
            bucket["bound"].append(row["assignment_bound_eV"])
        report["molecules"].append(row)
    for group, bucket in per_group.items():
        out = {"molecules": bucket["molecules"], "abstained": int(bucket["abstained"])}
        for name in ("S1", "T1", "S1_safe"):
            out[name] = error_summary([p for p, _ in bucket[name]], [r for _, r in bucket[name]])
        out["assignment_bound_mae_eV"] = float(np.mean(bucket["bound"])) if bucket["bound"] else None
        out["S1_f_mae"] = float(np.mean([abs(p - r) for p, r in bucket["f"]])) if bucket["f"] else None
        report["groups"][group] = out
    return report


def score_bs1500(lock: dict, predictions: dict[str, dict], raw: Path, split: str) -> dict:
    base = raw / lock["source"]["raw_dir"]
    with open(base / lock["source"]["table"], newline="", encoding="utf-8") as stream:
        table = {row["ID"].strip(): row for row in csv.DictReader(stream)}
    entries = [m for m in lock["molecules"] if m["split"] == split]
    pairs: dict[str, list] = {name: [] for name in BS1500_REFERENCE}
    abstained = 0
    for entry in entries:
        prediction = predictions.get(entry["id"])
        singlets, triplets = _energies(prediction, "singlets"), _energies(prediction, "triplets")
        abstained += singlets is None
        for name, column in BS1500_REFERENCE.items():
            energies = singlets if name[0] == "S" else triplets
            if energies is not None:
                pairs[name].append((energies[int(name[1]) - 1], float(table[entry["id"]][column])))
    return {"benchmark": lock["benchmark"], "lock_sha256": lock["sha256"], "split": split, "molecules": len(entries),
            "abstained": int(abstained),
            "states": {name: error_summary([p for p, _ in values], [r for _, r in values]) for name, values in pairs.items()}}


def verify(lock: dict, raw: Path) -> list[str]:
    """Problems with a lock: a changed sha256 or a raw file whose checksum differs. Empty when sound."""
    problems = [] if lock_sha256(lock) == lock.get("sha256") else ["the lock's sha256 does not match its content"]
    base = raw / lock["source"]["raw_dir"]
    files = dict(lock.get("files", {}))
    files.update({m["xyz"]: m["xyz_sha256"] for m in lock["molecules"] if "xyz_sha256" in m})
    if "table_sha256" in lock["source"]:
        files[lock["source"]["table"]] = lock["source"]["table_sha256"]
    problems += [f"{rel}: checksum differs or file missing" for rel, digest in files.items()
                 if not (base / rel).exists() or sha256_file(base / rel) != digest]
    return problems


def is_final(lock: dict, split: str | None) -> bool:
    return lock["benchmark"] == "quest2025" or split == "test"


def lock_entries(lock: dict, split: str | None) -> list[dict]:
    """The lock's molecules, or those of one BenchmarkSet1500 split."""
    if lock["benchmark"] == "bs1500" and not split:
        raise SystemExit("--split is required for bs1500")
    return [m for m in lock["molecules"] if not split or m["split"] == split]


def xyz_paths(lock: dict, raw: Path, split: str | None = None) -> list[Path]:
    """Geometry files of the lock's molecules, for scripts/predict.py --xyz. predict.py names a molecule by its
    file stem, so every stem must be the lock id and be unique."""
    entries = lock_entries(lock, split)
    paths = [raw / lock["source"]["raw_dir"] / m["xyz"] for m in entries]
    stems = [p.stem for p in paths]
    if stems != [m["id"] for m in entries] or len(set(stems)) != len(stems):
        raise SystemExit("a geometry file stem differs from its lock id, or two molecules share a stem")
    return paths


def coverage(lock: dict, predictions: dict[str, dict], split: str | None = None) -> dict:
    """Which lock molecules have a prediction and how many abstained. Reads no reference value."""
    ids = [m["id"] for m in lock_entries(lock, split)]
    missing = [i for i in ids if i not in predictions]
    abstained = [i for i in ids if i in predictions and predictions[i]["singlets"]["status"] != "ok"]
    no_triplets = [i for i in ids if i in predictions and predictions[i]["triplets"]["status"] != "ok"]
    return {"molecules": len(ids), "missing": missing, "abstained": abstained, "without_triplets": len(no_triplets)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("--raw", default="data/raw/benchmarks")
    build.add_argument("--out-dir", default="configs/benchmarks")
    build.add_argument("--identities", default="data/raw/qm9gwbse/qm9_identities.csv")
    build.add_argument("--packed", default="data/processed/qm9gwbse/qm9gwbse_packed.npz")
    build.add_argument("--external-labels", default="data/processed/external_testsets/labels.csv")
    for name in ("verify", "score"):
        command = sub.add_parser(name)
        command.add_argument("--lock", required=True)
        command.add_argument("--raw", default="data/raw/benchmarks")
    for name in ("xyz", "coverage"):  # neither reads a reference value
        command = sub.add_parser(name)
        command.add_argument("--lock", required=True)
        command.add_argument("--raw", default="data/raw/benchmarks")
        command.add_argument("--split", choices=["shot_pool", "dev", "test"], help="BenchmarkSet1500 only")
    sub.choices["coverage"].add_argument("--predictions", required=True)
    score = sub.choices["score"]
    score.add_argument("--predictions", required=True, help="scripts/predict.py JSON for the lock's molecules")
    score.add_argument("--split", choices=["shot_pool", "dev", "test"], help="BenchmarkSet1500 only")
    score.add_argument("--confirm-final", action="store_true", help="required for QUEST and for the bs1500 test split")
    score.add_argument("--report", help="default runs/benchmarks/<benchmark>[_<split>].json")
    args = parser.parse_args(argv)
    raw = Path(args.raw)

    if args.command == "build":
        identity = qm9gwbse_inchi_index(args.identities, args.packed)
        out = Path(args.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        for lock in (build_quest(raw, identity), build_bs1500(raw, external_refcode_families(args.external_labels), identity)):
            lock["sha256"] = lock_sha256(lock)
            lock["locked_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
            path = out / f"{lock['benchmark']}.lock.json"
            path.write_text(json.dumps(lock, indent=1) + "\n", encoding="utf-8")
            print(f"{path}: sha256 {lock['sha256']}")
            print(json.dumps(lock["counts"], indent=1))
            print("excluded:", json.dumps(lock["excluded"][:60]))
        return

    lock = json.loads(Path(args.lock).read_text(encoding="utf-8"))
    problems = verify(lock, raw)
    if args.command == "verify":
        print(json.dumps({"lock": args.lock, "sha256": lock.get("sha256"), "problems": problems}, indent=1))
        if problems:
            raise SystemExit(1)
        return
    if problems:
        raise SystemExit("the lock or its raw files changed:\n  " + "\n  ".join(problems[:10]))
    if args.command == "xyz":
        print("\n".join(str(p) for p in xyz_paths(lock, raw, args.split)))
        return
    if args.command == "coverage":
        found = coverage(lock, read_predictions(args.predictions), args.split)
        print(json.dumps({**found, "missing": found["missing"][:20], "abstained": found["abstained"][:20],
                          "n_missing": len(found["missing"]), "n_abstained": len(found["abstained"])}, indent=1))
        if found["missing"]:
            raise SystemExit(f"{len(found['missing'])} lock molecules have no prediction")
        return
    if lock["benchmark"] == "bs1500" and not args.split:
        raise SystemExit("--split is required for bs1500")
    final = is_final(lock, args.split)
    report_path = Path(args.report or f"runs/benchmarks/{lock['benchmark']}{'_' + args.split if args.split else ''}.json")
    if final and not args.confirm_final:
        raise SystemExit("this scoring is final (QUEST, or the bs1500 test split): pass --confirm-final, once per reported result")
    if final and report_path.exists():
        raise SystemExit(f"{report_path} exists: this benchmark was already scored")
    predictions = read_predictions(args.predictions)
    report = (score_quest(lock, predictions, raw) if lock["benchmark"] == "quest2025"
              else score_bs1500(lock, predictions, raw, args.split))
    report["final"] = final
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "molecules"}, indent=1))


if __name__ == "__main__":
    main()
