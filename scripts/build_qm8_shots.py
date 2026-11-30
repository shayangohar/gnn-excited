#!/usr/bin/env python3
"""Few-shot QM8 CC2 label sets: a second target fidelity on in-domain chemistry (TASK-344, DOC-327 D1).

Wave F and G gave a GW-trained model a few GW-BSE labels on new chemistry (OE62H; KNOW-314, KNOW-337).
This is the complementary case: the chemistry is QM9GWBSE's own, and only the label fidelity changes.
QM8 (Ramakrishnan et al. 2015) has CC2/def2-TZVP E1 and E2 for 21,786 QM9 molecules with up to 8 heavy
atoms, at the QM9 B3LYP geometries. data/raw/qm8/gdb8.tar.gz holds qm8.sdf.csv (gdb9_index and the
energies in hartree) and qm8.sdf (the geometries).

Roles follow the QM9GWBSE split of each molecule, fixed before any fine-tune:
  shot pool  QM8 molecules in the QM9GWBSE train split (the model has seen them with GW labels)
  dev        QM8 molecules in the QM9GWBSE val split   (every wave H decision is scored here)
  test       QM8 molecules in the QM9GWBSE test split  (locked; scored once per reported result)
Shot sets of size k (--ks) are nested prefixes of one seeded permutation of the shot pool per draw.

Writes:
  <out-dir>/d{d}_k{k}.npz   packed shots (targets E1, E2 in eV as S1_eV, S2_eV; split="train")
  <out-dir>/pool.npz        geometry pool: dev, test and every shot molecule (QM9GWBSE geometries)
  <out-dir>/labels.csv      molecule_key, role, CC2 E1/E2 and the GW S1/S2 labels in eV
  <out-dir>/folds.json      ks, the shot sets per draw, dev and test keys, the split sha256, the SDF check
  <config-dir>/k0.yaml, d{d}_k{k}.yaml and configs.txt (one config per line; the array job's index)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import yaml

from build_oe62h_shots import nested_shots
from build_xtb_packed import kabsch_rmsd

HARTREE_EV = 27.211386245988
STATES = ["S1_eV", "S2_eV"]
SYMBOL_Z = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}


def parse_cc2_rows(rows) -> dict[str, tuple[float, float]]:
    """gdb9 index (string key) -> (E1, E2) CC2 in eV, ascending, from qm8.sdf.csv rows with a header."""
    rows = iter(rows)
    header = next(rows)
    if [h.strip() for h in header[:3]] != ["gdb9_index", "E1-CC2", "E2-CC2"]:
        raise ValueError(f"unexpected qm8.sdf.csv header: {header[:3]}")
    out = {}
    for row in rows:
        if not row or not row[0].strip():
            continue
        e1, e2 = sorted(float(v) * HARTREE_EV for v in row[1:3])
        out[str(int(float(row[0])))] = (e1, e2)
    return out


def parse_sdf_geometries(text: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """gdb9 index (string key) -> (atomic numbers, positions) from the V2000 blocks of qm8.sdf."""
    out = {}
    for block in text.split("$$$$"):
        lines = block.strip("\n").split("\n")
        if len(lines) < 4 or not lines[0].startswith("gdb"):
            continue
        n = int(lines[3][:3])
        atoms = [line.split() for line in lines[4:4 + n]]
        out[lines[0].split()[1]] = (np.array([SYMBOL_Z[a[3]] for a in atoms], dtype=np.uint8),
                                    np.array([[float(v) for v in a[:3]] for a in atoms], dtype=np.float64))
    return out


def read_qm8(tar_path: str) -> tuple[dict, dict]:
    with tarfile.open(tar_path) as tar:
        members = {Path(m.name).name: m for m in tar.getmembers()}
        cc2 = parse_cc2_rows(csv.reader(io.TextIOWrapper(tar.extractfile(members["qm8.sdf.csv"]), encoding="utf-8")))
        sdf = parse_sdf_geometries(tar.extractfile(members["qm8.sdf"]).read().decode("utf-8"))
    return cc2, sdf


def assign_roles(cc2_keys, packed_keys: list[str], packed_split: list[str]) -> dict[str, list[str]]:
    """shot_pool / dev / test = QM8 molecules in the QM9GWBSE train / val / test split, in numeric key order."""
    split = dict(zip(packed_keys, packed_split))
    roles = {"shot_pool": [], "dev": [], "test": []}
    for key in sorted(cc2_keys, key=int):
        role = {"train": "shot_pool", "val": "dev", "test": "test"}.get(split.get(key))
        if role:
            roles[role].append(key)
    return roles


def split_sha256(roles: dict[str, list[str]]) -> str:
    return hashlib.sha256(("dev:" + ",".join(roles["dev"]) + "|test:" + ",".join(roles["test"])).encode()).hexdigest()


def geometry_check(sdf: dict, packed: dict[str, np.ndarray], index: dict[str, int], keys: list[str]) -> dict:
    """Do the QM8 SDF geometries equal the packed QM9GWBSE geometries (same atoms, same frame)?"""
    off = packed["atom_offsets"]
    same_composition, same_order, deviations, rmsds = 0, 0, [], []
    for key in keys:
        if key not in sdf:
            continue
        z, pos = sdf[key]
        r = index[key]
        pz, ppos = packed["numbers"][off[r]:off[r + 1]], packed["positions"][off[r]:off[r + 1]].astype(np.float64)
        same_composition += int(sorted(z.tolist()) == sorted(pz.tolist()))
        if z.size == pz.size and np.array_equal(z, pz):
            same_order += 1
            deviations.append(float(np.abs(pos - ppos).max()))  # same frame as well
            rmsds.append(kabsch_rmsd(ppos, pos))                # any frame
    dev = np.array(deviations) if deviations else np.array([np.nan])
    rmsd = np.array(rmsds) if rmsds else np.array([np.nan])
    return {"compared": sum(k in sdf for k in keys), "same_composition": same_composition, "same_atom_order": same_order,
            "same_frame_within_0.01_A": int((dev < 0.01).sum()),
            "best_fit_rmsd_A": {"median": float(np.nanmedian(rmsd)), "p99": float(np.nanquantile(rmsd, 0.99)),
                                "max": float(np.nanmax(rmsd)), "above_0.05": int((rmsd > 0.05).sum())}}


def pack_molecules(keys: list[str], packed: dict[str, np.ndarray], index: dict[str, int],
                   targets: dict[str, tuple[float, float]] | None = None) -> dict[str, np.ndarray]:
    """Packed arrays of the named molecules with the QM9GWBSE geometries; with targets, a shots file."""
    rows = [index[k] for k in keys]
    off = packed["atom_offsets"]
    counts = np.array([off[r + 1] - off[r] for r in rows], dtype=np.int64)
    out = {"numbers": np.concatenate([packed["numbers"][off[r]:off[r + 1]] for r in rows]).astype(np.uint8),
           "positions": np.concatenate([packed["positions"][off[r]:off[r + 1]] for r in rows]).astype(np.float32),
           "atom_offsets": np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
           "molecule_key": np.array(keys)}
    if targets is not None:
        out.update(targets=np.array([targets[k] for k in keys], dtype=np.float32), target_columns=np.array(STATES),
                   split=np.array(["train"] * len(keys)))
    return out


def run_config(template: dict, name: str, shots_path: str | None, run_dir: str, pool_path: str) -> dict:
    cfg = yaml.safe_load(yaml.safe_dump(template))  # deep copy
    t = cfg["training"]
    t["checkpoint_path"] = f"checkpoints/fewshot_qm8/{name}.pt"
    t["metrics_csv_path"] = f"{run_dir}/{name}.metrics.csv"
    t["summary_json_path"] = f"{run_dir}/{name}.summary.json"
    cfg["wandb"]["name"] = f"fewshot_qm8_{name}"
    if shots_path is None:
        # The control has no CC2 head: its GW head is the k0 prediction of the CC2 energies.
        cfg.pop("shots", None)
        cfg["post_inference"] = [{"pool_path": pool_path, "out_csv": f"{run_dir}/qm8_{name}.csv"}]
    else:
        cfg["shots"]["packed_path"] = shots_path
        cfg["post_inference"] = [{"pool_path": pool_path, "out_csv": f"{run_dir}/qm8_{name}.csv", "fidelity": "shots"},
                                 {"pool_path": pool_path, "out_csv": f"{run_dir}/qm8gw_{name}.csv"}]
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qm8", default="data/raw/qm8/gdb8.tar.gz")
    parser.add_argument("--packed", default="data/processed/qm9gwbse/qm9gwbse_packed.npz")
    parser.add_argument("--template", default="configs/uma_fewshot_qm8cc2.yaml")
    parser.add_argument("--ks", type=int, nargs="+", default=[25, 100, 400, 1600])
    parser.add_argument("--draws", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default="data/processed/qm8_fewshot")
    parser.add_argument("--config-dir", default="runs/fewshot_qm8/configs")
    parser.add_argument("--run-dir", default="runs/fewshot_qm8")
    args = parser.parse_args()
    cc2, sdf = read_qm8(args.qm8)
    packed = dict(np.load(args.packed, allow_pickle=False))
    packed_keys = [str(k) for k in packed["molecule_key"]]
    index = {k: i for i, k in enumerate(packed_keys)}
    roles = assign_roles(cc2, packed_keys, packed["split"].astype(str).tolist())
    matched = [k for role in roles.values() for k in role]
    check = geometry_check(sdf, packed, index, matched)
    if check["same_composition"] < 0.99 * len(matched):
        raise SystemExit(f"QM8 SDF compositions disagree with the packed QM9GWBSE molecules: {check}")
    columns = [str(c) for c in packed["target_columns"]]
    gw = packed["targets"][:, [columns.index(c) for c in STATES]].astype(float)

    out, config_dir = Path(args.out_dir), Path(args.config_dir)
    out.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)
    template = yaml.safe_load(Path(args.template).read_text(encoding="utf-8"))
    pool_path = str(out / "pool.npz")
    draws = [nested_shots(roles["shot_pool"], args.ks, args.seed + 1 + d) for d in range(args.draws)]
    shot_union = sorted({k for shots in draws for k in shots[max(args.ks)]}, key=int)
    np.savez(pool_path, **pack_molecules(roles["dev"] + roles["test"] + shot_union, packed, index))

    role_of = {k: role for role, keys in roles.items() for k in keys}
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["molecule_key", "role", "E1_CC2_eV", "E2_CC2_eV", "S1_GW_eV", "S2_GW_eV"])
        for key in matched:
            writer.writerow([key, role_of[key], *(f"{v:.6f}" for v in cc2[key]), *(f"{v:.6f}" for v in gw[index[key]])])

    configs = [config_dir / "k0.yaml"]
    configs[0].write_text(yaml.safe_dump(run_config(template, "k0", None, args.run_dir, pool_path), sort_keys=False),
                          encoding="utf-8")
    for d, shots in enumerate(draws):
        for k, chosen in shots.items():
            name = f"d{d}_k{k}"
            path = out / f"{name}.npz"
            np.savez(path, **pack_molecules(chosen, packed, index, cc2))
            cfg_path = config_dir / f"{name}.yaml"
            cfg_path.write_text(yaml.safe_dump(run_config(template, name, str(path), args.run_dir, pool_path),
                                               sort_keys=False), encoding="utf-8")
            configs.append(cfg_path)
    (config_dir / "configs.txt").write_text("\n".join(str(c) for c in configs) + "\n", encoding="utf-8")

    offset = np.array([cc2[k] for k in roles["dev"]]) - gw[[index[k] for k in roles["dev"]]]
    manifest = {"set": "QM8-CC2", "qm8_molecules": len(cc2), "matched": len(matched), "ks": args.ks, "seed": args.seed,
                "roles": {role: len(keys) for role, keys in roles.items()}, "split_sha256": split_sha256(roles),
                "sdf_geometry_check": check,
                "dev_cc2_minus_gw_eV": {"mean": offset.mean(axis=0).round(4).tolist(), "std": offset.std(axis=0).round(4).tolist(),
                                        "mae": np.abs(offset).mean(axis=0).round(4).tolist()},
                "pool_molecules": len(roles["dev"]) + len(roles["test"]) + len(shot_union),
                "dev": roles["dev"], "test": roles["test"],
                "shots": [{str(k): v for k, v in shots.items()} for shots in draws]}
    (out / "folds.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("dev", "test", "shots")}, indent=1))
    print(f"{len(configs)} configs -> {config_dir / 'configs.txt'}")


if __name__ == "__main__":
    main()
