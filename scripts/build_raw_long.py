#!/usr/bin/env python3
"""Longer raw UMA-S controls on OE62H and BenchmarkSet1500 (TASK-404, KNOW-403): files and configs.

The raw controls of wave N (OE62H, every k) and wave K (BS1500, k = 25 and 100) had 2 epochs, and their
convergence was not shown. These 18 runs repeat them with 6 epochs. The shots, the tiled rows per epoch, the
learning rates and the seed do not change. The checkpoint is the epoch with the lowest error on held-back
molecules, as in the QM8 long control (KNOW-368):

  oe62h_rawlong_d{d}_k{k}   held back: development molecules that are not among the draw's 200 shots
  bs1500_rawlong_d{d}_k{k}  held back: the shot-pool molecules that no draw uses (already in the ctrl files)

The locked OE62H test half and the BS1500 test split enter as geometries to predict, never with a label.
Writes <out-dir>/oe62h_rawlong_d{d}_k{k}.npz, one YAML per run and rawlong.txt under <run-dir>/configs/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from build_bs1500_fewshot import raw_config as bs1500_raw_config
from build_oe62h_shots import ENERGY, pack_shots
from build_qm8_controls import tiled
from build_wave_n import oe62h_raw_config

EPOCHS, WARMUP_EPOCHS, MAX_HOURS = 6, 0.5, 1.0
BS1500_KS = (25, 100)      # the k = 400 control already had 6 epochs and converged
PER_ATOM = ("numbers", "positions")


def lengthen(cfg: dict, name: str, run_dir: str, checkpoint_dir: str, benchmark: str) -> dict:
    """A short raw control turned into the long one: epochs, warmup and checkpoint choice change, nothing else."""
    cfg["training"].update(epochs=EPOCHS, max_hours=MAX_HOURS, checkpoint_metric="val_energy_eV_mae",
                           checkpoint_path=f"{checkpoint_dir}/{name}.pt", metrics_csv_path=f"{run_dir}/{name}.metrics.csv",
                           summary_json_path=f"{run_dir}/{name}.summary.json")
    cfg["training"]["scheduler"]["warmup_epochs"] = WARMUP_EPOCHS
    cfg["wandb"].update(name=f"wave_n_{name}", group="wave-n", tags=["QM9GWBSE", "few-shot", "control", benchmark, "TASK-404"])
    return cfg


def oe62h_config(template: dict, name: str, packed_path: str, run_dir: str, checkpoint_dir: str) -> dict:
    cfg = oe62h_raw_config(template, name, packed_path, run_dir, checkpoint_dir)
    return lengthen(cfg, name, run_dir, checkpoint_dir, "OE62H")


def bs1500_config(template: dict, name: str, ctrl_path: str, k: int, run_dir: str, checkpoint_dir: str, pool_path: str,
                  test_pool: str) -> dict:
    cfg = lengthen(bs1500_raw_config(template, name, ctrl_path, k, run_dir, pool_path, test_pool), name, run_dir,
                   checkpoint_dir, "BenchmarkSet1500")
    return cfg


def held_back(dev_keys: list[str], largest_shots: list[str]) -> list[str]:
    """Development molecules that are not in the draw's largest shot set (the sets are nested)."""
    used = set(largest_shots)
    return sorted(k for k in dev_keys if k not in used)


def oe62h_file(shots: list[str], rows: int, val: list[str], pool: dict, index: dict, targets: dict) -> dict:
    """The control's tiled shots as train, the held-back molecules as val."""
    train = tiled(shots, rows)
    out = pack_shots(train + val, pool, index, targets)
    out["split"] = np.array(["train"] * len(train) + ["val"] * len(val))
    return out


def train_rows(packed: dict) -> dict:
    """The training part of a packed file whose training molecules come first."""
    n = int((packed["split"].astype(str) == "train").sum())
    atoms = int(packed["atom_offsets"][n])
    return {"molecule_key": packed["molecule_key"][:n], "targets": packed["targets"][:n],
            **{name: packed[name][:atoms] for name in PER_ATOM}}


def same_training_data(a: dict, b: dict) -> bool:
    x, y = train_rows(a), train_rows(b)
    return all(np.array_equal(x[name], y[name]) for name in x)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wave-n", default="data/processed/wave_n", help="manifest and short-control files of wave N")
    parser.add_argument("--controls", default="data/processed/qm8_fewshot/controls/controls.json")
    parser.add_argument("--ext-labels", default="data/processed/external_testsets/labels.csv")
    parser.add_argument("--ext-pool", default="data/processed/external_testsets/pool.npz")
    parser.add_argument("--ext-split", default="configs/splits/external_dev_test.csv")
    parser.add_argument("--oe62h-template", default="configs/uma_fewshot_oe62h.yaml")
    parser.add_argument("--bs1500-dir", default="data/processed/bs1500_fewshot")
    parser.add_argument("--bs1500-template", default="configs/uma_fewshot_qm8cc2.yaml")
    parser.add_argument("--run-dir", default="runs/wave_n")
    parser.add_argument("--checkpoint-dir", default="checkpoints/wave_n")
    args = parser.parse_args()
    out, bs_dir, run_dir, ckpt = Path(args.wave_n), Path(args.bs1500_dir), args.run_dir, args.checkpoint_dir
    config_dir = Path(run_dir) / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    paths = []

    def write(cfg: dict, name: str) -> None:
        path = config_dir / f"{name}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        paths.append(str(path))

    # ---- OE62H ----
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["oe62h"]
    rows = int(json.loads(Path(args.controls).read_text(encoding="utf-8"))["rows_per_epoch"])
    with open(args.ext_split, newline="", encoding="utf-8") as stream:
        half = {r["molecule_key"]: r["half"] for r in csv.DictReader(stream) if r["set"] == "OE62H"}
    with open(args.ext_labels, newline="", encoding="utf-8") as stream:       # development labels only
        targets = {r["molecule_key"]: [float(r[c]) for c in ENERGY] for r in csv.DictReader(stream)
                   if r["set"] == "OE62H" and half.get(r["molecule_key"]) == "dev" and all(r[c] for c in ENERGY)}
    pool = dict(np.load(args.ext_pool, allow_pickle=False))
    index = {str(k): i for i, k in enumerate(pool["molecule_key"])}
    dev = sorted(k for k in targets if k in index)
    if len(dev) != manifest["dev"]:
        raise SystemExit(f"{len(dev)} development molecules, the wave N manifest has {manifest['dev']}")
    template = yaml.safe_load(Path(args.oe62h_template).read_text(encoding="utf-8"))
    counts = {}
    for d, shots in enumerate(manifest["shots"]):
        val = held_back(dev, shots[str(max(manifest["ks"]))])
        counts[f"oe62h_d{d}"] = len(val)
        for k in manifest["ks"]:
            chosen = shots[str(k)]
            if any(half[key] != "dev" for key in chosen + val) or set(chosen) & set(val):
                raise SystemExit("an OE62H shot or held-back molecule is misplaced")
            packed = oe62h_file(chosen, rows, val, pool, index, targets)
            if not same_training_data(packed, dict(np.load(out / f"oe62h_raw_d{d}_k{k}.npz", allow_pickle=False))):
                raise SystemExit(f"oe62h d{d} k{k}: the training rows differ from the short control's")
            name = f"oe62h_rawlong_d{d}_k{k}"
            np.savez(out / f"{name}.npz", **packed)
            write(oe62h_config(template, name, str(out / f"{name}.npz"), run_dir, ckpt), name)

    # ---- BenchmarkSet1500: the short control's own files, unchanged since the freeze ----
    final = json.loads((bs_dir / "final_manifest.json").read_text(encoding="utf-8"))["input_sha256"]
    template = yaml.safe_load(Path(args.bs1500_template).read_text(encoding="utf-8"))
    pool_path, test_pool = bs_dir / "pool.npz", bs_dir / "test_pool.npz"
    for d in range(3):
        for k in BS1500_KS:
            ctrl = bs_dir / f"ctrl_d{d}_k{k}.npz"
            for path in (ctrl, pool_path, test_pool):
                if hashlib.sha256(path.read_bytes()).hexdigest() != final[path.as_posix()]:
                    raise SystemExit(f"{path} changed since the final BS1500 runs")
            split = np.load(ctrl, allow_pickle=False)["split"].astype(str)
            counts[f"bs1500_d{d}_k{k}"] = int((split == "val").sum())
            name = f"bs1500_rawlong_d{d}_k{k}"
            write(bs1500_config(template, name, str(ctrl), k, run_dir, ckpt, str(pool_path), str(test_pool)), name)

    (config_dir / "rawlong.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
    print(json.dumps({"task": "TASK-404", "runs": len(paths), "epochs": EPOCHS, "rows_per_epoch": rows, "held_back": counts}, indent=1))


if __name__ == "__main__":
    main()
