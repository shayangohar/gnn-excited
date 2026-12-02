#!/usr/bin/env python3
"""Controls for the QM8 CC2 few-shot result (TASK-350; H1 is KNOW-349).

H1 fine-tunes the GW-trained model (he_heads_s17) on k CC2 labels and beats every recalibration. This
script builds the runs that say how much of that comes from the GW training:

  ctrl_{lo,hi}_d{d}_k{k}  the raw UMA-S backbone with new heads, trained on the SAME k CC2 shots only
                          (no GW data, no aux). Steps match the H1 fine-tune: 2 epochs of
                          (QM9GWBSE train // 64) steps of batch 8, which is one shots batch per GW step.
                          The shots are tiled to that length. "lo" uses the fine-tune learning rates of
                          configs/uma_fewshot_qm8cc2.yaml, "hi" the GW recipe's (he_heads_s17 from raw UMA-S).
  full_gw                 the H1 recipe (GW-init, separate CC2 head) with every shot-pool molecule except
                          the held-back ones as shots, shots batch 32.
  full_uma                raw UMA-S trained on the same molecules with the GW recipe (40 epochs, batch 64,
                          checkpoint chosen on the held-back molecules).

Held back: --holdout shot-pool molecules that no draw uses. They are the val split of every control and
full_uma training file (logging; full_uma also selects its checkpoint on them). The QM8 dev and test
halves never enter a training file.

Writes <out-dir>/ctrl_d{d}_k{k}.npz, full_train.npz, full_shots.npz, controls.json and, in
<config-dir>, one YAML per run plus ctrl.txt (24 runs) and full.txt (2 runs).
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from build_qm8_shots import STATES, pack_molecules, split_sha256

LR = {"lo": (5e-5, 2e-4), "hi": (2e-4, 1e-3)}  # (backbone, heads): fine-tune recipe, GW recipe
RAW_UMA = "checkpoints/uma/checkpoints/uma-s-1p2p1.pt"


def read_labels(path: str) -> tuple[dict[str, list[str]], dict[str, tuple[float, float]]]:
    roles: dict[str, list[str]] = {"shot_pool": [], "dev": [], "test": []}
    cc2 = {}
    with open(path, newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            roles[row["role"]].append(row["molecule_key"])
            cc2[row["molecule_key"]] = (float(row["E1_CC2_eV"]), float(row["E2_CC2_eV"]))
    return roles, cc2


def choose_holdout(shot_pool: list[str], used: set[str], n: int, seed: int) -> list[str]:
    """n shot-pool molecules that no draw uses, in a seeded random order."""
    free = [k for k in shot_pool if k not in used]
    if n > len(free):
        raise ValueError(f"holdout {n} exceeds the {len(free)} unused shot-pool molecules")
    return [free[i] for i in np.random.default_rng(seed).permutation(len(free))[:n]]


def tiled(keys: list[str], rows: int) -> list[str]:
    """keys repeated cyclically to exactly `rows` entries (each key appears floor or ceil of rows/len times)."""
    return [keys[i % len(keys)] for i in range(rows)]


def training_file(train_keys: list[str], val_keys: list[str], packed: dict, index: dict, cc2: dict) -> dict:
    """A packed training file: train and val splits with CC2 E1/E2 as S1_eV/S2_eV; no test split."""
    out = pack_molecules(train_keys + val_keys, packed, index, cc2)
    out["split"] = np.array(["train"] * len(train_keys) + ["val"] * len(val_keys))
    return out


def control_config(template: dict, name: str, packed_path: str, lr: str, run_dir: str, pool_path: str,
                   epochs: int = 2, batch_size: int = 8, warmup_epochs: float = 0.2, start_factor: float = 0.1,
                   checkpoint_metric: str = "last_epoch", max_hours: float = 0.6) -> dict:
    """Raw UMA-S, new heads, CC2 energies only: no init_checkpoint, aux or shots."""
    cfg = copy.deepcopy(template)
    for key in ("aux", "shots"):
        cfg.pop(key, None)
    cfg["dataset"] = {"packed_path": packed_path}
    cfg["targets"] = {"columns": list(STATES)}
    cfg["model"]["checkpoint_path"] = RAW_UMA
    t = cfg["training"]
    t.pop("init_checkpoint", None)
    t.update(epochs=epochs, batch_size=batch_size, backbone_lr=LR[lr][0], head_lr=LR[lr][1], max_hours=max_hours,
             checkpoint_metric=checkpoint_metric, checkpoint_path=f"checkpoints/fewshot_qm8/{name}.pt",
             metrics_csv_path=f"{run_dir}/{name}.metrics.csv", summary_json_path=f"{run_dir}/{name}.summary.json")
    t["scheduler"] = {"warmup_epochs": warmup_epochs, "start_factor": start_factor, "min_factor": 0.01}
    cfg["wandb"].update(name=f"fewshot_qm8_{name}", group="uma-wave-i-qm8-controls",
                        tags=["QM9GWBSE", "QM8-CC2", "few-shot", "control", "TASK-350"])
    cfg["post_inference"] = [{"pool_path": pool_path, "out_csv": f"{run_dir}/qm8_{name}.csv"}]
    return cfg


def full_gw_config(template: dict, shots_path: str, run_dir: str, pool_path: str, shots_batch: int = 32) -> dict:
    """The H1 recipe (GW-init, separate CC2 head) with the full shot set."""
    cfg = copy.deepcopy(template)
    name = "full_gw"
    t = cfg["training"]
    t.update(checkpoint_path=f"checkpoints/fewshot_qm8/{name}.pt", metrics_csv_path=f"{run_dir}/{name}.metrics.csv",
             summary_json_path=f"{run_dir}/{name}.summary.json", max_hours=1.1)
    cfg["shots"].update(packed_path=shots_path, batch_size=shots_batch)
    cfg["wandb"].update(name=f"fewshot_qm8_{name}", group="uma-wave-i-qm8-controls",
                        tags=["QM9GWBSE", "QM8-CC2", "full-data", "TASK-350"])
    cfg["post_inference"] = [{"pool_path": pool_path, "out_csv": f"{run_dir}/qm8_{name}.csv", "fidelity": "shots"},
                             {"pool_path": pool_path, "out_csv": f"{run_dir}/qm8gw_{name}.csv"}]
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", default="data/processed/qm8_fewshot/labels.csv")
    parser.add_argument("--folds", default="data/processed/qm8_fewshot/folds.json")
    parser.add_argument("--packed", default="data/processed/qm9gwbse/qm9gwbse_packed.npz")
    parser.add_argument("--template", default="configs/uma_fewshot_qm8cc2.yaml")
    parser.add_argument("--holdout", type=int, default=256)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--gw-batch", type=int, default=64, help="batch size of the H1 GW steps (sets the step count)")
    parser.add_argument("--out-dir", default="data/processed/qm8_fewshot/controls")
    parser.add_argument("--config-dir", default="runs/fewshot_qm8/configs_i")
    parser.add_argument("--run-dir", default="runs/fewshot_qm8")
    args = parser.parse_args()

    roles, cc2 = read_labels(args.labels)
    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))
    if split_sha256(roles) != folds["split_sha256"]:
        raise SystemExit("labels.csv roles do not match the locked QM8 split in folds.json")
    packed = dict(np.load(args.packed, allow_pickle=False))
    keys = [str(k) for k in packed["molecule_key"]]
    index = {k: i for i, k in enumerate(keys)}
    n_train = int((packed["split"].astype(str) == "train").sum())
    rows_per_epoch = (n_train // args.gw_batch) * 8  # one batch-8 shots step per H1 GW step

    used = {k for draw in folds["shots"] for chosen in draw.values() for k in chosen}
    holdout = choose_holdout(roles["shot_pool"], used, args.holdout, args.seed)
    held = set(holdout)
    full = [k for k in roles["shot_pool"] if k not in held]
    if held & (set(roles["dev"]) | set(roles["test"])):
        raise SystemExit("holdout overlaps the QM8 dev or test half")

    out, config_dir = Path(args.out_dir), Path(args.config_dir)
    out.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)
    template = yaml.safe_load(Path(args.template).read_text(encoding="utf-8"))
    pool_path = str(Path(args.folds).parent / "pool.npz")

    def write(cfg: dict, name: str) -> Path:
        path = config_dir / f"{name}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        return path

    ctrl = []
    for d, draw in enumerate(folds["shots"]):
        for k in folds["ks"]:
            chosen = draw[str(k)]
            path = out / f"ctrl_d{d}_k{k}.npz"
            np.savez(path, **training_file(tiled(chosen, rows_per_epoch), holdout, packed, index, cc2))
            for lr in LR:
                name = f"ctrl_{lr}_d{d}_k{k}"
                ctrl.append(write(control_config(template, name, str(path), lr, args.run_dir, pool_path), name))
    full_train, full_shots = out / "full_train.npz", out / "full_shots.npz"
    np.savez(full_train, **training_file(full, holdout, packed, index, cc2))
    np.savez(full_shots, **pack_molecules(full, packed, index, cc2))
    full_cfgs = [write(full_gw_config(template, str(full_shots), args.run_dir, pool_path), "full_gw"),
                 write(control_config(template, "full_uma", str(full_train), "hi", args.run_dir, pool_path, epochs=40,
                                      batch_size=64, warmup_epochs=2, start_factor=0.01,
                                      checkpoint_metric="val_energy_eV_mae", max_hours=1.3), "full_uma")]
    (config_dir / "ctrl.txt").write_text("\n".join(map(str, ctrl)) + "\n", encoding="utf-8")
    (config_dir / "full.txt").write_text("\n".join(map(str, full_cfgs)) + "\n", encoding="utf-8")
    manifest = {"split_sha256": folds["split_sha256"], "ks": folds["ks"], "draws": len(folds["shots"]),
                "lr": {name: {"backbone": b, "heads": h} for name, (b, h) in LR.items()},
                "qm9gwbse_train": n_train, "steps": 2 * rows_per_epoch // 8, "rows_per_epoch": rows_per_epoch,
                "holdout": holdout, "full_molecules": len(full), "ctrl_runs": len(ctrl), "full_runs": len(full_cfgs)}
    (out / "controls.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "holdout"}, indent=1))


if __name__ == "__main__":
    main()
