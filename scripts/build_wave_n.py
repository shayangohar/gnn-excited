#!/usr/bin/env python3
"""Wave N build (TASK-392, Roadmap v5 DOC-391): the GPU runs of rows 2 and 4.

N1 supervision ablation, QM8. Does the few-shot saving need GW-BSE pretraining, or does any excited-state
pretraining give it? Two source models are trained from raw UMA-S on the SAME molecules with the SAME recipe
(the wave I `full_uma` recipe on the 17,234 "full" shot-pool molecules, checkpoint chosen on the 256
held-back ones) and differ only in the labels:
  src_gw2    qsGW-BSE S1, S2 (QM9GWBSE)
  src_pbe2   TD-PBE0/def2-TZVP E1, E2 (QM8)
Each is then fine-tuned on the wave H CC2 shot sets with the `ctrl_lo` recipe (CC2-only updates on the tiled
shots), which is the raw control's recipe with a different start:
  ft_gw2_d{d}_k{k}, ft_pbe2_d{d}_k{k}
No source and no fine-tune sees a development or test molecule of the locked QM8 split.

N3 (iii) OE62H few-shot with shots from the development half only, for one scoring on the locked test half:
  oe62h_d{d}_k{k}      the wave F recipe (he_heads_s17, GW and aux replay, shots on the GW head)
  oe62h_raw_d{d}_k{k}  raw UMA-S with new S1-S5 heads trained on the same shots only (tiled, GW recipe rates)
The k0 control is the wave F one (runs/fewshot_oe62h/ext_k0.csv).

Writes the label files under data/processed/wave_n/, one YAML per run and source.txt, target.txt,
oe62h_gw.txt, oe62h_raw.txt under <run-dir>/configs/, and data/processed/wave_n/manifest.json.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import yaml

from build_oe62h_shots import ENERGY, nested_shots, pack_shots
from build_oe62h_shots import run_config as oe62h_run_config
from build_qm8_controls import control_config, tiled, training_file
from build_qm8_shots import split_sha256

SOURCES = {"src_gw2": ("S1_GW_eV", "S2_GW_eV"), "src_pbe2": ("E1_pbe0tz_eV", "E2_pbe0tz_eV")}
TARGETS = {"ft_gw2": "src_gw2", "ft_pbe2": "src_pbe2"}
OE62H_KS = (25, 50, 100, 200)
OE62H_DRAWS = 3
OE62H_SEED = 392
TAGS = ["QM9GWBSE", "few-shot", "wave-n", "TASK-392"]


def _finish(cfg: dict, name: str, run_dir: str, checkpoint_dir: str, extra_tags: list[str]) -> dict:
    cfg["training"].update(checkpoint_path=f"{checkpoint_dir}/{name}.pt", metrics_csv_path=f"{run_dir}/{name}.metrics.csv",
                           summary_json_path=f"{run_dir}/{name}.summary.json")
    cfg["wandb"].update(name=f"wave_n_{name}", group="wave-n", tags=[*TAGS, *extra_tags])
    return cfg


def source_config(template: dict, name: str, packed_path: str, run_dir: str, checkpoint_dir: str, pool_path: str) -> dict:
    """Raw UMA-S on one simulator's E1, E2 of the full molecules: the wave I `full_uma` recipe."""
    cfg = control_config(template, name, packed_path, "hi", run_dir, pool_path, epochs=40, batch_size=64, warmup_epochs=2,
                         start_factor=0.01, checkpoint_metric="val_energy_eV_mae", max_hours=1.3)
    return _finish(cfg, name, run_dir, checkpoint_dir, ["QM8", "supervision-ablation"])


def target_config(template: dict, name: str, source: str, ctrl_path: str, run_dir: str, checkpoint_dir: str,
                  pool_path: str) -> dict:
    """The `ctrl_lo` recipe (CC2-only updates on the tiled shots) started from a source model."""
    cfg = control_config(template, name, ctrl_path, "lo", run_dir, pool_path)
    cfg["training"]["init_checkpoint"] = f"{checkpoint_dir}/{source}.pt"
    return _finish(cfg, name, run_dir, checkpoint_dir, ["QM8-CC2", "supervision-ablation"])


def oe62h_dev_draws(dev_keys: list[str], ks: tuple[int, ...] = OE62H_KS, draws: int = OE62H_DRAWS,
                    seed: int = OE62H_SEED) -> list[dict[int, list[str]]]:
    """Nested shot sets drawn from the development half only, one seeded permutation per draw."""
    pool = sorted(dev_keys)
    return [nested_shots(pool, list(ks), seed + d) for d in range(draws)]


def oe62h_gw_config(template: dict, name: str, shots_path: str, run_dir: str, checkpoint_dir: str) -> dict:
    """The wave F fine-tune (GW and aux replay, shots on the GW head) with development-half shots."""
    cfg = oe62h_run_config(template, name, shots_path, run_dir)
    return _finish(cfg, name, run_dir, checkpoint_dir, ["OE62H", "locked-test"])


def oe62h_raw_config(template: dict, name: str, packed_path: str, run_dir: str, checkpoint_dir: str) -> dict:
    """Raw UMA-S with new S1-S5 heads on the shots only: no GW model, no GW or aux data."""
    pool_path = template["post_inference"]["pool_path"]
    cfg = control_config(template, name, packed_path, "hi", run_dir, pool_path, max_hours=1.0)
    cfg["targets"] = {"columns": list(ENERGY)}
    cfg["post_inference"] = {"pool_path": pool_path, "out_csv": f"{run_dir}/ext_{name}.csv"}
    return _finish(cfg, name, run_dir, checkpoint_dir, ["OE62H", "locked-test", "control"])


def raw_training_file(shots: list[str], rows: int, pool: dict, index: dict, targets: dict) -> dict:
    """Packed training file of the external pool: the shots tiled to `rows` as train, the shots once as val."""
    train = tiled(shots, rows)
    out = pack_shots(train + shots, pool, index, targets)
    out["split"] = np.array(["train"] * len(train) + ["val"] * len(shots))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qm8-labels", default="data/processed/qm8_multifid/labels.csv")
    parser.add_argument("--folds", default="data/processed/qm8_fewshot/folds.json")
    parser.add_argument("--controls", default="data/processed/qm8_fewshot/controls/controls.json")
    parser.add_argument("--packed", default="data/processed/qm9gwbse/qm9gwbse_packed.npz")
    parser.add_argument("--qm8-template", default="configs/uma_fewshot_qm8cc2.yaml")
    parser.add_argument("--ext-labels", default="data/processed/external_testsets/labels.csv")
    parser.add_argument("--ext-pool", default="data/processed/external_testsets/pool.npz")
    parser.add_argument("--ext-split", default="configs/splits/external_dev_test.csv")
    parser.add_argument("--oe62h-template", default="configs/uma_fewshot_oe62h.yaml")
    parser.add_argument("--out-dir", default="data/processed/wave_n")
    parser.add_argument("--run-dir", default="runs/wave_n")
    parser.add_argument("--checkpoint-dir", default="checkpoints/wave_n")
    args = parser.parse_args()
    out, run_dir, ckpt = Path(args.out_dir), args.run_dir, args.checkpoint_dir
    config_dir = Path(run_dir) / "configs"
    for path in (out, config_dir):
        path.mkdir(parents=True, exist_ok=True)

    def write(cfg: dict, name: str) -> str:
        path = config_dir / f"{name}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        return str(path)

    # ---- N1: sources and fine-tunes on QM8 ----
    with open(args.qm8_labels, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    roles: dict[str, list[str]] = {"shot_pool": [], "dev": [], "test": []}
    for r in rows:
        roles[r["role"]].append(r["molecule_key"])
    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))
    if split_sha256(roles) != folds["split_sha256"]:
        raise SystemExit("the QM8 roles do not match the locked split in folds.json")
    controls = json.loads(Path(args.controls).read_text(encoding="utf-8"))
    holdout = list(controls["holdout"])
    held = set(holdout)
    full = [k for k in roles["shot_pool"] if k not in held]
    locked = set(roles["dev"]) | set(roles["test"])
    if len(full) != controls["full_molecules"] or (held | set(full)) & locked:
        raise SystemExit("the source molecules do not match the wave I full set, or touch the dev/test halves")
    packed = dict(np.load(args.packed, allow_pickle=False))
    index = {str(k): i for i, k in enumerate(packed["molecule_key"])}
    qm8_template = yaml.safe_load(Path(args.qm8_template).read_text(encoding="utf-8"))
    qm8_pool = str(Path(args.folds).parent / "pool.npz")
    by_key = {r["molecule_key"]: r for r in rows}
    source_cfgs, target_cfgs = [], []
    for name, columns in SOURCES.items():
        table = {k: tuple(sorted(float(by_key[k][c]) for c in columns)) for k in full + holdout}
        path = out / f"{name}_train.npz"
        np.savez(path, **training_file(full, holdout, packed, index, table))
        source_cfgs.append(write(source_config(qm8_template, name, str(path), run_dir, ckpt, qm8_pool), name))
    ctrl_dir = Path(args.controls).parent
    for arm, source in TARGETS.items():
        for d in range(len(folds["shots"])):
            for k in folds["ks"]:
                name = f"{arm}_d{d}_k{k}"
                target_cfgs.append(write(target_config(qm8_template, name, source, str(ctrl_dir / f"ctrl_d{d}_k{k}.npz"),
                                                       run_dir, ckpt, qm8_pool), name))

    # ---- N3 (iii): OE62H, shots from the development half ----
    with open(args.ext_split, newline="", encoding="utf-8") as stream:
        half = {r["molecule_key"]: r["half"] for r in csv.DictReader(stream) if r["set"] == "OE62H"}
    with open(args.ext_labels, newline="", encoding="utf-8") as stream:
        targets = {r["molecule_key"]: [float(r[c]) for c in ENERGY] for r in csv.DictReader(stream)
                   if r["set"] == "OE62H" and all(r[c] for c in ENERGY)}
    pool = dict(np.load(args.ext_pool, allow_pickle=False))
    pool_index = {str(k): i for i, k in enumerate(pool["molecule_key"])}
    dev = sorted(k for k, h in half.items() if h == "dev" and k in targets and k in pool_index)
    test = sorted(k for k, h in half.items() if h == "test" and k in targets and k in pool_index)
    draws = oe62h_dev_draws(dev)
    if any(k in set(test) for shots in draws for chosen in shots.values() for k in chosen):
        raise SystemExit("an OE62H shot is in the locked test half")
    oe62h_template = yaml.safe_load(Path(args.oe62h_template).read_text(encoding="utf-8"))
    gw_cfgs, raw_cfgs = [], []
    for d, shots in enumerate(draws):
        for k, chosen in shots.items():
            shots_path = out / f"oe62h_d{d}_k{k}.npz"
            np.savez(shots_path, **pack_shots(chosen, pool, pool_index, targets))
            name = f"oe62h_d{d}_k{k}"
            gw_cfgs.append(write(oe62h_gw_config(oe62h_template, name, str(shots_path), run_dir, ckpt), name))
            raw_path = out / f"oe62h_raw_d{d}_k{k}.npz"
            np.savez(raw_path, **raw_training_file(chosen, int(controls["rows_per_epoch"]), pool, pool_index, targets))
            name = f"oe62h_raw_d{d}_k{k}"
            raw_cfgs.append(write(oe62h_raw_config(oe62h_template, name, str(raw_path), run_dir, ckpt), name))

    for name, paths in (("source", source_cfgs), ("target", target_cfgs), ("oe62h_gw", gw_cfgs), ("oe62h_raw", raw_cfgs)):
        (config_dir / f"{name}.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
    manifest = {"task": "TASK-392", "qm8_split_sha256": folds["split_sha256"], "ks": folds["ks"], "draws": len(folds["shots"]),
                "source_molecules": len(full), "holdout": len(holdout), "sources": {k: list(v) for k, v in SOURCES.items()},
                "targets": TARGETS,
                "oe62h": {"dev": len(dev), "test": len(test), "ks": list(OE62H_KS), "seed": OE62H_SEED,
                          "shots": [{str(k): v for k, v in shots.items()} for shots in draws], "test_keys": test},
                "runs": {"source": len(source_cfgs), "target": len(target_cfgs), "oe62h_gw": len(gw_cfgs),
                         "oe62h_raw": len(raw_cfgs)}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "oe62h"}, indent=1))
    print(json.dumps({k: v for k, v in manifest["oe62h"].items() if k not in ("shots", "test_keys")}))


if __name__ == "__main__":
    main()
