#!/usr/bin/env python3
"""Wave N build, second backbone (TASK-392 N5, Roadmap v5 A6): does the few-shot saving depend on UMA-S?

The N1 question on ViSNet, with checkpoints that already exist. Each run fine-tunes a ViSNet (the PubChemQC-e20
architecture) on k QM8 CC2 shots and predicts the QM8 development half. The runs differ in where the encoder
comes from; the readout always starts fresh (two energies, E1 and E2):
  raw     random initialisation: no pretraining at all
  tddft   checkpoints/pubchemqc_s5_pretrain_e20.pt: 3.2M PubChemQC TD-DFT molecules, no GW label
  gw      checkpoints/pubchemqc_e20_enc_qm9gwbse_full_finetune_s17.pt: the same, then fine-tuned on QM9GWBSE
Shots, held-back molecules and development half are those of the UMA experiments (scripts/build_qm8_shots.py,
build_qm8_controls.py). The locked QM8 test half is never written to a manifest.

The ViSNet trainer reads targets from a manifest CSV and geometries from the QM9GWBSE HDF5, so each (draw, k)
gets a manifest whose S1_eV, S2_eV columns hold the CC2 energies: the shots repeated to a fixed number of rows
(train), the 256 held-back molecules (val, used to pick the epoch) and the development half (the trainer's
"test" split, only predicted). Every run sees the same number of training samples as the UMA runs
(2 epochs x 13,384 rows there; 4 epochs x 6,692 rows here).

Writes data/processed/wave_n/visnet/{manifest,split}_d{d}_k{k}.csv, one YAML per run under
<run-dir>/configs/ and <run-dir>/configs/visnet.txt (one config per line: draw-major, then k, then source).
--smoke also writes a tiny CPU variant of the first run of each source to <run-dir>/smoke/.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import yaml

SOURCES = {"raw": None, "tddft": "checkpoints/pubchemqc_s5_pretrain_e20.pt",
           "gw": "checkpoints/pubchemqc_e20_enc_qm9gwbse_full_finetune_s17.pt"}
TARGETS = ["S1_eV", "S2_eV"]
ROWS_PER_EPOCH = 6692   # with 4 epochs: the 26,768 training samples of the UMA few-shot runs
EPOCHS = 4
BATCH_SIZE = 8


def manifest_rows(base: dict[str, dict], cc2: dict[str, tuple[float, float]], shots: list[str], holdout: list[str],
                  dev: list[str], rows_per_epoch: int = ROWS_PER_EPOCH) -> tuple[list[dict], list[tuple[str, str]]]:
    """Manifest rows (shots tiled, then held-back, then development molecules) with CC2 in S1_eV, S2_eV, and the
    split assignment of every distinct molecule."""
    roles = [(k, "train") for k in shots] + [(k, "val") for k in holdout] + [(k, "test") for k in dev]
    if len({k for k, _ in roles}) != len(roles):
        raise ValueError("a molecule has two roles")
    tiled = [shots[i % len(shots)] for i in range(rows_per_epoch)]
    rows = []
    for key in tiled + holdout + dev:
        row = dict(base[key])
        row["S1_eV"], row["S2_eV"] = (f"{v:.6f}" for v in sorted(cc2[key]))
        row["status"] = "ok"
        rows.append(row)
    return rows, roles


def run_config(template: dict, name: str, source: str, manifest: str, split: str, run_dir: str, checkpoint_dir: str) -> dict:
    cfg = copy.deepcopy(template)
    cfg["dataset"].update(manifest_path=manifest, split_path=split, split_column="random_split", local_copy=False)
    cfg["targets"] = {"columns": list(TARGETS)}
    cfg.pop("transfer", None)
    if SOURCES[source]:
        cfg["transfer"] = {"checkpoint_path": SOURCES[source], "mode": "encoder_finetune"}
    t = cfg["training"]
    t.update(epochs=EPOCHS, batch_size=BATCH_SIZE, checkpoint_path=f"{checkpoint_dir}/{name}.pt",
             metrics_csv_path=f"{run_dir}/{name}.metrics.csv", summary_json_path=f"{run_dir}/{name}.summary.json",
             checkpoint_metric="val_energy_eV_mae")
    t["scheduler"] = {"type": "warmup_cosine", "warmup_epochs": 1, "start_factor": 0.1, "min_lr": 1.0e-05}
    cfg["wandb"].update(name=f"wave_n_{name}", group="wave-n", tags=["QM8-CC2", "few-shot", "ViSNet", "wave-n", "TASK-392"])
    cfg["evaluation"] = {"predictions_csv_path": f"{run_dir}/{name}.dev_predictions.csv",
                         "val_predictions_csv_path": f"{run_dir}/{name}.heldback_predictions.csv"}
    return cfg


def smoke_config(cfg: dict, out_dir: str) -> dict:
    """A CPU variant that finishes in a minute: two epochs (the warmup needs fewer epochs than the run), no W&B,
    outputs under out_dir."""
    out = copy.deepcopy(cfg)
    out["wandb"]["enabled"] = False
    t = out["training"]
    t.update(device="cpu", epochs=2, checkpoint_path=f"{out_dir}/smoke.pt", metrics_csv_path=f"{out_dir}/smoke.metrics.csv",
             summary_json_path=f"{out_dir}/smoke.summary.json")
    t["dataloader"] = {"num_workers": 0}
    out["evaluation"] = {"predictions_csv_path": f"{out_dir}/dev_predictions.csv",
                         "val_predictions_csv_path": f"{out_dir}/heldback_predictions.csv"}
    return out


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qm8-labels", default="data/processed/qm8_multifid/labels.csv")
    parser.add_argument("--folds", default="data/processed/qm8_fewshot/folds.json")
    parser.add_argument("--controls", default="data/processed/qm8_fewshot/controls/controls.json")
    parser.add_argument("--manifest", default="data/processed/qm9gwbse/manifest.csv")
    parser.add_argument("--template", default="configs/pubchemqc_e20_enc_qm9gwbse_full_finetune_s17.yaml")
    parser.add_argument("--out-dir", default="data/processed/wave_n/visnet")
    parser.add_argument("--run-dir", default="runs/wave_n/visnet")
    parser.add_argument("--checkpoint-dir", default="checkpoints/wave_n")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    out, run_dir = Path(args.out_dir), args.run_dir
    config_dir = Path(run_dir) / "configs"
    for path in (out, config_dir):
        path.mkdir(parents=True, exist_ok=True)
    with open(args.qm8_labels, newline="", encoding="utf-8") as stream:
        labels = {r["molecule_key"]: r for r in csv.DictReader(stream)}
    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))
    holdout = list(json.loads(Path(args.controls).read_text(encoding="utf-8"))["holdout"])
    dev = list(folds["dev"])
    if any(labels[k]["role"] != "dev" for k in dev) or any(labels[k]["role"] != "shot_pool" for k in holdout):
        raise SystemExit("the development or held-back molecules do not match the locked QM8 roles")
    cc2 = {k: (float(r["E1_cc2_eV"]), float(r["E2_cc2_eV"])) for k, r in labels.items() if r["role"] != "test"}
    wanted = set(dev) | set(holdout) | {k for draw in folds["shots"] for chosen in draw.values() for k in chosen}
    with open(args.manifest, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = list(reader.fieldnames or [])
        base = {r["molecule_key"]: r for r in reader if r["molecule_key"] in wanted}
    missing = wanted - set(base)
    if missing:
        raise SystemExit(f"{len(missing)} QM8 molecules are not in the QM9GWBSE manifest, e.g. {sorted(missing)[:3]}")
    template = yaml.safe_load(Path(args.template).read_text(encoding="utf-8"))

    configs, smoke = [], []
    for d, draw in enumerate(folds["shots"]):
        for k in folds["ks"]:
            shots = draw[str(k)]
            if any(labels[s]["role"] != "shot_pool" for s in shots):
                raise SystemExit("a shot is outside the shot pool")
            rows, roles = manifest_rows(base, cc2, shots, holdout, dev)
            manifest, split = out / f"manifest_d{d}_k{k}.csv", out / f"split_d{d}_k{k}.csv"
            write_csv(manifest, fields, rows)
            write_csv(split, ["molecule_key", "random_split"], [{"molecule_key": key, "random_split": role} for key, role in roles])
            for source in SOURCES:
                name = f"visnet_{source}_d{d}_k{k}"
                cfg = run_config(template, name, source, str(manifest), str(split), run_dir, args.checkpoint_dir)
                path = config_dir / f"{name}.yaml"
                path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
                configs.append(str(path))
                if args.smoke and d == 0 and k == folds["ks"][0]:
                    sdir = Path(run_dir) / "smoke" / source
                    sdir.mkdir(parents=True, exist_ok=True)
                    tiny_rows, tiny_roles = manifest_rows(base, cc2, shots[:8], holdout[:8], dev[:8], rows_per_epoch=16)
                    write_csv(sdir / "manifest.csv", fields, tiny_rows)
                    write_csv(sdir / "split.csv", ["molecule_key", "random_split"],
                              [{"molecule_key": key, "random_split": role} for key, role in tiny_roles])
                    tiny = smoke_config(run_config(template, name, source, str(sdir / "manifest.csv"), str(sdir / "split.csv"),
                                                   run_dir, args.checkpoint_dir), str(sdir))
                    (sdir / "smoke.yaml").write_text(yaml.safe_dump(tiny, sort_keys=False), encoding="utf-8")
                    smoke.append(str(sdir / "smoke.yaml"))
    (config_dir / "visnet.txt").write_text("\n".join(configs) + "\n", encoding="utf-8")
    if smoke:
        (Path(run_dir) / "smoke" / "smoke.txt").write_text("\n".join(smoke) + "\n", encoding="utf-8")
    print(json.dumps({"runs": len(configs), "sources": SOURCES, "ks": folds["ks"], "draws": len(folds["shots"]),
                      "development_molecules": len(dev), "held_back": len(holdout), "rows_per_epoch": ROWS_PER_EPOCH,
                      "epochs": EPOCHS, "smoke": smoke}, indent=1))


if __name__ == "__main__":
    main()
