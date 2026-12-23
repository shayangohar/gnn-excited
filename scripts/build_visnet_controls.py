#!/usr/bin/env python3
"""Wave N build, ViSNet controls (TASK-392 N5b, KNOW-402): the two runs that make the N5 table readable.

  long     the raw ViSNet control at k = 400 and 1,600 with 8x the training samples of the N5 runs (32 epochs of
           6,692 tiled rows; the UMA-S long control of wave J also trained 8x longer). Epoch chosen on the 256
           held-back molecules, as in every N5 run.
  source   two raw ViSNets trained on the SAME 17,234 molecules (those of the UMA-S sources of N1) with the same
           recipe, one on the qsGW-BSE S1, S2 labels and one on the TD-PBE0/def2-TZVP E1, E2 labels. In N5 the GW
           encoder had seen more molecules than the TD-DFT one, so it could not separate labels from chemistry.
  target   each source fine-tuned on the wave H CC2 shot sets with the N5 recipe (encoder kept, fresh readout).

The few-shot manifests are the ones scripts/build_wave_n_visnet.py wrote. A source predicts the QM8 development
half with its own simulator's labels as targets. No locked QM8 test molecule enters any file.

Writes data/processed/wave_n/visnet/{manifest,split}_src17_{gw,pbe}.csv, one YAML per run and long.txt,
source.txt, target17.txt under <run-dir>/configs/. --smoke also writes a tiny CPU chain (a source, a fine-tune
from it, a long control) to <run-dir>/smoke_controls/.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import yaml

from build_qm8_shots import split_sha256
from build_wave_n_visnet import TARGETS, manifest_rows, run_config, smoke_config, write_csv

SOURCES = {"gw": ("S1_GW_eV", "S2_GW_eV"), "pbe": ("E1_pbe0tz_eV", "E2_pbe0tz_eV")}
LONG_EPOCHS = 32          # 8x the 4 epochs of the N5 runs
LONG_KS = (400, 1600)     # at k = 25 and 100 the short raw runs already fit their shots exactly
TAGS = ["QM8", "ViSNet", "wave-n", "TASK-392"]


def source_config(template: dict, name: str, manifest: str, split: str, run_dir: str, checkpoint_dir: str) -> dict:
    """A raw ViSNet on one simulator's E1, E2 with the production ViSNet recipe (50 epochs, batch 16)."""
    cfg = run_config(template, name, "raw", manifest, split, run_dir, checkpoint_dir)
    cfg["training"].update(epochs=template["training"]["epochs"], batch_size=template["training"]["batch_size"],
                           scheduler=copy.deepcopy(template["training"]["scheduler"]))
    cfg["wandb"]["tags"] = [*TAGS, "supervision-ablation"]
    return cfg


def target_config(template: dict, name: str, source_checkpoint: str, manifest: str, split: str, run_dir: str,
                  checkpoint_dir: str) -> dict:
    """The N5 fine-tune with another encoder."""
    cfg = run_config(template, name, "raw", manifest, split, run_dir, checkpoint_dir)
    cfg["transfer"] = {"checkpoint_path": source_checkpoint, "mode": "encoder_finetune"}
    return cfg


def long_config(template: dict, name: str, manifest: str, split: str, run_dir: str, checkpoint_dir: str) -> dict:
    """The N5 raw control, trained longer. Nothing else changes."""
    cfg = run_config(template, name, "raw", manifest, split, run_dir, checkpoint_dir)
    cfg["training"]["epochs"] = LONG_EPOCHS
    return cfg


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
    out, run_dir, ckpt = Path(args.out_dir), args.run_dir, args.checkpoint_dir
    config_dir = Path(run_dir) / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)

    with open(args.qm8_labels, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    roles: dict[str, list[str]] = {"shot_pool": [], "dev": [], "test": []}
    for r in rows:
        roles[r["role"]].append(r["molecule_key"])
    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))
    controls = json.loads(Path(args.controls).read_text(encoding="utf-8"))
    if split_sha256(roles) != folds["split_sha256"]:
        raise SystemExit("the QM8 roles do not match the locked split in folds.json")
    holdout, dev = list(controls["holdout"]), list(folds["dev"])
    held = set(holdout)
    full = [k for k in roles["shot_pool"] if k not in held]
    if len(full) != controls["full_molecules"] or set(dev) != set(roles["dev"]) or not held <= set(roles["shot_pool"]):
        raise SystemExit("the source molecules do not match the N1 sources")
    used = set(full) | held | set(dev)
    if used & set(roles["test"]):
        raise SystemExit("a locked QM8 test molecule is in a source")
    labels = {r["molecule_key"]: r for r in rows if r["molecule_key"] in used}
    with open(args.manifest, newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = list(reader.fieldnames or [])
        base = {r["molecule_key"]: r for r in reader if r["molecule_key"] in used}
    template = yaml.safe_load(Path(args.template).read_text(encoding="utf-8"))

    def write(cfg: dict, path: Path) -> str:
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        return str(path)

    def few_shot_files(d: int, k: int) -> tuple[str, str]:
        paths = out / f"manifest_d{d}_k{k}.csv", out / f"split_d{d}_k{k}.csv"
        if not all(p.exists() for p in paths):
            raise SystemExit(f"{paths[0]} is missing: run scripts/build_wave_n_visnet.py first")
        return str(paths[0]), str(paths[1])

    source_cfgs, target_cfgs, long_cfgs, tiny = [], [], [], {}
    for source, columns in SOURCES.items():
        table = {k: (float(labels[k][columns[0]]), float(labels[k][columns[1]])) for k in used}
        manifest, split = out / f"manifest_src17_{source}.csv", out / f"split_src17_{source}.csv"
        table_rows, table_roles = manifest_rows(base, table, full, holdout, dev, rows_per_epoch=len(full))
        write_csv(manifest, fields, table_rows)
        write_csv(split, ["molecule_key", "random_split"], [{"molecule_key": k, "random_split": r} for k, r in table_roles])
        name = f"visnet_src17_{source}"
        cfg = source_config(template, name, str(manifest), str(split), run_dir, ckpt)
        source_cfgs.append(write(cfg, config_dir / f"{name}.yaml"))
        tiny.setdefault("source", (cfg, manifest_rows(base, table, full[:16], holdout[:8], dev[:8], rows_per_epoch=16)))
        for d in range(len(folds["shots"])):
            for k in folds["ks"]:
                name = f"visnet_{source}17_d{d}_k{k}"
                cfg = target_config(template, name, f"{ckpt}/visnet_src17_{source}.pt", *few_shot_files(d, k), run_dir, ckpt)
                target_cfgs.append(write(cfg, config_dir / f"{name}.yaml"))
                tiny.setdefault("target", (cfg, tiny["source"][1]))
    for d in range(len(folds["shots"])):
        for k in LONG_KS:
            name = f"visnet_rawlong_d{d}_k{k}"
            cfg = long_config(template, name, *few_shot_files(d, k), run_dir, ckpt)
            long_cfgs.append(write(cfg, config_dir / f"{name}.yaml"))
            tiny.setdefault("long", (cfg, tiny["source"][1]))
    for name, paths in (("source", source_cfgs), ("target17", target_cfgs), ("long", long_cfgs)):
        (config_dir / f"{name}.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")

    if args.smoke:
        smoke = Path(run_dir) / "smoke_controls"
        paths = []
        for part in ("source", "target", "long"):       # the fine-tune loads the encoder the source just saved
            cfg, (tiny_rows, tiny_roles) = tiny[part]
            sdir = smoke / part
            sdir.mkdir(parents=True, exist_ok=True)
            write_csv(sdir / "manifest.csv", fields, tiny_rows)
            write_csv(sdir / "split.csv", ["molecule_key", "random_split"],
                      [{"molecule_key": k, "random_split": r} for k, r in tiny_roles])
            small = smoke_config(cfg, str(sdir))
            small["dataset"].update(manifest_path=str(sdir / "manifest.csv"), split_path=str(sdir / "split.csv"))
            small["training"]["scheduler"]["warmup_epochs"] = 1     # the smoke run has two epochs
            if part == "target":
                small["transfer"]["checkpoint_path"] = str(smoke / "source" / "smoke.pt")
            paths.append(write(small, sdir / "smoke.yaml"))
        (smoke / "smoke.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
    print(json.dumps({"source": len(source_cfgs), "target": len(target_cfgs), "long": len(long_cfgs), "source_molecules": len(full),
                      "held_back": len(holdout), "development_molecules": len(dev), "long_epochs": LONG_EPOCHS,
                      "source_epochs": template["training"]["epochs"]}, indent=1))


if __name__ == "__main__":
    main()
