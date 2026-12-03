#!/usr/bin/env python3
"""Wave J build: follow-up controls for the QM8 CC2 transfer result (TASK-363) and the simulator-count
pilot (TASK-364). Needs the wave H and wave I files (build_qm8_shots.py, build_qm8_controls.py).

J1 controls, configs in runs/fewshot_qm8/configs_j/ (outputs beside the wave I ones in runs/fewshot_qm8/):
  ctrlx_hi_d{d}_k{k}  the wave I raw UMA-S control (hi learning rates) trained 8x longer: 16 epochs of the same
                      tiled file, 1 warm-up epoch, checkpoint chosen on the 256 held-back molecules. k = 400, 1600.
  nr_d{d}_k{k}        the H1 recipe (GW-init, CC2 head copied from the GW head) with training.shots_only:
                      the GW and aux batches give no gradient ("no replay"). Every k.

J2 pilot: does training the GW model on more simulators make a held-out one cheaper to learn? QM8 has E1, E2
of the same molecules at RI-CC2, TD-PBE0/def2-SVP, TD-PBE0/def2-TZVP and TD-CAM-B3LYP/def2-TZVP (column blocks
of qm8.sdf.csv in that order). Source labels come only from the wave I "full" molecules (the shot pool
without the held-back ones); the dev and test halves never train a source head.
  data/processed/qm8_multifid/src_{cam,pbe0svp,pbe0tz}.npz   source labels as S1_eV, S2_eV
  data/processed/qm8_multifid/cam_d{d}_k{k}.npz              CAM-B3LYP shots on the H1 shot keys
  data/processed/qm8_multifid/labels.csv                     every simulator's E1, E2 per molecule, with roles
  stage A (runs/multifid_qm8/configs/source.txt): src_rep (replay only), src_cam, src_pbe, src_all. Start
      he_heads_s17, H1 schedule; each simulator trains its own energy head (`fidelity_heads`), batch 32.
  stage B (target.txt): the H1 fine-tune on k shots of a held-out simulator.
      cc2_all_d{d}_k{k}  CC2 from src_all        cam_gw_d{d}_k{k}  CAM-B3LYP from the GW-only model
      cam_pbe_d{d}_k{k}  CAM-B3LYP from src_pbe
"""
from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import tarfile
from pathlib import Path

import numpy as np
import yaml

from build_qm8_controls import control_config
from build_qm8_shots import HARTREE_EV, STATES, pack_molecules, run_config, split_sha256

PROTOCOLS = {"pbe0svp": ("E1-PBE0", 5), "pbe0tz": ("E1-PBE0", 9), "cam": ("E1-CAM", 13)}  # header label, column of E1
SOURCES = {"src_rep": [], "src_cam": ["cam"], "src_pbe": ["pbe0svp", "pbe0tz"], "src_all": ["cam", "pbe0svp", "pbe0tz"]}
TARGET_ARMS = {"cc2_all": ("cc2", "src_all"), "cam_gw": ("cam", None), "cam_pbe": ("cam", "src_pbe")}  # arm: target, source
LONG_KS = (400, 1600)


def parse_protocol_rows(rows) -> dict[str, dict[str, tuple[float, float]]]:
    """protocol -> gdb9 index (string key) -> (E1, E2) in eV, ascending, from qm8.sdf.csv rows with a header."""
    rows = iter(rows)
    header = [h.strip() for h in next(rows)]
    for name, (label, col) in PROTOCOLS.items():
        if len(header) <= col + 1 or header[col] != label:
            raise ValueError(f"unexpected qm8.sdf.csv header at column {col} for {name}: {header[col:col + 2]}")
    out: dict[str, dict[str, tuple[float, float]]] = {name: {} for name in PROTOCOLS}
    for row in rows:
        if not row or not row[0].strip():
            continue
        key = str(int(float(row[0])))
        for name, (_, col) in PROTOCOLS.items():
            e1, e2 = sorted(float(v) * HARTREE_EV for v in row[col:col + 2])
            out[name][key] = (e1, e2)
    return out


def read_protocols(tar_path: str) -> dict[str, dict[str, tuple[float, float]]]:
    with tarfile.open(tar_path) as tar:
        members = {Path(m.name).name: m for m in tar.getmembers()}
        return parse_protocol_rows(csv.reader(io.TextIOWrapper(tar.extractfile(members["qm8.sdf.csv"]), encoding="utf-8")))


def _paths(cfg: dict, name: str, run_dir: str, checkpoint_dir: str) -> None:
    cfg["training"].update(checkpoint_path=f"{checkpoint_dir}/{name}.pt", metrics_csv_path=f"{run_dir}/{name}.metrics.csv",
                           summary_json_path=f"{run_dir}/{name}.summary.json")


def _wandb(cfg: dict, name: str, group: str, task: str) -> None:
    cfg["wandb"].update(name=name, group=group, tags=["QM9GWBSE", "QM8", "few-shot", "multi-fidelity", task])


def source_config(template: dict, name: str, heads: list[str], data_dir: str, run_dir: str, pool_path: str,
                  batch_size: int = 32) -> dict:
    """Stage A: the H1 schedule (GW and aux replay) with one trained energy head per source simulator, no shots."""
    cfg = copy.deepcopy(template)
    cfg.pop("shots", None)
    _paths(cfg, name, run_dir, "checkpoints/multifid_qm8")
    _wandb(cfg, f"multifid_qm8_{name}", "uma-wave-j-multifid", "TASK-364")
    if heads:
        cfg["fidelity_heads"] = [{"name": h, "packed_path": f"{data_dir}/src_{h}.npz", "columns": list(STATES),
                                  "weight": 1.0, "batch_size": batch_size} for h in heads]
    cfg["post_inference"] = [{"pool_path": pool_path, "out_csv": f"{run_dir}/pool_{name}_gw.csv"}] + [
        {"pool_path": pool_path, "out_csv": f"{run_dir}/pool_{name}_{h}.csv", "fidelity": h} for h in heads]
    return cfg


def target_config(template: dict, name: str, shots_path: str, source: str | None, run_dir: str, pool_path: str) -> dict:
    """Stage B: the H1 fine-tune on the shots of a held-out simulator, from a stage A model or the GW-only model."""
    cfg = copy.deepcopy(template)
    _paths(cfg, name, run_dir, "checkpoints/multifid_qm8")
    _wandb(cfg, f"multifid_qm8_{name}", "uma-wave-j-multifid", "TASK-364")
    if source is not None:
        cfg["training"]["init_checkpoint"] = f"checkpoints/multifid_qm8/{source}.pt"
        cfg["fidelity_heads"] = [{"name": h, "in_checkpoint": True} for h in SOURCES[source]]
    cfg["shots"]["packed_path"] = shots_path
    cfg["post_inference"] = [{"pool_path": pool_path, "out_csv": f"{run_dir}/{name}.csv", "fidelity": "shots"},
                             {"pool_path": pool_path, "out_csv": f"{run_dir}/gw_{name}.csv"}]
    return cfg


def long_control_config(template: dict, name: str, packed_path: str, run_dir: str, pool_path: str, epochs: int = 16) -> dict:
    cfg = control_config(template, name, packed_path, "hi", run_dir, pool_path, epochs=epochs, warmup_epochs=1.0,
                         checkpoint_metric="val_energy_eV_mae", max_hours=1.5)
    _wandb(cfg, f"fewshot_qm8_{name}", "uma-wave-j-controls", "TASK-363")
    return cfg


def noreplay_config(template: dict, name: str, shots_path: str, run_dir: str, pool_path: str) -> dict:
    cfg = run_config(template, name, shots_path, run_dir, pool_path)
    cfg["training"]["shots_only"] = True
    _wandb(cfg, f"fewshot_qm8_{name}", "uma-wave-j-controls", "TASK-363")
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qm8", default="data/raw/qm8/gdb8.tar.gz")
    parser.add_argument("--labels", default="data/processed/qm8_fewshot/labels.csv")
    parser.add_argument("--folds", default="data/processed/qm8_fewshot/folds.json")
    parser.add_argument("--controls", default="data/processed/qm8_fewshot/controls/controls.json")
    parser.add_argument("--packed", default="data/processed/qm9gwbse/qm9gwbse_packed.npz")
    parser.add_argument("--template", default="configs/uma_fewshot_qm8cc2.yaml")
    parser.add_argument("--out-dir", default="data/processed/qm8_multifid")
    parser.add_argument("--run-dir", default="runs/multifid_qm8")
    parser.add_argument("--fewshot-run-dir", default="runs/fewshot_qm8")
    args = parser.parse_args()

    with open(args.labels, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    roles: dict[str, list[str]] = {"shot_pool": [], "dev": [], "test": []}
    for r in rows:
        roles[r["role"]].append(r["molecule_key"])
    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))
    if split_sha256(roles) != folds["split_sha256"]:
        raise SystemExit("labels.csv roles do not match the locked QM8 split in folds.json")
    controls = json.loads(Path(args.controls).read_text(encoding="utf-8"))
    held = set(controls["holdout"])
    full = [k for k in roles["shot_pool"] if k not in held]
    if len(full) != controls["full_molecules"] or held & (set(roles["dev"]) | set(roles["test"])):
        raise SystemExit("the source molecules do not match the wave I full set")
    protocols = read_protocols(args.qm8)
    missing = [k for r in rows for k in [r["molecule_key"]] if any(k not in table for table in protocols.values())]
    if missing:
        raise SystemExit(f"{len(missing)} QM8 molecules have no TD-DFT row, e.g. {missing[:3]}")
    packed = dict(np.load(args.packed, allow_pickle=False))
    index = {str(k): i for i, k in enumerate(packed["molecule_key"])}

    out, run_dir = Path(args.out_dir), args.run_dir
    config_dir, config_j = Path(run_dir) / "configs", Path(args.fewshot_run_dir) / "configs_j"
    for path in (out, config_dir, config_j):
        path.mkdir(parents=True, exist_ok=True)
    template = yaml.safe_load(Path(args.template).read_text(encoding="utf-8"))
    pool_path = str(Path(args.folds).parent / "pool.npz")
    shots_dir = Path(args.folds).parent

    def write(directory: Path, cfg: dict, name: str) -> Path:
        path = directory / f"{name}.yaml"
        path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        return path

    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["molecule_key", "role", "E1_cc2_eV", "E2_cc2_eV", "S1_GW_eV", "S2_GW_eV",
                         *(f"E{n}_{p}_eV" for p in PROTOCOLS for n in (1, 2))])
        for r in rows:
            k = r["molecule_key"]
            writer.writerow([k, r["role"], r["E1_CC2_eV"], r["E2_CC2_eV"], r["S1_GW_eV"], r["S2_GW_eV"],
                             *(f"{v:.6f}" for p in PROTOCOLS for v in protocols[p][k])])
    for name, table in protocols.items():
        np.savez(out / f"src_{name}.npz", **pack_molecules(full, packed, index, table))

    # J2 stage A and B
    source = [write(config_dir, source_config(template, name, heads, str(out), run_dir, pool_path), name)
              for name, heads in SOURCES.items()]
    target = []
    for d, draw in enumerate(folds["shots"]):
        for k in folds["ks"]:
            chosen = draw[str(k)]
            cam_shots = out / f"cam_d{d}_k{k}.npz"
            np.savez(cam_shots, **pack_molecules(chosen, packed, index, protocols["cam"]))
            for arm, (sim, src) in TARGET_ARMS.items():
                name = f"{arm}_d{d}_k{k}"
                shots_path = str(cam_shots) if sim == "cam" else str(shots_dir / f"d{d}_k{k}.npz")
                target.append(write(config_dir, target_config(template, name, shots_path, src, run_dir, pool_path), name))
    (config_dir / "source.txt").write_text("\n".join(map(str, source)) + "\n", encoding="utf-8")
    (config_dir / "target.txt").write_text("\n".join(map(str, target)) + "\n", encoding="utf-8")

    # J1 controls
    ctrlx, noreplay = [], []
    for d in range(len(folds["shots"])):
        for k in folds["ks"]:
            if k in LONG_KS:
                name = f"ctrlx_hi_d{d}_k{k}"
                ctrl_file = str(shots_dir / "controls" / f"ctrl_d{d}_k{k}.npz")
                ctrlx.append(write(config_j, long_control_config(template, name, ctrl_file, args.fewshot_run_dir, pool_path), name))
            name = f"nr_d{d}_k{k}"
            noreplay.append(write(config_j, noreplay_config(template, name, str(shots_dir / f"d{d}_k{k}.npz"),
                                                            args.fewshot_run_dir, pool_path), name))
    (config_j / "ctrlx.txt").write_text("\n".join(map(str, ctrlx)) + "\n", encoding="utf-8")
    (config_j / "nr.txt").write_text("\n".join(map(str, noreplay)) + "\n", encoding="utf-8")

    dev = roles["dev"]
    cc2_dev = np.array([[float(r["E1_CC2_eV"]), float(r["E2_CC2_eV"])] for r in rows if r["role"] == "dev"])
    manifest = {"split_sha256": folds["split_sha256"], "ks": folds["ks"], "draws": len(folds["shots"]),
                "source_molecules": len(full), "protocols": list(PROTOCOLS), "sources": SOURCES,
                "target_arms": {arm: {"target": sim, "source": src} for arm, (sim, src) in TARGET_ARMS.items()},
                "dev_label_as_cc2_mae_eV": {p: float(np.abs(np.array([protocols[p][k] for k in dev]) - cc2_dev).mean())
                                            for p in PROTOCOLS},
                "runs": {"source": len(source), "target": len(target), "ctrlx": len(ctrlx), "nr": len(noreplay)}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
