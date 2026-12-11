#!/usr/bin/env python3
"""Wave M configs (TASK-388): the six pilot runs that answer the fixed-data audit (DOC-385).

  M1  joint singlet+triplet loss fix (KNOW-382, KNOW-386), recipe uma_qm9gwbse_richind_st, seed 17
        m1a_ospin    ordering pairs within each spin; gap pairs as before (they are unbiased and they
                     supervise S_n - T_n)
        m1b_ogspin   ordering and gap pairs within each spin
  M2  absolute-error final phase, 8 epochs from the trained uma_qm9gwbse_richind_he_heads_s17 checkpoint
        m2c_mse      the same loss (what training longer does)
        m2h_huber    squared error with linear tails on the GW energies and gaps; the join is each column's
                     median absolute residual on 5,000 training molecules, measured at the start
  M3  directional readout (KNOW-384), recipe uma_qm9gwbse_richind, seed 17
        m3d_contract cross-channel contractions appended to the rich readout
        m3w_wide     the control: the same extra weights on inputs the head already has

Every run leaves the test split unread (evaluation.skip_test); TASK-388 holds the predictions and gates.
Writes <out>/<name>.yaml and <out>/configs.txt (one config path per line, in the order above).
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("m1a_ospin", "m1b_ogspin", "m2c_mse", "m2h_huber", "m3d_contract", "m3w_wide")
BASES = {"m1": "configs/uma_qm9gwbse_richind_st_s17.yaml", "m2": "configs/uma_qm9gwbse_richind_he_heads_s17.yaml",
         "m3": "configs/uma_qm9gwbse_richind_s17.yaml"}
M2_START = "checkpoints/uma_qm9gwbse_richind_he_heads_s17.pt"
M2_EPOCHS = 8
M2_LR_FACTOR = 0.25          # of the original learning rates
CALIBRATION_MOLECULES = 5000
CONTRACT_PAIRS = 16


def arm_config(arm: str, base: dict, run_dir: str = "runs/wave_m", checkpoint_dir: str = "checkpoints/wave_m") -> dict:
    """The config of one arm, from the config of its base recipe."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    cfg = copy.deepcopy(base)
    cfg.pop("post_inference", None)
    t = cfg["training"]
    t.update(checkpoint_path=f"{checkpoint_dir}/{arm}_s17.pt", metrics_csv_path=f"{run_dir}/{arm}_s17.metrics.csv",
             summary_json_path=f"{run_dir}/{arm}_s17.summary.json")
    cfg["evaluation"] = {"skip_test": True}
    cfg["wandb"].update(name=f"wave_m_{arm}_s17", group="wave-m",
                        tags=[*[tag for tag in cfg["wandb"].get("tags", []) if not str(tag).startswith("TASK-")], "TASK-388"])
    if arm.startswith("m1"):
        cfg["loss"]["ordering_scope"] = "spin"
        cfg["loss"]["gap_scope"] = "spin" if arm == "m1b_ogspin" else "interleaved"
    elif arm.startswith("m2"):
        t.update(init_checkpoint=M2_START, epochs=M2_EPOCHS, max_hours=4,
                 backbone_lr=float(t["backbone_lr"]) * M2_LR_FACTOR, head_lr=float(t["head_lr"]) * M2_LR_FACTOR,
                 # ends at the learning rate the original run ended at (0.01 of its peak)
                 scheduler={"warmup_epochs": 0.25, "start_factor": 0.1, "min_factor": 0.01 / M2_LR_FACTOR})
        cfg["loss"]["huber_calibration_molecules"] = CALIBRATION_MOLECULES  # both arms: one measures, one uses
        if arm == "m2h_huber":
            cfg["loss"].update(energy_loss="huber", huber_delta="auto", huber_gap_delta="auto")
    else:
        cfg["model"].update(readout="rich_contract" if arm == "m3d_contract" else "rich_wide", contract_pairs=CONTRACT_PAIRS)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="runs/wave_m/configs")
    parser.add_argument("--base-dir", default=str(ROOT), help="where the base configs are read from")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for arm in ARMS:
        with open(Path(args.base_dir) / BASES[arm[:2]], encoding="utf-8") as stream:
            base = yaml.safe_load(stream)
        path = out / f"{arm}.yaml"
        path.write_text(yaml.safe_dump(arm_config(arm, base), sort_keys=False), encoding="utf-8")
        paths.append(str(path))
    (out / "configs.txt").write_text("\n".join(paths) + "\n", encoding="utf-8")
    print(f"{len(paths)} configs in {out}")


if __name__ == "__main__":
    main()
