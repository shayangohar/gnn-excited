#!/usr/bin/env python3
"""N1 supervision ablation report (TASK-392): which pretraining gives the few-shot saving on QM8 CC2?

Development half only. Every arm fine-tunes on the same k CC2 shots with CC2-only updates; the arms differ in
the model they start from:
  raw_same_updates   raw UMA-S (the wave I `ctrl_lo` runs: same recipe, no pretraining on excited states)
  raw_best           the best raw control at that k (lo, hi or the 8x longer run)
  src_gw2            raw UMA-S trained on qsGW-BSE S1, S2 of the 17,234 full molecules
  src_pbe2           raw UMA-S trained on TD-PBE0/def2-TZVP E1, E2 of the same molecules, same recipe
  gw_full            the production-size GW model (he_heads_s17: 107k molecules, S1-S5, f, TD-DFT aux) with
                     CC2-only updates (the wave J `nr` runs)
Also each source's zero-shot error against CC2 and against its own simulator's labels, the labels the best
raw control needs to match each source, and the verdicts on the predictions written in TASK-392.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fewshot_qm8_report import labels_to_match
from head_to_head_report import paired_bootstrap, read_csv_columns

PRED = ["prediction_S1_eV", "prediction_S2_eV"]
OWN_LABELS = {"src_gw2": ("S1_GW_eV", "S2_GW_eV"), "src_pbe2": ("E1_pbe0tz_eV", "E2_pbe0tz_eV")}
ARM_FILES = {"raw_same_updates": ("fewshot", "qm8_ctrl_lo_d{d}_k{k}.csv"), "src_gw2": ("wave_n", "qm8_ft_gw2_d{d}_k{k}.csv"),
             "src_pbe2": ("wave_n", "qm8_ft_pbe2_d{d}_k{k}.csv"), "gw_full": ("fewshot", "qm8_nr_d{d}_k{k}.csv")}
RAW_FILES = ("qm8_ctrl_lo_d{d}_k{k}.csv", "qm8_ctrl_hi_d{d}_k{k}.csv", "qm8_ctrlx_hi_d{d}_k{k}.csv")


def mean_error(paths: list[Path], keys: list[str], target: np.ndarray) -> np.ndarray | None:
    """Per-molecule |error| averaged over states and over the draws whose prediction file exists."""
    errors = []
    for path in paths:
        if path.exists():
            pred = read_csv_columns(path, PRED)
            errors.append(np.abs(np.sort(np.array([pred[k] for k in keys]), axis=1) - target))
    return np.mean(errors, axis=0).mean(axis=1) if errors else None


def verdicts(rows: dict[str, dict], zero_shot: dict[str, float]) -> dict:
    """The TASK-392 predictions P1-P4 and the reading rule, from the per-k rows."""
    def diff(k: str, a: str, b: str) -> dict:
        return rows[k]["differences"][f"{a}_minus_{b}"]

    out = {
        "P1_pbe2_not_worse_than_gw2_at_25_and_100": bool(all(diff(k, "src_pbe2", "src_gw2")["eV"] <= 0 for k in ("25", "100"))),
        "P2_both_sources_beat_best_raw_at_every_k": bool(all(
            diff(k, s, "raw_best")["ci95"][1] < 0 for k in rows for s in ("src_gw2", "src_pbe2"))),
        "P3_gw2_at_least_10pct_worse_than_gw_full_at_25": bool(
            rows["25"]["src_gw2"]["E_agg_eV"] >= 1.10 * rows["25"]["gw_full"]["E_agg_eV"]),
        "P4_pbe2_zero_shot_below_gw_full_zero_shot": bool(zero_shot["src_pbe2"] < zero_shot["gw_full"]),
    }
    gw_better = all(diff(k, "src_gw2", "src_pbe2")["ci95"][1] < 0
                    and rows[k]["src_gw2"]["E_agg_eV"] <= 0.95 * rows[k]["src_pbe2"]["E_agg_eV"] for k in ("25", "100"))
    out["reading"] = ("excited_state_pretraining" if out["P1_pbe2_not_worse_than_gw2_at_25_and_100"]
                      else "higher_fidelity_pretraining_transfers_better" if gw_better else "no_detectable_difference")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", default="data/processed/qm8_multifid/labels.csv")
    parser.add_argument("--folds", default="data/processed/qm8_fewshot/folds.json")
    parser.add_argument("--controls", default="data/processed/qm8_fewshot/controls/controls.json")
    parser.add_argument("--fewshot-run-dir", default="runs/fewshot_qm8")
    parser.add_argument("--run-dir", default="runs/wave_n")
    parser.add_argument("--stored-dev", default="runs/fewshot_qm8_report.json")
    parser.add_argument("--report", default="runs/wave_n/supervision_report.json")
    args = parser.parse_args()
    with open(args.labels, newline="", encoding="utf-8") as stream:
        labels = {r["molecule_key"]: r for r in csv.DictReader(stream)}
    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))
    controls = json.loads(Path(args.controls).read_text(encoding="utf-8"))
    stored = json.loads(Path(args.stored_dev).read_text(encoding="utf-8"))
    dirs = {"fewshot": Path(args.fewshot_run_dir), "wave_n": Path(args.run_dir)}
    held = folds["dev"]  # the development half; the locked test half is never read here
    draws = range(len(folds["shots"]))

    def table(columns: tuple[str, str]) -> np.ndarray:
        return np.sort(np.array([[float(labels[k][c]) for c in columns] for k in held]), axis=1)

    y = table(("E1_cc2_eV", "E2_cc2_eV"))
    report: dict = {"task": "TASK-392", "half": "dev", "molecules": len(held), "split_sha256": folds["split_sha256"], "k": {},
                    "missing": []}
    zero_paths = {"src_gw2": dirs["wave_n"] / "qm8_src_gw2.csv", "src_pbe2": dirs["wave_n"] / "qm8_src_pbe2.csv",
                  "gw_full": dirs["fewshot"] / "qm8_k0.csv"}
    zero_shot, own = {}, {}
    for name, path in zero_paths.items():
        err = mean_error([path], held, y)
        if err is None:
            report["missing"].append(str(path))
            continue
        zero_shot[name] = float(err.mean())
        if name in OWN_LABELS:
            own[name] = float(mean_error([path], held, table(OWN_LABELS[name])).mean())
    report["zero_shot_E_agg_eV"], report["source_error_on_its_own_labels_eV"] = zero_shot, own

    raw_curve = []
    for k in folds["ks"]:
        errors = {}
        for arm, (where, pattern) in ARM_FILES.items():
            errors[arm] = mean_error([dirs[where] / pattern.format(d=d, k=k) for d in draws], held, y)
        raw_options = {p: mean_error([dirs["fewshot"] / p.format(d=d, k=k) for d in draws], held, y) for p in RAW_FILES}
        raw_options = {p: e for p, e in raw_options.items() if e is not None}
        best = min(raw_options, key=lambda p: raw_options[p].mean())
        errors["raw_best"] = raw_options[best]
        missing = [arm for arm, e in errors.items() if e is None]
        if missing:
            report["missing"] += [f"k={k}: {arm}" for arm in missing]
            continue
        rows: dict = {arm: {"E_agg_eV": float(e.mean())} for arm, e in errors.items()}
        rows["raw_best"]["run"] = best.split("_d{d}")[0]
        rows["differences"] = {}
        for a, b in (("src_pbe2", "src_gw2"), ("src_gw2", "src_pbe2"), ("src_gw2", "raw_best"), ("src_pbe2", "raw_best"),
                     ("src_gw2", "gw_full"), ("src_pbe2", "gw_full"), ("src_gw2", "raw_same_updates"),
                     ("src_pbe2", "raw_same_updates")):
            rows["differences"][f"{a}_minus_{b}"] = {"eV": float(errors[a].mean() - errors[b].mean()),
                                                    "ci95": paired_bootstrap(errors[a], errors[b])}
        report["k"][str(k)] = rows
        raw_curve.append((int(k), rows["raw_best"]["E_agg_eV"]))
    full_uma = stored.get("full", {}).get("full_uma", {}).get("E_agg_eV")
    if raw_curve and full_uma is not None:
        raw_curve.append((int(controls["full_molecules"]), float(full_uma)))
    def needed(k: str, error: float) -> dict:
        need = labels_to_match(raw_curve, error)
        return {"labels": need, "ratio": need / int(k) if need else None}

    report["labels_best_raw_control_needs"] = {
        arm: {k: needed(k, rows[arm]["E_agg_eV"]) for k, rows in report["k"].items()}
        for arm in ("src_gw2", "src_pbe2", "gw_full")} if raw_curve else {}
    if len(report["k"]) == len(folds["ks"]) and len(zero_shot) == 3:
        report["predictions"] = verdicts(report["k"], zero_shot)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("zero-shot E-agg:", {k: round(v, 4) for k, v in zero_shot.items()}, " own-label error:", {k: round(v, 4) for k, v in own.items()})
    for k, rows in report["k"].items():
        print(f"k={k}: " + "  ".join(f"{arm} {row['E_agg_eV']:.4f}" for arm, row in rows.items() if "E_agg_eV" in row))
    print("labels the best raw control needs:", json.dumps(report["labels_best_raw_control_needs"]))
    print("predictions:", json.dumps(report.get("predictions")), " missing:", report["missing"])


if __name__ == "__main__":
    main()
