#!/usr/bin/env python3
"""N5 report (TASK-392, Roadmap v5 A6): the supervision question on a second backbone (ViSNet), QM8 CC2.

Development half only: the runs of scripts/build_wave_n_visnet.py predict it as their "test" split, and the
locked QM8 test half is never in a manifest. Per shot count k, E-agg (E1, E2) of the three encoder sources
(raw, tddft, gw), with errors averaged over draws per molecule and paired bootstrap intervals between sources.
Prediction written in TASK-392: both pretrained encoders beat the raw one, and the GW-trained encoder is not
worse than the TD-DFT one.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from head_to_head_report import paired_bootstrap

SOURCES = ("raw", "tddft", "gw")
STATES = ("S1_eV", "S2_eV")


def read_errors(path: Path, keys: list[str]) -> np.ndarray | None:
    """Per-molecule |error| over the two states, sorted predictions, for the molecules in `keys`."""
    if not path.exists():
        return None
    table = {}
    with open(path, newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            target = sorted(float(row[f"target_{c}"]) for c in STATES)
            pred = sorted(float(row[f"prediction_{c}"]) for c in STATES)
            table[row["molecule_key"]] = np.abs(np.array(pred) - np.array(target))
    if any(k not in table for k in keys):
        return None
    return np.array([table[k] for k in keys])


def verdicts(rows_by_k: dict[str, dict]) -> dict:
    return {"both_pretrained_beat_raw_at_every_k": bool(all(
                rows["differences"][f"{s}_minus_raw"]["ci95"][1] < 0 for rows in rows_by_k.values() for s in ("tddft", "gw"))),
            "gw_not_worse_than_tddft_at_every_k": bool(all(
                rows["differences"]["gw_minus_tddft"]["ci95"][0] <= 0 for rows in rows_by_k.values())),
            "gw_better_than_tddft_at_every_k": bool(all(
                rows["differences"]["gw_minus_tddft"]["ci95"][1] < 0 for rows in rows_by_k.values()))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--folds", default="data/processed/qm8_fewshot/folds.json")
    parser.add_argument("--run-dir", default="runs/wave_n/visnet")
    parser.add_argument("--report", default="runs/wave_n/visnet_supervision_report.json")
    args = parser.parse_args()
    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))
    held, run_dir = list(folds["dev"]), Path(args.run_dir)
    report: dict = {"task": "TASK-392", "half": "dev", "molecules": len(held), "k": {}, "missing": []}
    for k in folds["ks"]:
        errors = {}
        for source in SOURCES:
            per_draw = []
            for d in range(len(folds["shots"])):
                path = run_dir / f"visnet_{source}_d{d}_k{k}.dev_predictions.csv"
                err = read_errors(path, held)
                if err is None:
                    report["missing"].append(str(path))
                else:
                    per_draw.append(err)
            if per_draw:
                errors[source] = np.mean(per_draw, axis=0)
        if len(errors) < len(SOURCES):
            continue
        rows: dict = {s: {"E1_mae_eV": float(e[:, 0].mean()), "E2_mae_eV": float(e[:, 1].mean()), "E_agg_eV": float(e.mean())}
                      for s, e in errors.items()}
        rows["differences"] = {f"{a}_minus_{b}": {"eV": float(errors[a].mean() - errors[b].mean()),
                                                  "ci95": paired_bootstrap(errors[a].mean(axis=1), errors[b].mean(axis=1))}
                               for a, b in (("tddft", "raw"), ("gw", "raw"), ("gw", "tddft"))}
        report["k"][str(k)] = rows
    if len(report["k"]) == len(folds["ks"]):
        report["predictions"] = verdicts(report["k"])
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for k, rows in report["k"].items():
        print(f"k={k}: " + "  ".join(f"{s} {rows[s]['E_agg_eV']:.4f}" for s in SOURCES)
              + f"  gw-tddft {rows['differences']['gw_minus_tddft']['eV']:+.4f} {rows['differences']['gw_minus_tddft']['ci95']}")
    print("predictions:", json.dumps(report.get("predictions")), " missing:", len(report["missing"]))


if __name__ == "__main__":
    main()
