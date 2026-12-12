#!/usr/bin/env python3
"""N4 method-error context (TASK-392): how far apart are the simulators themselves?

The surrogate reproduces its simulator (qsGW-BSE) to about 0.03 eV. This puts that number next to the
distance between simulators, from labels that already exist. Nothing is trained and no locked label is read.

  qm8     pairwise disagreement of the E1 and E2 labels of five protocols on the QM8 molecules of the shot pool
          and the development half (the locked test half is skipped): qsGW-BSE (QM9GWBSE), RI-CC2/def2-TZVP,
          TD-PBE0/def2-SVP, TD-PBE0/def2-TZVP, TD-CAM-B3LYP/def2-TZVP. Energies are matched by rank. Per pair
          and state: mean signed difference (row minus column), MAE, MAE after removing the median difference
          (what one constant cannot fix) and the Spearman rank correlation.
  quest   the QUEST 2025 molecules that are QM9GWBSE members, from the report that was scored once
          (runs/benchmarks/quest2025.json; descriptive, as in KNOW-379): the qsGW-BSE label against the
          theoretical best estimate, the production prediction against it, and the prediction against the label.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

PROTOCOLS = {"qsGW-BSE": ("S1_GW_eV", "S2_GW_eV"), "CC2/TZVP": ("E1_cc2_eV", "E2_cc2_eV"),
             "TD-PBE0/SVP": ("E1_pbe0svp_eV", "E2_pbe0svp_eV"), "TD-PBE0/TZVP": ("E1_pbe0tz_eV", "E2_pbe0tz_eV"),
             "TD-CAM-B3LYP/TZVP": ("E1_cam_eV", "E2_cam_eV")}
OPEN_ROLES = ("shot_pool", "dev")


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def pair_row(a: np.ndarray, b: np.ndarray) -> dict:
    """a, b: (molecules, states) energies of two protocols, each sorted per molecule."""
    diff = a - b
    return {"signed_eV": diff.mean(axis=0).round(4).tolist(), "mae_eV": np.abs(diff).mean(axis=0).round(4).tolist(),
            "mae_after_median_shift_eV": np.abs(diff - np.median(diff, axis=0)).mean(axis=0).round(4).tolist(),
            "spearman": [round(spearman(a[:, n], b[:, n]), 4) for n in range(a.shape[1])]}


def quest_rows(molecules: list[dict], gw: dict[str, dict[str, float]]) -> dict:
    """Label, prediction and reference on the QUEST molecules that are QM9GWBSE members, per state."""
    out = {}
    for state in ("S1", "T1"):
        rows = [(gw[m["qm9gwbse"].split(":", 1)[1]][state], m[f"{state}_pred"], m[f"{state}_ref"]) for m in molecules
                if str(m.get("qm9gwbse", "")).startswith("member:") and m.get(f"{state}_pred") is not None
                and m.get(f"{state}_ref") is not None and m["qm9gwbse"].split(":", 1)[1] in gw]
        if not rows:
            continue
        label, pred, ref = (np.array(col, dtype=float) for col in zip(*rows))
        out[state] = {"molecules": len(rows),
                      "label_minus_reference": {"mae_eV": float(np.abs(label - ref).mean()), "signed_eV": float((label - ref).mean()),
                                                "mae_after_median_shift_eV": float(np.abs(label - ref - np.median(label - ref)).mean())},
                      "prediction_minus_reference": {"mae_eV": float(np.abs(pred - ref).mean()), "signed_eV": float((pred - ref).mean())},
                      "prediction_minus_label": {"mae_eV": float(np.abs(pred - label).mean()), "signed_eV": float((pred - label).mean())}}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qm8-labels", default="data/processed/qm8_multifid/labels.csv")
    parser.add_argument("--quest-report", default="runs/benchmarks/quest2025.json")
    parser.add_argument("--packed", default="data/processed/qm9gwbse/qm9gwbse_packed.npz")
    parser.add_argument("--report", default="runs/wave_n/method_disagreement.json")
    args = parser.parse_args()
    with open(args.qm8_labels, newline="", encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if r["role"] in OPEN_ROLES]
    energies = {name: np.sort(np.array([[float(r[c]) for c in cols] for r in rows]), axis=1) for name, cols in PROTOCOLS.items()}
    report: dict = {"task": "TASK-392", "qm8": {"molecules": len(rows), "roles": list(OPEN_ROLES), "states": ["E1", "E2"], "pairs": {}}}
    names = list(PROTOCOLS)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            report["qm8"]["pairs"][f"{a} minus {b}"] = pair_row(energies[a], energies[b])

    quest = json.loads(Path(args.quest_report).read_text(encoding="utf-8"))
    packed = np.load(args.packed, allow_pickle=False)
    columns = [str(c) for c in packed["target_columns"]]
    targets = packed["targets"]
    gw = {str(k): {"S1": float(targets[i, columns.index("S1_eV")]), "T1": float(targets[i, columns.index("T1_eV")])}
          for i, k in enumerate(packed["molecule_key"])}
    report["quest_members"] = quest_rows(quest["molecules"], gw)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"QM8: {len(rows)} molecules ({', '.join(OPEN_ROLES)})")
    for pair, row in report["qm8"]["pairs"].items():
        print(f"  {pair:38s} MAE {row['mae_eV']}  signed {row['signed_eV']}  after shift {row['mae_after_median_shift_eV']}  rho {row['spearman']}")
    print("QUEST members:", json.dumps(report["quest_members"], indent=1))


if __name__ == "__main__":
    main()
