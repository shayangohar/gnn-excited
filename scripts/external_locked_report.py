#!/usr/bin/env python3
"""N3 (ii), TASK-392: the frozen production ensemble (he5), zero-shot, on the locked halves of PC9, OE62L and
OE62H against the published ViSNetGWBSE checkpoints (Baum et al.). Predictions already exist; nothing trains.

The external sets were split into a development half and a locked test half (configs/splits/external_dev_test.csv,
KNOW-330). KNOW-360 reported the development halves. This script repeats those numbers (--half dev, the
rehearsal) and, once, reads the test halves (--half test --confirm-final). The QM9 rows of the split file are
not read. "Clean" molecules only: no QM9GWBSE connectivity match (scripts/head_to_head_report.py).

Per set: S1 MAE of he5 (guarded, sorted blend), of the paper's default checkpoint, and of their checkpoint with
the lowest S1 MAE on the development half of that set (chosen there, applied to the test half); the paired
bootstrap of the difference; he5's signed error, 90th percentile, share within 0.10 eV and, where five labels
exist, S-agg; screening recall (the lowest tenth of reference S1 as hits, the lowest fifth of predictions as
the shortlist); and the confidence gate of KNOW-360 (spread of the four family predictions, threshold fixed on
QM9GWBSE validation).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from head_to_head_report import (ENERGY, VALID_EV, family_predictions, guarded_blend, load_production, paired_bootstrap,
                                 read_csv_columns)

SETS = ("PC9", "OE62L", "OE62H")
DEFAULT_CHECKPOINT = "gapbse5M128502532"
GATE_THRESHOLD_EV = 0.02582475  # 80th percentile of the family spread on QM9GWBSE validation (KNOW-360)
DEV_EXPECTED = {"PC9": (115, 0.11708), "OE62L": (417, 0.11508), "OE62H": (287, 0.16907)}  # KNOW-360: n, he5 S1 MAE


def screening_recall(reference: np.ndarray, prediction: np.ndarray, hit_fraction: float = 0.10, budget: float = 0.20) -> dict:
    """Hits = the lowest ceil(hit_fraction*n) reference values; shortlist = the lowest ceil(budget*n) predictions."""
    n = reference.size
    hits = set(np.argsort(reference, kind="stable")[:math.ceil(hit_fraction * n)].tolist())
    shortlist = set(np.argsort(prediction, kind="stable")[:math.ceil(budget * n)].tolist())
    return {"hits": len(hits), "shortlist": len(shortlist), "recovered": len(hits & shortlist)}


def family_spread(groups: list[list[dict]], weights: list[float], keys: list[str]) -> np.ndarray:
    """Weighted population SD of the families' seed-mean S1 (roots sorted within a family; invalid families dropped)."""
    means = np.stack([np.sort(np.mean([np.stack([m[k] for k in keys]) for m in group], axis=0), axis=1) for group in groups])
    ok = np.all(np.isfinite(means) & (means >= VALID_EV[0]) & (means <= VALID_EV[1]), axis=2)
    w = np.asarray(weights, dtype=float)[:, None] * ok
    w = w / np.where(w.sum(axis=0) > 0, w.sum(axis=0), np.nan)
    s1 = np.where(ok, means[:, :, 0], 0.0)
    mean = (w * s1).sum(axis=0)
    return np.sqrt((w * (s1 - mean) ** 2).sum(axis=0))


def score_set(rows: list[dict], ours: np.ndarray, spread: np.ndarray, theirs: dict[str, np.ndarray], best: str) -> dict:
    """One set's row. `ours` is (molecules, 5) sorted; `theirs` maps a checkpoint to its S1 predictions."""
    target = np.array([float(r["S1_eV"]) for r in rows])
    err = ours[:, 0] - target
    out = {"n": len(rows), "he5": {"S1_mae_eV": float(np.abs(err).mean()), "S1_signed_eV": float(err.mean()),
                                   "S1_p90_abs_eV": float(np.percentile(np.abs(err), 90)),
                                   "S1_within_0.10_eV": float((np.abs(err) <= 0.10).mean())}}
    full = np.array([[float(r[c]) if r[c] else np.nan for c in ENERGY] for r in rows])
    if not np.isnan(full).any():
        out["he5"]["S_agg_eV"] = float(np.abs(ours - full).mean())
        out["he5"]["all_five_within_0.10_eV"] = float((np.abs(ours - full) <= 0.10).all(axis=1).mean())
    for label, name in (("default", DEFAULT_CHECKPOINT), ("best_on_dev", best)):
        their_err = theirs[name] - target
        out[f"theirs_{label}"] = {"checkpoint": name, "S1_mae_eV": float(np.abs(their_err).mean()),
                                  "he5_minus_theirs_eV": float(np.abs(err).mean() - np.abs(their_err).mean()),
                                  "he5_minus_theirs_ci95": paired_bootstrap(err, their_err)}
    out["screening"] = {"he5": screening_recall(target, ours[:, 0]), "theirs_default": screening_recall(target, theirs[DEFAULT_CHECKPOINT])}
    kept = spread <= GATE_THRESHOLD_EV
    out["confidence_gate"] = {"threshold_eV": GATE_THRESHOLD_EV, "kept": int(kept.sum()),
                              "kept_within_0.10_eV": int((np.abs(err[kept]) <= 0.10).sum())}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", default="data/processed/external_testsets/labels.csv")
    parser.add_argument("--split", default="configs/splits/external_dev_test.csv")
    parser.add_argument("--pred-dir", default="runs/head_to_head")
    parser.add_argument("--production", default="configs/production.yaml")
    parser.add_argument("--half", choices=["dev", "test"], default="dev")
    parser.add_argument("--confirm-final", action="store_true", help="required with --half test: it is read once")
    parser.add_argument("--report-dir", default="runs/wave_n")
    args = parser.parse_args()
    report_path = Path(args.report_dir) / f"external_report_{args.half}.json"
    rehearsal = Path(args.report_dir) / "external_report_dev.json"
    if args.half == "test":
        if not args.confirm_final:
            raise SystemExit("--half test reads the locked halves; pass --confirm-final (one pass, TASK-392)")
        if report_path.exists():
            raise SystemExit(f"{report_path} exists: the test halves were already scored")
        if not rehearsal.exists():
            raise SystemExit(f"run the development rehearsal first ({rehearsal})")

    with open(args.split, newline="", encoding="utf-8") as stream:
        half = {r["molecule_key"]: r["half"] for r in csv.DictReader(stream) if r["set"] in SETS}
    with open(args.labels, newline="", encoding="utf-8") as stream:
        labels = [r for r in csv.DictReader(stream) if r["set"] in SETS and not r["qm9_overlap_ids"]]
    families = load_production(args.production)
    weights = [float(f["weight"]) for f in families]
    groups = [family_predictions(f, "external", [f"prediction_{c}" for c in ENERGY]) for f in families]
    pred_dir = Path(args.pred_dir) / "visnetgwbse"
    names = sorted(p.name.split(".")[1] for p in pred_dir.glob("pool.*.csv") if not p.name.split(".")[1].startswith("pre"))
    theirs_all = {n: read_csv_columns(pred_dir / f"pool.{n}.csv", ["prediction_S1_eV"]) for n in names}

    def rows_of(set_name: str, which: str) -> list[dict]:
        return [r for r in labels if r["set"] == set_name and half.get(r["molecule_key"]) == which]

    def their_s1(rows: list[dict]) -> dict[str, np.ndarray]:
        return {n: np.array([theirs_all[n][r["molecule_key"]][0] for r in rows]) for n in names}

    report: dict = {"task": "TASK-392", "half": args.half, "final": args.half == "test", "production": args.production,
                    "their_checkpoints": names, "sets": {}}
    for set_name in SETS:
        dev_rows = rows_of(set_name, "dev")
        dev_theirs = their_s1(dev_rows)
        dev_target = np.array([float(r["S1_eV"]) for r in dev_rows])
        best = min(names, key=lambda n: float(np.abs(dev_theirs[n] - dev_target).mean()))  # chosen on the development half
        rows = dev_rows if args.half == "dev" else rows_of(set_name, "test")
        keys = [r["molecule_key"] for r in rows]
        ours, guarded = guarded_blend(groups, weights, keys)
        row = score_set(rows, ours, family_spread(groups, weights, keys), their_s1(rows), best)
        row["he5"]["guarded_molecules"] = guarded
        report["sets"][set_name] = row
    if args.half == "dev":
        report["matches_KNOW_360"] = {s: bool(report["sets"][s]["n"] == n and abs(report["sets"][s]["he5"]["S1_mae_eV"] - mae) < 1e-4)
                                      for s, (n, mae) in DEV_EXPECTED.items()}
    else:
        dev = json.loads(rehearsal.read_text(encoding="utf-8"))
        if not all(dev.get("matches_KNOW_360", {}).values()):
            raise SystemExit("the development rehearsal does not reproduce KNOW-360; the test halves stay unread")
        sets = report["sets"]
        report["predictions"] = {
            "S1_mae_within_0.02_of_dev": {s: bool(abs(sets[s]["he5"]["S1_mae_eV"] - dev["sets"][s]["he5"]["S1_mae_eV"]) <= 0.02) for s in SETS},
            "he5_below_default_interval_excludes_zero": {s: bool(sets[s]["theirs_default"]["he5_minus_theirs_ci95"][1] < 0) for s in SETS},
            "screening_recall_at_least_default": {s: bool(sets[s]["screening"]["he5"]["recovered"] >= sets[s]["screening"]["theirs_default"]["recovered"])
                                                  for s in SETS}}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
