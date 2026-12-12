#!/usr/bin/env python3
"""N3 (iii), TASK-392: OE62H few-shot with shots from the development half, scored once on the locked test half.

The wave F result (KNOW-314, KNOW-329) was cross-fitted over all 574 OE62H molecules before the halves were
locked. Here the shots come only from the development half (scripts/build_wave_n.py: k = 25/50/100/200, three
draws) and the 287 test-half molecules are read once. Arms, all fitted on the same shots:
  k0                the wave F fine-tune without shots (runs/fewshot_oe62h/ext_k0.csv)
  shift_global, shift_per_state, affine_per_state, element_offsets, feature_ridge
                    recalibrations of the k0 predictions (scripts/fewshot_baselines.py)
  raw               raw UMA-S with new heads trained on the shots only (ext_oe62h_raw_d{d}_k{k}.csv)
  finetune          the wave F fine-tune of he_heads_s17 on the shots (ext_oe62h_d{d}_k{k}.csv)

--half dev is the rehearsal: each draw is scored on the development molecules that are not among its 200
shots (about 87), and the arms' S1 MAE is averaged over draws.
--half test --confirm-final reads the test half once: errors are averaged over draws per molecule, with paired
bootstrap intervals against the fine-tune and against k0. It needs every run's output and a rehearsal whose
fine-tune lands within 0.06 eV of the cross-fitted curve (a broken run must not be scored on the locked half).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fewshot_baselines import fit_predict, pooled_features
from head_to_head_report import ENERGY, paired_bootstrap, read_csv_columns

PRED = [f"prediction_{c}" for c in ENERGY]
RECALIBRATIONS = ("shift_global", "shift_per_state", "affine_per_state", "element_offsets", "feature_ridge")
ARMS = ("k0", *RECALIBRATIONS, "raw", "finetune")
CROSS_FITTED = {"25": 0.165, "50": 0.136, "100": 0.114, "200": 0.099}  # KNOW-314, S1 MAE in eV
REHEARSAL_TOLERANCE = 0.06
REPRODUCE_TOLERANCE = 0.02


def draw_predictions(k0_shot, y_shot, k0_held, x_shot: dict, x_held: dict, finetune, raw) -> dict[str, np.ndarray]:
    """Every arm's sorted prediction of the held-out molecules for one draw and one k."""
    out = {"k0": np.sort(k0_held, axis=1), "finetune": np.sort(finetune, axis=1), "raw": np.sort(raw, axis=1)}
    for arm in RECALIBRATIONS:
        out[arm] = fit_predict(arm, k0_shot, y_shot, k0_held, x_shot.get(arm), x_held.get(arm))
    return out


def rows_from_errors(errors: dict[str, list[np.ndarray]], signed: dict[str, list[float]], paired: bool) -> dict:
    """Per-arm rows. errors[arm] holds one (molecules, 5) |error| array per draw. With `paired` the arrays share
    their molecules: errors are averaged over draws per molecule and compared by paired bootstrap."""
    rows = {}
    for arm, errs in errors.items():
        per_draw = [float(e[:, 0].mean()) for e in errs]
        rows[arm] = {"S1_mae_eV": float(np.mean(per_draw)), "S1_signed_eV": float(np.mean(signed[arm])),
                     "S_agg_eV": float(np.mean([e.mean() for e in errs])), "S1_mae_per_draw_eV": per_draw}
    if paired:
        s1 = {arm: np.mean([e[:, 0] for e in errs], axis=0) for arm, errs in errors.items()}
        for arm in rows:
            rows[arm]["S1_mae_eV"] = float(s1[arm].mean())
            for other in ("finetune", "k0"):
                if arm != other:
                    rows[arm][f"minus_{other}_eV"] = float(s1[arm].mean() - s1[other].mean())
                    rows[arm][f"minus_{other}_ci95"] = paired_bootstrap(s1[arm], s1[other])
    return rows


def verdicts(rows_by_k: dict[str, dict]) -> dict:
    """The TASK-392 predictions for the locked test half."""
    return {
        "finetune_within_0.02_of_cross_fitted": {k: bool(abs(rows["finetune"]["S1_mae_eV"] - CROSS_FITTED[k]) <= REPRODUCE_TOLERANCE)
                                                 for k, rows in rows_by_k.items()},
        "finetune_beats_every_recalibration": {k: bool(all(rows[a]["minus_finetune_ci95"][0] > 0 for a in RECALIBRATIONS))
                                               for k, rows in rows_by_k.items()},
        "raw_control_worse_than_k0": {k: bool(rows["raw"]["minus_k0_eV"] > 0) for k, rows in rows_by_k.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", default="data/processed/external_testsets/labels.csv")
    parser.add_argument("--split", default="configs/splits/external_dev_test.csv")
    parser.add_argument("--manifest", default="data/processed/wave_n/manifest.json")
    parser.add_argument("--k0", default="runs/fewshot_oe62h/ext_k0.csv")
    parser.add_argument("--run-dir", default="runs/wave_n")
    parser.add_argument("--features", default="data/processed/uma_features/pool_he_heads_s17")
    parser.add_argument("--half", choices=["dev", "test"], default="dev")
    parser.add_argument("--confirm-final", action="store_true", help="required with --half test: it is read once")
    parser.add_argument("--report-dir", default="runs/wave_n")
    args = parser.parse_args()
    report_path = Path(args.report_dir) / f"oe62h_report_{args.half}.json"
    rehearsal = Path(args.report_dir) / "oe62h_report_dev.json"
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))["oe62h"]
    ks, draws, run_dir = [str(k) for k in manifest["ks"]], manifest["shots"], Path(args.run_dir)
    runs = {(d, k, arm): run_dir / f"ext_oe62h{'_raw' if arm == 'raw' else ''}_d{d}_k{k}.csv"
            for d in range(len(draws)) for k in ks for arm in ("finetune", "raw")}
    missing = [str(p) for p in runs.values() if not p.exists()]
    if args.half == "test":
        if not args.confirm_final:
            raise SystemExit("--half test reads the locked half; pass --confirm-final (one pass, TASK-392)")
        if report_path.exists():
            raise SystemExit(f"{report_path} exists: the test half was already scored")
        if missing:
            raise SystemExit("the locked half is scored once, with every run present; missing:\n  " + "\n  ".join(missing))
        if not rehearsal.exists():
            raise SystemExit(f"run the development rehearsal first ({rehearsal})")
        dev = json.loads(rehearsal.read_text(encoding="utf-8"))
        off = {k: dev["k"][k]["finetune"]["S1_mae_eV"] - CROSS_FITTED[k] for k in ks}
        if any(abs(v) > REHEARSAL_TOLERANCE for v in off.values()):
            raise SystemExit(f"the rehearsal fine-tune is off the cross-fitted curve by {off}; the test half stays unread")

    with open(args.labels, newline="", encoding="utf-8") as stream:
        labels = {r["molecule_key"]: r for r in csv.DictReader(stream) if r["set"] == "OE62H"}
    with open(args.split, newline="", encoding="utf-8") as stream:
        half = {r["molecule_key"]: r["half"] for r in csv.DictReader(stream) if r["set"] == "OE62H"}
    test_keys = list(manifest["test_keys"])
    if any(half[k] != "test" for k in test_keys) or any(half[k] != "dev" for shots in draws for k in shots[ks[-1]]):
        raise SystemExit("the manifest does not match the locked split")
    dev_keys = sorted(k for k, h in half.items() if h == "dev" and k in labels and all(labels[k][c] for c in ENERGY))
    k0 = read_csv_columns(args.k0, PRED)
    feats = pooled_features(args.features)
    heavy = {k: set(r["elements"].split("-")) - set("HCNOF") for k, r in labels.items()}
    element_cols = sorted(set().union(*heavy.values()))

    def target(keys):
        return np.array([[float(labels[k][c]) for c in ENERGY] for k in keys])

    def x_for(keys) -> dict:
        return {"element_offsets": np.array([[float(e in heavy[k]) for e in element_cols] for k in keys]),
                "feature_ridge": np.array([feats[k] for k in keys])}

    def take(table, keys):
        return np.array([table[k] for k in keys])

    report: dict = {"task": "TASK-392", "half": args.half, "final": args.half == "test", "draws": len(draws), "k": {},
                    "missing_runs": missing}
    for k in ks:
        errors: dict[str, list[np.ndarray]] = {arm: [] for arm in ARMS}
        signed: dict[str, list[float]] = {arm: [] for arm in ARMS}
        for d, shots in enumerate(draws):
            if not (runs[(d, k, "finetune")].exists() and runs[(d, k, "raw")].exists()):
                continue
            chosen = shots[k]
            held = test_keys if args.half == "test" else [key for key in dev_keys if key not in set(shots[ks[-1]])]
            y_held = target(held)
            preds = draw_predictions(np.sort(take(k0, chosen), axis=1), target(chosen), np.sort(take(k0, held), axis=1),
                                     x_for(chosen), x_for(held),
                                     take(read_csv_columns(runs[(d, k, "finetune")], PRED), held),
                                     take(read_csv_columns(runs[(d, k, "raw")], PRED), held))
            for arm, pred in preds.items():
                errors[arm].append(np.abs(pred - y_held))
                signed[arm].append(float((pred - y_held)[:, 0].mean()))
        if errors["finetune"]:
            report["k"][k] = rows_from_errors(errors, signed, paired=args.half == "test")
            report["k"][k]["molecules_per_draw"] = [int(e.shape[0]) for e in errors["finetune"]]
    if args.half == "test":
        report["predictions"] = verdicts(report["k"])
        report["note"] = "The OE62 halves guided development before the lock (KNOW-330)."
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for k, rows in report["k"].items():
        print(f"k={k}: " + "  ".join(f"{arm} {rows[arm]['S1_mae_eV']:.4f}" for arm in ARMS if arm in rows))
    print("predictions:", json.dumps(report.get("predictions")), " missing runs:", len(missing))


if __name__ == "__main__":
    main()
