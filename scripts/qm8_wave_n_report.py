#!/usr/bin/env python3
"""QM8 CC2, wave N (TASK-392): the Delta-learning baselines (N2) and the one pass over the locked test half
for the arms that were never scored there (N3 i).

Delta-learning is the classical way to change method with few labels (Ramakrishnan et al. 2015): run a cheap
quantum calculation for every molecule and learn only the correction. Base = the true TD-PBE0/def2-TZVP E1, E2
of each molecule (so this baseline needs a quantum calculation at inference; the fine-tune needs none).
Fitted on the same k CC2 shots as every other arm:
  tddft_as_cc2            no correction
  delta_shift_per_state   one constant per state
  delta_affine_per_state  y_n = a_n * base_n + b_n
  delta_ridge_gw          per state, ridge of the residual on frozen pooled he_heads_s17 features
  delta_ridge_uma         the same on frozen pooled raw UMA-S features (no GW anywhere)

--half dev (default) scores these arms and the wave J arms on the development half; it is the rehearsal.
--half test --confirm-final reads the locked half once, and only for the arms named in --test-arms. The
default is the one arm the user approved on 2026-12-11: uma_finetune_long, the converged raw control at
k = 400 and 1,600. finetune_noreplay and the Delta arms have never been scored on the test half either; they
stay unscored until the user approves them (pass them in --test-arms of a later, separate pass). The arms
scored in wave I (k0, the recalibrations, uma_finetune, finetune, the full-data runs) are not re-reported:
their numbers are read from runs/fewshot_qm8_report_test.json, and the fine-tune's per-molecule errors are
recomputed only to pair the new arms against it (the recomputed E-agg must equal the stored one). The
label-equivalent factors use the better of the short and the long control at each k, as on the development half.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fewshot_baselines import fit_predict, pooled_features
from fewshot_qm8_report import labels_to_match
from head_to_head_report import paired_bootstrap, read_csv_columns

PRED = ["prediction_S1_eV", "prediction_S2_eV"]
DELTA_ARMS = ("tddft_as_cc2", "delta_shift_per_state", "delta_affine_per_state", "delta_ridge_gw", "delta_ridge_uma")
RUN_ARMS = {"finetune": "qm8_d{d}_k{k}.csv", "finetune_noreplay": "qm8_nr_d{d}_k{k}.csv",
            "uma_finetune_long": "qm8_ctrlx_hi_d{d}_k{k}.csv"}
NEVER_SCORED_ON_TEST = ("uma_finetune_long", "finetune_noreplay", *DELTA_ARMS)
APPROVED_ON_TEST = ("uma_finetune_long",)


def delta_prediction(arm: str, base_shot, y_shot, base_held, x_shot=None, x_held=None) -> np.ndarray:
    """One Delta arm's prediction of the held-out CC2 energies from the TD-DFT base, sorted per molecule."""
    if arm == "tddft_as_cc2":
        return np.sort(base_held, axis=1)
    kind = {"delta_shift_per_state": "shift_per_state", "delta_affine_per_state": "affine_per_state",
            "delta_ridge_gw": "feature_ridge", "delta_ridge_uma": "feature_ridge"}[arm]
    return fit_predict(kind, base_shot, y_shot, base_held, x_shot, x_held)


def arm_row(errors: list[np.ndarray]) -> tuple[dict, np.ndarray]:
    """Row of one arm from its per-draw |error| arrays (molecules, states); errors are averaged over draws."""
    err = np.mean(errors, axis=0)
    return ({"E1_mae_eV": float(err[:, 0].mean()), "E2_mae_eV": float(err[:, 1].mean()), "E_agg_eV": float(err.mean()),
             "E_agg_per_draw_eV": [float(e.mean()) for e in errors], "draws": len(errors)}, err.mean(axis=1))


def best_control_curve(rows_by_k: dict[str, dict], full_molecules: int | None, full_uma: float | None) -> list[tuple[int, float]]:
    """(k, E-agg) of the better raw control at each k, plus the full-data raw run."""
    curve = [(int(k), min(row[a] for a in ("uma_finetune", "uma_finetune_long") if row.get(a) is not None))
             for k, row in rows_by_k.items() if row.get("uma_finetune") is not None]
    if full_molecules and full_uma is not None:
        curve.append((int(full_molecules), float(full_uma)))
    return curve


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", default="data/processed/qm8_multifid/labels.csv", help="every simulator's E1, E2 with roles")
    parser.add_argument("--folds", default="data/processed/qm8_fewshot/folds.json")
    parser.add_argument("--controls", default="data/processed/qm8_fewshot/controls/controls.json")
    parser.add_argument("--run-dir", default="runs/fewshot_qm8")
    parser.add_argument("--features", default="data/processed/uma_features/qm8pool_he_heads_s17")
    parser.add_argument("--features-uma", default="data/processed/uma_features/qm8pool_uma_s")
    parser.add_argument("--base", default="pbe0tz", help="the TD-DFT protocol used as the Delta base")
    parser.add_argument("--half", choices=["dev", "test"], default="dev")
    parser.add_argument("--confirm-final", action="store_true", help="required with --half test: it is read once")
    parser.add_argument("--test-arms", nargs="+", default=list(APPROVED_ON_TEST), choices=NEVER_SCORED_ON_TEST,
                        help="the arms scored in a --half test pass (each arm once; default: the approved arm)")
    parser.add_argument("--stored-dev", default="runs/fewshot_qm8_report.json")
    parser.add_argument("--stored-test", default="runs/fewshot_qm8_report_test.json")
    parser.add_argument("--report-dir", default="runs/wave_n")
    args = parser.parse_args()
    suffix = "" if args.half == "dev" or tuple(args.test_arms) == APPROVED_ON_TEST else "_" + "_".join(sorted(args.test_arms))
    report_path = Path(args.report_dir) / f"qm8_report_{args.half}{suffix}.json"
    wanted = (*RUN_ARMS, *DELTA_ARMS) if args.half == "dev" else ("finetune", *args.test_arms)
    rehearsal = Path(args.report_dir) / "qm8_report_dev.json"
    if args.half == "test":
        if not args.confirm_final:
            raise SystemExit("--half test reads the locked half; pass --confirm-final (one pass, TASK-392)")
        if report_path.exists():
            raise SystemExit(f"{report_path} exists: the test half was already read for these arms")
        if not rehearsal.exists():
            raise SystemExit(f"run the development rehearsal first ({rehearsal})")

    with open(args.labels, newline="", encoding="utf-8") as stream:
        labels = {r["molecule_key"]: r for r in csv.DictReader(stream)}
    folds = json.loads(Path(args.folds).read_text(encoding="utf-8"))
    controls = json.loads(Path(args.controls).read_text(encoding="utf-8"))
    stored = json.loads(Path(args.stored_test if args.half == "test" else args.stored_dev).read_text(encoding="utf-8"))
    run_dir = Path(args.run_dir)
    held = folds[args.half]
    if any(labels[k]["role"] != args.half for k in held):
        raise SystemExit("the roles in the labels file do not match folds.json")

    def table(columns: tuple[str, str], keys: list[str]) -> np.ndarray:
        return np.sort(np.array([[float(labels[k][c]) for c in columns] for k in keys]), axis=1)

    def cc2(keys):
        return table(("E1_cc2_eV", "E2_cc2_eV"), keys)

    def base(keys):
        return table((f"E1_{args.base}_eV", f"E2_{args.base}_eV"), keys)

    def take(path: Path, keys: list[str]) -> np.ndarray:
        pred = read_csv_columns(path, PRED)
        return np.sort(np.array([pred[k] for k in keys]), axis=1)

    feats, feats_uma = pooled_features(args.features), pooled_features(args.features_uma)
    y_held, base_held = cc2(held), base(held)
    x_held = {"delta_ridge_gw": np.array([feats[k] for k in held]), "delta_ridge_uma": np.array([feats_uma[k] for k in held])}
    report = {"task": "TASK-392", "half": args.half, "final": args.half == "test", "molecules": len(held),
              "split_sha256": folds["split_sha256"], "delta_base": args.base, "arms": [a for a in wanted if a != "finetune" or args.half == "dev"],
              "k": {}}
    if args.half == "dev":
        report["base_as_cc2_mae_eV"] = np.abs(base_held - y_held).mean(axis=0).round(4).tolist()
    curve_rows: dict[str, dict] = {}
    for k in folds["ks"]:
        errors: dict[str, list[np.ndarray]] = {arm: [] for arm in wanted}
        for d, shots in enumerate(folds["shots"]):
            chosen = shots[str(k)]
            for arm, pattern in RUN_ARMS.items():
                path = run_dir / pattern.format(d=d, k=k)
                if arm in wanted and path.exists():
                    errors[arm].append(np.abs(take(path, held) - y_held))
            y_shot, base_shot = cc2(chosen), base(chosen)
            for arm in (a for a in DELTA_ARMS if a in wanted):
                table_x = {"delta_ridge_gw": feats, "delta_ridge_uma": feats_uma}.get(arm)
                x_shot = np.array([table_x[key] for key in chosen]) if table_x is not None else None
                pred = delta_prediction(arm, base_shot, y_shot, base_held, x_shot, x_held.get(arm))
                errors[arm].append(np.abs(pred - y_held))
        rows, per_molecule = {}, {}
        for arm, errs in errors.items():
            if errs:
                rows[arm], per_molecule[arm] = arm_row(errs)
        if "finetune" not in rows:
            raise SystemExit(f"no fine-tune predictions at k={k}")
        stored_ft = stored["k"][str(k)]["finetune"]["E_agg_eV"]
        if abs(rows["finetune"]["E_agg_eV"] - stored_ft) > 1e-6:
            raise SystemExit(f"k={k}: recomputed fine-tune E-agg {rows['finetune']['E_agg_eV']:.6f} != stored {stored_ft:.6f}")
        for arm in ("uma_finetune_long", "finetune_noreplay"):  # the reading of the run files must match the stored report
            stored_arm = stored["k"][str(k)].get(arm, {}).get("E_agg_eV") if args.half == "dev" else None
            if stored_arm is not None and arm in rows and abs(rows[arm]["E_agg_eV"] - stored_arm) > 1e-6:
                raise SystemExit(f"k={k}: recomputed {arm} E-agg {rows[arm]['E_agg_eV']:.6f} != stored {stored_arm:.6f}")
        for arm in rows:
            if arm != "finetune":
                rows[arm]["minus_finetune_eV"] = float(per_molecule[arm].mean() - per_molecule["finetune"].mean())
                rows[arm]["minus_finetune_ci95"] = paired_bootstrap(per_molecule[arm], per_molecule["finetune"])
        if any(a in rows for a in DELTA_ARMS):
            rows["best_delta_arm"] = min((a for a in DELTA_ARMS if a in rows), key=lambda a: rows[a]["E_agg_eV"])
        report["k"][str(k)] = rows if args.half == "dev" else {a: r for a, r in rows.items() if a != "finetune"}
        curve_rows[str(k)] = {"uma_finetune": stored["k"][str(k)].get("uma_finetune", {}).get("E_agg_eV"),
                              "uma_finetune_long": rows.get("uma_finetune_long", {}).get("E_agg_eV"),
                              "finetune": stored_ft}

    curve = best_control_curve(curve_rows, controls.get("full_molecules"), stored.get("full", {}).get("full_uma", {}).get("E_agg_eV"))
    report["best_raw_control_curve"] = curve
    report["labels_raw_control_needs"] = {}
    for k, row in curve_rows.items():
        need = labels_to_match(curve, row["finetune"]) if curve else None
        report["labels_raw_control_needs"][k] = {"to_match_finetune_E_agg_eV": row["finetune"], "labels": need,
                                                 "ratio": need / int(k) if need else None}

    # Verdicts on the TASK-392 predictions.
    ks = [str(k) for k in folds["ks"]]
    rows = report["k"]
    verdict = {}
    if all("best_delta_arm" in rows[k] for k in ks):
        verdict["best_delta_beats_finetune_at_25_and_loses_at_400_1600"] = bool(
            rows["25"][rows["25"]["best_delta_arm"]]["minus_finetune_eV"] < 0
            and all(rows[k][rows[k]["best_delta_arm"]]["minus_finetune_eV"] > 0 for k in ("400", "1600")))
    if all("finetune_noreplay" in rows[k] for k in ks):
        verdict["noreplay_beats_replay_finetune_at_every_k"] = bool(all(
            rows[k]["finetune_noreplay"]["minus_finetune_ci95"][1] < 0 for k in ks))
    if any("uma_finetune_long" in rows[k] for k in ks):
        verdict["every_label_factor_in_8_to_25"] = bool(all(
            v["ratio"] is not None and 8 <= v["ratio"] <= 25 for v in report["labels_raw_control_needs"].values()))
    if args.half == "test" and "uma_finetune_long" in args.test_arms:
        dev = json.loads(rehearsal.read_text(encoding="utf-8"))
        verdict["long_control_within_0.005_of_dev"] = bool(all(
            abs(rows[k]["uma_finetune_long"]["E_agg_eV"] - dev["k"][k]["uma_finetune_long"]["E_agg_eV"]) <= 0.005
            for k in ks if "uma_finetune_long" in rows[k]))
    report["predictions"] = verdict
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{args.half}: {len(held)} molecules; arms {report['arms']}")
    for k in ks:
        line = "  ".join(f"{arm} {row['E_agg_eV']:.4f}" for arm, row in rows[k].items() if isinstance(row, dict))
        print(f"k={k}: {line}")
    print("labels the best raw control needs:", json.dumps(report["labels_raw_control_needs"]))
    print("predictions:", json.dumps(verdict))


if __name__ == "__main__":
    main()
