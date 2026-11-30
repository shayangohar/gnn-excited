#!/usr/bin/env python3
"""Few-shot QM8 CC2 against trivial recalibration: does a fidelity change need more than an affine map?
(TASK-344, DOC-327 D1; the same-chemistry counterpart of scripts/fewshot_baselines.py)

For each shot count k and draw d (scripts/build_qm8_shots.py) the fine-tune's CC2 head predicts E1 and E2
of the held-out molecules (runs/fewshot_qm8/qm8_d{d}_k{k}.csv). The baselines recalibrate the k0 control's
GW-head predictions (qm8_k0.csv), fitted on the SAME k shots and applied to the held-out molecules:

  k0                no correction: the GW model's S1, S2 taken as the CC2 E1, E2
  shift_global      one constant for both states
  shift_per_state   one constant per state
  affine_per_state  y_n = a_n * pred_n + b_n
  feature_ridge     per state, ridge of the residual on frozen pooled he_heads_s17 features (LOO-CV alpha)
  finetune          the k-shot fine-tune

Errors are averaged over draws per molecule, then compared by paired bootstrap over molecules. Also reports
the label-level relation between the fidelities on the held-out molecules (how far an affine map of the
true GW labels gets), and what the fine-tune does to the GW head (its error against the GW labels).

--half dev (default) scores the QM9GWBSE-val QM8 molecules. --half test scores the locked half and needs
--confirm-test: it is scored once per reported result (KNOW-330).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fewshot_baselines import fit_predict, pooled_features
from head_to_head_report import paired_bootstrap, read_csv_columns

STATES = ["S1_eV", "S2_eV"]
PRED = [f"prediction_{c}" for c in STATES]
ARMS = ("k0", "shift_global", "shift_per_state", "affine_per_state", "feature_ridge", "finetune")


def compare_arms(p0_held: np.ndarray, y_held: np.ndarray, draws: list[dict], x_held: np.ndarray | None = None) -> dict:
    """Rows per arm from several draws. Each draw: p0_shot, y_shot, finetune (held-out prediction), optional x_shot."""
    errors: dict[str, list[np.ndarray]] = {arm: [] for arm in ARMS}
    signed: dict[str, list[float]] = {arm: [] for arm in ARMS}
    for draw in draws:
        for arm in ARMS:
            if arm == "finetune":
                pred = np.sort(draw["finetune"], axis=1)
            elif arm == "feature_ridge":
                if x_held is None or draw.get("x_shot") is None:
                    continue
                pred = fit_predict(arm, draw["p0_shot"], draw["y_shot"], p0_held, draw["x_shot"], x_held)
            else:
                pred = fit_predict(arm, draw["p0_shot"], draw["y_shot"], p0_held)
            errors[arm].append(np.abs(pred - y_held))
            signed[arm].append(float((pred - y_held)[:, 0].mean()))
    mean_err = {arm: np.mean(errs, axis=0) for arm, errs in errors.items() if errs}  # (molecules, states)
    rows = {}
    for arm, err in mean_err.items():
        row = {"E1_mae_eV": float(err[:, 0].mean()), "E2_mae_eV": float(err[:, 1].mean()), "E_agg_eV": float(err.mean()),
               "E1_signed_eV": float(np.mean(signed[arm])), "E_agg_per_draw_eV": [float(e.mean()) for e in errors[arm]]}
        for other in ("finetune", "k0"):
            if arm != other and other in mean_err:
                row[f"minus_{other}_eV"] = float(err.mean() - mean_err[other].mean())
                row[f"minus_{other}_ci95"] = paired_bootstrap(err.mean(axis=1), mean_err[other].mean(axis=1))
        rows[arm] = row
    if "finetune" in rows:
        gain = rows["k0"]["E_agg_eV"] - rows["finetune"]["E_agg_eV"]
        for arm, row in rows.items():
            if arm != "k0":
                row["share_of_finetune_gain"] = float((rows["k0"]["E_agg_eV"] - row["E_agg_eV"]) / gain) if gain > 0 else None
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", default="data/processed/qm8_fewshot/labels.csv")
    parser.add_argument("--folds", default="data/processed/qm8_fewshot/folds.json")
    parser.add_argument("--run-dir", default="runs/fewshot_qm8")
    parser.add_argument("--features", default="data/processed/uma_features/qm8pool_he_heads_s17",
                        help="prefix of scripts/extract_uma_features.py output on the QM8 pool")
    parser.add_argument("--half", choices=["dev", "test"], default="dev")
    parser.add_argument("--confirm-test", action="store_true", help="required with --half test")
    parser.add_argument("--report", default=None, help="default runs/fewshot_qm8_report.json (dev) or ..._test.json")
    args = parser.parse_args()
    if args.half == "test" and not args.confirm_test:
        raise SystemExit("--half test scores the locked half; pass --confirm-test (once per reported result)")
    report_path = Path(args.report or ("runs/fewshot_qm8_report.json" if args.half == "dev" else "runs/fewshot_qm8_report_test.json"))
    with open(args.labels, newline="", encoding="utf-8") as stream:
        labels = {r["molecule_key"]: r for r in csv.DictReader(stream)}
    manifest = json.loads(Path(args.folds).read_text(encoding="utf-8"))
    run_dir = Path(args.run_dir)
    held = manifest[args.half]
    k0 = read_csv_columns(run_dir / "qm8_k0.csv", PRED)
    feats = pooled_features(args.features) if Path(f"{args.features}.meta.npz").exists() else None

    def cc2(keys):
        return np.array([[float(labels[k]["E1_CC2_eV"]), float(labels[k]["E2_CC2_eV"])] for k in keys])

    def gw(keys):
        return np.sort(np.array([[float(labels[k]["S1_GW_eV"]), float(labels[k]["S2_GW_eV"])] for k in keys]), axis=1)

    def take(pred, keys):
        return np.sort(np.array([pred[k] for k in keys]), axis=1)

    def features(keys):
        return np.array([feats[k] for k in keys]) if feats is not None else None

    y_held, p0_held, gw_held = cc2(held), take(k0, held), gw(held)
    offset = y_held - gw_held
    report = {"half": args.half, "molecules": len(held), "split_sha256": manifest["split_sha256"],
              "features": args.features if feats is not None else None,
              "labels": {"cc2_minus_gw_mean_eV": offset.mean(axis=0).round(4).tolist(),
                         "cc2_minus_gw_std_eV": offset.std(axis=0).round(4).tolist(),
                         "gw_label_as_cc2_mae_eV": np.abs(offset).mean(axis=0).round(4).tolist(),
                         "corr_gw_cc2": [round(float(np.corrcoef(gw_held[:, n], y_held[:, n])[0, 1]), 4) for n in range(2)]},
              "gw_head_vs_gw_labels_mae_eV": {"k0": float(np.abs(p0_held - gw_held).mean())},
              "k": {}}
    for k in manifest["ks"]:
        draws, gw_drift, label_arms = [], [], {"shift_per_state": [], "affine_per_state": []}
        for d, shots in enumerate(manifest["shots"]):
            path = run_dir / f"qm8_d{d}_k{k}.csv"
            if not path.exists():
                print(f"missing {path}; draw skipped")
                continue
            chosen = shots[str(k)]
            draws.append({"p0_shot": take(k0, chosen), "y_shot": cc2(chosen), "x_shot": features(chosen),
                          "finetune": take(read_csv_columns(path, PRED), held)})
            gw_path = run_dir / f"qm8gw_d{d}_k{k}.csv"
            if gw_path.exists():
                gw_drift.append(float(np.abs(take(read_csv_columns(gw_path, PRED), held) - gw_held).mean()))
            for arm in label_arms:  # the same maps fitted on the true GW labels: the ceiling of recalibration
                label_arms[arm].append(float(np.abs(fit_predict(arm, gw(chosen), cc2(chosen), gw_held) - y_held).mean()))
        if not draws:
            continue
        rows = compare_arms(p0_held, y_held, draws, features(held))
        rows["draws"] = len(draws)
        rows["oracle_gw_labels_E_agg_eV"] = {arm: float(np.mean(v)) for arm, v in label_arms.items()}
        if gw_drift:
            report["gw_head_vs_gw_labels_mae_eV"][f"k{k}"] = float(np.mean(gw_drift))
        report["k"][str(k)] = rows
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{args.half}: {len(held)} molecules; labels {report['labels']}")
    print("GW head vs GW labels (S1, S2 MAE):", {k: round(v, 4) for k, v in report["gw_head_vs_gw_labels_mae_eV"].items()})
    for k, rows in report["k"].items():
        print(f"k={k} ({rows['draws']} draws); affine map of the true GW labels: {rows['oracle_gw_labels_E_agg_eV']['affine_per_state']:.4f}")
        for arm in ARMS:
            if arm in rows:
                r = rows[arm]
                ci = r.get("minus_finetune_ci95")
                share = r.get("share_of_finetune_gain")
                print(f"  {arm:17s} E1 {r['E1_mae_eV']:.4f} ({r['E1_signed_eV']:+.3f})  E-agg {r['E_agg_eV']:.4f}"
                      + (f"  share {share:.2f}" if share is not None else "")
                      + (f"  vs finetune [{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else ""))


if __name__ == "__main__":
    main()
