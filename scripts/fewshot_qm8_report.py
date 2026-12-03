#!/usr/bin/env python3
"""Few-shot QM8 CC2 against trivial recalibration: does a fidelity change need more than an affine map?
(TASK-344, DOC-327 D1; the same-chemistry counterpart of scripts/fewshot_baselines.py.) TASK-350 adds the
arms that say how much of the fine-tune's gain comes from the GW training (scripts/build_qm8_controls.py).

For each shot count k and draw d (scripts/build_qm8_shots.py) the fine-tune's CC2 head predicts E1 and E2
of the held-out molecules (runs/fewshot_qm8/qm8_d{d}_k{k}.csv). The baselines recalibrate the k0 control's
GW-head predictions (qm8_k0.csv), fitted on the SAME k shots and applied to the held-out molecules:

  k0                 no correction: the GW model's S1, S2 taken as the CC2 E1, E2
  shift_global       one constant for both states
  shift_per_state    one constant per state
  affine_per_state   y_n = a_n * pred_n + b_n
  feature_ridge      per state, ridge of the residual on frozen pooled he_heads_s17 features (LOO-CV alpha)
  feature_ridge_uma  the same residual ridge on frozen pooled raw UMA-S features (TASK-350)
  probe_uma          ridge of E1, E2 directly on frozen pooled raw UMA-S features: no GW anywhere (TASK-350)
  uma_finetune       raw UMA-S fine-tuned on the same k shots only (qm8_ctrl_{lo,hi}_d{d}_k{k}.csv). Of the
                     two learning-rate settings, the one with the lower dev E-agg at that k is reported;
                     the test half reuses the dev choice (TASK-350)
  finetune           the k-shot fine-tune of the GW-trained model

Dev half only (TASK-363, scripts/build_wave_j.py; the test half was scored once in wave I and stays as it is):
  uma_finetune_long  uma_finetune (hi learning rates) trained 8x longer with the checkpoint chosen on the
                     held-back molecules (qm8_ctrlx_hi_d{d}_k{k}.csv), k = 400 and 1600
  finetune_noreplay  the fine-tune with CC2-only updates: no GW or aux gradient (qm8_nr_d{d}_k{k}.csv).
                     `same_updates_gw_init_vs_raw_init` compares it with the raw control at the same
                     learning rates (ctrl_lo), which differs only in the starting weights
  geometry_sensitivity  the fine-tune and k0 errors without the molecules whose QM8 SDF geometry differs
                     from the packed QM9GWBSE geometry (scripts/qm8_geometry_mismatch.py; TASK-365)

Errors are averaged over draws per molecule, then compared by paired bootstrap over molecules. Also reports
the label-level relation between the fidelities on the held-out molecules (how far an affine map of the
true GW labels gets), what the fine-tune does to the GW head (its error against the GW labels), the two
full-data runs (full_gw, full_uma), and how many labels uma_finetune needs to match the fine-tune at each k.

--half dev (default) scores the QM9GWBSE-val QM8 molecules. --half test scores the locked half and needs
--confirm-test: it is scored once per reported result (KNOW-330). It needs every run's output and refuses
to overwrite an existing test report unless --rescore-test is given.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fewshot_baselines import fit_predict, pooled_features, ridge_cv
from head_to_head_report import paired_bootstrap, read_csv_columns

STATES = ["S1_eV", "S2_eV"]
PRED = [f"prediction_{c}" for c in STATES]
ARMS = ("k0", "shift_global", "shift_per_state", "affine_per_state", "feature_ridge", "feature_ridge_uma",
        "probe_uma", "uma_finetune", "uma_finetune_long", "finetune_noreplay", "finetune")
PREDICTED = ("finetune", "uma_finetune", "uma_finetune_long", "finetune_noreplay")  # arms read from a run's predictions
LR_SETTINGS = ("lo", "hi")


def training_curve(path: Path) -> dict | None:
    """Best epoch and the held-back MAE along a run's metrics CSV: did a long control stop improving?"""
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as stream:
        vals = [float(r["val_energy_eV_mae"]) for r in csv.DictReader(stream)]
    if not vals:
        return None
    return {"epochs": len(vals), "best_epoch": int(np.argmin(vals)) + 1, "val_mae_best": float(min(vals)),
            "val_mae_last": float(vals[-1]), "val_mae_at_half": float(vals[max(len(vals) // 2 - 1, 0)])}


def probe(x_shot: np.ndarray, y_shot: np.ndarray, x_out: np.ndarray) -> np.ndarray:
    """Ridge of the targets directly on frozen features (LOO-CV alpha), sorted per molecule."""
    return np.sort(ridge_cv(x_shot, y_shot, np.logspace(-3, 5, 17)).predict(x_out), axis=1)


def compare_arms(p0_held: np.ndarray, y_held: np.ndarray, draws: list[dict], x_held: np.ndarray | None = None,
                 xu_held: np.ndarray | None = None) -> dict:
    """Rows per arm from several draws. Each draw: p0_shot, y_shot, finetune (held-out prediction); optional
    x_shot (GW-trained features), xu_shot (raw UMA-S features) and held-out predictions of the other
    PREDICTED arms (uma_finetune, uma_finetune_long, finetune_noreplay)."""
    errors: dict[str, list[np.ndarray]] = {arm: [] for arm in ARMS}
    signed: dict[str, list[float]] = {arm: [] for arm in ARMS}
    for draw in draws:
        for arm in ARMS:
            if arm in PREDICTED:
                if draw.get(arm) is None:
                    continue
                pred = np.sort(draw[arm], axis=1)
            elif arm == "feature_ridge":
                if x_held is None or draw.get("x_shot") is None:
                    continue
                pred = fit_predict(arm, draw["p0_shot"], draw["y_shot"], p0_held, draw["x_shot"], x_held)
            elif arm in ("feature_ridge_uma", "probe_uma"):
                if xu_held is None or draw.get("xu_shot") is None:
                    continue
                if arm == "probe_uma":
                    pred = probe(draw["xu_shot"], draw["y_shot"], xu_held)
                else:
                    pred = fit_predict("feature_ridge", draw["p0_shot"], draw["y_shot"], p0_held, draw["xu_shot"], xu_held)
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


def labels_to_match(points: list[tuple[float, float]], target: float) -> float | None:
    """Smallest label count at which an error curve, given as (k, error) points and interpolated linearly in
    log k, reaches `target`. The first k if it already does; None if no point reaches it."""
    pts = sorted(points)
    if pts[0][1] <= target:
        return float(pts[0][0])
    for (k1, e1), (k2, e2) in zip(pts, pts[1:]):
        if e2 <= target:
            t = (e1 - target) / (e1 - e2)
            return float(np.exp(np.log(k1) + t * (np.log(k2) - np.log(k1))))
    return None


def expected_outputs(run_dir: Path, ks: list[int], draws: int, lr_choice: dict[str, str]) -> list[Path]:
    paths = [run_dir / "qm8_k0.csv", run_dir / "qm8_full_gw.csv", run_dir / "qm8_full_uma.csv"]
    for k in ks:
        for d in range(draws):
            paths += [run_dir / f"qm8_d{d}_k{k}.csv", run_dir / f"qm8_ctrl_{lr_choice.get(str(k), 'MISSING')}_d{d}_k{k}.csv"]
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", default="data/processed/qm8_fewshot/labels.csv")
    parser.add_argument("--folds", default="data/processed/qm8_fewshot/folds.json")
    parser.add_argument("--controls", default="data/processed/qm8_fewshot/controls/controls.json")
    parser.add_argument("--run-dir", default="runs/fewshot_qm8")
    parser.add_argument("--features", default="data/processed/uma_features/qm8pool_he_heads_s17",
                        help="prefix of scripts/extract_uma_features.py output on the QM8 pool")
    parser.add_argument("--features-uma", default="data/processed/uma_features/qm8pool_uma_s",
                        help="the same for the raw UMA-S backbone (--pretrained)")
    parser.add_argument("--half", choices=["dev", "test"], default="dev")
    parser.add_argument("--confirm-test", action="store_true", help="required with --half test")
    parser.add_argument("--rescore-test", action="store_true", help="allow overwriting an existing test report")
    parser.add_argument("--dev-report", default="runs/fewshot_qm8_report.json", help="test half: learning-rate choice")
    parser.add_argument("--report", default=None, help="default runs/fewshot_qm8_report.json (dev) or ..._test.json")
    parser.add_argument("--geometry", default="data/processed/qm8_fewshot/geometry_mismatch.csv",
                        help="scripts/qm8_geometry_mismatch.py output; adds geometry_sensitivity when present")
    args = parser.parse_args()
    if args.half == "test" and not args.confirm_test:
        raise SystemExit("--half test scores the locked half; pass --confirm-test (once per reported result)")
    report_path = Path(args.report or ("runs/fewshot_qm8_report.json" if args.half == "dev" else "runs/fewshot_qm8_report_test.json"))
    if args.half == "test" and report_path.exists() and not args.rescore_test:
        raise SystemExit(f"{report_path} exists: the test half was already scored (pass --rescore-test to overwrite)")
    with open(args.labels, newline="", encoding="utf-8") as stream:
        labels = {r["molecule_key"]: r for r in csv.DictReader(stream)}
    manifest = json.loads(Path(args.folds).read_text(encoding="utf-8"))
    controls = json.loads(Path(args.controls).read_text(encoding="utf-8")) if Path(args.controls).exists() else {}
    run_dir = Path(args.run_dir)
    held = manifest[args.half]

    lr_fixed: dict[str, str] = {}
    if args.half == "test":
        dev = json.loads(Path(args.dev_report).read_text(encoding="utf-8"))
        lr_fixed = {k: row["uma_finetune_lr"]["chosen"] for k, row in dev["k"].items() if "uma_finetune_lr" in row}
        missing = [p for p in expected_outputs(run_dir, manifest["ks"], len(manifest["shots"]), lr_fixed) if not p.exists()]
        missing += [Path(f"{p}.meta.npz") for p in (args.features, args.features_uma) if not Path(f"{p}.meta.npz").exists()]
        if missing:
            raise SystemExit("the locked test half is scored once, with every run present; missing:\n  "
                             + "\n  ".join(map(str, missing)))

    k0 = read_csv_columns(run_dir / "qm8_k0.csv", PRED)
    feats = pooled_features(args.features) if Path(f"{args.features}.meta.npz").exists() else None
    feats_uma = pooled_features(args.features_uma) if Path(f"{args.features_uma}.meta.npz").exists() else None

    def cc2(keys):
        return np.array([[float(labels[k]["E1_CC2_eV"]), float(labels[k]["E2_CC2_eV"])] for k in keys])

    def gw(keys):
        return np.sort(np.array([[float(labels[k]["S1_GW_eV"]), float(labels[k]["S2_GW_eV"])] for k in keys]), axis=1)

    def take(pred, keys):
        return np.sort(np.array([pred[k] for k in keys]), axis=1)

    def features(table, keys):
        return np.array([table[k] for k in keys]) if table is not None else None

    y_held, p0_held, gw_held = cc2(held), take(k0, held), gw(held)
    offset = y_held - gw_held
    report = {"half": args.half, "molecules": len(held), "split_sha256": manifest["split_sha256"],
              "features": args.features if feats is not None else None,
              "features_uma": args.features_uma if feats_uma is not None else None,
              "labels": {"cc2_minus_gw_mean_eV": offset.mean(axis=0).round(4).tolist(),
                         "cc2_minus_gw_std_eV": offset.std(axis=0).round(4).tolist(),
                         "gw_label_as_cc2_mae_eV": np.abs(offset).mean(axis=0).round(4).tolist(),
                         "corr_gw_cc2": [round(float(np.corrcoef(gw_held[:, n], y_held[:, n])[0, 1]), 4) for n in range(2)]},
              "gw_head_vs_gw_labels_mae_eV": {"k0": float(np.abs(p0_held - gw_held).mean())},
              "k": {}}
    follow_up = args.half == "dev"  # the wave J arms are dev-only
    flagged: set[str] = set()
    if Path(args.geometry).exists():
        with open(args.geometry, newline="", encoding="utf-8") as stream:
            flagged = {r["molecule_key"] for r in csv.DictReader(stream) if r["status"] == "rmsd_above"}
    kept = np.array([key not in flagged for key in held])
    sensitivity, long_curves = {}, {}
    for k in manifest["ks"]:
        # uma_finetune: per learning-rate setting, the draw-averaged held-out error; dev picks, test reuses the pick
        ctrl = {lr: {d: run_dir / f"qm8_ctrl_{lr}_d{d}_k{k}.csv" for d in range(len(manifest["shots"]))} for lr in LR_SETTINGS}
        ctrl_scores = {}
        for lr, paths in ctrl.items():
            preds = [take(read_csv_columns(p, PRED), held) for p in paths.values() if p.exists()]
            if preds:
                ctrl_scores[lr] = {"E_agg_eV": float(np.mean([np.abs(p - y_held) for p in preds], axis=0).mean()),
                                   "draws": len(preds)}
        chosen = lr_fixed.get(str(k)) or (min(ctrl_scores, key=lambda lr: ctrl_scores[lr]["E_agg_eV"]) if ctrl_scores else None)

        draws, gw_drift, label_arms = [], [], {"shift_per_state": [], "affine_per_state": []}
        for d, shots in enumerate(manifest["shots"]):
            path = run_dir / f"qm8_d{d}_k{k}.csv"
            if not path.exists():
                print(f"missing {path}; draw skipped")
                continue
            chosen_shots = shots[str(k)]
            ctrl_path = ctrl[chosen][d] if chosen else None
            extra = {"uma_finetune_long": run_dir / f"qm8_ctrlx_hi_d{d}_k{k}.csv",
                     "finetune_noreplay": run_dir / f"qm8_nr_d{d}_k{k}.csv"} if follow_up else {}
            draws.append({"p0_shot": take(k0, chosen_shots), "y_shot": cc2(chosen_shots),
                          "x_shot": features(feats, chosen_shots), "xu_shot": features(feats_uma, chosen_shots),
                          "finetune": take(read_csv_columns(path, PRED), held),
                          "uma_finetune": take(read_csv_columns(ctrl_path, PRED), held) if ctrl_path and ctrl_path.exists() else None,
                          **{arm: take(read_csv_columns(p, PRED), held) if p.exists() else None for arm, p in extra.items()}})
            if follow_up:
                curve = training_curve(run_dir / f"ctrlx_hi_d{d}_k{k}.metrics.csv")
                if curve:
                    long_curves.setdefault(str(k), []).append(curve)
                nr_gw = run_dir / f"qm8gw_nr_d{d}_k{k}.csv"
                if nr_gw.exists():
                    report["gw_head_vs_gw_labels_mae_eV"].setdefault(f"k{k}_noreplay_per_draw", []).append(
                        float(np.abs(take(read_csv_columns(nr_gw, PRED), held) - gw_held).mean()))
            gw_path = run_dir / f"qm8gw_d{d}_k{k}.csv"
            if gw_path.exists():
                gw_drift.append(float(np.abs(take(read_csv_columns(gw_path, PRED), held) - gw_held).mean()))
            for arm in label_arms:  # the same maps fitted on the true GW labels: the ceiling of recalibration
                label_arms[arm].append(float(np.abs(fit_predict(arm, gw(chosen_shots), cc2(chosen_shots), gw_held) - y_held).mean()))
        if not draws:
            continue
        rows = compare_arms(p0_held, y_held, draws, features(feats, held), features(feats_uma, held))
        rows["draws"] = len(draws)
        rows["oracle_gw_labels_E_agg_eV"] = {arm: float(np.mean(v)) for arm, v in label_arms.items()}
        if chosen:
            rows["uma_finetune_lr"] = {"chosen": chosen, "chosen_on": "dev", "settings": ctrl_scores}
        if gw_drift:
            report["gw_head_vs_gw_labels_mae_eV"][f"k{k}"] = float(np.mean(gw_drift))
        # Same updates, different start: GW-init with CC2-only updates against the raw control at the same
        # learning rates (TASK-363).
        noreplay = [d["finetune_noreplay"] for d in draws if d.get("finetune_noreplay") is not None]
        raw_lo = [take(read_csv_columns(p, PRED), held) for p in ctrl["lo"].values() if p.exists()]
        if noreplay and raw_lo:
            e_gw = np.mean([np.abs(p - y_held) for p in noreplay], axis=0).mean(axis=1)
            e_raw = np.mean([np.abs(p - y_held) for p in raw_lo], axis=0).mean(axis=1)
            rows["same_updates_gw_init_vs_raw_init"] = {
                "gw_init_E_agg_eV": float(e_gw.mean()), "raw_init_E_agg_eV": float(e_raw.mean()),
                "diff_eV": float(e_gw.mean() - e_raw.mean()), "ci95": paired_bootstrap(e_gw, e_raw), "learning_rates": "lo"}
        if flagged:
            ft_err = np.mean([np.abs(d["finetune"] - y_held) for d in draws], axis=0)
            sensitivity[str(k)] = {"finetune_E_agg_eV": float(ft_err.mean()), "finetune_kept_E_agg_eV": float(ft_err[kept].mean()),
                                   "k0_kept_E_agg_eV": float(np.abs(p0_held - y_held)[kept].mean())}
        report["k"][str(k)] = rows
    for key in [name for name in report["gw_head_vs_gw_labels_mae_eV"] if name.endswith("_noreplay_per_draw")]:
        values = report["gw_head_vs_gw_labels_mae_eV"].pop(key)
        report["gw_head_vs_gw_labels_mae_eV"][key.replace("_per_draw", "")] = float(np.mean(values))
    if long_curves:
        report["uma_finetune_long_training"] = long_curves
    if flagged:
        report["geometry_sensitivity"] = {"threshold_A": 0.05, "flagged_total": len(flagged),
                                          "flagged_in_half": int((~kept).sum()), "k": sensitivity}

    # Full-data runs: every shot-pool molecule but the held-back ones.
    full, full_err = {}, {}
    for name in ("full_gw", "full_uma"):
        path = run_dir / f"qm8_{name}.csv"
        if path.exists():
            err = np.abs(take(read_csv_columns(path, PRED), held) - y_held)
            full[name] = {"E1_mae_eV": float(err[:, 0].mean()), "E2_mae_eV": float(err[:, 1].mean()), "E_agg_eV": float(err.mean())}
            full_err[name] = err.mean(axis=1)
    if len(full_err) == 2:
        full["full_gw_minus_full_uma_eV"] = float(full_err["full_gw"].mean() - full_err["full_uma"].mean())
        full["full_gw_minus_full_uma_ci95"] = paired_bootstrap(full_err["full_gw"], full_err["full_uma"])
    if (run_dir / "qm8gw_full_gw.csv").exists():
        report["gw_head_vs_gw_labels_mae_eV"]["full_gw"] = float(
            np.abs(take(read_csv_columns(run_dir / "qm8gw_full_gw.csv", PRED), held) - gw_held).mean())
    if full:
        full["molecules"] = controls.get("full_molecules")
        report["full"] = full

    # Label efficiency: how many labels the UMA-S-only fine-tune needs to reach the GW-init fine-tune's error.
    curve = [(int(k), rows["uma_finetune"]["E_agg_eV"]) for k, rows in report["k"].items() if "uma_finetune" in rows]
    if "full_uma" in full and controls.get("full_molecules"):
        curve.append((int(controls["full_molecules"]), full["full_uma"]["E_agg_eV"]))
    if curve:
        report["labels_uma_finetune_needs"] = {}
        for k, rows in report["k"].items():
            if "finetune" in rows:
                need = labels_to_match(curve, rows["finetune"]["E_agg_eV"])
                report["labels_uma_finetune_needs"][k] = {"to_match_finetune_E_agg_eV": rows["finetune"]["E_agg_eV"],
                                                          "labels": need, "ratio": need / int(k) if need else None}
    # The same with the better of the short and the long control at each k (TASK-363).
    if any("uma_finetune_long" in rows for rows in report["k"].values()):
        best = [(int(k), min(rows[a]["E_agg_eV"] for a in ("uma_finetune", "uma_finetune_long") if a in rows))
                for k, rows in report["k"].items() if "uma_finetune" in rows]
        if "full_uma" in full and controls.get("full_molecules"):
            best.append((int(controls["full_molecules"]), full["full_uma"]["E_agg_eV"]))
        report["labels_uma_finetune_needs_long"] = {}
        for k, rows in report["k"].items():
            if "finetune" in rows:
                need = labels_to_match(best, rows["finetune"]["E_agg_eV"])
                report["labels_uma_finetune_needs_long"][k] = {"labels": need, "ratio": need / int(k) if need else None}

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{args.half}: {len(held)} molecules; labels {report['labels']}")
    print("GW head vs GW labels (S1, S2 MAE):", {k: round(v, 4) for k, v in report["gw_head_vs_gw_labels_mae_eV"].items()})
    for k, rows in report["k"].items():
        lr = rows.get("uma_finetune_lr")
        print(f"k={k} ({rows['draws']} draws); affine map of the true GW labels: {rows['oracle_gw_labels_E_agg_eV']['affine_per_state']:.4f}"
              + (f"; uma_finetune lr {lr['chosen']} {json.dumps(lr['settings'])}" if lr else ""))
        for arm in ARMS:
            if arm in rows:
                r = rows[arm]
                ci = r.get("minus_finetune_ci95")
                share = r.get("share_of_finetune_gain")
                print(f"  {arm:17s} E1 {r['E1_mae_eV']:.4f} ({r['E1_signed_eV']:+.3f})  E-agg {r['E_agg_eV']:.4f}"
                      + (f"  share {share:.2f}" if share is not None else "")
                      + (f"  vs finetune [{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else ""))
    if full:
        print("full data:", json.dumps(full))
    if report.get("labels_uma_finetune_needs"):
        print("labels uma_finetune needs to match finetune:", json.dumps(report["labels_uma_finetune_needs"]))
    for name in ("labels_uma_finetune_needs_long", "uma_finetune_long_training", "geometry_sensitivity"):
        if report.get(name):
            print(f"{name}:", json.dumps(report[name]))
    for k, rows in report["k"].items():
        if "same_updates_gw_init_vs_raw_init" in rows:
            print(f"k={k} same updates, GW-init vs raw-init:", json.dumps(rows["same_updates_gw_init_vs_raw_init"]))


if __name__ == "__main__":
    main()
