#!/usr/bin/env python3
"""Few-shot adaptation to BenchmarkSet1500's simulator on new chemistry: the dev-split report (TASK-370).

Scores S1 and S2 against SC-NEVPT2 on the dev molecules of the locked benchmark (KNOW-369). The test split is
not read: it is scored once, later, with scripts/benchmark_lock.py. The arms are those of
scripts/fewshot_qm8_report.py, fitted on the lock's few-shot draws (scripts/build_bs1500_fewshot.py):

  k0, shift_global, shift_per_state, affine_per_state   the GW model's prediction, uncorrected and recalibrated
  feature_ridge, feature_ridge_uma, probe_uma           ridge on frozen GW-trained / raw UMA-S features
  uma_finetune                                          raw UMA-S fine-tuned on the shots (pool_raw_d{d}_k{k}.csv)
  finetune                                              the H1 fine-tune of the GW-trained model (pool_gw_d{d}_k{k}.csv)

`verdict` applies the rule written in TASK-370 before the runs: transfer holds for a new simulator on new
chemistry only if, at k = 100 and k = 400, the fine-tune beats both the raw control and the constant shift,
paired intervals excluding 0.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from benchmark_lock import spearman
from fewshot_baselines import pooled_features
from fewshot_qm8_report import ARMS, PRED, compare_arms, training_curve
from head_to_head_report import read_csv_columns

RULE_KS = ("100", "400")


def verdict(rows_by_k: dict[str, dict], ks: tuple[str, ...] = RULE_KS) -> dict:
    """The TASK-370 reading rule. A missing arm fails its part."""
    def beaten(arm: str) -> bool:
        for k in ks:
            ci = rows_by_k.get(k, {}).get(arm, {}).get("minus_finetune_ci95")
            if ci is None or not ci[0] > 0:
                return False
        return True

    raw, shift = beaten("uma_finetune"), beaten("shift_global")
    return {"ks": list(ks), "finetune_beats_raw_control": raw, "finetune_beats_constant_shift": shift,
            "claim": "transfer_holds_new_simulator_new_chemistry" if raw and shift else "report_as_limit"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lock", default="configs/benchmarks/bs1500.lock.json")
    parser.add_argument("--labels", default="data/processed/bs1500_fewshot/labels.csv")
    parser.add_argument("--run-dir", default="runs/fewshot_bs1500")
    parser.add_argument("--features", default="data/processed/uma_features/bs1500pool_he_heads_s17")
    parser.add_argument("--features-uma", default="data/processed/uma_features/bs1500pool_uma_s")
    parser.add_argument("--report", default="runs/fewshot_bs1500_report.json")
    args = parser.parse_args()
    lock = json.loads(Path(args.lock).read_text(encoding="utf-8"))
    with open(args.labels, newline="", encoding="utf-8") as stream:
        labels = {r["molecule_key"]: r for r in csv.DictReader(stream)}
    if any(r["split"] == "test" for r in labels.values()):
        raise SystemExit("the labels file holds test-split molecules; this report is dev only")
    held = [key for key, r in labels.items() if r["split"] == "dev"]
    run_dir = Path(args.run_dir)

    def target(keys):
        return np.array([[float(labels[k]["S1_ref_eV"]), float(labels[k]["S2_ref_eV"])] for k in keys])

    def take(pred, keys):
        return np.sort(np.array([pred[k] for k in keys]), axis=1)

    def features(table, keys):
        return np.array([table[k] for k in keys]) if table is not None else None

    k0 = read_csv_columns(run_dir / "pool_k0.csv", PRED)
    feats = pooled_features(args.features) if Path(f"{args.features}.meta.npz").exists() else None
    feats_uma = pooled_features(args.features_uma) if Path(f"{args.features_uma}.meta.npz").exists() else None
    y_held, p0_held = target(held), take(k0, held)
    report = {"benchmark": "bs1500", "lock_sha256": lock["sha256"], "half": "dev", "molecules": len(held),
              "zero_shot": {"S1_mae_eV": float(np.abs(p0_held - y_held)[:, 0].mean()), "E_agg_eV": float(np.abs(p0_held - y_held).mean()),
                            "S1_signed_eV": float((p0_held - y_held)[:, 0].mean()), "S1_spearman": spearman(p0_held[:, 0], y_held[:, 0])},
              "k": {}, "raw_control_training": {}, "missing": []}
    for k in sorted({int(k) for draw in lock["few_shot_draws"] for k in draw}):
        draws, curves = [], []
        for d, draw in enumerate(lock["few_shot_draws"]):
            shots = draw[str(k)]
            paths = {"finetune": run_dir / f"pool_gw_d{d}_k{k}.csv", "uma_finetune": run_dir / f"pool_raw_d{d}_k{k}.csv"}
            report["missing"] += [str(p) for p in paths.values() if not p.exists()]
            if not paths["finetune"].exists():
                continue
            draws.append({"p0_shot": take(k0, shots), "y_shot": target(shots), "x_shot": features(feats, shots),
                          "xu_shot": features(feats_uma, shots), "finetune": take(read_csv_columns(paths["finetune"], PRED), held),
                          "uma_finetune": take(read_csv_columns(paths["uma_finetune"], PRED), held) if paths["uma_finetune"].exists() else None})
            try:
                curve = training_curve(run_dir / f"raw_d{d}_k{k}.metrics.csv")
            except ValueError:  # a blank val column: the control had no held-back molecules
                curve = None
            if curve:
                curves.append(curve)
        if not draws:
            continue
        rows = compare_arms(p0_held, y_held, draws, features(feats, held), features(feats_uma, held))
        mean_finetune = np.mean([d["finetune"] for d in draws], axis=0)
        rows["finetune"]["S1_spearman"] = spearman(mean_finetune[:, 0], y_held[:, 0])
        rows["draws"] = len(draws)
        report["k"][str(k)] = rows
        if curves:
            report["raw_control_training"][str(k)] = curves
    report["verdict"] = verdict(report["k"])
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"dev: {len(held)} molecules; zero-shot {json.dumps(report['zero_shot'])}")
    for k, rows in report["k"].items():
        print(f"k={k} ({rows['draws']} draws)")
        for arm in ARMS:
            if arm in rows:
                r = rows[arm]
                ci = r.get("minus_finetune_ci95")
                print(f"  {arm:17s} S1 {r['E1_mae_eV']:.4f} ({r['E1_signed_eV']:+.3f})  E-agg {r['E_agg_eV']:.4f}"
                      + (f"  vs finetune [{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else ""))
    print("raw control training:", json.dumps(report["raw_control_training"]))
    print("VERDICT " + json.dumps(report["verdict"]))
    if report["missing"]:
        print(f"missing {len(report['missing'])} files, e.g. {report['missing'][:4]}")


if __name__ == "__main__":
    main()
