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

--half test (TASK-376, after the freeze) scores the locked test split once: it needs --confirm-final, every
run of runs/fewshot_bs1500_final (scripts/build_bs1500_fewshot.py --final) and refuses to overwrite its report.
The shots, their zero-shot predictions and their features stay those of the open pool; only the held-out
molecules change. The test labels are read here and nowhere else.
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


def final_inputs(run_dir: Path, lock: dict, feature_prefixes: list[str]) -> list[Path]:
    """Every file the test report needs. All must exist before a test label is read."""
    ks = sorted({int(k) for draw in lock["few_shot_draws"] for k in draw})
    runs = [run_dir / f"testpool_{arm}_d{d}_k{k}.csv" for arm in ("gw", "raw") for d in range(len(lock["few_shot_draws"])) for k in ks]
    return [run_dir / "testpool_k0.csv", *runs, *(Path(f"{p}.meta.npz") for p in feature_prefixes)]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lock", default="configs/benchmarks/bs1500.lock.json")
    parser.add_argument("--raw", default="data/raw/benchmarks")
    parser.add_argument("--labels", default="data/processed/bs1500_fewshot/labels.csv", help="shot-pool and dev labels (open)")
    parser.add_argument("--half", choices=["dev", "test"], default="dev")
    parser.add_argument("--confirm-final", action="store_true", help="required with --half test: the split is scored once")
    parser.add_argument("--run-dir", default=None, help="default runs/fewshot_bs1500 (dev) or runs/fewshot_bs1500_final (test)")
    parser.add_argument("--k0", default="runs/fewshot_bs1500/pool_k0.csv", help="zero-shot prediction of the open pool")
    parser.add_argument("--features", default="data/processed/uma_features/bs1500pool_he_heads_s17")
    parser.add_argument("--features-uma", default="data/processed/uma_features/bs1500pool_uma_s")
    parser.add_argument("--features-test", default="data/processed/uma_features/bs1500test_he_heads_s17")
    parser.add_argument("--features-uma-test", default="data/processed/uma_features/bs1500test_uma_s")
    parser.add_argument("--freeze", default="runs/benchmarks/freeze.json")
    parser.add_argument("--report", default=None, help="default runs/fewshot_bs1500_report.json (dev) or ..._test.json")
    args = parser.parse_args(argv)
    final = args.half == "test"
    run_dir = Path(args.run_dir or ("runs/fewshot_bs1500_final" if final else "runs/fewshot_bs1500"))
    report_path = Path(args.report or ("runs/fewshot_bs1500_report_test.json" if final else "runs/fewshot_bs1500_report.json"))
    if final and not args.confirm_final:
        raise SystemExit("--half test scores the locked test split; pass --confirm-final (once per reported result)")
    if final and report_path.exists():
        raise SystemExit(f"{report_path} exists: the test split was already scored")
    lock = json.loads(Path(args.lock).read_text(encoding="utf-8"))
    with open(args.labels, newline="", encoding="utf-8") as stream:
        labels = {r["molecule_key"]: r for r in csv.DictReader(stream)}
    if any(r["split"] == "test" for r in labels.values()):
        raise SystemExit("the labels file holds test-split molecules; it must hold the shot pool and dev only")

    def target(keys):
        return np.array([[float(labels[k]["S1_ref_eV"]), float(labels[k]["S2_ref_eV"])] for k in keys])

    def take(pred, keys):
        return np.sort(np.array([pred[k] for k in keys]), axis=1)

    def features(table, keys):
        return np.array([table[k] for k in keys]) if table is not None else None

    def load_features(prefix):
        return pooled_features(prefix) if Path(f"{prefix}.meta.npz").exists() else None

    k0 = read_csv_columns(args.k0, PRED)
    feats, feats_uma = load_features(args.features), load_features(args.features_uma)
    prefix = "testpool" if final else "pool"
    if final:
        missing = [str(p) for p in final_inputs(run_dir, lock, [args.features, args.features_uma, args.features_test, args.features_uma_test])
                   if not p.exists()]
        if missing:
            raise SystemExit("the test split is scored once, with every run present; missing:\n  " + "\n  ".join(missing[:12]))
        from build_bs1500_fewshot import reference_labels  # the only place a test label is read

        held = [m["id"] for m in lock["molecules"] if m["split"] == "test"]
        reference = reference_labels(Path(args.raw) / lock["source"]["raw_dir"] / lock["source"]["table"], set(held))
        y_held = np.array([reference[k] for k in held])
        k0_held = read_csv_columns(run_dir / "testpool_k0.csv", PRED)
        feats_held, feats_uma_held = pooled_features(args.features_test), pooled_features(args.features_uma_test)
    else:
        held = [key for key, r in labels.items() if r["split"] == "dev"]
        y_held, k0_held, feats_held, feats_uma_held = target(held), k0, feats, feats_uma
    p0_held = take(k0_held, held)
    freeze = json.loads(Path(args.freeze).read_text(encoding="utf-8")) if Path(args.freeze).exists() else None
    report = {"benchmark": "bs1500", "lock_sha256": lock["sha256"], "half": args.half, "final": final, "run_dir": str(run_dir),
              "freeze_commit": freeze["commit"] if freeze else None, "molecules": len(held),
              "zero_shot": {"S1_mae_eV": float(np.abs(p0_held - y_held)[:, 0].mean()), "E_agg_eV": float(np.abs(p0_held - y_held).mean()),
                            "S1_signed_eV": float((p0_held - y_held)[:, 0].mean()), "S1_spearman": spearman(p0_held[:, 0], y_held[:, 0])},
              "k": {}, "raw_control_training": {}, "missing": []}
    for k in sorted({int(k) for draw in lock["few_shot_draws"] for k in draw}):
        draws, curves = [], []
        for d, draw in enumerate(lock["few_shot_draws"]):
            shots = draw[str(k)]
            paths = {"finetune": run_dir / f"{prefix}_gw_d{d}_k{k}.csv", "uma_finetune": run_dir / f"{prefix}_raw_d{d}_k{k}.csv"}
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
        rows = compare_arms(p0_held, y_held, draws, features(feats_held, held), features(feats_uma_held, held))
        mean_finetune = np.mean([d["finetune"] for d in draws], axis=0)
        rows["finetune"]["S1_spearman"] = spearman(mean_finetune[:, 0], y_held[:, 0])
        rows["draws"] = len(draws)
        report["k"][str(k)] = rows
        if curves:
            report["raw_control_training"][str(k)] = curves
    report["verdict"] = verdict(report["k"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"{args.half}: {len(held)} molecules; zero-shot {json.dumps(report['zero_shot'])}")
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
