#!/usr/bin/env python3
"""Simulator-count pilot report (TASK-364): does training the GW model on more simulators make a held-out
simulator cheaper to learn? Dev half only: the QM8 CC2 test half stays locked (KNOW-330).

Per target simulator (cc2, cam), shot count k and draw (the H1 shot keys), scored on the dev molecules:

  k0_<m>        model m's GW head taken as the target, no correction
  ridge_gw      the H1 embedding ridge: residual ridge on frozen he_heads_s17 features, base = the H1 k0 prediction
  ridge_<m>     the same on source model m's frozen features, base = m's GW-head prediction
  ridgeh_<m>    ridge_<m> with m's simulator-head predictions added to the features
  finetune_gw   the H1 fine-tune from the GW-only model
  finetune_<m>  the H1 fine-tune from source model m

Source models (scripts/build_wave_j.py): rep (replay only), cam, pbe, all. A model is scored on a target only
if it never trained on that simulator. Errors are averaged over draws per molecule and compared by paired
bootstrap over molecules. `gate` applies the rule written in TASK-364 before the runs:
  G1  cc2: finetune_all at most 0.9x ridge_gw at k=25 and k=100, interval of the difference below 0
  G2  cc2: finetune_all below finetune_gw, and ridge_all below ridge_rep, at both k, intervals below 0
  G3  cam: finetune_pbe below finetune_gw at both k, interval below 0
All three -> fund_method_work; otherwise close_as_transfer_benchmark.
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
HEADS = {"rep": [], "cam": ["cam"], "pbe": ["pbe0svp", "pbe0tz"], "all": ["cam", "pbe0svp", "pbe0tz"]}
TARGETS = {  # target simulator: source models that never saw it, the method's model, fine-tune prediction files
    "cc2": {"models": ["rep", "cam", "pbe", "all"], "method": "all",
            "finetune": {"gw": "{fewshot}/qm8_d{d}_k{k}.csv", "all": "{run}/cc2_all_d{d}_k{k}.csv"}},
    "cam": {"models": ["rep", "pbe"], "method": "pbe",
            "finetune": {"gw": "{run}/cam_gw_d{d}_k{k}.csv", "pbe": "{run}/cam_pbe_d{d}_k{k}.csv"}}}
GATE_KS = ("25", "100")


def arm_errors(y_held: np.ndarray, draws: list[dict]) -> dict[str, np.ndarray]:
    """arm -> absolute error (molecules, states) averaged over the draws that have the arm. Each draw holds
    y_shot, `ridge`: arm -> (p_shot, p_held, x_shot, x_held) and `pred`: arm -> held-out prediction."""
    errors: dict[str, list[np.ndarray]] = {}
    for draw in draws:
        for arm, (p_shot, p_held, x_shot, x_held) in draw.get("ridge", {}).items():
            pred = fit_predict("feature_ridge", p_shot, draw["y_shot"], p_held, x_shot, x_held)
            errors.setdefault(arm, []).append(np.abs(pred - y_held))
        for arm, pred in draw.get("pred", {}).items():
            errors.setdefault(arm, []).append(np.abs(np.sort(pred, axis=1) - y_held))
    return {arm: np.mean(errs, axis=0) for arm, errs in errors.items()}


def contrast(err: dict[str, np.ndarray], a: str, b: str) -> dict | None:
    """E-agg of arm a minus arm b, its paired bootstrap interval over molecules, and the ratio a / b."""
    if a not in err or b not in err:
        return None
    ea, eb = err[a].mean(axis=1), err[b].mean(axis=1)
    return {"diff_eV": float(ea.mean() - eb.mean()), "ci95": paired_bootstrap(ea, eb), "ratio": float(ea.mean() / eb.mean())}


def contrasts(err: dict[str, np.ndarray], method: str) -> dict:
    pairs = [(f"finetune_{method}", "ridge_gw"), (f"finetune_{method}", "finetune_gw"), (f"ridge_{method}", "ridge_rep"),
             (f"ridge_{method}", "ridge_gw"), (f"ridgeh_{method}", f"ridge_{method}"), ("ridge_rep", "ridge_gw")]
    return {f"{a}_vs_{b}": c for a, b in pairs if (c := contrast(err, a, b)) is not None}


def gate(report: dict, ks: tuple[str, ...] = GATE_KS) -> dict:
    """The TASK-364 decision rule. A missing contrast fails its gate."""
    def passes(target: str, name: str, max_ratio: float | None = None) -> bool:
        rows = report["targets"].get(target, {}).get("k", {})
        for k in ks:
            c = rows.get(k, {}).get("contrasts", {}).get(name)
            if c is None or not c["ci95"][1] < 0 or (max_ratio is not None and c["ratio"] > max_ratio):
                return False
        return True

    g1 = passes("cc2", "finetune_all_vs_ridge_gw", 0.9)
    g2 = passes("cc2", "finetune_all_vs_finetune_gw") and passes("cc2", "ridge_all_vs_ridge_rep")
    g3 = passes("cam", "finetune_pbe_vs_finetune_gw")
    return {"ks": list(ks), "G1_cc2_finetune_all_at_most_0.9x_ridge_gw": g1, "G2_cc2_attribution": g2,
            "G3_cam_second_family": g3, "decision": "fund_method_work" if g1 and g2 and g3 else "close_as_transfer_benchmark"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", default="data/processed/qm8_multifid/labels.csv")
    parser.add_argument("--folds", default="data/processed/qm8_fewshot/folds.json")
    parser.add_argument("--run-dir", default="runs/multifid_qm8")
    parser.add_argument("--fewshot-run-dir", default="runs/fewshot_qm8")
    parser.add_argument("--features-gw", default="data/processed/uma_features/qm8pool_he_heads_s17")
    parser.add_argument("--features-prefix", default="data/processed/uma_features/qm8pool_src_",
                        help="scripts/extract_uma_features.py output prefix of the source models, before the model name")
    parser.add_argument("--report", default="runs/multifid_qm8_report.json")
    args = parser.parse_args()
    with open(args.labels, newline="", encoding="utf-8") as stream:
        labels = {r["molecule_key"]: r for r in csv.DictReader(stream)}
    manifest = json.loads(Path(args.folds).read_text(encoding="utf-8"))
    held = manifest["dev"]  # never the test half
    run, fewshot = Path(args.run_dir), Path(args.fewshot_run_dir)

    def y(sim, keys):
        return np.array([[float(labels[k][f"E1_{sim}_eV"]), float(labels[k][f"E2_{sim}_eV"])] for k in keys])

    def take(pred, keys):
        return np.sort(np.array([pred[k] for k in keys]), axis=1)

    missing: list[str] = []

    def read(path: Path):
        if not path.exists():
            missing.append(str(path))
            return None
        return read_csv_columns(path, PRED)

    models = sorted({m for spec in TARGETS.values() for m in spec["models"]})
    base = {"gw": read(fewshot / "qm8_k0.csv"), **{m: read(run / f"pool_src_{m}_gw.csv") for m in models}}
    heads = {m: {h: read(run / f"pool_src_{m}_{h}.csv") for h in HEADS[m]} for m in models}
    feats = {}
    for m, prefix in [("gw", args.features_gw), *((m, f"{args.features_prefix}{m}") for m in models)]:
        if Path(f"{prefix}.meta.npz").exists():
            feats[m] = pooled_features(prefix)
        else:
            missing.append(f"{prefix}.meta.npz")
    usable = [m for m in ["gw", *models] if base.get(m) is not None and m in feats]
    x_held = {m: np.array([feats[m][k] for k in held]) for m in usable}
    with_heads = [m for m in usable if m != "gw" and HEADS[m] and all(heads[m][h] is not None for h in HEADS[m])]

    report = {"half": "dev", "molecules": len(held), "split_sha256": manifest["split_sha256"], "targets": {}}
    for sim, spec in TARGETS.items():
        y_held = y(sim, held)
        scored = [m for m in usable if m == "gw" or m in spec["models"]]
        rows_by_k = {}
        for k in manifest["ks"]:
            draws = []
            for d, shots in enumerate(manifest["shots"]):
                chosen = shots[str(k)]
                draw = {"y_shot": y(sim, chosen), "ridge": {}, "pred": {}}
                for m in scored:
                    x_shot = np.array([feats[m][key] for key in chosen])
                    p_shot, p_held = take(base[m], chosen), take(base[m], held)
                    draw["ridge"][f"ridge_{m}"] = (p_shot, p_held, x_shot, x_held[m])
                    if m in with_heads:
                        h_shot = np.hstack([take(heads[m][h], chosen) for h in HEADS[m]])
                        h_held = np.hstack([take(heads[m][h], held) for h in HEADS[m]])
                        draw["ridge"][f"ridgeh_{m}"] = (p_shot, p_held, np.hstack([x_shot, h_shot]), np.hstack([x_held[m], h_held]))
                for m, pattern in spec["finetune"].items():
                    pred = read(Path(pattern.format(run=run, fewshot=fewshot, d=d, k=k)))
                    if pred is not None:
                        draw["pred"][f"finetune_{m}"] = take(pred, held)
                draws.append(draw)
            err = arm_errors(y_held, draws)
            for m in scored:
                err[f"k0_{m}"] = np.abs(take(base[m], held) - y_held)
            arms = {arm: {"E1_mae_eV": float(e[:, 0].mean()), "E2_mae_eV": float(e[:, 1].mean()), "E_agg_eV": float(e.mean())}
                    for arm, e in sorted(err.items())}
            by_count = [arms[f"ridge_{m}"]["E_agg_eV"] for m in spec["models"] if f"ridge_{m}" in arms]
            rows_by_k[str(k)] = {"arms": arms, "contrasts": contrasts(err, spec["method"]),
                                 "ridge_by_source_model": dict(zip(spec["models"], by_count)),
                                 "finetune_draws": {m: sum(f"finetune_{m}" in d["pred"] for d in draws) for m in spec["finetune"]}}
        report["targets"][sim] = {"method_model": spec["method"], "k": rows_by_k}
    report["gate"] = gate(report)
    report["missing"] = sorted(set(missing))

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for sim, block in report["targets"].items():
        for k, rows in block["k"].items():
            print(f"{sim} k={k}: " + "  ".join(f"{arm} {v['E_agg_eV']:.4f}" for arm, v in rows["arms"].items()))
            for name, c in rows["contrasts"].items():
                print(f"    {name}: {c['diff_eV']:+.4f} [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}] ratio {c['ratio']:.3f}")
    print("GATE " + json.dumps(report["gate"]))
    if report["missing"]:
        print(f"missing {len(report['missing'])} files, e.g. {report['missing'][:5]}")


if __name__ == "__main__":
    main()
