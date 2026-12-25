#!/usr/bin/env python3
"""Longer raw UMA-S controls on OE62H and BenchmarkSet1500: development gate and the one test pass (TASK-404).

Arms: k0 (our GW model, no labels), raw (the short control), raw_long (6 epochs, scripts/build_raw_long.py),
raw_best (per k, the raw run with the lower error on the scored half, which favours the baseline) and finetune.
Metric: S1 MAE on OE62H, the mean MAE of S1 and S2 on BenchmarkSet1500.

--half dev   writes the gate: every run present and finite, the stored arms reproduce the stored development
             reports, and the held-back error has stopped improving. Exit code 1 if the gate fails.
--half test --confirm-final   needs a passed gate, reproduces the stored test numbers of the existing arms, then
             scores raw_long once. It refuses to overwrite its report.
The rules in `verdicts` were written in TASK-404 before the runs.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from build_raw_long import BS1500_KS, held_back
from head_to_head_report import ENERGY, read_csv_columns
from visnet_controls_report import joint_interval

LATE_GAIN_EV = 0.010       # largest mean improvement of the held-back error in the last quarter of the epochs
REPRODUCE_EV = 1e-6
STORED = ("k0", "raw", "finetune")
DRAWS = 3


def late_gain(curve: list[float]) -> float:
    """How much the best held-back error improves in the last quarter of the epochs."""
    cut = max(1, (3 * len(curve)) // 4)
    return min(curve[:cut]) - min(curve)


def read_curve(path: Path) -> list[float]:
    with open(path, newline="", encoding="utf-8") as stream:
        return [float(r["val_energy_eV_mae"]) for r in csv.DictReader(stream)]


def errors_of(pred: dict[str, np.ndarray], keys: list[str], target: np.ndarray, states: int) -> np.ndarray:
    """|error| of the first `states` states, molecules x states. Predictions are sorted per molecule."""
    values = np.sort(np.array([pred[k] for k in keys]), axis=1)
    if not np.isfinite(values).all():
        raise SystemExit("a prediction is missing or not finite")
    return np.abs(values - target)[:, :states]


def difference(a: list[np.ndarray], b: list[np.ndarray], paired: bool) -> dict:
    """a minus b, one molecules x states array per draw. The interval needs the same molecules in every draw."""
    diffs = [(x - y).mean(axis=1) for x, y in zip(a, b)]
    mean_b = float(np.mean([y.mean() for y in b]))
    out = {"eV": float(np.mean([d.mean() for d in diffs])), "per_draw_eV": [float(d.mean()) for d in diffs]}
    out["relative"] = out["eV"] / mean_b
    if paired:
        out["ci95_draws_and_molecules"] = joint_interval(np.stack(diffs))
    return out


def score(errors: dict[str, list[np.ndarray]], paired: bool) -> dict:
    """Rows of one benchmark and k, with raw_best chosen on the scored half."""
    mae = {arm: float(np.mean([e.mean() for e in errs])) for arm, errs in errors.items()}
    best = min((a for a in ("raw", "raw_long") if a in mae), key=mae.get)
    arms = {**errors, "raw_best": errors[best]}
    rows: dict = {arm: {"mae_eV": float(np.mean([e.mean() for e in errs])), "per_draw_eV": [float(e.mean()) for e in errs]}
                  for arm, errs in arms.items()}
    rows["raw_best"]["run"] = best
    rows["differences"] = {f"{a}_minus_{b}": difference(arms[a], arms[b], paired)
                           for a, b in (("raw_long", "raw"), ("finetune", "raw_best"), ("raw_best", "k0")) if a in arms and b in arms}
    return rows


def reproduces(rows: dict, stored: dict[str, float]) -> dict[str, float]:
    """Largest gap between the recomputed stored arms and the stored report, per arm above the tolerance."""
    return {arm: rows[arm]["mae_eV"] - value for arm, value in stored.items() if abs(rows[arm]["mae_eV"] - value) > REPRODUCE_EV}


def gate(missing: list[str], late: dict[str, float], mismatches: dict) -> dict:
    checks = {"every_run_present": not missing, "stored_arms_reproduced": not mismatches,
              "held_back_error_stopped_improving": bool(late) and all(v <= LATE_GAIN_EV for v in late.values())}
    return {**checks, "pass": all(checks.values())}


def verdicts(oe62h: dict[str, dict], bs1500: dict[str, dict]) -> dict:
    """R1-R4 of TASK-404. Each argument maps k to its rows."""
    def cell(rows: dict, name: str) -> dict:
        return rows["differences"][name]

    def wins(rows: dict) -> bool:
        return cell(rows, "finetune_minus_raw_best")["ci95_draws_and_molecules"][1] < 0

    return {"R1_long_changes_oe62h_raw_by_under_15pct": {k: bool(abs(cell(r, "raw_long_minus_raw")["relative"]) < 0.15) for k, r in oe62h.items()},
            "R2_finetune_beats_best_raw_on_oe62h": {k: bool(wins(r)) for k, r in oe62h.items()},
            "R2b_error_at_least_50pct_lower_on_oe62h": {k: bool(cell(r, "finetune_minus_raw_best")["relative"] <= -0.50) for k, r in oe62h.items()},
            "R3_finetune_beats_best_raw_on_bs1500": {k: bool(wins(r)) for k, r in bs1500.items()},
            "R4_long_cuts_bs1500_raw_by_5pct_at_100": bool(cell(bs1500["100"], "raw_long_minus_raw")["relative"] <= -0.05)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--half", choices=["dev", "test"], default="dev")
    parser.add_argument("--confirm-final", action="store_true", help="required with --half test: each locked half is read once")
    parser.add_argument("--ext-labels", default="data/processed/external_testsets/labels.csv")
    parser.add_argument("--manifest", default="data/processed/wave_n/manifest.json")
    parser.add_argument("--ext-split", default="configs/splits/external_dev_test.csv")
    parser.add_argument("--oe62h-k0", default="runs/fewshot_oe62h/ext_k0.csv")
    parser.add_argument("--lock", default="configs/benchmarks/bs1500.lock.json")
    parser.add_argument("--raw", default="data/raw/benchmarks")
    parser.add_argument("--bs1500-labels", default="data/processed/bs1500_fewshot/labels.csv", help="shot-pool and dev labels (open)")
    parser.add_argument("--run-dir", default="runs/wave_n")
    args = parser.parse_args()
    run_dir, final = Path(args.run_dir), args.half == "test"
    report_path = run_dir / f"raw_long_report_{args.half}.json"
    if final:
        if not args.confirm_final:
            raise SystemExit("--half test reads two locked halves; pass --confirm-final (one pass, TASK-404)")
        if report_path.exists():
            raise SystemExit(f"{report_path} exists: the test halves were already scored")
        dev_report = run_dir / "raw_long_report_dev.json"
        if not dev_report.exists() or not json.loads(dev_report.read_text(encoding="utf-8"))["gate"]["pass"]:
            raise SystemExit("the development gate has not passed; the test halves stay unread")

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))["oe62h"]
    lock = json.loads(Path(args.lock).read_text(encoding="utf-8"))
    oe_ks, bs_ks = [str(k) for k in manifest["ks"]], [str(k) for k in BS1500_KS]
    bs_prefix, bs_dir = ("testpool", Path("runs/fewshot_bs1500_final")) if final else ("pool", Path("runs/fewshot_bs1500"))
    files = {("oe62h", k, d): run_dir / f"ext_oe62h_rawlong_d{d}_k{k}.csv" for k in oe_ks for d in range(DRAWS)}
    files |= {("bs1500", k, d): run_dir / f"{bs_prefix}_bs1500_rawlong_d{d}_k{k}.csv" for k in bs_ks for d in range(DRAWS)}
    curves = {key: run_dir / f"{key[0]}_rawlong_d{key[2]}_k{key[1]}.metrics.csv" for key in files}
    missing = sorted(str(p) for p in [*files.values(), *curves.values()] if not p.exists())
    if final and missing:
        raise SystemExit("the locked halves are read once, with every run present; missing:\n  " + "\n  ".join(missing))

    report: dict = {"task": "TASK-404", "half": args.half, "final": final, "missing": missing, "oe62h": {}, "bs1500": {}, "training": {}}
    late: dict[str, float] = {}
    for bench, ks in (("oe62h", oe_ks), ("bs1500", bs_ks)):
        for k in ks:
            found = [read_curve(curves[(bench, k, d)]) for d in range(DRAWS) if curves[(bench, k, d)].exists()]
            if found:
                report["training"][f"{bench}_k{k}"] = {"held_back_eV": found, "best_epoch": [int(np.argmin(c)) + 1 for c in found]}
                late[f"{bench}_k{k}"] = float(np.mean([late_gain(c) for c in found]))
    report["late_gain_eV"] = late

    # ---- predictions of every arm; no label is read before this point ----
    singlets, two = [f"prediction_{c}" for c in ENERGY], [f"prediction_{c}" for c in ENERGY[:2]]
    k0 = {"oe62h": read_csv_columns(args.oe62h_k0, singlets),
          "bs1500": read_csv_columns(bs_dir / "testpool_k0.csv" if final else "runs/fewshot_bs1500/pool_k0.csv", two)}

    def predictions(bench: str, k: str, d: int) -> dict[str, dict]:
        if bench == "oe62h":
            paths = {"raw": run_dir / f"ext_oe62h_raw_d{d}_k{k}.csv", "finetune": run_dir / f"ext_oe62h_d{d}_k{k}.csv"}
        else:
            paths = {"raw": bs_dir / f"{bs_prefix}_raw_d{d}_k{k}.csv", "finetune": bs_dir / f"{bs_prefix}_gw_d{d}_k{k}.csv"}
        if files[(bench, k, d)].exists():
            paths["raw_long"] = files[(bench, k, d)]
        return {"k0": k0[bench], **{arm: read_csv_columns(p, singlets if bench == "oe62h" else two) for arm, p in paths.items()}}

    # ---- held-out molecules and labels ----
    with open(args.ext_split, newline="", encoding="utf-8") as stream:
        half = {r["molecule_key"]: r["half"] for r in csv.DictReader(stream) if r["set"] == "OE62H"}
    with open(args.ext_labels, newline="", encoding="utf-8") as stream:
        oe_labels = {r["molecule_key"]: np.array([float(r[c]) for c in ENERGY]) for r in csv.DictReader(stream)
                     if r["set"] == "OE62H" and half[r["molecule_key"]] == args.half and all(r[c] for c in ENERGY)}
    if final:
        oe_held = [list(manifest["test_keys"])] * DRAWS
        from build_bs1500_fewshot import reference_labels
        bs_held = [m["id"] for m in lock["molecules"] if m["split"] == "test"]
        bs_labels = reference_labels(Path(args.raw) / lock["source"]["raw_dir"] / lock["source"]["table"], set(bs_held))
    else:
        oe_held = [held_back(sorted(oe_labels), shots[oe_ks[-1]]) for shots in manifest["shots"]]
        with open(args.bs1500_labels, newline="", encoding="utf-8") as stream:
            bs_labels = {r["molecule_key"]: (float(r["S1_ref_eV"]), float(r["S2_ref_eV"])) for r in csv.DictReader(stream) if r["split"] == "dev"}
        bs_held = list(bs_labels)
    held = {"oe62h": oe_held, "bs1500": [bs_held] * DRAWS}
    labels, states = {"oe62h": oe_labels, "bs1500": bs_labels}, {"oe62h": 1, "bs1500": 2}

    oe_stored = json.loads((run_dir / f"oe62h_report_{args.half}.json").read_text(encoding="utf-8"))["k"]
    bs_stored = json.loads(Path("runs/fewshot_bs1500_report_test.json" if final else "runs/fewshot_bs1500_report.json").read_text(encoding="utf-8"))["k"]
    stored = {"oe62h": {k: {arm: oe_stored[k][arm]["S1_mae_eV"] for arm in STORED} for k in oe_ks},
              "bs1500": {k: {"k0": bs_stored[k]["k0"]["E_agg_eV"], "raw": bs_stored[k]["uma_finetune"]["E_agg_eV"],
                             "finetune": bs_stored[k]["finetune"]["E_agg_eV"]} for k in bs_ks}}

    def errors(bench: str, k: str, arms: tuple[str, ...]) -> dict[str, list[np.ndarray]]:
        out: dict[str, list[np.ndarray]] = {arm: [] for arm in arms}
        for d in range(DRAWS):
            keys = held[bench][d]
            target = np.sort(np.array([labels[bench][key] for key in keys], dtype=float), axis=1)
            preds = predictions(bench, k, d)
            for arm in arms:
                if arm in preds:
                    out[arm].append(errors_of(preds[arm], keys, target, states[bench]))
        return {arm: errs for arm, errs in out.items() if len(errs) == DRAWS}

    mismatches = {}
    for bench, ks in (("oe62h", oe_ks), ("bs1500", bs_ks)):       # the existing arms first
        for k in ks:
            off = reproduces(score(errors(bench, k, STORED), paired=False), stored[bench][k])
            if off:
                mismatches[f"{bench}_k{k}"] = off
    report["stored_arm_mismatches_eV"] = mismatches
    if final and mismatches:
        raise SystemExit(f"the stored test numbers are not reproduced, so the new arm stays unscored: {mismatches}")
    for bench, ks in (("oe62h", oe_ks), ("bs1500", bs_ks)):
        for k in ks:
            report[bench][k] = score(errors(bench, k, (*STORED, "raw_long")), paired=final or bench == "bs1500")
            report[bench][k]["molecules"] = [len(keys) for keys in held[bench]]
    if final:
        report["predictions"] = verdicts(report["oe62h"], report["bs1500"])
    else:
        report["gate"] = gate(missing, late, mismatches)
        report["note"] = "OE62H: the long run's checkpoint was chosen on these molecules, so its development error is optimistic."
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for bench in ("oe62h", "bs1500"):
        for k, rows in report[bench].items():
            print(f"{bench} k={k}: " + "  ".join(f"{a} {rows[a]['mae_eV']:.4f}" for a in (*STORED, "raw_long", "raw_best") if a in rows))
            for name, diff in rows["differences"].items():
                print(f"   {name}: {diff['eV']:+.4f} ({diff['relative']:+.1%})  draws " + " ".join(f"{x:+.4f}" for x in diff["per_draw_eV"])
                      + "  ci95 " + json.dumps([round(x, 4) for x in diff.get("ci95_draws_and_molecules", [])]))
    print(json.dumps({key: report.get(key) for key in ("late_gain_eV", "stored_arm_mismatches_eV", "missing", "gate", "predictions")}, indent=1))
    if not final and not report["gate"]["pass"]:
        raise SystemExit("GATE FAILED: the test halves stay unread")


if __name__ == "__main__":
    main()
