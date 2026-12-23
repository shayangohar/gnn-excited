#!/usr/bin/env python3
"""N5b report (TASK-392, KNOW-402): the converged raw ViSNet and the matched GW / TD-PBE0 sources, QM8 CC2.

Development half only. Arms (runs of build_wave_n_visnet.py and build_visnet_controls.py):
  raw, tddft, gw   the N5 arms
  raw_long         the raw control trained 8x longer (k = 400, 1,600)
  raw_best         per k, the raw run with the lower mean error
  gw17, pbe17      encoders trained on the same 17,234 molecules with GW or with TD-PBE0/def2-TZVP labels

Every difference is given per draw, with a 95% interval that resamples the draws and the molecules together
(KNOW-400: intervals over molecules alone are too narrow). The rules in `verdicts` were written in TASK-392
before any of these runs started.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fewshot_qm8_report import labels_to_match
from visnet_supervision_report import read_errors

FILES = {"raw": "raw", "raw_long": "rawlong", "tddft": "tddft", "gw": "gw", "gw17": "gw17", "pbe17": "pbe17"}
PRETRAINED = ("tddft", "gw", "gw17", "pbe17")
SOURCES = ("gw", "pbe")
CONVERGED_EV = 0.005      # held-back error at 3/4 of the epochs against the best epoch


def joint_interval(diff: np.ndarray, n_boot: int = 4000, seed: int = 0) -> list[float]:
    """95% interval of the mean of `diff` (draws x molecules), resampling draws and molecules with replacement."""
    rng = np.random.default_rng(seed)
    draws, n = diff.shape
    means = np.empty(n_boot)
    for b in range(n_boot):
        rows = diff[rng.integers(0, draws, draws)].mean(axis=0)
        means[b] = rows[rng.integers(0, n, n)].mean()
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def difference(a: np.ndarray, b: np.ndarray) -> dict:
    """a minus b, both draws x molecules x states."""
    diff = (a - b).mean(axis=2)
    return {"eV": float(diff.mean()), "relative": float(a.mean() / b.mean() - 1), "per_draw_eV": diff.mean(axis=1).tolist(),
            "ci95_draws_and_molecules": joint_interval(diff)}


def convergence(metrics: list[dict]) -> dict:
    """Held-back energy error at three quarters of the epochs, at the best epoch and at the last one."""
    curve = [float(r["val_energy_eV_mae"]) for r in metrics]
    late = min(curve[: max(1, (3 * len(curve)) // 4)])
    return {"best_epoch": int(np.argmin(curve)) + 1, "epochs": len(curve), "best_eV": min(curve), "last_eV": curve[-1],
            "best_by_three_quarters_eV": late, "converged": bool(late - min(curve) <= CONVERGED_EV)}


def verdicts(rows: dict[str, dict]) -> dict:
    """The N5b predictions and reading rules of TASK-392. `rows` maps k to {"differences": ...}."""
    def diff(k: str, a: str, b: str) -> dict:
        return rows[k]["differences"][f"{a}_minus_{b}"]

    def below(k: str, a: str, b: str) -> bool:
        return diff(k, a, b)["ci95_draws_and_molecules"][1] < 0

    signs = [d for k in rows for d in diff(k, "pbe17", "gw17")["per_draw_eV"]]
    wins = sum(d < 0 for d in signs)
    if wins >= 10:
        reading = "td_pbe0_start_better_as_on_uma"
    elif wins <= 2:
        reading = "gw_start_better_unlike_uma"
    else:
        reading = "no_detectable_difference"
    return {"L1_long_cuts_raw_by_10pct_at_400_and_25pct_at_1600": bool(
                diff("400", "raw_long", "raw")["relative"] <= -0.10 and diff("1600", "raw_long", "raw")["relative"] <= -0.25),
            "L2_tddft_and_gw_beat_best_raw": {k: bool(below(k, "tddft", "raw_best") and below(k, "gw", "raw_best")) for k in rows},
            "S1_pbe17_not_worse_than_gw17_at_25_and_100": bool(all(diff(k, "pbe17", "gw17")["eV"] <= 0 for k in ("25", "100"))),
            "S2_both_17k_sources_beat_best_raw": {k: bool(below(k, "gw17", "raw_best") and below(k, "pbe17", "raw_best")) for k in rows},
            "S3_gw17_worse_than_gw_from_100": bool(all(diff(k, "gw17", "gw")["eV"] > 0 for k in rows if int(k) >= 100)),
            "pbe17_better_pairs": f"{wins} of {len(signs)}", "supervision_reading": reading}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qm8-labels", default="data/processed/qm8_multifid/labels.csv")
    parser.add_argument("--folds", default="data/processed/qm8_fewshot/folds.json")
    parser.add_argument("--run-dir", default="runs/wave_n/visnet")
    parser.add_argument("--report", default="runs/wave_n/visnet_controls_report.json")
    args = parser.parse_args()
    folds, run_dir = json.loads(Path(args.folds).read_text(encoding="utf-8")), Path(args.run_dir)
    held, ks, draws = list(folds["dev"]), [int(k) for k in folds["ks"]], len(folds["shots"])
    report: dict = {"task": "TASK-392", "half": "dev", "molecules": len(held), "k": {}, "missing": [], "convergence": {}, "sources": {}}

    curve: dict[int, float] = {}
    for k in ks:
        errors = {}
        for arm, stem in FILES.items():
            found = []
            for d in range(draws):
                name = f"visnet_{stem}_d{d}_k{k}"
                err = read_errors(run_dir / f"{name}.dev_predictions.csv", held)
                if err is not None:
                    found.append(err)
                elif arm != "raw_long" or k >= 400:
                    report["missing"].append(name)
                if arm == "raw_long" and err is not None:
                    with open(run_dir / f"{name}.metrics.csv", newline="", encoding="utf-8") as stream:
                        report["convergence"][name] = convergence(list(csv.DictReader(stream)))
            if len(found) == draws:
                errors[arm] = np.stack(found)
        if "raw" not in errors:
            continue
        best = min((a for a in ("raw", "raw_long") if a in errors), key=lambda a: errors[a].mean())
        errors["raw_best"] = errors[best]
        curve[k] = float(errors["raw_best"].mean())
        rows: dict = {a: {"E1_mae_eV": float(e[..., 0].mean()), "E2_mae_eV": float(e[..., 1].mean()), "E_agg_eV": float(e.mean()),
                          "E_agg_per_draw_eV": e.mean(axis=(1, 2)).tolist()} for a, e in errors.items()}
        rows["raw_best"]["run"] = best
        pairs = [(a, "raw_best") for a in PRETRAINED] + [("raw_long", "raw"), ("gw", "tddft"), ("pbe17", "gw17"), ("gw17", "gw"),
                                                         ("pbe17", "gw")]
        rows["differences"] = {f"{a}_minus_{b}": difference(errors[a], errors[b]) for a, b in pairs if a in errors and b in errors}
        report["k"][str(k)] = rows

    with open(args.qm8_labels, newline="", encoding="utf-8") as stream:
        labels = {r["molecule_key"]: r for r in csv.DictReader(stream) if r["role"] == "dev"}
    for source in SOURCES:                    # zero-shot: each source on its own labels and against CC2
        path = run_dir / f"visnet_src17_{source}.dev_predictions.csv"
        own = read_errors(path, held)
        if own is None:
            report["missing"].append(path.name)
            continue
        with open(path, newline="", encoding="utf-8") as stream:
            pred = {r["molecule_key"]: sorted((float(r["prediction_S1_eV"]), float(r["prediction_S2_eV"]))) for r in csv.DictReader(stream)}
        cc2 = np.array([sorted((float(labels[k]["E1_cc2_eV"]), float(labels[k]["E2_cc2_eV"]))) for k in held])
        report["sources"][source] = {"own_labels_E_agg_eV": float(own.mean()),
                                     "cc2_zero_shot_E_agg_eV": float(np.abs(np.array([pred[k] for k in held]) - cc2).mean())}
    if not report["missing"]:
        report["labels_best_raw_needs"] = {a: {k: labels_to_match(list(curve.items()), rows[a]["E_agg_eV"]) for k, rows in report["k"].items()}
                                           for a in PRETRAINED}
        report["predictions"] = verdicts(report["k"])
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for k, rows in report["k"].items():
        print(f"k={k}: " + "  ".join(f"{a} {rows[a]['E_agg_eV']:.4f}" for a in (*FILES, "raw_best") if a in rows))
        for name, d in rows["differences"].items():
            low, high = d["ci95_draws_and_molecules"]
            print(f"   {name}: {d['eV']:+.4f} [{low:+.4f}, {high:+.4f}]  draws " + " ".join(f"{x:+.4f}" for x in d["per_draw_eV"]))
    print(json.dumps({k: report.get(k) for k in ("sources", "convergence", "labels_best_raw_needs", "predictions", "missing")}, indent=1))


if __name__ == "__main__":
    main()
