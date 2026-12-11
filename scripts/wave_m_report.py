#!/usr/bin/env python3
"""Wave M report (TASK-388): applies the written predictions and gates to the six pilot runs.

Reads only QM9GWBSE validation predictions (the runs leave the test split unread). Energies are sorted
within each spin before scoring, as everywhere in the project. A difference between two models is the mean
over molecules of the per-molecule mean absolute error difference, with a 95% interval from identity
clusters (duplicate identities move together).

  M1  loss fix: is the triplet bias gone (P1), and what did the retrain change (P2-P5)?
  M2  absolute-error final phase against the train-longer control
  M3  directional readout against the width control
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

S = [f"S{i}_eV" for i in range(1, 6)]
T = [f"T{i}_eV" for i in range(1, 6)]
BIAS_LIMIT = 0.006        # eV: P1, mean signed error of every T_n
SIBLING_LIMIT = 0.003     # eV: P1, joint S1 signed error against the singlet-only sibling
GO_RATIO = 0.985          # M2 and M3: the arm must reach this share of its control's S-agg
ABLATION_RATIO = 0.995    # M2: between the two ratios the result is an ablation only


def read_predictions(path: str | Path, columns: list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]] | None:
    """molecule_key -> (target, prediction) over `columns`, or None when the file does not exist."""
    path = Path(path)
    if not path.is_file():
        return None
    out = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            out[row["molecule_key"]] = (np.array([float(row[f"target_{c}"]) for c in columns]),
                                        np.array([float(row[f"prediction_{c}"]) for c in columns]))
    return out


def stack(table: dict, keys: list[str]) -> tuple[np.ndarray, np.ndarray]:
    return np.array([table[k][0] for k in keys]), np.sort(np.array([table[k][1] for k in keys]), axis=1)


def clusters(keys: list[str], identity: dict[str, str]) -> np.ndarray:
    index: dict[str, int] = {}
    return np.array([index.setdefault(identity.get(k, k), len(index)) for k in keys])


def paired(err_a: np.ndarray, err_b: np.ndarray, cluster: np.ndarray) -> dict:
    """Mean of (a - b) over molecules, per-molecule errors averaged over states; negative = a is better."""
    diff = (err_a - err_b).mean(axis=1)
    sums = np.bincount(cluster, weights=diff - diff.mean())
    half = 1.96 * float(np.linalg.norm(sums)) / len(diff)
    mean = float(diff.mean())
    return {"difference_eV": mean, "ci95_eV": [mean - half, mean + half], "excludes_zero": bool(abs(mean) > half),
            "ratio": float(err_a.mean() / err_b.mean())}


def scores(target: np.ndarray, pred: np.ndarray) -> dict:
    err = np.abs(pred - target)
    return {"agg_eV": float(err.mean()), "per_state_eV": err.mean(axis=0).tolist(),
            "signed_per_state_eV": (pred - target).mean(axis=0).tolist()}


def terciles(gap: np.ndarray, signed: np.ndarray) -> list[dict]:
    edges = np.quantile(gap, [0, 1 / 3, 2 / 3, 1])
    return [{"mean_gap_eV": float(gap[(gap >= lo) & (gap <= hi)].mean()), "signed_eV": float(signed[(gap >= lo) & (gap <= hi)].mean())}
            for lo, hi in zip(edges[:-1], edges[1:])]


def m1_arm(arm: dict, base: dict, sibling: dict, keys: list[str], cluster: np.ndarray) -> dict:
    """arm / base: joint-model tables over S+T; sibling: the singlet-only model's table over S."""
    (y, s), (_, s0), (_, sib) = stack({k: (v[0][:5], v[1][:5]) for k, v in arm.items()}, keys), \
        stack({k: (v[0][:5], v[1][:5]) for k, v in base.items()}, keys), stack(sibling, keys)
    (yt, t), (_, t0) = stack({k: (v[0][5:], v[1][5:]) for k, v in arm.items()}, keys), \
        stack({k: (v[0][5:], v[1][5:]) for k, v in base.items()}, keys)
    gap_true = y[:, 0] - yt[:, 0]
    st = np.abs((s[:, 0] - t[:, 0]) - gap_true)[:, None]
    st0 = np.abs((s0[:, 0] - t0[:, 0]) - gap_true)[:, None]
    singlet, triplet, base_s, base_t, sib_s = scores(y, s), scores(yt, t), scores(y, s0), scores(yt, t0), scores(y, sib)
    t_change = paired(np.abs(t - yt), np.abs(t0 - yt), cluster)
    s_change = paired(np.abs(s - y), np.abs(s0 - y), cluster)
    st_change = paired(st, st0, cluster)
    p1 = bool(max(triplet["signed_per_state_eV"]) < BIAS_LIMIT
              and abs(singlet["signed_per_state_eV"][0] - sib_s["signed_per_state_eV"][0]) < SIBLING_LIMIT)
    return {
        "singlets": singlet, "triplets": triplet, "baseline_singlets": base_s, "baseline_triplets": base_t,
        "sibling_singlets": sib_s, "s1_t1_gap_mae_eV": float(st.mean()), "baseline_s1_t1_gap_mae_eV": float(st0.mean()),
        "s1_t1_gap_signed_eV": float(((s[:, 0] - t[:, 0]) - gap_true).mean()),
        "triplet_vs_baseline": t_change, "singlet_vs_baseline": s_change, "s1_t1_gap_vs_baseline": st_change,
        "singlet_penalty_vs_sibling": float(singlet["agg_eV"] / sib_s["agg_eV"] - 1),
        "s1_signed_by_gap_tercile": {"arm": terciles(gap_true, s[:, 0] - y[:, 0]), "baseline": terciles(gap_true, s0[:, 0] - y[:, 0]),
                                     "sibling": terciles(gap_true, sib[:, 0] - y[:, 0])},
        "t1_signed_by_gap_tercile": {"arm": terciles(gap_true, t[:, 0] - yt[:, 0]), "baseline": terciles(gap_true, t0[:, 0] - yt[:, 0])},
        "predictions": {
            "P1_bias_gone": p1,
            "P2_t_agg_at_least_1.5pct_lower": bool(t_change["ratio"] <= 0.985),
            "P3_s1_t1_gap_mae_at_least_10pct_lower": bool(st_change["ratio"] <= 0.90),
            "P4_singlets_improve_under_1.5pct_and_penalty_above_2.5pct": bool(
                s_change["ratio"] > 0.985 and singlet["agg_eV"] / sib_s["agg_eV"] - 1 > 0.025),
        },
    }


def m1_gate(arms: dict[str, dict]) -> dict:
    """The TASK-388 rule: P1 true -> the spin-scoped loss is adopted; pick the arm by val T-agg, then gap MAE."""
    passing = {name: row for name, row in arms.items() if row["predictions"]["P1_bias_gone"]}
    if not arms:
        return {"decision": "no_m1_run_finished"}
    if not passing:
        return {"decision": "stop_joint_training_and_investigate"}
    chosen = min(passing, key=lambda name: (round(passing[name]["triplets"]["agg_eV"], 5), passing[name]["s1_t1_gap_mae_eV"]))
    out = {"decision": "adopt_spin_scoped_loss", "chosen_arm": chosen, "arms_with_bias_gone": sorted(passing)}
    if {"m1a_ospin", "m1b_ogspin"} <= set(arms):
        out["P5_m1a_has_lower_s1_t1_gap_mae"] = bool(arms["m1a_ospin"]["s1_t1_gap_mae_eV"] < arms["m1b_ogspin"]["s1_t1_gap_mae_eV"])
    return out


def compare_singlets(arm: dict, control: dict, keys: list[str], cluster: np.ndarray) -> dict:
    (y, a), (_, c) = stack(arm, keys), stack(control, keys)
    return {"arm": scores(y, a), "control": scores(y, c), "arm_vs_control": paired(np.abs(a - y), np.abs(c - y), cluster)}


def m2_gate(row: dict) -> str:
    change = row["arm_vs_control"]
    if change["ratio"] <= GO_RATIO and change["excludes_zero"]:
        return "go_train_from_scratch_with_huber"
    return "ablation_only" if change["ratio"] <= ABLATION_RATIO else "close"


def m3_gate(row: dict) -> str:
    change = row["arm_vs_control"]
    upper_roots = all(a < c for a, c in zip(row["arm"]["per_state_eV"][2:], row["control"]["per_state_eV"][2:]))
    return "go_two_more_seeds" if change["ratio"] <= GO_RATIO and change["excludes_zero"] and upper_roots else "close_readout_form"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", default="runs/wave_m")
    parser.add_argument("--splits", default="data/processed/qm9gwbse/splits.csv")
    parser.add_argument("--report", default="runs/wave_m_report.json")
    args = parser.parse_args()
    with open(args.splits, newline="", encoding="utf-8") as stream:
        identity = {row["molecule_key"]: row["identity_key"] for row in csv.DictReader(stream) if row["random_split"] == "val"}

    def arm(name: str, columns: list[str]):
        return read_predictions(f"{args.run_dir}/{name}_s17.val_predictions.csv", columns)

    def old(name: str, seed: int, columns: list[str]):
        return read_predictions(f"runs/uma_qm9gwbse_{name}_s{seed}.val_predictions.csv", columns)

    report: dict = {"task": "TASK-388", "split": "val", "missing": []}
    st_base, sibling = old("richind_st", 17, S + T), old("richind", 17, S)
    m1 = {}
    for name in ("m1a_ospin", "m1b_ogspin"):
        table = arm(name, S + T)
        if table is None or st_base is None or sibling is None:
            report["missing"].append(name)
            continue
        keys = sorted(set(table) & set(st_base) & set(sibling))
        m1[name] = {"molecules": len(keys), **m1_arm(table, st_base, sibling, keys, clusters(keys, identity))}
    report["M1"] = {"arms": m1, "gate": m1_gate(m1)}

    start, control, huber = old("richind_he_heads", 17, S), arm("m2c_mse", S), arm("m2h_huber", S)
    report["M2"] = {}
    if control is None or huber is None or start is None:
        report["missing"] += [n for n, t in (("m2c_mse", control), ("m2h_huber", huber)) if t is None]
    else:
        keys = sorted(set(control) & set(huber) & set(start))
        cluster = clusters(keys, identity)
        row = compare_singlets(huber, control, keys, cluster)
        against_start = compare_singlets(control, start, keys, cluster)
        report["M2"] = {"molecules": len(keys), "huber_vs_control": row, "control_vs_start": against_start,
                        "huber_vs_start": compare_singlets(huber, start, keys, cluster)["arm_vs_control"],
                        "prediction_control_within_0.5pct_of_start": bool(abs(against_start["arm_vs_control"]["ratio"] - 1) <= 0.005),
                        "prediction_huber_1_to_3pct_below_control": bool(0.97 <= row["arm_vs_control"]["ratio"] <= 0.99),
                        "gate": m2_gate(row)}
        summary = Path(f"{args.run_dir}/m2h_huber_s17.summary.json")
        if summary.is_file():
            report["M2"]["calibration"] = json.loads(summary.read_text(encoding="utf-8")).get("huber_calibration")

    contract, wide = arm("m3d_contract", S), arm("m3w_wide", S)
    seeds = [old("richind", seed, S) for seed in (17, 18, 19)]
    report["M3"] = {}
    if contract is None or wide is None:
        report["missing"] += [n for n, t in (("m3d_contract", contract), ("m3w_wide", wide)) if t is None]
    else:
        keys = sorted(set(contract) & set(wide))
        row = compare_singlets(contract, wide, keys, clusters(keys, identity))
        report["M3"] = {"molecules": len(keys), "contract_vs_wide": row, "gate": m3_gate(row)}
        if all(seed is not None for seed in seeds):
            baseline = float(np.mean([scores(*stack(seed, keys))["agg_eV"] for seed in seeds]))
            report["M3"].update({
                "baseline_single_model_mean_eV": baseline,
                "prediction_wide_within_0.5pct_of_baseline": bool(abs(row["control"]["agg_eV"] / baseline - 1) <= 0.005),
                "prediction_contract_at_least_1.5pct_below_wide": bool(row["arm_vs_control"]["ratio"] <= GO_RATIO)})
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
