#!/usr/bin/env python3
"""Crowded-states check on the QM9GWBSE test set (TASK-373 L1): does the production error rise when a state
sits close to a neighbouring state? It is the gate for a coupled (per-atom, singlet-triplet) readout (TASK-277).

For every test molecule and state n, the gap is the label distance to the nearest labelled neighbour among the
five states of the same spin (S5 and T5 only have a lower neighbour). The report gives, for singlets and triplets:

  bins                  MAE and state-adjusted error (|error| / that state's MAE) per gap bin
  raw_headroom          share of the aggregate MAE removed if every state had the adjusted error of the widest bin
  within_molecule       the same contrast with a molecule fixed effect (cluster bootstrap over molecules)
  pair_split            adjacent pairs by label gap: error of the pair mean against error of the pair splitting

and, across spins, the rate of predicted S_n < T_n against the label rate and the error of S1 - T1.
`decision` applies the rule written in TASK-373 before the run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from head_to_head_report import ENERGY, family_predictions, guarded_blend, load_production, read_csv_columns

TRIPLET = [f"T{i}_eV" for i in range(1, 6)]
EDGES = (0.0, 0.02, 0.05, 0.1, 0.2, 0.4, np.inf)
CROWDED_BELOW = 0.1  # eV: the bins under this are "crowded" in the rule
GO_HEADROOM, CLOSE_HEADROOM = 0.10, 0.05


def bin_label(i: int, edges=EDGES) -> str:
    return f"{edges[i]:g}+" if np.isinf(edges[i + 1]) else f"{edges[i]:g}-{edges[i + 1]:g}"


def neighbour_gap(target: np.ndarray) -> np.ndarray:
    """Per molecule and state, the distance to the nearest labelled neighbour (rows sorted ascending)."""
    diff = np.diff(target, axis=1)
    lower = np.concatenate([np.full((len(target), 1), np.inf), diff], axis=1)
    upper = np.concatenate([diff, np.full((len(target), 1), np.inf)], axis=1)
    return np.minimum(lower, upper)


def gap_bins(gap: np.ndarray, edges=EDGES) -> np.ndarray:
    return np.clip(np.searchsorted(edges, gap, side="right") - 1, 0, len(edges) - 2)


def within_molecule(adjusted: np.ndarray, bins: np.ndarray, n_bins: int, n_boot: int = 1000, seed: int = 0) -> dict:
    """Excess adjusted error of each bin over the widest bin, with a molecule fixed effect.

    OLS of the molecule-demeaned adjusted error on molecule-demeaned bin dummies (widest bin left out). The
    interval resamples molecules. A bin no molecule mixes with another bin has no within-molecule contrast.
    """
    dummies = np.stack([(bins == b) for b in range(n_bins - 1)], axis=2).astype(float)  # molecules x states x bins
    x = dummies - dummies.mean(axis=1, keepdims=True)
    y = adjusted - adjusted.mean(axis=1, keepdims=True)
    xtx = np.einsum("msb,msc->mbc", x, x)
    xty = np.einsum("msb,ms->mb", x, y)

    def solve(index):
        a, b = xtx[index].sum(axis=0), xty[index].sum(axis=0)
        return np.linalg.lstsq(a, b, rcond=None)[0]

    point = solve(np.arange(len(adjusted)))
    rng = np.random.default_rng(seed)
    boot = np.array([solve(rng.integers(0, len(adjusted), len(adjusted))) for _ in range(n_boot)])
    low, high = np.percentile(boot, [2.5, 97.5], axis=0)
    return {"excess": point, "low": low, "high": high, "boot": boot}


def spin_report(pred: np.ndarray, target: np.ndarray, n_boot: int = 1000) -> dict:
    err = np.abs(pred - target)
    state_mae = err.mean(axis=0)
    adjusted = err / state_mae
    gap = neighbour_gap(target)
    bins = gap_bins(gap)
    n_bins = len(EDGES) - 1
    share = np.array([(bins == b).mean() for b in range(n_bins)])
    adj_by_bin = np.array([adjusted[bins == b].mean() if (bins == b).any() else np.nan for b in range(n_bins)])
    reference = adj_by_bin[-1]
    raw_headroom = float(np.nansum(share * (adj_by_bin - reference)) / adjusted.mean())
    plain_by_bin = np.array([err[bins == b].mean() if (bins == b).any() else np.nan for b in range(n_bins)])
    plain_headroom = float(np.nansum(share * (plain_by_bin - plain_by_bin[-1])) / err.mean())  # not in the rule
    fixed = within_molecule(adjusted, bins, n_bins, n_boot)
    crowded = [b for b in range(n_bins - 1) if EDGES[b + 1] <= CROWDED_BELOW]
    weights = share[crowded] / share[crowded].sum() if share[crowded].sum() > 0 else np.zeros(len(crowded))
    crowded_boot = fixed["boot"][:, crowded] @ weights
    within_headroom = float((share[:-1] * fixed["excess"]).sum() / adjusted.mean())
    within_headroom_boot = (fixed["boot"] * share[:-1]).sum(axis=1) / adjusted.mean()

    rows = []
    for b in range(n_bins):
        mask = bins == b
        row = {"gap_eV": bin_label(b), "share_of_states": float(share[b]), "n_states": int(mask.sum()),
               "mae_eV": float(err[mask].mean()) if mask.any() else None,
               "adjusted_error": float(adj_by_bin[b]) if mask.any() else None,
               "per_state_n": [int(mask[:, s].sum()) for s in range(pred.shape[1])],
               "per_state_mae_eV": [float(err[:, s][mask[:, s]].mean()) if mask[:, s].any() else None for s in range(pred.shape[1])]}
        if b < n_bins - 1:
            row["within_molecule_excess"] = float(fixed["excess"][b])
            row["within_molecule_ci95"] = [float(fixed["low"][b]), float(fixed["high"][b])]
        rows.append(row)

    pair_gap = np.diff(target, axis=1)
    mean_err = np.abs((pred[:, 1:] + pred[:, :-1]) - (target[:, 1:] + target[:, :-1])) / 2
    split_err = np.abs(np.diff(pred, axis=1) - pair_gap) / 2
    split_signed = (np.diff(pred, axis=1) - pair_gap)
    pair_bins = gap_bins(pair_gap)
    pairs = [{"gap_eV": bin_label(b), "n_pairs": int((pair_bins == b).sum()),
              "pair_mean_mae_eV": float(mean_err[pair_bins == b].mean()),
              "pair_split_mae_eV": float(split_err[pair_bins == b].mean()),
              "predicted_gap_minus_label_gap_eV": float(split_signed[pair_bins == b].mean())}
             for b in range(n_bins) if (pair_bins == b).any()]
    return {"molecules": int(len(pred)), "agg_mae_eV": float(err.mean()), "per_state_mae_eV": state_mae.round(5).tolist(),
            "bins": rows, "raw_headroom": raw_headroom, "raw_headroom_no_state_adjustment": plain_headroom,
            "within_molecule_headroom": within_headroom,
            "within_molecule_headroom_ci95": [float(v) for v in np.percentile(within_headroom_boot, [2.5, 97.5])],
            "crowded_within_molecule_excess": float(fixed["excess"][crowded] @ weights),
            "crowded_within_molecule_ci95": [float(v) for v in np.percentile(crowded_boot, [2.5, 97.5])],
            "share_of_states_crowded": float(share[crowded].sum()),
            "pair_split": pairs}


def decide(singlets: dict) -> dict:
    """The TASK-373 rule, on the singlet blend."""
    headroom, ci = singlets["raw_headroom"], singlets["crowded_within_molecule_ci95"]
    if headroom >= GO_HEADROOM and ci[0] > 0:
        verdict = "go_frozen_feature_readout_experiment"
    elif headroom < CLOSE_HEADROOM:
        verdict = "close_coupled_readout_as_accuracy_lever"
    else:
        verdict = "between_lean_close"
    return {"raw_headroom": headroom, "crowded_within_molecule_ci95": ci, "go_at": GO_HEADROOM, "close_below": CLOSE_HEADROOM,
            "decision": verdict}


def blend(production: str, part: str, columns: list[str]) -> tuple[list[str], np.ndarray, np.ndarray, dict]:
    families = load_production(production, part)
    preds = [family_predictions(f, "test", [f"prediction_{c}" for c in columns]) for f in families]
    targets = read_csv_columns(families[0]["test"].format(seed=families[0]["seeds"][0]), [f"target_{c}" for c in columns])
    keys = sorted(set(targets).intersection(*(set(d) for group in preds for d in group)))
    pred, _ = guarded_blend(preds, [float(f["weight"]) for f in families], keys)
    target = np.array([targets[k] for k in keys])
    rows = np.isfinite(pred).all(axis=1) & np.isfinite(target).all(axis=1)
    single = {f["family"]: np.sort(np.array([g[0][k] for k in keys]), axis=1)[rows] for f, g in zip(families, preds)}
    return [k for k, r in zip(keys, rows) if r], pred[rows], np.sort(target[rows], axis=1), single


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--production", default="configs/production.yaml")
    parser.add_argument("--single-family", default="he_heads", help="family whose first seed is reported as a single model")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--report", default="runs/crowded_states_report.json")
    args = parser.parse_args()

    s_keys, s_pred, s_target, s_single = blend(args.production, "singlets", ENERGY)
    t_keys, t_pred, t_target, _ = blend(args.production, "triplets", TRIPLET)
    report = {"production": args.production, "gap_bins_eV": [bin_label(b) for b in range(len(EDGES) - 1)],
              "singlets": spin_report(s_pred, s_target, args.n_boot),
              "triplets": spin_report(t_pred, t_target, args.n_boot)}
    if args.single_family in s_single:
        report["singlets_single_model"] = {"family": args.single_family,
                                           **spin_report(s_single[args.single_family], s_target, args.n_boot)}

    t_index = {k: i for i, k in enumerate(t_keys)}
    both = [k for k in s_keys if k in t_index]
    si = np.array([i for i, k in enumerate(s_keys) if k in t_index])
    ti = np.array([t_index[k] for k in both])
    sp, st, tp, tt = s_pred[si], s_target[si], t_pred[ti], t_target[ti]
    gap_err = (sp[:, 0] - tp[:, 0]) - (st[:, 0] - tt[:, 0])
    report["singlet_triplet"] = {
        "molecules": len(both),
        "label_any_Sn_below_Tn": float((st < tt).any(axis=1).mean()),
        "predicted_any_Sn_below_Tn": float((sp < tp).any(axis=1).mean()),
        "predicted_Sn_below_Tn_per_state": (sp < tp).mean(axis=0).round(6).tolist(),
        "predicted_violation_depth_eV": float((tp - sp)[sp < tp].mean()) if (sp < tp).any() else 0.0,
        "S1_minus_T1_mae_eV": float(np.abs(gap_err).mean()), "S1_minus_T1_signed_eV": float(gap_err.mean()),
        "S1_mae_eV": float(np.abs(sp[:, 0] - st[:, 0]).mean()), "T1_mae_eV": float(np.abs(tp[:, 0] - tt[:, 0]).mean())}
    report["decision"] = decide(report["singlets"])

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name in ("singlets", "singlets_single_model", "triplets"):
        if name not in report:
            continue
        part = report[name]
        print(f"{name}: {part['molecules']} molecules, agg {part['agg_mae_eV']:.5f} eV; crowded states "
              f"{part['share_of_states_crowded']:.3f}; raw headroom {part['raw_headroom']:+.3f}; within-molecule headroom "
              f"{part['within_molecule_headroom']:+.3f} {[round(v, 3) for v in part['within_molecule_headroom_ci95']]}")
        for row in part["bins"]:
            excess = (f"  within {row['within_molecule_excess']:+.3f} [{row['within_molecule_ci95'][0]:+.3f}, "
                      f"{row['within_molecule_ci95'][1]:+.3f}]") if "within_molecule_excess" in row else ""
            print(f"  gap {row['gap_eV']:>9s}  share {row['share_of_states']:.3f}  MAE {row['mae_eV']:.4f}  "
                  f"adjusted {row['adjusted_error']:.3f}{excess}")
        for row in part["pair_split"]:
            print(f"  pair {row['gap_eV']:>9s}  n {row['n_pairs']:6d}  mean {row['pair_mean_mae_eV']:.4f}  split "
                  f"{row['pair_split_mae_eV']:.4f}  gap bias {row['predicted_gap_minus_label_gap_eV']:+.4f}")
    print("singlet-triplet: " + json.dumps(report["singlet_triplet"]))
    print("DECISION " + json.dumps(report["decision"]))


if __name__ == "__main__":
    main()
