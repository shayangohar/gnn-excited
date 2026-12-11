#!/usr/bin/env python3
"""Where the BenchmarkSet1500 error sits: a dev-split breakdown of the wave K predictions (TASK-373 L2).

Descriptive and exploratory. It reads the dev molecules only (376): the lock's metadata, the reference table
rows of the dev molecules (SC-NEVPT2 and SA-CASSCF energies, NEVPT2 oscillator strengths), the zero-shot
prediction of the GW-trained model (pool_k0.csv, S1-S5) and the k-shot fine-tunes of wave K (pool_gw_*, pool_raw_*).
The test split is not read.

  strata        S1 and S2 error by heavy-atom count, element class, reference S1 energy, reference brightness,
                reference S2-S1 gap and the size of the SA-CASSCF -> NEVPT2 correction
  best_match    zero-shot only: reference S1 and S2 against the closest predicted states among S1-S5, the index
                of the matched state, and whether the matched state also agrees better in brightness
  residuals     slope of prediction against reference, the error tail, and how far the residuals of the
                GW-init and raw fine-tunes agree molecule by molecule
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from benchmark_lock import assignment_bound, spearman
from head_to_head_report import read_csv_columns

ENERGY5 = [f"prediction_S{i}_eV" for i in range(1, 6)]
LOGF5 = [f"prediction_log1p_S{i}_f" for i in range(1, 6)]
CHNOF = {"C", "H", "N", "O", "F"}


def quantile_groups(values: np.ndarray, parts: int = 4, fmt: str = "{:.2f}") -> dict[str, np.ndarray]:
    """Masks of `parts` quantile groups, labelled by their value range."""
    edges = np.quantile(values, np.linspace(0, 1, parts + 1))
    groups = {}
    for i in range(parts):
        last = i == parts - 1
        mask = (values >= edges[i]) & ((values <= edges[i + 1]) if last else (values < edges[i + 1]))
        if mask.any():
            groups[f"{fmt.format(values[mask].min())} to {fmt.format(values[mask].max())}"] = mask
    return groups


def cut_groups(values: np.ndarray, edges: list[float], fmt: str = "{:g}") -> dict[str, np.ndarray]:
    bounds = [-np.inf, *edges, np.inf]
    groups = {}
    for low, high in zip(bounds[:-1], bounds[1:]):
        label = f"< {fmt.format(high)}" if np.isinf(low) else f">= {fmt.format(low)}" if np.isinf(high) else f"{fmt.format(low)} to {fmt.format(high)}"
        mask = (values >= low) & (values < high)
        if mask.any():
            groups[label] = mask
    return groups


def stratum_row(mask: np.ndarray, errors: dict[str, np.ndarray]) -> dict:
    """Mean |error| and signed error of S1 and S2 for each prediction (molecules x 2 signed errors) in a group."""
    row = {"n": int(mask.sum())}
    for name, err in errors.items():
        e = err[mask]
        row[name] = {"S1_mae_eV": float(np.abs(e[:, 0]).mean()), "S1_signed_eV": float(e[:, 0].mean()),
                     "S2_mae_eV": float(np.abs(e[:, 1]).mean()), "S2_signed_eV": float(e[:, 1].mean())}
    return row


def best_match(pred5: np.ndarray, reference: np.ndarray) -> dict:
    """Reference S1, S2 against the closest predicted states. pred5 sorted ascending, reference molecules x 2."""
    d1 = np.abs(pred5 - reference[:, :1])
    d2 = np.abs(pred5 - reference[:, 1:2])
    n1, n2 = d1.argmin(axis=1), d2.argmin(axis=1)
    paired = np.array([assignment_bound(list(p), list(r)) for p, r in zip(pred5, reference)])
    return {"S1_to_S1_mae_eV": float(d1[:, 0].mean()), "S1_best_match_mae_eV": float(d1.min(axis=1).mean()),
            "S1_matched_state_counts": np.bincount(n1, minlength=5).tolist(),
            "S2_to_S2_mae_eV": float(d2[:, 1].mean()), "S2_best_match_mae_eV": float(d2.min(axis=1).mean()),
            "S2_matched_state_counts": np.bincount(n2, minlength=5).tolist(),
            "E_agg_sorted_eV": float((d1[:, 0] + d2[:, 1]).mean() / 2), "E_agg_best_assignment_eV": float(paired.mean()),
            "_n1": n1, "_n2": n2}


def slope(pred: np.ndarray, reference: np.ndarray) -> float:
    return float(np.polyfit(reference, pred, 1)[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--lock", default="configs/benchmarks/bs1500.lock.json")
    parser.add_argument("--raw", default="data/raw/benchmarks")
    parser.add_argument("--labels", default="data/processed/bs1500_fewshot/labels.csv")
    parser.add_argument("--run-dir", default="runs/fewshot_bs1500")
    parser.add_argument("--k", type=int, default=400)
    parser.add_argument("--report", default="runs/bs1500_breakdown.json")
    args = parser.parse_args()

    lock = json.loads(Path(args.lock).read_text(encoding="utf-8"))
    meta = {m["id"]: m for m in lock["molecules"]}
    with open(args.labels, newline="", encoding="utf-8") as stream:
        labels = {r["molecule_key"]: r for r in csv.DictReader(stream)}
    if any(r["split"] == "test" for r in labels.values()):
        raise SystemExit("the labels file holds test-split molecules; this breakdown is dev only")
    keys = sorted(k for k, r in labels.items() if r["split"] == "dev")
    if any(meta[k]["split"] != "dev" for k in keys):
        raise SystemExit("a labels-file dev molecule is not a dev molecule of the lock")
    wanted = set(keys)
    table = {}
    with open(Path(args.raw) / lock["source"]["raw_dir"] / lock["source"]["table"], newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["ID"].strip() in wanted:  # only dev rows are kept
                table[row["ID"].strip()] = row

    def column(name: str) -> np.ndarray:
        return np.array([float(table[k][name]) for k in keys])

    reference = np.stack([column("NEVPT2_E(S1)"), column("NEVPT2_E(S2)")], axis=1)
    listed = np.array([[float(labels[k]["S1_ref_eV"]), float(labels[k]["S2_ref_eV"])] for k in keys])
    if np.abs(reference - listed).max() > 1e-6:
        raise SystemExit("the reference table and the labels file disagree on a dev molecule")
    casscf = np.stack([column("SA_CASSCF_E(S1)"), column("SA_CASSCF_E(S2)")], axis=1)
    f_ref = np.stack([column("NEVPT2_f(S1)"), column("NEVPT2_f(S2)")], axis=1)
    heavy = np.array([meta[k]["heavy_atoms"] for k in keys], dtype=float)
    elements = [set(meta[k]["elements"]) for k in keys]

    run_dir = Path(args.run_dir)
    k0 = read_csv_columns(run_dir / "pool_k0.csv", ENERGY5 + LOGF5)
    raw5 = np.array([k0[k][:5] for k in keys])
    order = np.argsort(raw5, axis=1)
    pred5 = np.take_along_axis(raw5, order, axis=1)
    f5 = np.expm1(np.take_along_axis(np.array([k0[k][5:] for k in keys]), order, axis=1))

    def finetuned(prefix: str) -> np.ndarray | None:
        draws = []
        for d in range(len(lock["few_shot_draws"])):
            path = run_dir / f"{prefix}_d{d}_k{args.k}.csv"
            if path.exists():
                table_d = read_csv_columns(path, ENERGY5[:2])
                draws.append(np.sort(np.array([table_d[k] for k in keys]), axis=1))
        return np.stack(draws) if draws else None  # draws x molecules x 2

    gw, raw = finetuned("pool_gw"), finetuned("pool_raw")
    errors = {"zero_shot": pred5[:, :2] - reference}
    if gw is not None:
        errors[f"finetune_k{args.k}"] = gw.mean(axis=0) - reference  # the 3-draw mean prediction
    if raw is not None:
        errors[f"raw_finetune_k{args.k}"] = raw.mean(axis=0) - reference

    correction = np.abs(reference[:, 0] - casscf[:, 0])
    gap = reference[:, 1] - reference[:, 0]
    strata = {
        "heavy_atoms": quantile_groups(heavy, 4, "{:.0f}"),
        "element_class": {"C, H, N, O, F only": np.array([e <= CHNOF for e in elements]),
                          "beyond C, H, N, O, F": np.array([not e <= CHNOF for e in elements])},
        "contains_element": {el: np.array([el in e for e in elements]) for el in ("S", "Cl", "Br", "P", "Si", "B", "F", "N", "O")},
        "reference_S1_eV": quantile_groups(reference[:, 0], 4),
        "reference_f_S1": cut_groups(f_ref[:, 0], [0.01, 0.1]),
        "reference_S2_minus_S1_eV": cut_groups(gap, [0.0, 0.1, 0.3, 0.7]),
        "casscf_to_nevpt2_correction_S1_eV": quantile_groups(correction, 4),
    }
    report = {"benchmark": "bs1500", "lock_sha256": lock["sha256"], "half": "dev", "molecules": len(keys), "k": args.k,
              "overall": stratum_row(np.ones(len(keys), dtype=bool), errors),
              "per_draw_E_agg_eV": {name: [float(np.abs(d - reference).mean()) for d in arr]
                                    for name, arr in (("finetune", gw), ("raw_finetune", raw)) if arr is not None},
              "strata": {name: {label: stratum_row(mask, errors) for label, mask in groups.items() if mask.sum() >= 5}
                         for name, groups in strata.items()}}

    match = best_match(pred5, reference)
    n1, n2 = match.pop("_n1"), match.pop("_n2")
    rows = np.arange(len(keys))
    moved = n1 != 0
    f_gain = np.abs(f5[rows, n1] - f_ref[:, 0]) < np.abs(f5[:, 0] - f_ref[:, 0])
    match["S1_matched_elsewhere"] = int(moved.sum())
    match["S1_matched_elsewhere_brightness_closer"] = float(f_gain[moved].mean()) if moved.any() else None
    match["f_S1_spearman_sorted"] = spearman(f5[:, 0], f_ref[:, 0])
    match["f_S1_spearman_matched"] = spearman(f5[rows, n1], f_ref[:, 0])
    match["f_S2_spearman_sorted"] = spearman(f5[:, 1], f_ref[:, 1])
    match["f_S2_spearman_matched"] = spearman(f5[rows, n2], f_ref[:, 1])
    match["predicted_states_below_reference_S1_minus_0.3"] = float((pred5 < reference[:, :1] - 0.3).sum(axis=1).mean())
    match["predicted_states_between_reference_S1_and_S2"] = float(
        ((pred5 > reference[:, :1] + 0.15) & (pred5 < reference[:, 1:2] - 0.15)).sum(axis=1).mean())
    report["best_match_zero_shot"] = match

    residuals = {}
    for name, err in errors.items():
        s1 = np.abs(err[:, 0])
        top = np.argsort(-s1)[: max(1, len(keys) // 10)]
        residuals[name] = {"S1_slope_vs_reference": slope(reference[:, 0] + err[:, 0], reference[:, 0]),
                           "S2_slope_vs_reference": slope(reference[:, 1] + err[:, 1], reference[:, 1]),
                           "S1_abs_error_quantiles_eV": [float(v) for v in np.quantile(s1, [0.5, 0.75, 0.9, 0.99])],
                           "worst_tenth_share_of_S1_error": float(s1[top].sum() / s1.sum()),
                           "S1_mae_without_worst_tenth_eV": float(np.delete(s1, top).mean())}
    names = list(errors)
    residuals["S1_residual_correlation"] = {f"{a} vs {b}": float(np.corrcoef(errors[a][:, 0], errors[b][:, 0])[0, 1])
                                            for i, a in enumerate(names) for b in names[i + 1:]}
    worst = np.argsort(-np.abs(errors[names[-1 if len(names) == 1 else 1]][:, 0]))[:15]
    residuals["worst_S1_molecules"] = [
        {"id": keys[i], "formula": meta[keys[i]]["formula"], "heavy_atoms": int(heavy[i]), "reference_S1_eV": float(reference[i, 0]),
         "reference_f_S1": float(f_ref[i, 0]), "casscf_S1_eV": float(casscf[i, 0]),
         **{name: float(err[i, 0]) for name, err in errors.items()}} for i in worst]
    report["residuals"] = residuals
    ordered = np.sort(reference, axis=1)  # NEVPT2 can reorder the SA-CASSCF roots, so "S2" may lie below "S1"
    report["reference"] = {"S1_sd_eV": float(reference[:, 0].std()), "S2_sd_eV": float(reference[:, 1].std()),
                           "share_S2_below_S1": float((gap < 0).mean()),
                           "zero_shot_vs_sorted_reference": {
                               "S1_mae_eV": float(np.abs(pred5[:, 0] - ordered[:, 0]).mean()),
                               "S2_mae_eV": float(np.abs(pred5[:, 1] - ordered[:, 1]).mean())},
                           "casscf_to_nevpt2_S1_mean_abs_eV": float(correction.mean()),
                           "casscf_to_nevpt2_S2_mean_abs_eV": float(np.abs(reference[:, 1] - casscf[:, 1]).mean()),
                           "share_beyond_chnof": float(np.mean([not e <= CHNOF for e in elements])),
                           "heavy_atoms_median": float(np.median(heavy))}

    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"dev: {len(keys)} molecules; reference {json.dumps(report['reference'])}")
    print("overall " + json.dumps(report["overall"]))
    for name, groups in report["strata"].items():
        print(name)
        for label, row in groups.items():
            cells = "  ".join(f"{arm} S1 {v['S1_mae_eV']:.3f} ({v['S1_signed_eV']:+.2f}) S2 {v['S2_mae_eV']:.3f} ({v['S2_signed_eV']:+.2f})"
                              for arm, v in row.items() if arm != "n")
            print(f"  {label:>22s}  n {row['n']:3d}  {cells}")
    print("best match (zero-shot) " + json.dumps(report["best_match_zero_shot"]))
    for name, value in residuals.items():
        if name != "worst_S1_molecules":
            print(f"residuals {name} " + json.dumps(value))
    for row in residuals["worst_S1_molecules"]:
        print("  worst " + json.dumps(row))


if __name__ == "__main__":
    main()
