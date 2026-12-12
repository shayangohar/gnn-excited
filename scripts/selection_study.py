#!/usr/bin/env python3
"""N6 label-selection study (TASK-392, Roadmap v5 B1): which molecules should a chemist label?

CPU only, development data only. Three pools whose labels already exist; a label is used only after its
molecule has been selected. The learner is the frozen-feature recalibration that recovers about 70% of the
fine-tune's gain (KNOW-329): per state, ridge of the residual to the zero-shot prediction on pooled he_heads_s17
features. Selection rules see geometries and features only:

  random          30 seeded draws
  fps_raw         farthest-point order in raw UMA-S features (structural diversity, no GW training)
  fps_gw          farthest-point order in GW-trained features
  centres_gw      the molecules nearest the k-means centres of the GW features (k = budget)
  leverage_gw     greedy D-optimal design in the leading principal components of the GW features
  stratified_fps  THE CANDIDATE, fixed in TASK-392 before any run: the budget is split across strata in proportion
                  to the square root of stratum size, then farthest-point selection in GW features inside each
                  stratum. A stratum is the set of non-CHONF elements of a molecule; on QM8 (CHONF only) it is
                  the heavy-atom count.

Pools:  qm8     candidates = QM8 shot-pool molecules with features, scored on the development half (E-agg, CC2)
        oe62h   five folds inside the OE62H development half (S1 MAE, qsGW-BSE); the test half is not read
        bs1500  candidates = BenchmarkSet1500 shot pool, scored on its development split (E-agg, SC-NEVPT2)

Gate (TASK-392): at budgets 25 and 100 the candidate has a lower error than random and than the best of fps_raw,
fps_gw and centres_gw, each paired interval excluding zero, on at least two pools.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from fewshot_baselines import fit_predict, pooled_features
from head_to_head_report import paired_bootstrap, read_csv_columns

BUDGETS = (10, 25, 50, 100, 200)
GATE_BUDGETS = (25, 100)
DIVERSITY = ("fps_raw", "fps_gw", "centres_gw")
RANDOM_DRAWS = 30
CHONF = {1, 6, 7, 8, 9}


def standardise(x: np.ndarray) -> np.ndarray:
    return (x - x.mean(axis=0)) / np.maximum(x.std(axis=0), 1e-8)


def farthest_point_order(x: np.ndarray, n: int) -> list[int]:
    """Greedy farthest-point order of the rows of x, starting from the row nearest the mean."""
    n = min(n, len(x))
    if n <= 0:
        return []
    first = int(np.argmin(((x - x.mean(axis=0)) ** 2).sum(axis=1)))
    order, dist = [first], ((x - x[first]) ** 2).sum(axis=1)
    while len(order) < n:
        nxt = int(np.argmax(dist))
        order.append(nxt)
        dist = np.minimum(dist, ((x - x[nxt]) ** 2).sum(axis=1))
    return order


def principal_scores(x: np.ndarray, rank: int = 64) -> np.ndarray:
    """Whitened scores of the leading principal components of standardised features."""
    z = standardise(x)
    u, s, _ = np.linalg.svd(z, full_matrices=False)
    r = int(min(rank, (s > 1e-8 * s[0]).sum()))
    return u[:, :r] * np.sqrt(len(x))


def leverage_order(scores: np.ndarray, n: int, ridge: float = 1.0) -> list[int]:
    """Greedy D-optimal design: each step takes the row with the largest leverage given the rows already taken."""
    a_inv = np.eye(scores.shape[1]) / ridge
    taken = np.zeros(len(scores), dtype=bool)
    order = []
    for _ in range(min(n, len(scores))):
        lev = np.einsum("ij,jk,ik->i", scores, a_inv, scores)
        lev[taken] = -np.inf
        i = int(np.argmax(lev))
        order.append(i)
        taken[i] = True
        v = a_inv @ scores[i]
        a_inv -= np.outer(v, v) / (1.0 + scores[i] @ v)
    return order


def centre_selection(scores: np.ndarray, n: int, seed: int = 0) -> list[int]:
    """The distinct rows nearest the k-means centres (k = n)."""
    from sklearn.cluster import KMeans

    n = min(n, len(scores))
    centres = KMeans(n_clusters=n, n_init=3, random_state=seed).fit(scores).cluster_centers_
    chosen: list[int] = []
    for c in centres:
        for i in np.argsort(((scores - c) ** 2).sum(axis=1)):
            if int(i) not in chosen:
                chosen.append(int(i))
                break
    return chosen


def allocate(sizes: dict, budget: int) -> dict:
    """Split `budget` across strata in proportion to sqrt(size), by largest remainder, never above a stratum's size."""
    budget = min(budget, sum(sizes.values()))
    out = {s: 0 for s in sizes}
    while sum(out.values()) < budget:
        open_strata = [s for s in sizes if out[s] < sizes[s]]
        weights = np.array([np.sqrt(sizes[s]) for s in open_strata])
        share = (budget - sum(out.values())) * weights / weights.sum()
        give = np.floor(share).astype(int)
        if give.sum() == 0:  # hand out the remainder one by one, largest fraction first
            for j in np.argsort(-(share - give), kind="stable")[: budget - sum(out.values())]:
                give[j] += 1
        for s, g in zip(open_strata, give):
            out[s] = min(sizes[s], out[s] + int(g))
    return out


def stratified_selection(x: np.ndarray, strata: list, budget: int) -> list[int]:
    """The candidate rule: sqrt-proportional allocation across strata, farthest-point selection inside each."""
    members: dict = {}
    for i, s in enumerate(strata):
        members.setdefault(s, []).append(i)
    quota = allocate({s: len(m) for s, m in members.items()}, budget)
    chosen = []
    for s in sorted(members, key=str):
        rows = np.array(members[s])
        chosen += [int(rows[j]) for j in farthest_point_order(x[rows], quota[s])]
    return chosen


def stratum_of(numbers: np.ndarray) -> str:
    """Non-CHONF elements of a molecule; for a CHONF molecule its heavy-atom count."""
    other = sorted({int(z) for z in numbers} - CHONF)
    return "Z" + "-".join(map(str, other)) if other else f"heavy{int((numbers > 1).sum())}"


def selections(xg: np.ndarray, xu: np.ndarray, strata: list, budgets: tuple[int, ...], seed: int) -> dict[str, dict[int, list[list[int]]]]:
    """rule -> budget -> list of selections (several for random, one otherwise); indices into the candidates."""
    top = max(budgets)
    zg, zu = standardise(xg), standardise(xu)
    scores = principal_scores(xg)
    orders = {"fps_raw": farthest_point_order(zu, top), "fps_gw": farthest_point_order(zg, top), "leverage_gw": leverage_order(scores, top)}
    rng = np.random.default_rng(seed)
    permutations = [rng.permutation(len(xg)) for _ in range(RANDOM_DRAWS)]
    out: dict[str, dict[int, list[list[int]]]] = {name: {} for name in ("random", *orders, "centres_gw", "stratified_fps")}
    for b in budgets:
        if b > len(xg):
            continue
        out["random"][b] = [p[:b].tolist() for p in permutations]
        for name, order in orders.items():
            out[name][b] = [order[:b]]
        out["centres_gw"][b] = [centre_selection(scores, b, seed)]
        out["stratified_fps"][b] = [stratified_selection(zg, strata, b)]
    return out


def evaluate(selected: list[int], p0_c, y_c, x_c, p0_e, y_e, x_e, metric_states: int) -> np.ndarray:
    """Per-molecule error on the evaluation set after fitting the recalibration on the selected candidates."""
    pred = fit_predict("feature_ridge", p0_c[selected], y_c[selected], p0_e, x_c[selected], x_e)
    return np.abs(pred - y_e)[:, :metric_states].mean(axis=1)


def labels_random_needs(curve: dict[int, float], target: float) -> float | None:
    """Budget at which random selection reaches `target`, interpolated linearly in log budget."""
    pts = sorted(curve.items())
    if pts[0][1] <= target:
        return float(pts[0][0])
    for (b1, e1), (b2, e2) in zip(pts, pts[1:]):
        if e2 <= target:
            return float(np.exp(np.log(b1) + (e1 - target) / (e1 - e2) * (np.log(b2) - np.log(b1))))
    return None


def summarise(errors: dict[str, dict[int, np.ndarray]], zero_shot: np.ndarray) -> dict:
    """errors: rule -> budget -> per-molecule error (random: mean over its draws). Rows and the gate inputs."""
    random_curve = {b: float(e.mean()) for b, e in errors["random"].items()}
    rows: dict = {"zero_shot": float(zero_shot.mean()), "budgets": {}}
    for b in sorted(errors["random"]):
        row = {rule: {"error_eV": float(errors[rule][b].mean())} for rule in errors if b in errors[rule]}
        best_div = min((r for r in DIVERSITY if r in row), key=lambda r: row[r]["error_eV"])
        cand = errors["stratified_fps"][b]
        for other, label in (("random", "random"), (best_div, "best_diversity")):
            row["stratified_fps"][f"minus_{label}_eV"] = float(cand.mean() - errors[other][b].mean())
            row["stratified_fps"][f"minus_{label}_ci95"] = paired_bootstrap(cand, errors[other][b])
        need = labels_random_needs(random_curve, float(cand.mean()))
        row["stratified_fps"]["labels_random_needs"] = need
        row["stratified_fps"]["saving_factor"] = need / b if need else None
        row["best_diversity_rule"] = best_div
        rows["budgets"][str(b)] = row
    rows["passes"] = {str(b): bool(rows["budgets"][str(b)]["stratified_fps"]["minus_random_ci95"][1] < 0
                                   and rows["budgets"][str(b)]["stratified_fps"]["minus_best_diversity_ci95"][1] < 0)
                      for b in GATE_BUDGETS if str(b) in rows["budgets"]}
    rows["pool_passes"] = bool(rows["passes"]) and all(rows["passes"].values()) and len(rows["passes"]) == len(GATE_BUDGETS)
    return rows


def gate(pools: dict[str, dict]) -> dict:
    passed = sorted(name for name, rows in pools.items() if rows["pool_passes"])
    return {"pools_passing": passed, "decision": "go_fine_tune_confirmation" if len(passed) >= 2 else "report_as_negative_result"}


def run_pool(cand: list[str], held: list[str], p0: dict, y: dict, fg: dict, fu: dict, strata: dict, metric_states: int,
             seed: int) -> tuple[dict[str, dict[int, np.ndarray]], np.ndarray]:
    """Per-molecule errors on `held` of every rule and budget, selecting among `cand`."""
    def stack(table, keys):
        return np.array([table[k] for k in keys], dtype=float)

    p0_c, y_c, xg_c, xu_c = np.sort(stack(p0, cand), axis=1), stack(y, cand), stack(fg, cand), stack(fu, cand)
    p0_e, y_e, xg_e = np.sort(stack(p0, held), axis=1), stack(y, held), stack(fg, held)
    chosen = selections(xg_c, xu_c, [strata[k] for k in cand], BUDGETS, seed)
    errors = {rule: {b: np.mean([evaluate(sel, p0_c, y_c, xg_c, p0_e, y_e, xg_e, metric_states) for sel in sels], axis=0)
                     for b, sels in by_budget.items()} for rule, by_budget in chosen.items()}
    return errors, np.abs(p0_e - y_e)[:, :metric_states].mean(axis=1)


def pool_strata(pool_path: str) -> dict[str, str]:
    pool = np.load(pool_path, allow_pickle=False)
    off, numbers = pool["atom_offsets"], pool["numbers"]
    return {str(k): stratum_of(numbers[off[i]:off[i + 1]]) for i, k in enumerate(pool["molecule_key"])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--features-dir", default="data/processed/uma_features")
    parser.add_argument("--report", default="runs/wave_n/selection_study.json")
    parser.add_argument("--seed", type=int, default=392)
    args = parser.parse_args()
    fdir = Path(args.features_dir)
    report: dict = {"task": "TASK-392", "budgets": list(BUDGETS), "random_draws": RANDOM_DRAWS, "pools": {}}

    # QM8 CC2: candidates = shot-pool molecules with features; scored on the development half.
    with open("data/processed/qm8_multifid/labels.csv", newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    fg, fu = pooled_features(str(fdir / "qm8pool_he_heads_s17")), pooled_features(str(fdir / "qm8pool_uma_s"))
    y = {r["molecule_key"]: sorted((float(r["E1_cc2_eV"]), float(r["E2_cc2_eV"]))) for r in rows if r["role"] != "test"}
    p0 = read_csv_columns("runs/fewshot_qm8/qm8_k0.csv", ["prediction_S1_eV", "prediction_S2_eV"])
    strata = pool_strata("data/processed/qm8_fewshot/pool.npz")
    cand = sorted((r["molecule_key"] for r in rows if r["role"] == "shot_pool" and r["molecule_key"] in fg), key=int)
    held = [r["molecule_key"] for r in rows if r["role"] == "dev"]
    errors, zero = run_pool(cand, held, p0, y, fg, fu, strata, 2, args.seed)
    report["pools"]["qm8"] = {"candidates": len(cand), "evaluated": len(held), "metric": "E-agg (E1, E2), CC2", **summarise(errors, zero)}

    # OE62H: five folds inside the development half; S1 MAE.
    energy = [f"S{i}_eV" for i in range(1, 6)]
    with open("configs/splits/external_dev_test.csv", newline="", encoding="utf-8") as stream:
        dev_half = {r["molecule_key"] for r in csv.DictReader(stream) if r["set"] == "OE62H" and r["half"] == "dev"}
    with open("data/processed/external_testsets/labels.csv", newline="", encoding="utf-8") as stream:
        y = {r["molecule_key"]: [float(r[c]) for c in energy] for r in csv.DictReader(stream)
             if r["molecule_key"] in dev_half and all(r[c] for c in energy)}
    fg, fu = pooled_features(str(fdir / "pool_he_heads_s17")), None
    raw_prefix = fdir / "pool_uma_s"
    fu = pooled_features(str(raw_prefix)) if Path(f"{raw_prefix}.meta.npz").exists() else fg  # no raw features: fps_raw = fps_gw
    p0 = read_csv_columns("runs/fewshot_oe62h/ext_k0.csv", [f"prediction_{c}" for c in energy])
    strata = pool_strata("data/processed/external_testsets/pool.npz")
    keys = sorted(y)
    order = np.random.default_rng(args.seed).permutation(len(keys))
    folds = [sorted(keys[i] for i in part) for part in np.array_split(order, 5)]
    merged: dict[str, dict[int, list]] = {}
    zeros = []
    for fold in folds:
        cand = sorted(set(keys) - set(fold))
        errors, zero = run_pool(cand, fold, p0, y, fg, fu, strata, 1, args.seed)
        zeros.append(zero)
        for rule, by_budget in errors.items():
            for b, e in by_budget.items():
                merged.setdefault(rule, {}).setdefault(b, []).append(e)
    errors = {rule: {b: np.concatenate(parts) for b, parts in by_budget.items() if len(parts) == len(folds)}
              for rule, by_budget in merged.items()}
    report["pools"]["oe62h"] = {"candidates_per_fold": len(keys) - len(folds[0]), "evaluated": len(keys), "metric": "S1 MAE, qsGW-BSE",
                                "raw_features": fu is not fg, **summarise(errors, np.concatenate(zeros))}

    # BenchmarkSet1500: candidates = shot pool; scored on the development split.
    with open("data/processed/bs1500_fewshot/labels.csv", newline="", encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if r["split"] in ("shot_pool", "dev") and r["S1_ref_eV"] and r["S2_ref_eV"]]
    y = {r["molecule_key"]: sorted((float(r["S1_ref_eV"]), float(r["S2_ref_eV"]))) for r in rows}
    fg, fu = pooled_features(str(fdir / "bs1500pool_he_heads_s17")), pooled_features(str(fdir / "bs1500pool_uma_s"))
    p0 = read_csv_columns("runs/fewshot_bs1500/pool_k0.csv", ["prediction_S1_eV", "prediction_S2_eV"])
    strata = pool_strata("data/processed/bs1500_fewshot/pool.npz")
    cand = sorted(r["molecule_key"] for r in rows if r["split"] == "shot_pool" and r["molecule_key"] in fg and r["molecule_key"] in p0)
    held = sorted(r["molecule_key"] for r in rows if r["split"] == "dev" and r["molecule_key"] in fg and r["molecule_key"] in p0)
    errors, zero = run_pool(cand, held, p0, y, fg, fu, strata, 2, args.seed)
    report["pools"]["bs1500"] = {"candidates": len(cand), "evaluated": len(held), "metric": "E-agg (S1, S2), SC-NEVPT2", **summarise(errors, zero)}

    report["gate"] = gate(report["pools"])
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, rows in report["pools"].items():
        print(f"{name}: zero-shot {rows['zero_shot']:.4f}  ({rows['metric']})")
        for b, row in rows["budgets"].items():
            print(f"  b={b:>3s}  " + "  ".join(f"{rule} {cell['error_eV']:.4f}" for rule, cell in row.items() if isinstance(cell, dict)))
        print(f"  passes {rows['passes']}")
    print("gate:", json.dumps(report["gate"]))


if __name__ == "__main__":
    main()
