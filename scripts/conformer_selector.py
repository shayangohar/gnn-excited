#!/usr/bin/env python3
"""A selector for the label conformer among SMILES-built conformers, and the hybrid SMILES pipeline (TASK-380).

Step 1 (scripts/conformer_precision_report.py) showed that a built conformer is either the label conformer
(within 0.1 A after GFN2-xTB) or a different one, and that the same-conformer model beats the current pipeline
only on the former. This script trains P(label conformer) on frozen pooled features and evaluates

  hybrid         the --target model on the conformer with the highest P; the current pipeline (the --pipeline
                 model's prediction averaged over the molecule's conformers) when that P is below a threshold
  always_select  the same without the fallback
  lowest_energy  the --target model on the conformer with the lowest GFN2-xTB energy
  oracle_hybrid  the --target model on the closest conformer if it is within --close, else the pipeline

Sets (scripts/build_selector_data.py): sel_train fits the selector; sel_dev stops the training and fixes the
feature set, the target model and the threshold; the test set (the E3 conformers of the wave G study) is read
once, after those choices. `gate` applies the rule written in TASK-380 before any data was built.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from head_to_head_report import ENERGY, paired_bootstrap, read_csv_columns

PRED = [f"prediction_{c}" for c in ENERGY]
CLOSE = 0.1
FEATURES = ("uma", "xtbsc")
FEATURE_SETS = {"raw": ("uma",), "same_conformer": ("xtbsc",), "both": ("uma", "xtbsc")}
THRESHOLDS = tuple(round(0.05 * i, 2) for i in range(0, 20))  # 0 = always select
GATE_RATIO = 0.95
HARTREE_KCAL = 627.509


def split_key(key: str) -> tuple[str, int]:
    mol, j = key.rsplit(":c", 1)
    return mol, int(j)


def load_set(features_dir: str, name: str, rmsd_csv: str, conformers_csv: str) -> dict:
    """Per-conformer arrays of one set, in the order of its feature files."""
    x = {}
    keys = None
    for feat in FEATURES:
        blob = np.load(f"{features_dir}/{name}_{feat}.npz", allow_pickle=False)
        these = [str(k) for k in blob["molecule_key"]]
        if keys is not None and these != keys:
            raise SystemExit(f"{name}: the {feat} features are not in the order of the other feature file")
        keys, x[feat] = these, blob["features"]
    with open(rmsd_csv, newline="", encoding="utf-8") as stream:
        rmsd = {(r["molecule_key"], int(r["conf"])): float(r["rmsd_all_A"]) for r in csv.DictReader(stream) if r["rmsd_all_A"]}
    with open(conformers_csv, newline="", encoding="utf-8") as stream:
        energy = {(r["molecule_key"], int(r["conf"])): float(r["xtb_energy_Eh"]) for r in csv.DictReader(stream)}
    pairs = [split_key(k) for k in keys]
    return {"key": np.array(keys), "mol": np.array([m for m, _ in pairs]), "j": np.array([j for _, j in pairs]),
            "rmsd": np.array([rmsd.get(p, np.nan) for p in pairs]), "energy": np.array([energy.get(p, np.nan) for p in pairs]), "x": x}


def groups(mol: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
    """Unique molecules and, for each, the row indices of its conformers."""
    ids, inverse = np.unique(mol, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    bounds = np.searchsorted(inverse[order], np.arange(len(ids) + 1))
    return ids, [order[bounds[i]:bounds[i + 1]] for i in range(len(ids))]


def design(data: dict, feats: tuple[str, ...], rows: np.ndarray, scaler: dict) -> np.ndarray:
    """Selector inputs of the conformers `rows`: standardised features, the same relative to the molecule's mean
    over `rows`, and three energy descriptors (relative energy, rank, share of conformers with the same energy)."""
    _, members = groups(data["mol"][rows])
    blocks = []
    for feat in feats:
        z = (data["x"][feat][rows] - scaler[feat][0]) / scaler[feat][1]
        relative = np.empty_like(z)
        for m in members:
            relative[m] = z[m] - z[m].mean(axis=0)
        blocks += [z, relative]
    energy = data["energy"][rows]
    extra = np.zeros((len(rows), 3), dtype=np.float32)
    for m in members:
        e = energy[m]
        extra[m, 0] = np.clip((e - np.nanmin(e)) * HARTREE_KCAL, 0.0, 20.0) / 5.0
        extra[m, 1] = np.argsort(np.argsort(e)) / max(len(m) - 1, 1)
        extra[m, 2] = (np.abs(e[:, None] - e[None, :]) < 1e-5).mean(axis=1)
    return np.concatenate([*blocks, np.nan_to_num(extra)], axis=1).astype(np.float32)


def fit_scaler(data: dict, rows: np.ndarray) -> dict:
    return {feat: (data["x"][feat][rows].mean(axis=0), data["x"][feat][rows].std(axis=0) + 1e-6) for feat in FEATURES}


def top1_among_covered(p: np.ndarray, rmsd: np.ndarray, members: list[np.ndarray], close: float = CLOSE) -> float:
    """Share of the molecules that have a label conformer for which the highest-P conformer is one."""
    hits = [rmsd[m][np.argmax(p[m])] < close for m in members if np.nanmin(rmsd[m]) < close]
    return float(np.mean(hits)) if hits else float("nan")


def train_selector(x_train: np.ndarray, y_train: np.ndarray, x_dev: np.ndarray, score, seeds=(0, 1, 2), epochs: int = 30,
                   hidden: int = 256, lr: float = 1e-3, weight_decay: float = 1e-2, batch: int = 512):
    """An ensemble of small MLPs for P(label conformer). `score(p_dev)` picks each member's best epoch.
    Returns (predict function, the ensemble's dev probabilities, each member's best dev score)."""
    import torch
    from torch import nn

    xt, yt, xd = torch.from_numpy(x_train), torch.from_numpy(y_train.astype(np.float32)), torch.from_numpy(x_dev)
    positive = float(y_train.mean())
    states, best_scores = [], []

    def build():
        return nn.Sequential(nn.Linear(x_train.shape[1], hidden), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hidden, 64), nn.ReLU(), nn.Linear(64, 1))

    for seed in seeds:
        torch.manual_seed(seed)
        model = build()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - positive) / max(positive, 1e-6)))
        best, state = -np.inf, None
        generator = torch.Generator().manual_seed(seed)
        for _ in range(epochs):
            model.train()
            for idx in torch.randperm(len(xt), generator=generator).split(batch):
                opt.zero_grad()
                loss_fn(model(xt[idx]).squeeze(1), yt[idx]).backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                value = score(torch.sigmoid(model(xd).squeeze(1)).numpy())
            if value > best:
                best, state = value, {k: v.clone() for k, v in model.state_dict().items()}
        states.append(state)
        best_scores.append(float(best))

    def predict(x: np.ndarray) -> np.ndarray:
        out = []
        for state in states:
            model = build()
            model.load_state_dict(state)
            model.eval()
            with torch.no_grad():
                out.append(torch.sigmoid(model(torch.from_numpy(x)).squeeze(1)).numpy())
        return np.mean(out, axis=0)

    return predict, predict(x_dev), best_scores, states


def conformer_errors(data: dict, rows: np.ndarray, preds: dict[str, dict], labels: dict[str, np.ndarray], pipeline: str) -> dict:
    """Per-conformer S-agg of every model on `rows` and the pipeline's per-molecule S-agg (its prediction averaged
    over the molecule's conformers in `rows`). Conformers without a prediction or a label get NaN."""
    keys, mols = data["key"][rows], data["mol"][rows]
    out = {name: np.array([np.abs(np.sort(p[k]) - labels[m]).mean() if k in p and m in labels else np.nan
                           for k, m in zip(keys, mols)]) for name, p in preds.items()}
    ids, members = groups(mols)
    pipe = np.full(len(ids), np.nan)
    for i, m in enumerate(members):
        have = [np.sort(preds[pipeline][k]) for k in keys[m] if k in preds[pipeline]]
        if have and ids[i] in labels:
            pipe[i] = np.abs(np.mean(have, axis=0) - labels[ids[i]]).mean()
    return {"conformer": out, "pipeline": pipe, "ids": ids, "members": members}


def evaluate(p: np.ndarray, rmsd: np.ndarray, energy: np.ndarray, errors: dict, target: str, threshold: float,
             close: float = CLOSE, with_ci: bool = True) -> dict:
    """The rows of one target model and threshold over the molecules that have every needed number."""
    target_err, pipe, members = errors["conformer"][target], errors["pipeline"], errors["members"]
    rows = {name: [] for name in ("hybrid", "always_select", "lowest_energy", "oracle_closest", "oracle_hybrid", "pipeline")}
    picked_close, confident, has_label, selected_close_confident = [], [], [], []
    for i, m in enumerate(members):
        ok = m[np.isfinite(rmsd[m]) & np.isfinite(target_err[m])]
        if len(ok) == 0 or not np.isfinite(pipe[i]):
            continue
        pick = ok[np.argmax(p[ok])]
        closest = ok[np.argmin(rmsd[ok])]
        sure = p[pick] >= threshold
        rows["pipeline"].append(pipe[i])
        rows["always_select"].append(target_err[pick])
        rows["hybrid"].append(target_err[pick] if sure else pipe[i])
        rows["lowest_energy"].append(target_err[ok[np.nanargmin(energy[ok])]])
        rows["oracle_closest"].append(target_err[closest])
        rows["oracle_hybrid"].append(target_err[closest] if rmsd[closest] < close else pipe[i])
        has_label.append(rmsd[closest] < close)
        picked_close.append(rmsd[pick] < close)
        confident.append(bool(sure))
        selected_close_confident.append(bool(sure) and rmsd[pick] < close)
    arrays = {name: np.array(v) for name, v in rows.items()}
    has_label, picked_close, confident = np.array(has_label), np.array(picked_close), np.array(confident)
    out = {"molecules": int(len(arrays["pipeline"])), "threshold": threshold, "target": target,
           "share_with_label_conformer": float(has_label.mean()),
           "picked_label_conformer_among_covered": float(picked_close[has_label].mean()) if has_label.any() else None,
           "confident_share": float(confident.mean()),
           "confident_picks_that_are_label_conformer": float(np.sum(selected_close_confident) / max(confident.sum(), 1))}
    for name, values in arrays.items():
        out[f"{name}_eV"] = float(values.mean())
        if with_ci and name != "pipeline":
            out[f"{name}_minus_pipeline_eV"] = float((values - arrays["pipeline"]).mean())
            out[f"{name}_minus_pipeline_ci95"] = paired_bootstrap(values, arrays["pipeline"])
    return out


def gate(row: dict, ratio: float = GATE_RATIO) -> dict:
    """The TASK-380 rule on the test row of the chosen configuration."""
    reached = row["hybrid_eV"] / row["pipeline_eV"]
    passed = reached <= ratio and row["hybrid_minus_pipeline_ci95"][1] < 0
    return {"hybrid_over_pipeline": reached, "needs_at_most": ratio, "ci95": row["hybrid_minus_pipeline_ci95"],
            "decision": "pass_candidate_smiles_route" if passed else "fail_close_cheap_path"}


def named(items: list[str]) -> dict[str, str]:
    return dict(item.split("=", 1) for item in items)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dir", default="data/processed/conformer_selector")
    parser.add_argument("--test-rmsd", default="data/processed/conformers/rmsd_to_label.csv")
    parser.add_argument("--test-conformers", default="data/processed/conformers/conformers.csv")
    parser.add_argument("--packed", default="data/processed/qm9gwbse/qm9gwbse_packed.npz")
    parser.add_argument("--dev-pred", action="append", required=True, help="name=csv: a model's predictions on the sel_dev pool")
    parser.add_argument("--test-pred", action="append", required=True, help="name=csv: the same model on the test pool")
    parser.add_argument("--targets", nargs="+", default=["xtbsc_trained", "mixed"])
    parser.add_argument("--pipeline", default="xtb_trained")
    parser.add_argument("--n-conf", type=int, default=10, help="conformers per molecule the pipeline builds")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--model-out", default="checkpoints/conformer_selector.pt")
    parser.add_argument("--report", default="runs/conformer_selector_report.json")
    args = parser.parse_args()

    base = Path(args.dir)
    train = load_set(f"{base}/features", "sel_train", f"{base}/sel_train_rmsd.csv", f"{base}/sel_train_conformers.csv")
    dev = load_set(f"{base}/features", "sel_dev", f"{base}/sel_dev_rmsd.csv", f"{base}/sel_dev_conformers.csv")
    q = np.load(args.packed, allow_pickle=False)
    cols = [str(c) for c in q["target_columns"]]
    labels ={str(k): t for k, t in zip(q["molecule_key"], q["targets"][:, [cols.index(c) for c in ENERGY]].astype(float))}
    dev_preds = {name: read_csv_columns(path, PRED) for name, path in named(args.dev_pred).items()}

    def usable(data):  # conformers the pipeline would build, with a measured distance
        return np.flatnonzero((data["j"] < args.n_conf) & np.isfinite(data["rmsd"]) & np.isfinite(data["energy"]))

    rows_train, rows_dev = usable(train), usable(dev)
    scaler = fit_scaler(train, rows_train)
    y_train = (train["rmsd"][rows_train] < CLOSE)
    _, dev_members = groups(dev["mol"][rows_dev])
    dev_rmsd, dev_energy = dev["rmsd"][rows_dev], dev["energy"][rows_dev]
    dev_errors = conformer_errors(dev, rows_dev, dev_preds, labels, args.pipeline)

    report = {"task": "TASK-380", "n_conf": args.n_conf, "close_A": CLOSE,
              "data": {"sel_train": {"molecules": int(len(set(train["mol"][rows_train]))), "conformers": int(len(rows_train)),
                                     "label_conformer_share": float(y_train.mean())},
                       "sel_dev": {"molecules": int(len(dev_members)), "conformers": int(len(rows_dev)),
                                   "label_conformer_share": float((dev_rmsd < CLOSE).mean())}},
              "selectors": {}, "dev_grid": []}
    selectors = {}
    for set_name, feats in FEATURE_SETS.items():
        x_train, x_dev = design(train, feats, rows_train, scaler), design(dev, feats, rows_dev, scaler)
        predict, p_dev, scores, states = train_selector(x_train, y_train, x_dev, lambda p: top1_among_covered(p, dev_rmsd, dev_members),
                                                        epochs=args.epochs)
        selectors[set_name] = {"predict": predict, "p_dev": p_dev, "states": states}
        report["selectors"][set_name] = {"inputs": int(x_train.shape[1]), "member_dev_top1": scores,
                                         "ensemble_dev_top1": top1_among_covered(p_dev, dev_rmsd, dev_members)}
        for target, threshold in itertools.product(args.targets, THRESHOLDS):
            row = evaluate(p_dev, dev_rmsd, dev_energy, dev_errors, target, threshold, with_ci=False)
            report["dev_grid"].append({"features": set_name, "target": target, "threshold": threshold,
                                       "hybrid_eV": row["hybrid_eV"], "pipeline_eV": row["pipeline_eV"]})
    best = min(report["dev_grid"], key=lambda r: r["hybrid_eV"])
    choice = {"features": best["features"], "target": best["target"], "threshold": best["threshold"]}
    chosen = selectors[choice["features"]]
    report["choice"] = {**choice, "dev": evaluate(chosen["p_dev"], dev_rmsd, dev_energy, dev_errors, choice["target"], choice["threshold"])}

    # More conformers on sel_dev (information only): the chosen selector over the first 20 and 30 conformers.
    report["dev_more_conformers"] = {}
    for n in (20, 30):
        rows_n = np.flatnonzero((dev["j"] < n) & np.isfinite(dev["rmsd"]) & np.isfinite(dev["energy"]))
        if len(rows_n) == len(rows_dev):
            continue
        p_n = chosen["predict"](design(dev, FEATURE_SETS[choice["features"]], rows_n, scaler))
        errors_n = conformer_errors(dev, rows_n, dev_preds, labels, args.pipeline)
        report["dev_more_conformers"][str(n)] = evaluate(p_n, dev["rmsd"][rows_n], dev["energy"][rows_n], errors_n,
                                                         choice["target"], choice["threshold"])

    # The test set is read here, once, after every choice above.
    test = load_set(f"{base}/features", "test", args.test_rmsd, args.test_conformers)
    test_preds = {name: read_csv_columns(path, PRED) for name, path in named(args.test_pred).items()}
    rows_test = usable(test)
    p_test = chosen["predict"](design(test, FEATURE_SETS[choice["features"]], rows_test, scaler))
    test_errors = conformer_errors(test, rows_test, test_preds, labels, args.pipeline)
    report["test"] = evaluate(p_test, test["rmsd"][rows_test], test["energy"][rows_test], test_errors, choice["target"], choice["threshold"])
    report["data"]["test"] = {"molecules": report["test"]["molecules"], "conformers": int(len(rows_test)),
                              "label_conformer_share": float((test["rmsd"][rows_test] < CLOSE).mean())}
    report["gate"] = gate(report["test"])

    import torch

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"task": "TASK-380", "choice": choice, "features": FEATURE_SETS[choice["features"]], "n_conf": args.n_conf,
                "scaler": {k: (v[0], v[1]) for k, v in scaler.items()}, "states": chosen["states"]}, args.model_out)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("data " + json.dumps(report["data"]))
    print("selectors " + json.dumps(report["selectors"]))
    print("choice " + json.dumps(choice))
    for name in ("choice", "test"):
        row = report[name]["dev"] if name == "choice" else report[name]
        print(f"{'dev ' if name == 'choice' else 'test'}: " + json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}))
    for n, row in report["dev_more_conformers"].items():
        print(f"dev with {n} conformers: hybrid {row['hybrid_eV']:.4f} pipeline {row['pipeline_eV']:.4f} "
              f"covered {row['share_with_label_conformer']:.3f} picked {row['picked_label_conformer_among_covered']:.3f}")
    print("GATE " + json.dumps(report["gate"]))


if __name__ == "__main__":
    main()
