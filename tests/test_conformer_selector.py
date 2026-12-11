"""Tests for the conformer selector and its data build (TASK-380)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

pytest.importorskip("yaml")
import build_selector_data as data_build  # noqa: E402
import conformer_selector as selector  # noqa: E402
import pool_uma_features  # noqa: E402


def test_sample_keys_and_coverage():
    keys = np.array([str(i) for i in range(40)])
    split = np.array(["train"] * 20 + ["val"] * 10 + ["test"] * 10)
    drawn = data_build.sample_keys(keys, split, set(keys) - {"3"}, {"train": 5, "val": 4}, seed=1)
    assert len(drawn["train"]) == 5 and len(drawn["val"]) == 4 and "3" not in drawn["train"]
    assert all(int(k) < 20 for k in drawn["train"]) and all(20 <= int(k) < 30 for k in drawn["val"])   # no test molecule
    assert drawn == data_build.sample_keys(keys, split, set(keys) - {"3"}, {"train": 5, "val": 4}, seed=1)
    with pytest.raises(SystemExit, match="fewer"):
        data_build.sample_keys(keys, split, set(keys), {"val": 11})
    rows = [("a", 0, 0.5), ("a", 12, 0.02), ("b", 0, 0.03), ("b", 25, 0.9), ("c", 0, None), ("d", 5, 0.4)]
    found = data_build.coverage(rows)
    assert found["molecules"] == 4
    assert found["share_with_label_conformer"] == {"10": pytest.approx(0.25), "20": pytest.approx(0.5), "30": pytest.approx(0.5)}


def test_pool_matches_mean_and_std():
    features = np.arange(24, dtype=np.float16).reshape(6, 4)
    pooled = pool_uma_features.pool(features, np.array([0, 2, 6]))
    assert pooled.shape == (2, 8) and pooled.dtype == np.float32
    assert np.allclose(pooled[0], np.concatenate([features[:2].mean(axis=0), features[:2].astype(float).std(axis=0)]))
    assert np.allclose(pooled[1, :4], features[2:].mean(axis=0))


def _toy():
    mol = np.array(["m1", "m1", "m1", "m2", "m2", "m3"])
    rng = np.random.default_rng(0)
    return {"key": np.array([f"{m}:c{j}" for m, j in zip(mol, [0, 1, 2, 0, 1, 0])]), "mol": mol, "j": np.array([0, 1, 2, 0, 1, 0]),
            "rmsd": np.array([0.02, 0.8, 0.03, 0.6, 0.7, 0.01]), "energy": np.array([-1.0, -1.01, -1.0, -2.0, -2.0, -3.0]),
            "x": {"uma": rng.normal(size=(6, 4)).astype(np.float32), "xtbsc": rng.normal(size=(6, 4)).astype(np.float32)}}


def test_groups_and_design():
    data = _toy()
    ids, members = selector.groups(data["mol"])
    assert ids.tolist() == ["m1", "m2", "m3"] and [m.tolist() for m in members] == [[0, 1, 2], [3, 4], [5]]
    rows = np.arange(6)
    scaler = selector.fit_scaler(data, rows)
    x = selector.design(data, ("uma",), rows, scaler)
    assert x.shape == (6, 4 + 4 + 3) and x.dtype == np.float32
    assert np.allclose(x[:3, 4:8].sum(axis=0), 0.0, atol=1e-5) and np.allclose(x[5, 4:8], 0.0)     # relative to the molecule mean
    assert x[1, 8] == 0.0 and x[0, 8] == pytest.approx(0.01 * selector.HARTREE_KCAL / 5.0, rel=1e-4)  # relative energy
    assert x[0, 10] == pytest.approx(2 / 3) and x[1, 10] == pytest.approx(1 / 3) and x[3, 10] == 1.0  # same-energy share
    assert selector.design(data, ("uma", "xtbsc"), rows, scaler).shape == (6, 16 + 3)
    assert selector.split_key("123:c4") == ("123", 4)


def test_evaluate_and_gate():
    data = _toy()
    _, members = selector.groups(data["mol"])
    errors = {"conformer": {"t": np.array([0.05, 0.20, 0.06, 0.15, 0.16, 0.04])}, "pipeline": np.array([0.08, 0.09, 0.10]), "members": members}
    p = np.array([0.9, 0.1, 0.2, 0.3, 0.6, 0.95])      # picks m1:c0 (label), m2:c1 (not label, P 0.6), m3:c0 (label)
    row = selector.evaluate(p, data["rmsd"], data["energy"], errors, "t", threshold=0.7)
    assert row["molecules"] == 3 and row["share_with_label_conformer"] == pytest.approx(2 / 3)
    assert row["picked_label_conformer_among_covered"] == 1.0 and row["confident_share"] == pytest.approx(2 / 3)
    assert row["hybrid_eV"] == pytest.approx((0.05 + 0.09 + 0.04) / 3)                   # m2 falls back to the pipeline
    assert row["always_select_eV"] == pytest.approx((0.05 + 0.16 + 0.04) / 3)
    assert row["oracle_hybrid_eV"] == pytest.approx((0.05 + 0.09 + 0.04) / 3) and row["oracle_closest_eV"] == pytest.approx((0.05 + 0.15 + 0.04) / 3)
    assert row["lowest_energy_eV"] == pytest.approx((0.20 + 0.15 + 0.04) / 3)
    assert row["pipeline_eV"] == pytest.approx(0.09) and row["confident_picks_that_are_label_conformer"] == 1.0
    loose = selector.evaluate(p, data["rmsd"], data["energy"], errors, "t", threshold=0.5, with_ci=False)
    assert loose["hybrid_eV"] == pytest.approx(loose["always_select_eV"]) and "hybrid_minus_pipeline_ci95" not in loose
    assert selector.top1_among_covered(p, data["rmsd"], members) == 1.0
    assert selector.top1_among_covered(np.array([0.1, 0.9, 0.2, 0.3, 0.6, 0.95]), data["rmsd"], members) == 0.5

    assert selector.gate({"hybrid_eV": 0.079, "pipeline_eV": 0.0836, "hybrid_minus_pipeline_ci95": [-0.007, -0.002]})["decision"] == "pass_candidate_smiles_route"
    assert selector.gate({"hybrid_eV": 0.081, "pipeline_eV": 0.0836, "hybrid_minus_pipeline_ci95": [-0.005, -0.001]})["decision"] == "fail_close_cheap_path"
    assert selector.gate({"hybrid_eV": 0.079, "pipeline_eV": 0.0836, "hybrid_minus_pipeline_ci95": [-0.009, 0.001]})["decision"] == "fail_close_cheap_path"


def test_conformer_errors_and_training():
    pytest.importorskip("torch")
    data = _toy()
    labels = {"m1": np.zeros(5), "m2": np.ones(5)}                                         # m3 has no label
    preds = {"t": {k: np.full(5, 0.1) for k in data["key"]}, "pipe": {"m1:c0": np.full(5, 0.2), "m1:c1": np.full(5, 0.4), "m2:c0": np.full(5, 1.5)}}
    errors = selector.conformer_errors(data, np.arange(6), preds, labels, "pipe")
    assert np.allclose(errors["conformer"]["t"][:5], [0.1, 0.1, 0.1, 0.9, 0.9]) and np.isnan(errors["conformer"]["t"][5])
    assert errors["pipeline"][0] == pytest.approx(0.3) and errors["pipeline"][1] == pytest.approx(0.5) and np.isnan(errors["pipeline"][2])

    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 6)).astype(np.float32)
    y = x[:, 0] + 0.5 * x[:, 1] > 0
    predict, p_dev, scores, states = selector.train_selector(x[:400], y[:400], x[400:], lambda p: float(((p > 0.5) == y[400:]).mean()),
                                                             seeds=(0, 1), epochs=30, hidden=16, lr=5e-3, batch=32)
    assert len(states) == 2 and len(scores) == 2 and min(scores) > 0.85
    assert ((p_dev > 0.5) == y[400:]).mean() > 0.85 and np.allclose(predict(x[400:]), p_dev)
