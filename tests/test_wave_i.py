"""Tests for the wave I pieces: the QM8 CC2 controls (TASK-350) and the real-molecule separability check
(TASK-351)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def _packed(keys, atoms, split):
    counts = np.array(atoms)
    n = int(counts.sum())
    rng = np.random.default_rng(0)
    return {"numbers": np.full(n, 6, dtype=np.uint8), "positions": rng.normal(size=(n, 3)).astype(np.float32),
            "atom_offsets": np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
            "molecule_key": np.array(keys), "split": np.array(split),
            "targets": np.arange(len(keys) * 2, dtype=np.float32).reshape(len(keys), 2),
            "target_columns": np.array(["S1_eV", "S2_eV"])}


def test_control_files_and_configs():
    pytest.importorskip("yaml")
    from build_qm8_controls import LR, RAW_UMA, choose_holdout, control_config, full_gw_config, tiled, training_file

    pool = [str(i) for i in range(10)]
    held = choose_holdout(pool, {"0", "1", "2"}, 4, seed=0)
    assert len(held) == 4 and not {"0", "1", "2"} & set(held) and held == choose_holdout(pool, {"0", "1", "2"}, 4, seed=0)
    with pytest.raises(ValueError):
        choose_holdout(pool, set(pool[:8]), 3, seed=0)
    rows = tiled(["a", "b", "c"], 8)
    assert len(rows) == 8 and rows.count("a") == 3 and rows.count("c") == 2

    packed = _packed(["1", "2", "3"], [2, 1, 3], ["train", "val", "test"])
    index = {"1": 0, "2": 1, "3": 2}
    cc2 = {"1": (4.0, 5.0), "2": (6.0, 7.0), "3": (8.0, 9.0)}
    out = training_file(["1", "1", "3"], ["2"], packed, index, cc2)
    assert out["split"].tolist() == ["train", "train", "train", "val"]
    assert out["targets"].tolist() == [[4.0, 5.0], [4.0, 5.0], [8.0, 9.0], [6.0, 7.0]]
    assert out["atom_offsets"].tolist() == [0, 2, 4, 7, 8]

    template = {"model": {"checkpoint_path": RAW_UMA, "readout": "rich"}, "dataset": {"packed_path": "q.npz"},
                "targets": {"columns": ["S1_eV", "log1p_S1_f"]},
                "training": {"init_checkpoint": "gw.pt", "epochs": 2, "batch_size": 64, "backbone_lr": 5e-5, "head_lr": 2e-4},
                "wandb": {"name": "x", "tags": ["a"]}, "aux": {"packed_path": "aux.npz"},
                "shots": {"packed_path": "SHOTS", "head": "copy", "batch_size": 8},
                "post_inference": [{"pool_path": "pool.npz", "out_csv": "x.csv", "fidelity": "shots"}]}
    cfg = control_config(template, "ctrl_hi_d0_k25", "c.npz", "hi", "runs/q", "pool.npz")
    assert "aux" not in cfg and "shots" not in cfg and "init_checkpoint" not in cfg["training"]
    assert cfg["model"]["checkpoint_path"] == RAW_UMA and cfg["targets"]["columns"] == ["S1_eV", "S2_eV"]
    t = cfg["training"]
    assert (t["backbone_lr"], t["head_lr"]) == LR["hi"] and (t["epochs"], t["batch_size"]) == (2, 8)
    assert t["checkpoint_metric"] == "last_epoch" and t["checkpoint_path"] == "checkpoints/fewshot_qm8/ctrl_hi_d0_k25.pt"
    assert cfg["post_inference"] == [{"pool_path": "pool.npz", "out_csv": "runs/q/qm8_ctrl_hi_d0_k25.csv"}]
    assert cfg["dataset"]["packed_path"] == "c.npz" and template["training"]["init_checkpoint"] == "gw.pt"
    full = full_gw_config(template, "full.npz", "runs/q", "pool.npz")
    assert full["training"]["init_checkpoint"] == "gw.pt" and full["shots"] == {"packed_path": "full.npz", "head": "copy", "batch_size": 32}
    assert [i.get("fidelity") for i in full["post_inference"]] == ["shots", None]
    assert full["post_inference"][0]["out_csv"] == "runs/q/qm8_full_gw.csv"


def test_evaluate_returns_nan_on_an_empty_split():
    pytest.importorskip("torch")
    from train_uma_qm9gwbse import evaluate

    class Model:
        def eval(self):
            return self

    metrics = evaluate(Model(), [], ("S1_eV", "S2_eV"), {}, "cpu")
    assert metrics["molecules"] == 0 and np.isnan(metrics["loss"])


def test_report_control_arms_and_label_efficiency():
    pytest.importorskip("sklearn")
    from fewshot_qm8_report import compare_arms, expected_outputs, labels_to_match

    rng = np.random.default_rng(0)
    gw = np.sort(rng.uniform(4.0, 9.0, size=(300, 2)), axis=1)
    x = rng.normal(size=(300, 4))
    y = gw + 0.3 + 0.2 * x[:, :1]               # an offset plus a feature-dependent term
    p0 = gw + rng.normal(0.0, 0.02, size=gw.shape)
    held, shot = slice(0, 200), slice(200, 300)
    draws = [{"p0_shot": p0[shot], "y_shot": y[shot], "xu_shot": x[shot], "finetune": y[held] + 0.01,
              "uma_finetune": y[held] + 0.05}]
    rows = compare_arms(p0[held], y[held], draws, xu_held=x[held])
    assert rows["uma_finetune"]["E_agg_eV"] == pytest.approx(0.05)
    assert rows["uma_finetune"]["minus_finetune_eV"] == pytest.approx(0.04)
    assert rows["feature_ridge_uma"]["E_agg_eV"] < 0.05 < rows["affine_per_state"]["E_agg_eV"]
    assert "probe_uma" in rows and "feature_ridge" not in rows
    no_ctrl = compare_arms(p0[held], y[held], [{**draws[0], "uma_finetune": None}])
    assert "uma_finetune" not in no_ctrl

    curve = [(25, 0.40), (100, 0.30), (400, 0.20)]
    assert labels_to_match(curve, 0.25) == pytest.approx(200.0)
    assert labels_to_match(curve, 0.50) == 25.0 and labels_to_match(curve, 0.10) is None
    paths = expected_outputs(Path("r"), [25], 2, {"25": "hi"})
    assert Path("r/qm8_ctrl_hi_d1_k25.csv") in paths and Path("r/qm8_full_uma.csv") in paths
    assert Path("r/qm8_ctrl_MISSING_d0_k100.csv") in expected_outputs(Path("r"), [100], 1, {})


def test_pi_system_components():
    from separability_real_report import components

    assert components(6, [(0, 1), (1, 2), (4, 5)]) == [[0, 1, 2], [4, 5]]
    assert components(3, []) == []


def test_pi_systems_from_geometry():
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from separability_real_report import pi_systems

    def sizes(smiles):
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        AllChem.EmbedMolecule(mol, randomSeed=7)
        numbers = np.array([a.GetAtomicNum() for a in mol.GetAtoms()])
        return [len(c) for c in pi_systems(numbers, mol.GetConformer().GetPositions())]

    assert sizes("c1ccccc1Cc1ccccc1") == [6, 6]       # diphenylmethane: two separate rings
    assert sizes("C=Cc1ccccc1") == [8]                # styrene: one conjugated system
    assert sizes("CCCC") == []


def test_adjusted_effect_and_verdict():
    from separability_real_report import adjusted_effect, analyse, verdict

    rng = np.random.default_rng(1)
    n = 400
    multi = rng.random(n) < 0.3
    heavy = rng.integers(5, 40, n)
    sets = list(rng.choice(["PC9", "OE62L", "OE62H"], n))
    y = 0.1 + 0.05 * multi + 0.001 * heavy + rng.normal(0, 0.01, n)
    effect = adjusted_effect(y, multi, heavy, sets, n_boot=200)
    assert effect["coef_eV"] == pytest.approx(0.05, abs=0.005) and effect["ci95"][0] > 0.03

    n_chrom = np.where(multi, 2, 1)
    err = np.where(multi, 0.15, 0.0) + rng.normal(0, 0.05, n)
    res = analyse(err, n_chrom, heavy, sets, np.full(n, 0.5))
    assert res["pooled_primary"]["2+"]["n"] == int(multi.sum()) and res["pooled_primary"]["0"]["n"] == 0
    assert verdict(res)["decision"] == "fund_d3_step2"
    flat = analyse(rng.normal(0, 0.05, n), n_chrom, heavy, sets, np.full(n, 0.5))
    assert verdict(flat)["decision"] == "close_d3_as_limitation"
