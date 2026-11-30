"""Tests for the wave H pieces (TASK-344): the shots head, same-conformer packing, QM8 CC2 shot sets,
the recalibration comparison, the dimer pool and the inference / smoke config helpers."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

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


def test_shots_head_starts_as_a_copy_and_leaves_the_gw_head_alone():
    torch = pytest.importorskip("torch")
    pytest.importorskip("yaml")
    from train_uma_qm9gwbse import UMAExcitedState

    class Backbone(torch.nn.Module):
        def __init__(self, channels: int = 8):
            super().__init__()
            self.embed = torch.nn.Linear(1, channels)
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(channels, channels), torch.nn.Linear(channels, channels)])

        def forward(self, batch):
            x = self.embed(batch.atomic_numbers.float().unsqueeze(1)).unsqueeze(1).repeat(1, 9, 1)
            for block in self.blocks:
                x = torch.tanh(block(x))
            return {"node_embedding": x, "batch": batch.batch}

    batch = SimpleNamespace(atomic_numbers=torch.tensor([6, 1, 1, 8, 1]), batch=torch.tensor([0, 0, 0, 1, 1]),
                            natoms=torch.tensor([3, 2]))
    columns = ("S1_eV", "log1p_S1_f", "S2_eV", "log1p_S2_f")
    model = UMAExcitedState(Backbone(), columns, [5.0, 0.1, 6.0, 0.2], [1.0, 0.05, 1.5, 0.1], embed_dim=8,
                            head_hidden=16, readout="rich", readout_layers=1)
    with pytest.raises(ValueError):
        model(batch, fidelity="shots")
    with torch.no_grad():
        for p in model.energy_head.out[-1].parameters():
            p.normal_()
    model.add_shots_head()
    assert model.shots_head in model.heads()
    gw = model(batch).detach()
    assert torch.allclose(model(batch, fidelity="shots"), gw)
    with torch.no_grad():
        model.shots_head.out[-1].bias.add_(1.0)
    shots = model(batch, fidelity="shots").detach()
    assert torch.allclose(model(batch), gw)                      # the GW head did not move
    assert torch.allclose(shots[:, [0, 2]], gw[:, [0, 2]] + torch.tensor([1.0, 1.5]))  # bias x target std
    assert torch.allclose(shots[:, [1, 3]], gw[:, [1, 3]])       # oscillator columns are shared
    assert any(k.startswith("shots_head.") for k in model.state_dict())
    plain = UMAExcitedState(Backbone(), ("S1_eV",), [1.0], [1.0], embed_dim=8, head_hidden=16)
    with pytest.raises(ValueError):
        plain.add_shots_head()
    with pytest.raises(ValueError):
        plain(batch, fidelity="shots")


def test_kabsch_rmsd_ignores_rigid_motion():
    from build_xtb_packed import kabsch_rmsd

    rng = np.random.default_rng(1)
    a = rng.normal(size=(7, 3))
    angle = 0.7
    rot = np.array([[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]])
    assert kabsch_rmsd(a, a @ rot + np.array([3.0, -2.0, 5.0])) == pytest.approx(0.0, abs=1e-9)
    moved = a.copy()
    moved[0, 0] += 0.7
    assert 0.0 < kabsch_rmsd(a, moved) <= 0.7 / np.sqrt(7) + 1e-9


def test_assemble_keeps_rmsd_and_pool_subset_follows_the_requested_order():
    from build_xtb_packed import assemble, pool_subset

    arrays = _packed(["1", "2", "3"], [2, 3, 1], ["train", "val", "test"])
    built = {0: (np.array([6, 1], dtype=np.uint8), np.zeros((2, 3))), 2: (np.array([8], dtype=np.uint8), np.ones((1, 3)))}
    out = assemble(arrays, built, {0: 0.05, 2: 0.2})
    assert out["molecule_key"].tolist() == ["1", "3"] and out["split"].tolist() == ["train", "test"]
    assert out["atom_offsets"].tolist() == [0, 2, 3] and out["source_row"].tolist() == [0, 2]
    assert np.allclose(out["rmsd_to_source"], [0.05, 0.2])
    assert "rmsd_to_source" not in assemble(arrays, built)
    records = pool_subset(out, ["3", "9", "1"])
    assert [r[0] for r in records] == ["3", "1"]
    assert records[0][1].tolist() == [8] and np.allclose(records[0][2], 1.0)


def test_qm8_parsing_roles_and_configs():
    pytest.importorskip("yaml")
    from build_qm8_shots import (HARTREE_EV, assign_roles, geometry_check, pack_molecules, parse_cc2_rows,
                                 parse_sdf_geometries, run_config, split_sha256)

    rows = [["gdb9_index", "E1-CC2", "E2-CC2", "f1-CC2"], ["1.0e+00", "0.30", "0.25", "0.1"], ["3.0e+00", "0.2", "0.4", "0"], []]
    cc2 = parse_cc2_rows(rows)
    assert set(cc2) == {"1", "3"}
    assert cc2["1"] == pytest.approx((0.25 * HARTREE_EV, 0.30 * HARTREE_EV))  # sorted ascending
    with pytest.raises(ValueError):
        parse_cc2_rows([["smiles", "E1-CC2", "E2-CC2"]])
    sdf = ("gdb 1\t157.7\n OpenBabel\n\n  2  1  0  0  0  0  0  0  0  0999 V2000\n"
           "   -0.0127    1.0858    0.0080 C   0  0  0\n    0.0022   -0.0060    0.0020 H   0  0  0\n  1  2  1  0\nM  END\n$$$$\n"
           "gdb 3\t1.0\n OpenBabel\n\n  1  0  0  0  0  0  0  0  0  0999 V2000\n    1.0000    2.0000    3.0000 O   0  0  0\nM  END\n$$$$\n")
    geoms = parse_sdf_geometries(sdf)
    assert geoms["1"][0].tolist() == [6, 1] and geoms["3"][1].tolist() == [[1.0, 2.0, 3.0]]

    packed = _packed(["1", "2", "3", "4"], [2, 1, 1, 1], ["train", "train", "val", "test"])
    packed["numbers"] = np.array([6, 1, 7, 8, 9], dtype=np.uint8)
    packed["positions"][0:2] = geoms["1"][1]
    packed["positions"][3] = [1.0, 2.0, 3.0]
    roles = assign_roles({"1": 0, "3": 0, "4": 0, "99": 0}, packed["molecule_key"].tolist(), packed["split"].tolist())
    assert roles == {"shot_pool": ["1"], "dev": ["3"], "test": ["4"]}
    assert split_sha256(roles) == split_sha256({"shot_pool": [], "dev": ["3"], "test": ["4"]})
    assert split_sha256(roles) != split_sha256({"dev": ["4"], "test": ["3"]})
    index = {k: i for i, k in enumerate(packed["molecule_key"].tolist())}
    check = geometry_check(geoms, packed, index, ["1", "3"])
    assert check["compared"] == 2 and check["same_composition"] == 2 and check["same_frame_within_0.01_A"] == 2

    shots = pack_molecules(["3", "1"], packed, index, {"1": (4.0, 5.0), "3": (6.0, 7.0)})
    assert shots["molecule_key"].tolist() == ["3", "1"] and shots["atom_offsets"].tolist() == [0, 1, 3]
    assert shots["targets"].tolist() == [[6.0, 7.0], [4.0, 5.0]] and shots["target_columns"].tolist() == ["S1_eV", "S2_eV"]
    assert "targets" not in pack_molecules(["3"], packed, index)

    template = {"training": {}, "wandb": {"name": "x"}, "shots": {"packed_path": "SHOTS", "head": "copy"}, "post_inference": []}
    control = run_config(template, "k0", None, "runs/q", "pool.npz")
    assert "shots" not in control and control["post_inference"] == [{"pool_path": "pool.npz", "out_csv": "runs/q/qm8_k0.csv"}]
    run = run_config(template, "d0_k25", "s.npz", "runs/q", "pool.npz")
    assert run["shots"] == {"packed_path": "s.npz", "head": "copy"}
    assert run["post_inference"][0] == {"pool_path": "pool.npz", "out_csv": "runs/q/qm8_d0_k25.csv", "fidelity": "shots"}
    assert run["post_inference"][1]["out_csv"] == "runs/q/qm8gw_d0_k25.csv" and "fidelity" not in run["post_inference"][1]
    assert run["training"]["checkpoint_path"] == "checkpoints/fewshot_qm8/d0_k25.pt" and template["shots"]["packed_path"] == "SHOTS"


def test_recalibration_arms_recover_a_pure_offset():
    pytest.importorskip("sklearn")
    from fewshot_qm8_report import compare_arms

    rng = np.random.default_rng(0)
    gw = np.sort(rng.uniform(4.0, 9.0, size=(300, 2)), axis=1)
    y = gw + np.array([0.3, 0.3])                       # a constant fidelity offset
    p0 = gw + rng.normal(0.0, 0.02, size=gw.shape)      # the model's GW-level prediction
    held, shot = slice(0, 200), slice(200, 300)
    draws = [{"p0_shot": p0[shot][:k], "y_shot": y[shot][:k], "finetune": y[held] + 0.01} for k in (40, 100)]
    rows = compare_arms(p0[held], y[held], draws)
    assert rows["k0"]["E_agg_eV"] == pytest.approx(0.3, abs=0.01)
    assert rows["finetune"]["E_agg_eV"] == pytest.approx(0.01)
    for arm in ("shift_global", "shift_per_state", "affine_per_state"):
        assert rows[arm]["E_agg_eV"] < 0.03
        assert rows[arm]["share_of_finetune_gain"] > 0.9
        assert len(rows[arm]["minus_finetune_ci95"]) == 2 and rows[arm]["minus_k0_eV"] < -0.25
    assert "feature_ridge" not in rows and len(rows["k0"]["E_agg_per_draw_eV"]) == 2


def test_dimer_pool_pieces_and_separability():
    from build_dimer_pool import choose_pairs, make_dimer
    from separability_report import separability, sorted_union

    za, zb = np.array([6, 1], dtype=np.uint8), np.array([8], dtype=np.uint8)
    pa, pb = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), np.array([[7.0, 7.0, 7.0]])
    z, pos, closest = make_dimer(za, pa, zb, pb, 50.0)
    assert z.tolist() == [6, 1, 8] and np.allclose(pos[:2], pa)
    assert np.allclose(pos[2], [50.5, 0.0, 0.0]) and closest == pytest.approx(49.5)
    pairs, selfs = choose_pairs(np.arange(10, 30), 15, 4, seed=0)
    assert len(pairs) == 15 and all(a != b for a, b in pairs) and len({frozenset(p) for p in pairs}) == 15
    assert len(set(selfs)) == 4 and choose_pairs(np.arange(10, 30), 15, 4, seed=0) == (pairs, selfs)

    a = np.array([[1.0, 2.0, 3.0, 4.0, 5.0]])
    b = np.array([[1.5, 2.5, 9.0, 9.5, 9.9]])
    union = sorted_union(a, b)
    assert union.tolist() == [[1.0, 1.5, 2.0, 2.5, 3.0]]
    n = np.array([10.0])
    exact = separability(union, a, b, n, n)
    assert exact["vs_union_S_agg_eV"] == pytest.approx(0.0) and exact["n"] == 1
    pooled = separability(np.sort(0.5 * (a + b), axis=1), a, b, n, n)   # a mean-pooling model
    assert pooled["vs_weighted_mean_S_agg_eV"] == pytest.approx(0.0)
    assert pooled["vs_union_S_agg_eV"] == pytest.approx(pooled["union_vs_weighted_mean_S_agg_eV"]) and pooled["vs_union_S1_signed_eV"] > 0


def test_inference_and_smoke_configs(tmp_path):
    pytest.importorskip("yaml")
    from make_inference_config import inference_config, smoke_config, subset_packed, truncate_file

    packed = _packed(["1", "2", "3", "4"], [2, 3, 1, 2], ["train", "val", "train", "val"])
    sub = subset_packed(packed, np.array([1, 3]))
    assert sub["molecule_key"].tolist() == ["2", "4"] and sub["atom_offsets"].tolist() == [0, 3, 5]
    assert np.allclose(sub["positions"][:3], packed["positions"][2:5]) and sub["target_columns"].tolist() == ["S1_eV", "S2_eV"]
    np.savez(tmp_path / "aux.npz", **packed)
    pool = {k: v for k, v in packed.items() if k in ("numbers", "positions", "atom_offsets", "molecule_key")}
    np.savez(tmp_path / "pool.npz", **pool)
    cut = np.load(truncate_file(str(tmp_path / "aux.npz"), tmp_path / "s" / "aux.npz", 1))
    assert cut["molecule_key"].tolist() == ["1", "2"] and cut["split"].tolist() == ["train", "val"]

    config = {"training": {"epochs": 40, "batch_size": 64, "init_checkpoint": "a.pt"}, "dataset": {"packed_path": "q.npz"},
              "wandb": {"enabled": True}, "aux": {"packed_path": str(tmp_path / "aux.npz"), "batch_size": 32},
              "shots": {"packed_path": "s.npz"},
              "post_inference": [{"pool_path": str(tmp_path / "pool.npz"), "out_csv": "x.csv", "fidelity": "shots"}]}
    inf = inference_config(config, str(tmp_path / "pool.npz"), ["a.pt", "b.pt"], ["a.csv", "b.csv"])
    assert inf["inference"]["checkpoint_paths"] == ["a.pt", "b.pt"] and inf["wandb"]["enabled"] is False
    assert not {"post_inference", "shots"} & set(inf) and "init_checkpoint" not in inf["training"]
    assert "shots" in config and config["training"]["init_checkpoint"] == "a.pt"
    with pytest.raises(ValueError):
        inference_config(config, "p.npz", ["a.pt"], [])

    smoke = smoke_config(config, str(tmp_path / "smoke"), molecules=1, pool_molecules=2)
    t = smoke["training"]
    assert (t["device"], t["epochs"], t["batch_size"]) == ("cpu", 1, 8) and t["init_checkpoint"] == "a.pt"
    assert smoke["dataset"]["max_molecules"] == {"train": 1, "val": 1, "test": 1} and smoke["wandb"]["enabled"] is False
    assert np.load(smoke["aux"]["packed_path"])["molecule_key"].tolist() == ["1", "2"]
    item = smoke["post_inference"][0]
    assert np.load(item["pool_path"])["molecule_key"].tolist() == ["1", "2"] and item["fidelity"] == "shots"
    smoke_inf = smoke_config(inf, str(tmp_path / "smoke2"), molecules=1, pool_molecules=3)
    assert smoke_inf["inference"]["checkpoint_paths"] == ["a.pt"]
    assert np.load(smoke_inf["inference"]["pool_path"])["molecule_key"].tolist() == ["1", "2", "3"]
