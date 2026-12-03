"""Tests for the wave J pieces: simulator heads and the QM8 simulator-count pilot (TASK-364), the follow-up
controls (TASK-363) and the hygiene fixes (TASK-365)."""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_fidelity_heads_start_as_copies_and_load_strictly():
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

    def build():
        return UMAExcitedState(Backbone(), ("S1_eV", "log1p_S1_f", "S2_eV", "log1p_S2_f"), [5.0, 0.1, 6.0, 0.2],
                               [1.0, 0.05, 1.5, 0.1], embed_dim=8, head_hidden=16, readout="rich", readout_layers=1)

    batch = SimpleNamespace(atomic_numbers=torch.tensor([6, 1, 1, 8, 1]), batch=torch.tensor([0, 0, 0, 1, 1]),
                            natoms=torch.tensor([3, 2]))
    model = build()
    assert not any(k.startswith("fidelity_heads.") for k in model.state_dict())  # older checkpoints still load
    with pytest.raises(ValueError):
        model(batch, fidelity="cam")
    with torch.no_grad():
        for p in model.energy_head.out[-1].parameters():
            p.normal_()
    model.add_fidelity_head("cam")
    model.add_fidelity_head("pbe0tz")
    for reserved in ("gw", "shots", "cam"):
        with pytest.raises(ValueError):
            model.add_fidelity_head(reserved)
    assert len(model.heads()) == 4 and model.fidelity_heads["cam"] in model.heads()
    gw = model(batch).detach()
    assert torch.allclose(model(batch, fidelity="cam"), gw)
    with torch.no_grad():
        model.fidelity_heads["cam"].out[-1].bias.add_(1.0)
    cam = model(batch, fidelity="cam").detach()
    assert torch.allclose(model(batch), gw) and torch.allclose(model(batch, fidelity="pbe0tz"), gw)
    assert torch.allclose(cam[:, [0, 2]], gw[:, [0, 2]] + torch.tensor([1.0, 1.5]))  # bias x target std
    assert torch.allclose(cam[:, [1, 3]], gw[:, [1, 3]])                             # oscillator columns are shared

    # A later stage adds the heads the checkpoint holds, loads it, then adds its own head.
    later = build()
    later.add_fidelity_head("cam")
    later.add_fidelity_head("pbe0tz")
    later.load_state_dict(model.state_dict())
    later.add_shots_head()
    assert torch.allclose(later(batch, fidelity="cam"), cam) and torch.allclose(later(batch, fidelity="shots"), gw)
    with pytest.raises(RuntimeError):
        build().load_state_dict(model.state_dict())  # the heads must be declared


def test_protocol_parsing_and_wave_j_configs():
    pytest.importorskip("yaml")
    from build_qm8_shots import HARTREE_EV
    from build_wave_j import SOURCES, long_control_config, noreplay_config, parse_protocol_rows, source_config, target_config

    header = ["gdb9_index", "E1-CC2", "E2-CC2", "f1-CC2", "f2-CC2", "E1-PBE0", "E2-PBE0", "f1-PBE0", "f2-PBE0",
              "E1-PBE0", "E2-PBE0", "f1-PBE0", "f2-PBE0", "E1-CAM", "E2-CAM", "f1-CAM", "f2-CAM"]
    row = ["7.0", "0.3", "0.4", "0", "0", "0.31", "0.29", "0", "0", "0.33", "0.35", "0", "0", "0.37", "0.36", "0", "0"]
    table = parse_protocol_rows([header, row, []])
    assert set(table) == {"pbe0svp", "pbe0tz", "cam"}
    assert table["pbe0svp"]["7"] == pytest.approx((0.29 * HARTREE_EV, 0.31 * HARTREE_EV))  # sorted ascending
    assert table["pbe0tz"]["7"] == pytest.approx((0.33 * HARTREE_EV, 0.35 * HARTREE_EV))
    assert table["cam"]["7"] == pytest.approx((0.36 * HARTREE_EV, 0.37 * HARTREE_EV))
    with pytest.raises(ValueError):
        parse_protocol_rows([header[:13] + ["E1-X", "E2-X", "f1", "f2"], row])

    template = {"model": {"checkpoint_path": "raw.pt", "readout": "rich"}, "dataset": {"packed_path": "q.npz"},
                "targets": {"columns": ["S1_eV", "log1p_S1_f", "S2_eV", "log1p_S2_f"]},
                "training": {"init_checkpoint": "gw.pt", "epochs": 2, "batch_size": 64, "backbone_lr": 5e-5, "head_lr": 2e-4},
                "wandb": {"name": "x", "group": "g", "tags": ["a"]}, "aux": {"packed_path": "aux.npz"},
                "shots": {"packed_path": "SHOTS", "columns": ["S1_eV", "S2_eV"], "head": "copy", "batch_size": 8},
                "post_inference": [{"pool_path": "pool.npz", "out_csv": "x.csv", "fidelity": "shots"}]}
    src = source_config(template, "src_all", SOURCES["src_all"], "data/mf", "runs/mf", "pool.npz")
    assert "shots" not in src and src["training"]["init_checkpoint"] == "gw.pt"
    assert src["training"]["checkpoint_path"] == "checkpoints/multifid_qm8/src_all.pt"
    assert [h["name"] for h in src["fidelity_heads"]] == ["cam", "pbe0svp", "pbe0tz"]
    assert src["fidelity_heads"][0] == {"name": "cam", "packed_path": "data/mf/src_cam.npz", "columns": ["S1_eV", "S2_eV"],
                                        "weight": 1.0, "batch_size": 32}
    assert [i.get("fidelity") for i in src["post_inference"]] == [None, "cam", "pbe0svp", "pbe0tz"]
    assert src["post_inference"][1]["out_csv"] == "runs/mf/pool_src_all_cam.csv"
    rep = source_config(template, "src_rep", SOURCES["src_rep"], "data/mf", "runs/mf", "pool.npz")
    assert "fidelity_heads" not in rep and len(rep["post_inference"]) == 1

    tgt = target_config(template, "cc2_all_d0_k25", "d0_k25.npz", "src_all", "runs/mf", "pool.npz")
    assert tgt["training"]["init_checkpoint"] == "checkpoints/multifid_qm8/src_all.pt"
    assert tgt["fidelity_heads"] == [{"name": h, "in_checkpoint": True} for h in ("cam", "pbe0svp", "pbe0tz")]
    assert tgt["shots"]["packed_path"] == "d0_k25.npz" and tgt["shots"]["head"] == "copy"
    assert tgt["post_inference"] == [{"pool_path": "pool.npz", "out_csv": "runs/mf/cc2_all_d0_k25.csv", "fidelity": "shots"},
                                     {"pool_path": "pool.npz", "out_csv": "runs/mf/gw_cc2_all_d0_k25.csv"}]
    plain = target_config(template, "cam_gw_d0_k25", "cam.npz", None, "runs/mf", "pool.npz")
    assert plain["training"]["init_checkpoint"] == "gw.pt" and "fidelity_heads" not in plain
    assert template["shots"]["packed_path"] == "SHOTS" and template["wandb"]["tags"] == ["a"]

    long = long_control_config(template, "ctrlx_hi_d0_k400", "c.npz", "runs/q", "pool.npz")
    t = long["training"]
    assert (t["epochs"], t["batch_size"], t["checkpoint_metric"]) == (16, 8, "val_energy_eV_mae")
    assert "init_checkpoint" not in t and t["scheduler"]["warmup_epochs"] == 1.0 and "shots" not in long
    assert long["post_inference"] == [{"pool_path": "pool.npz", "out_csv": "runs/q/qm8_ctrlx_hi_d0_k400.csv"}]
    nr = noreplay_config(template, "nr_d0_k25", "s.npz", "runs/q", "pool.npz")
    assert nr["training"]["shots_only"] is True and nr["training"]["init_checkpoint"] == "gw.pt" and "aux" in nr
    assert [i["out_csv"] for i in nr["post_inference"]] == ["runs/q/qm8_nr_d0_k25.csv", "runs/q/qm8gw_nr_d0_k25.csv"]
    assert "shots_only" not in template["training"]


def test_smoke_config_shrinks_trained_fidelity_heads(tmp_path):
    pytest.importorskip("yaml")
    from make_inference_config import smoke_config

    config = {"training": {"epochs": 2, "batch_size": 64}, "dataset": {"packed_path": "q.npz"},
              "fidelity_heads": [{"name": "cam", "packed_path": "src_cam.npz", "batch_size": 32},
                                 {"name": "pbe0tz", "in_checkpoint": True}]}
    smoke = smoke_config(config, str(tmp_path / "s"))
    assert smoke["fidelity_heads"] == [{"name": "cam", "packed_path": "src_cam.npz", "batch_size": 8},
                                       {"name": "pbe0tz", "in_checkpoint": True}]
    assert config["fidelity_heads"][0]["batch_size"] == 32


def test_multifid_arms_contrasts_and_gate():
    pytest.importorskip("sklearn")
    from multifid_qm8_report import arm_errors, contrast, contrasts, gate

    rng = np.random.default_rng(0)
    n = 240
    x = rng.normal(size=(n, 3))
    base = np.sort(rng.uniform(4.0, 9.0, size=(n, 2)), axis=1)
    y = base + 0.3 + 0.2 * x[:, :1]                      # an offset plus a feature-dependent term
    held, shot = slice(0, 160), slice(160, 240)
    noise = rng.normal(size=(n, 3))
    draws = [{"y_shot": y[shot],
              "ridge": {"ridge_good": (base[shot], base[held], x[shot], x[held]),
                        "ridge_noise": (base[shot], base[held], noise[shot], noise[held])},
              "pred": {"finetune_a": y[held][:, ::-1] + 0.01}}]  # unsorted on purpose
    err = arm_errors(y[held], draws)
    assert err["ridge_good"].shape == (160, 2) and err["ridge_good"].mean() < 0.02 < err["ridge_noise"].mean()
    assert err["finetune_a"].mean() == pytest.approx(0.01)
    c = contrast(err, "ridge_good", "ridge_noise")
    assert c["diff_eV"] < 0 and c["ci95"][1] < 0 and c["ratio"] < 0.5
    assert contrast(err, "ridge_good", "absent") is None

    low, high = np.full((50, 2), 0.10), np.full((50, 2), 0.20)
    jitter = rng.normal(0, 0.001, (50, 2))
    cc2 = {"finetune_all": low + jitter, "ridge_gw": high, "finetune_gw": low + 0.02, "ridge_all": low, "ridge_rep": high}
    cam = {"finetune_pbe": low + jitter, "finetune_gw": high, "ridge_gw": high}
    report = {"targets": {"cc2": {"k": {k: {"contrasts": contrasts(cc2, "all")} for k in ("25", "100")}},
                          "cam": {"k": {k: {"contrasts": contrasts(cam, "pbe")} for k in ("25", "100")}}}}
    assert "finetune_all_vs_ridge_gw" in report["targets"]["cc2"]["k"]["25"]["contrasts"]
    assert gate(report)["decision"] == "fund_method_work"
    # 5% below the ridge is significant but misses the 0.9x bar: G1 fails
    cc2_small = {**cc2, "finetune_all": high * 0.95 + jitter, "finetune_gw": high}
    report["targets"]["cc2"]["k"]["25"]["contrasts"] = contrasts(cc2_small, "all")
    verdict = gate(report)
    assert verdict["G1_cc2_finetune_all_at_most_0.9x_ridge_gw"] is False and verdict["G2_cc2_attribution"] is True
    assert verdict["decision"] == "close_as_transfer_benchmark"
    del report["targets"]["cam"]["k"]["100"]              # a missing contrast fails its gate
    assert gate(report)["G3_cam_second_family"] is False


def test_fewshot_report_follow_up_arms(tmp_path):
    pytest.importorskip("sklearn")
    from fewshot_qm8_report import compare_arms, labels_to_match, training_curve

    rng = np.random.default_rng(0)
    gw = np.sort(rng.uniform(4.0, 9.0, size=(120, 2)), axis=1)
    y = gw + 0.3
    held, shot = slice(0, 80), slice(80, 120)
    draws = [{"p0_shot": gw[shot], "y_shot": y[shot], "finetune": y[held] + 0.01, "uma_finetune": y[held] + 0.08,
              "uma_finetune_long": y[held] + 0.05, "finetune_noreplay": y[held] + 0.02}]
    rows = compare_arms(gw[held], y[held], draws)
    assert rows["uma_finetune_long"]["E_agg_eV"] == pytest.approx(0.05)
    assert rows["finetune_noreplay"]["minus_finetune_eV"] == pytest.approx(0.01)
    assert "uma_finetune_long" not in compare_arms(gw[held], y[held], [{**draws[0], "uma_finetune_long": None}])
    best = [(25, 0.40), (400, min(0.20, 0.15)), (1600, 0.10)]  # the better of the short and the long control
    assert labels_to_match(best, 0.15) == pytest.approx(400.0)

    path = tmp_path / "ctrlx.metrics.csv"
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "val_energy_eV_mae"])
        writer.writerows([[1, 0.4], [2, 0.3], [3, 0.2], [4, 0.21]])
    assert training_curve(path) == {"epochs": 4, "best_epoch": 3, "val_mae_best": 0.2, "val_mae_last": 0.21, "val_mae_at_half": 0.3}
    assert training_curve(tmp_path / "absent.csv") is None


def test_part_metrics_counts_abstentions(tmp_path):
    from production_metrics import part_metrics, scored_metrics

    columns = ["T1_eV", "T2_eV"]
    target = {"a": (1.0, 2.0), "b": (2.0, 3.0), "c": (-0.7, 1.0)}   # c: a negative reference, as in KNOW-358
    preds = {"fam1": {"a": (1.1, 2.1), "b": (2.1, 3.1), "c": (-0.6, 1.1)},
             "fam2": {"a": (0.9, 1.9), "b": (2.3, 3.3), "c": (-0.8, 0.9)}}
    families = []
    for name, table in preds.items():
        path = tmp_path / f"{name}_s17.csv"
        with open(path, "w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["molecule_key", *(f"target_{c}" for c in columns), *(f"prediction_{c}" for c in columns)])
            for key, values in table.items():
                writer.writerow([key, *target[key], *values])
        families.append({"family": name, "weight": 0.5, "seeds": [17], "test": str(tmp_path / (name + "_s{seed}.csv"))})
    out = part_metrics(families, columns)
    blend = out["blend"]
    assert out["n"] == 3 and (blend["n_scored"], blend["n_abstained"]) == (2, 1) and blend["abstained_keys"] == ["c"]
    assert blend["agg_mae_eV"] == pytest.approx(0.1)          # a: 0.0, b: 0.2 on both states
    assert blend["unguarded"]["n_scored"] == 3 and blend["unguarded"]["agg_mae_eV"] == pytest.approx(0.2 / 3)
    assert out["fam2"]["n_abstained"] == 1 and out["fam2"]["agg_mae_eV"] == pytest.approx(0.2)
    empty = scored_metrics(np.full((2, 2), np.nan), np.zeros((2, 2)))
    assert empty["agg_mae_eV"] is None and empty["n_abstained"] == 2


def test_geometry_classify():
    pytest.importorskip("yaml")
    from qm8_geometry_mismatch import classify

    z = np.array([6, 1, 1, 8])
    pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.2]])
    turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert classify(z, pos @ turn.T + 3.0, z, pos, 0.05) == ("ok", pytest.approx(0.0, abs=1e-9))
    moved = pos.copy()
    moved[3, 2] += 0.5
    status, rmsd = classify(z, moved, z, pos, 0.05)
    assert status == "rmsd_above" and rmsd > 0.05
    assert classify(z[[0, 1, 3, 2]], pos, z, pos, 0.05) == ("atom_order", None)
    assert classify(np.array([6, 1, 1, 7]), pos, z, pos, 0.05) == ("composition", None)
