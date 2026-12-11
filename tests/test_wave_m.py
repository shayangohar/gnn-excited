"""Wave M (TASK-388): spin-scoped gap/ordering pairs, the Huber energy loss, the contraction readout, the
config builder and the report rules."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

JOINT = ("S1_eV", "log1p_S1_f", "S2_eV", "log1p_S2_f", "S3_eV", "log1p_S3_f", "T1_eV", "T2_eV", "T3_eV")
SINGLET = ("S1_eV", "log1p_S1_f", "S2_eV", "log1p_S2_f", "S3_eV", "log1p_S3_f")


def _joint_target(torch):
    """Correct physics: every S_n above T_n, each spin ascending. Columns as in JOINT."""
    return torch.tensor([[5.0, 0.1, 6.0, 0.0, 7.5, 0.2, 4.0, 5.5, 6.5],
                         [3.0, 0.0, 3.2, 0.3, 3.3, 0.1, 2.0, 2.9, 3.25]])


def _old_loss(torch, prediction, target, columns, gap_weight, ordering_weight):
    """The loss as it was before TASK-388, written out."""
    import torch.nn.functional as F

    from gnn_excited.losses import target_layout

    energy, oscillator = target_layout(columns)
    pe, te = prediction[:, list(energy)], target[:, list(energy)]
    total = F.mse_loss(pe, te) + F.mse_loss(prediction[:, list(oscillator)], target[:, list(oscillator)])
    total = total + gap_weight * F.mse_loss(pe[:, 1:] - pe[:, :-1], te[:, 1:] - te[:, :-1])
    return total + ordering_weight * F.relu(pe[:, :-1] - pe[:, 1:]).pow(2).mean()


def test_adjacent_pairs_by_scope():
    from gnn_excited.losses import adjacent_pairs

    interleaved = adjacent_pairs(JOINT, "interleaved")
    assert [(JOINT[i], JOINT[j]) for i, j in interleaved] == [
        ("S1_eV", "T1_eV"), ("T1_eV", "S2_eV"), ("S2_eV", "T2_eV"), ("T2_eV", "S3_eV"), ("S3_eV", "T3_eV")]
    spin = adjacent_pairs(JOINT, "spin")
    assert [(JOINT[i], JOINT[j]) for i, j in spin] == [
        ("S1_eV", "S2_eV"), ("S2_eV", "S3_eV"), ("T1_eV", "T2_eV"), ("T2_eV", "T3_eV")]
    assert adjacent_pairs(SINGLET, "spin") == adjacent_pairs(SINGLET, "interleaved")
    assert adjacent_pairs(("E1_eV", "E2_eV"), "spin") == [(0, 1)]  # no spin prefix: one group
    with pytest.raises(ValueError):
        adjacent_pairs(JOINT, "pairs")


def test_spin_scope_gives_correct_physics_zero_ordering_penalty():
    torch = pytest.importorskip("torch")
    from gnn_excited.losses import qm9gwbse_loss

    target = _joint_target(torch)
    old = qm9gwbse_loss(target.clone(), target, JOINT, ordering_weight=1.0, return_components=True)
    assert float(old["energy_order_penalty"]) > 0.1  # the bug: a perfect prediction is penalised
    new = qm9gwbse_loss(target.clone(), target, JOINT, gap_weight=1.0, ordering_weight=1.0, ordering_scope="spin",
                        gap_scope="spin", return_components=True)
    assert float(new["energy_order_penalty"]) == 0.0 and float(new["total"]) == 0.0
    mixed = qm9gwbse_loss(target.clone(), target, JOINT, gap_weight=1.0, ordering_weight=1.0, ordering_scope="spin",
                          return_components=True)
    assert float(mixed["total"]) == 0.0  # interleaved gap pairs are unbiased: zero at a perfect prediction


def test_spin_scope_detects_an_inversion_inside_a_spin():
    torch = pytest.importorskip("torch")
    from gnn_excited.losses import qm9gwbse_loss

    target = _joint_target(torch)
    wrong = target.clone()
    wrong[0, JOINT.index("T2_eV")] = 3.0  # below T1 = 4.0
    terms = qm9gwbse_loss(wrong, target, JOINT, ordering_weight=1.0, ordering_scope="spin", return_components=True)
    assert float(terms["energy_order_penalty"]) == pytest.approx(1.0 / 8)  # (4 - 3)^2 over 2 molecules x 4 pairs
    wrong = target.clone()
    wrong[1, JOINT.index("S1_eV")] = 3.3  # above S2 = 3.2, with oscillator columns in between
    terms = qm9gwbse_loss(wrong, target, JOINT, ordering_weight=1.0, ordering_scope="spin", return_components=True)
    assert float(terms["energy_order_penalty"]) == pytest.approx(0.1 ** 2 / 8, rel=1e-4)


@pytest.mark.parametrize("columns", [JOINT, SINGLET])
def test_default_options_reproduce_the_old_loss(columns):
    torch = pytest.importorskip("torch")
    from gnn_excited.losses import qm9gwbse_loss

    generator = torch.Generator().manual_seed(0)
    prediction = torch.randn(16, len(columns), generator=generator, requires_grad=True)
    target = torch.randn(16, len(columns), generator=generator)
    new = qm9gwbse_loss(prediction, target, columns, gap_weight=0.1, ordering_weight=0.01)
    old = _old_loss(torch, prediction, target, columns, 0.1, 0.01)
    assert torch.allclose(new, old, rtol=1e-6, atol=0.0)
    grad_new, = torch.autograd.grad(new, prediction, retain_graph=True)
    grad_old, = torch.autograd.grad(old, prediction)
    assert torch.allclose(grad_new, grad_old, atol=1e-7)
    if columns is SINGLET:  # one spin: the scope does not matter
        spin = qm9gwbse_loss(prediction, target, columns, gap_weight=0.1, ordering_weight=0.01, ordering_scope="spin", gap_scope="spin")
        assert torch.equal(spin, new)


def test_scaled_huber_is_squared_error_with_linear_tails():
    torch = pytest.importorskip("torch")
    from gnn_excited.losses import qm9gwbse_loss, scaled_huber

    r = torch.tensor([[0.0, 0.05, -0.1, 0.1, 0.4, -2.0]])
    out = scaled_huber(r, 0.1)
    assert torch.allclose(out[0, :4], r[0, :4] ** 2)                       # squared error up to the join
    assert torch.allclose(out[0, 4:], torch.tensor([2 * 0.1 * 0.4 - 0.01, 2 * 0.1 * 2.0 - 0.01]))
    per_column = scaled_huber(torch.tensor([[0.3, 0.3]]), [0.1, 1.0])
    assert torch.allclose(per_column, torch.tensor([[2 * 0.1 * 0.3 - 0.01, 0.09]]))
    generator = torch.Generator().manual_seed(1)
    prediction, target = torch.randn(8, len(JOINT), generator=generator), torch.randn(8, len(JOINT), generator=generator)
    plain = qm9gwbse_loss(prediction, target, JOINT, gap_weight=0.1, ordering_weight=0.01, ordering_scope="spin")
    wide = qm9gwbse_loss(prediction, target, JOINT, gap_weight=0.1, ordering_weight=0.01, ordering_scope="spin",
                         energy_loss="huber", huber_delta=1e6, huber_gap_delta=1e6)
    assert torch.allclose(plain, wide)                                      # a join far away: the same loss
    tight = qm9gwbse_loss(prediction, target, JOINT, energy_loss="huber", huber_delta=[0.05] * 6)
    assert float(tight) < float(qm9gwbse_loss(prediction, target, JOINT))  # linear tails weigh big errors less
    with pytest.raises(ValueError):
        qm9gwbse_loss(prediction, target, JOINT, energy_loss="huber")
    with pytest.raises(ValueError):
        qm9gwbse_loss(prediction, target, JOINT, energy_loss="l1")


def _orthogonal(torch, n: int, seed: int):
    q, r = torch.linalg.qr(torch.randn(n, n, generator=torch.Generator().manual_seed(seed)))
    return q * torch.sign(torch.diagonal(r))


def test_contraction_is_unchanged_by_rotation_and_reflection_and_sees_direction():
    torch = pytest.importorskip("torch")
    pytest.importorskip("yaml")
    from train_uma_qm9gwbse import ChannelContraction, spherical_invariants

    generator = torch.Generator().manual_seed(0)
    x = torch.randn(5, 9, 6, generator=generator)
    module = ChannelContraction(channels=6, lmax=2, maps=2, pairs=4)
    assert module.out_dim == 16 and module([x, x]).shape == (5, 16)
    moved = x.clone()
    # Any orthogonal map of the 2l+1 components covers what a rotation does; -1 on l = 1 is a reflection.
    moved[:, 1:4, :] = torch.einsum("mk,nkc->nmc", -_orthogonal(torch, 3, 1), x[:, 1:4, :])
    moved[:, 4:9, :] = torch.einsum("mk,nkc->nmc", _orthogonal(torch, 5, 2), x[:, 4:9, :])
    assert torch.allclose(module([x, x]), module([moved, moved]), atol=1e-5)

    # Two channels of equal length, parallel in one atom and perpendicular in the other.
    pair = torch.zeros(2, 4, 2)
    pair[:, 1, 0] = 1.0
    pair[0, 1, 1] = 1.0
    pair[1, 2, 1] = 1.0
    assert torch.allclose(spherical_invariants(pair)[0], spherical_invariants(pair)[1])  # the norms cannot tell
    probe = ChannelContraction(channels=2, lmax=1, maps=1, pairs=1)
    with torch.no_grad():
        probe.left.copy_(torch.tensor([1.0, 0.0]).view(1, 1, 1, 2))
        probe.right.copy_(torch.tensor([0.0, 1.0]).view(1, 1, 1, 2))
    assert torch.allclose(probe([pair]).flatten(), torch.tensor([1.0, 0.0]), atol=1e-4)
    control = ChannelContraction(channels=2, lmax=1, maps=1, pairs=1, mode="wide")
    assert torch.allclose(control([pair])[0], control([pair])[1])                        # the control cannot either
    assert sum(p.numel() for p in control.parameters()) == sum(p.numel() for p in probe.parameters())
    with pytest.raises(ValueError):
        ChannelContraction(2, 1, 1, mode="other")


class _SphericalBackbone:
    """Built lazily (needs torch): two blocks giving [N, 9, C] features with direction in every order."""

    @staticmethod
    def make(torch, channels: int = 8):
        class Backbone(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.mix = torch.nn.Parameter(torch.randn(9, channels, generator=torch.Generator().manual_seed(3)))
                self.blocks = torch.nn.ModuleList([torch.nn.Linear(channels, channels), torch.nn.Linear(channels, channels)])

            def forward(self, batch):
                x = batch.atomic_numbers.float().view(-1, 1, 1) * self.mix.unsqueeze(0) / 8.0
                for block in self.blocks:
                    x = torch.tanh(block(x))
                return {"node_embedding": x, "batch": batch.batch}

        return Backbone()


def _batch(torch):
    return SimpleNamespace(atomic_numbers=torch.tensor([6, 1, 1, 8, 1]), batch=torch.tensor([0, 0, 0, 1, 1]),
                           natoms=torch.tensor([3, 2]))


@pytest.mark.parametrize("readout", ["rich_contract", "rich_wide"])
def test_contraction_readouts_train_and_keep_the_rich_behaviour(readout):
    torch = pytest.importorskip("torch")
    pytest.importorskip("yaml")
    from train_uma_qm9gwbse import UMAExcitedState

    columns = ("S1_eV", "log1p_S1_f", "S2_eV", "log1p_S2_f")
    mean, std = [5.0, 0.1, 6.0, 0.2], [1.0, 0.05, 1.5, 0.1]
    torch.manual_seed(0)
    model = UMAExcitedState(_SphericalBackbone.make(torch), columns, mean, std, embed_dim=8, head_hidden=16,
                            readout=readout, readout_layers=1, contract_pairs=4)
    assert model.rich and model.contraction.out_dim == 2 * 2 * 4
    assert model.energy_head.trunk[0].normalized_shape == (8 * 3 * 2 + 16,)
    assert any(p is model.contraction.left for head in model.heads() for p in head.parameters())  # reaches the optimizer
    assert torch.allclose(model(_batch(torch)), torch.tensor([mean, mean]))                          # zero-init output
    with torch.no_grad():
        for p in model.energy_head.out[-1].parameters():
            p.normal_()
    model(_batch(torch)).sum().backward()
    assert float(model.contraction.left.grad.abs().sum()) > 0
    model.add_shots_head()                                                                            # counts as rich
    assert model(_batch(torch), fidelity="shots").shape == (2, 4)
    plain = UMAExcitedState(_SphericalBackbone.make(torch), columns, mean, std, embed_dim=8, head_hidden=16,
                            readout="rich", readout_layers=1)
    assert plain.contraction is None and plain.energy_head.trunk[0].normalized_shape == (48,)


def test_both_contraction_modes_give_the_heads_the_same_initial_weights():
    torch = pytest.importorskip("torch")
    pytest.importorskip("yaml")
    from train_uma_qm9gwbse import UMAExcitedState

    states = []
    for readout in ("rich_contract", "rich_wide"):
        torch.manual_seed(5)
        model = UMAExcitedState(_SphericalBackbone.make(torch), ("S1_eV",), [1.0], [1.0], embed_dim=8, head_hidden=16,
                                readout=readout, readout_layers=1, contract_pairs=4)
        states.append({k: v for k, v in model.state_dict().items() if not k.startswith("backbone.")})
    assert states[0].keys() == states[1].keys()
    assert all(torch.equal(states[0][k], states[1][k]) for k in states[0])


def test_huber_values_accepts_auto_number_mapping_and_list():
    pytest.importorskip("torch")
    pytest.importorskip("yaml")
    from train_uma_qm9gwbse import huber_values

    names = ["S1_eV", "S2_eV"]
    assert huber_values("auto", names, [0.02, 0.03], "d") == [0.02, 0.03]
    assert huber_values(0.05, names, None, "d") == [0.05, 0.05]
    assert huber_values({"S2_eV": 0.2, "S1_eV": 0.1}, names, None, "d") == [0.1, 0.2]
    assert huber_values([0.1, 0.2], names, None, "d") == [0.1, 0.2]
    for bad in (None, "auto", [0.1], 0.0, [0.1, float("nan")]):
        with pytest.raises((ValueError, TypeError)):
            huber_values(bad, names, None, "d")


def _base(name: str) -> dict:
    yaml = pytest.importorskip("yaml")
    import build_wave_m as build

    return yaml.safe_load((ROOT / build.BASES[name]).read_text(encoding="utf-8"))


def test_wave_m_configs_change_only_what_each_arm_tests():
    pytest.importorskip("yaml")
    import build_wave_m as build

    configs = {arm: build.arm_config(arm, _base(arm[:2])) for arm in build.ARMS}
    outputs = [c["training"][k] for c in configs.values() for k in ("checkpoint_path", "metrics_csv_path", "summary_json_path")]
    assert len(set(outputs)) == len(outputs) and all("wave_m" in path for path in outputs)
    for arm, cfg in configs.items():
        assert cfg["evaluation"] == {"skip_test": True} and "post_inference" not in cfg
        assert cfg["training"]["seed"] == 17
        assert [tag for tag in cfg["wandb"]["tags"] if tag.startswith("TASK-")] == ["TASK-388"]
        assert cfg["wandb"]["name"] == f"wave_m_{arm}_s17"
    a, b = configs["m1a_ospin"], configs["m1b_ogspin"]
    assert (a["loss"]["ordering_scope"], a["loss"]["gap_scope"]) == ("spin", "interleaved")
    assert (b["loss"]["ordering_scope"], b["loss"]["gap_scope"]) == ("spin", "spin")
    base = _base("m1")
    assert a["training"]["epochs"] == base["training"]["epochs"] and a["model"] == base["model"] and "T5_eV" in a["targets"]["columns"]
    assert {k: v for k, v in a["loss"].items() if k not in ("ordering_scope", "gap_scope")} == base["loss"]

    c, h = configs["m2c_mse"], configs["m2h_huber"]
    base = _base("m2")
    for cfg in (c, h):
        t = cfg["training"]
        assert t["init_checkpoint"] == base["training"]["checkpoint_path"] and t["epochs"] == 8
        assert t["backbone_lr"] == pytest.approx(0.25 * base["training"]["backbone_lr"])
        assert t["head_lr"] == pytest.approx(0.25 * base["training"]["head_lr"])
        end = t["backbone_lr"] * t["scheduler"]["min_factor"]
        assert end == pytest.approx(base["training"]["backbone_lr"] * base["training"]["scheduler"]["min_factor"])
        assert cfg["aux"] == base["aux"] and cfg["loss"]["huber_calibration_molecules"] == 5000
    assert "energy_loss" not in c["loss"]
    assert (h["loss"]["energy_loss"], h["loss"]["huber_delta"], h["loss"]["huber_gap_delta"]) == ("huber", "auto", "auto")
    assert {k: v for k, v in h["training"].items()} == {k: v for k, v in c["training"].items()} | {
        key: h["training"][key] for key in ("checkpoint_path", "metrics_csv_path", "summary_json_path")}

    d, w = configs["m3d_contract"], configs["m3w_wide"]
    base = _base("m3")
    assert (d["model"]["readout"], w["model"]["readout"]) == ("rich_contract", "rich_wide")
    assert d["model"]["contract_pairs"] == w["model"]["contract_pairs"] == 16
    assert d["loss"] == base["loss"] == w["loss"] and d["training"]["epochs"] == base["training"]["epochs"]
    with pytest.raises(ValueError):
        build.arm_config("m9", base)


def _table(target: np.ndarray, prediction: np.ndarray) -> dict:
    return {f"m{i}": (target[i], prediction[i]) for i in range(len(target))}


def test_report_rules_follow_the_written_gates():
    import wave_m_report as report

    rng = np.random.default_rng(0)
    n = 600
    yt = np.sort(rng.uniform(2.0, 6.0, size=(n, 5)), axis=1)
    y = yt + rng.uniform(0.2, 1.5, size=(n, 1))                 # S_n above T_n
    noise = rng.normal(0, 0.02, size=(n, 10))
    keys = [f"m{i}" for i in range(n)]
    cluster = report.clusters(keys, {k: f"id{i // 2}" for i, k in enumerate(keys)})  # pairs share an identity
    assert cluster.max() == n // 2 - 1
    gap = y - yt
    truth = np.hstack([y, yt])
    biased = truth + noise + np.hstack([-0.03 * gap, 0.03 * gap])  # the old loss: S down, T up, by the gap
    fixed = truth + noise
    sibling = _table(y, y + noise[:, :5])
    row = report.m1_arm(_table(truth, fixed), _table(truth, biased), sibling, keys, cluster)
    assert row["predictions"]["P1_bias_gone"] and row["triplet_vs_baseline"]["difference_eV"] < 0
    assert row["s1_t1_gap_mae_eV"] < row["baseline_s1_t1_gap_mae_eV"]
    tercile = row["s1_signed_by_gap_tercile"]
    assert tercile["baseline"][2]["signed_eV"] < tercile["baseline"][0]["signed_eV"] - 0.005  # the dose-response
    assert abs(tercile["arm"][2]["signed_eV"] - tercile["arm"][0]["signed_eV"]) < 0.01
    still = report.m1_arm(_table(truth, biased), _table(truth, biased), sibling, keys, cluster)
    assert not still["predictions"]["P1_bias_gone"]
    assert report.m1_gate({"m1a_ospin": row, "m1b_ogspin": still}) == {
        "decision": "adopt_spin_scoped_loss", "chosen_arm": "m1a_ospin", "arms_with_bias_gone": ["m1a_ospin"],
        "P5_m1a_has_lower_s1_t1_gap_mae": True}
    assert report.m1_gate({"m1a_ospin": still})["decision"] == "stop_joint_training_and_investigate"
    assert report.m1_gate({})["decision"] == "no_m1_run_finished"

    control = _table(y, y + noise[:, :5])
    better = report.compare_singlets(_table(y, y + 0.9 * noise[:, :5]), control, keys, cluster)
    assert better["arm_vs_control"]["ratio"] == pytest.approx(0.9, abs=0.01) and better["arm_vs_control"]["excludes_zero"]
    assert report.m2_gate(better) == "go_train_from_scratch_with_huber" and report.m3_gate(better) == "go_two_more_seeds"
    slight = report.compare_singlets(_table(y, y + 0.99 * noise[:, :5]), control, keys, cluster)
    assert report.m2_gate(slight) == "ablation_only" and report.m3_gate(slight) == "close_readout_form"
    same = report.compare_singlets(control, control, keys, cluster)
    assert report.m2_gate(same) == "close" and not same["arm_vs_control"]["excludes_zero"]
    lopsided = y + 0.9 * noise[:, :5]
    lopsided[:, 4] = y[:, 4] + 1.2 * noise[:, 4]                # S5 gets worse: the M3 gate needs S3-S5 lower
    assert report.m3_gate(report.compare_singlets(_table(y, lopsided), control, keys, cluster)) == "close_readout_form"


def test_read_predictions_reads_named_columns(tmp_path):
    import wave_m_report as report

    path = tmp_path / "p.csv"
    path.write_text("molecule_key,target_S1_eV,prediction_S1_eV,target_T1_eV,prediction_T1_eV\na,5.0,5.1,4.0,3.9\n", encoding="utf-8")
    table = report.read_predictions(path, ["S1_eV", "T1_eV"])
    assert table["a"][0].tolist() == [5.0, 4.0] and table["a"][1].tolist() == [5.1, 3.9]
    assert report.read_predictions(tmp_path / "missing.csv", ["S1_eV"]) is None
