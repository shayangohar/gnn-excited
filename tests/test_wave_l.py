"""Tests for the wave L diagnostics: the crowded-states check and the BenchmarkSet1500 breakdown (TASK-373)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

pytest.importorskip("yaml")
import bs1500_breakdown as breakdown  # noqa: E402
import crowded_states_report as crowded  # noqa: E402


def test_neighbour_gap_and_bins():
    target = np.array([[1.0, 1.01, 1.5, 3.0, 3.03]])
    gap = crowded.neighbour_gap(target)
    assert np.allclose(gap, [[0.01, 0.01, 0.49, 0.03, 0.03]])
    assert crowded.gap_bins(gap).tolist() == [[0, 0, 5, 1, 1]]
    assert crowded.gap_bins(np.array([0.0, 0.02, 0.4, np.inf])).tolist() == [0, 1, 5, 5]
    assert crowded.bin_label(0) == "0-0.02" and crowded.bin_label(5) == "0.4+"


def _synthetic(excess: float, molecules: int = 4000, seed: int = 0):
    """Five sorted states per molecule; a state within 0.1 eV of a neighbour gets `excess` times more error."""
    rng = np.random.default_rng(seed)
    target = np.sort(rng.uniform(2.0, 6.0, (molecules, 5)), axis=1)
    gap = crowded.neighbour_gap(target)
    hardness = rng.uniform(0.5, 1.5, (molecules, 1))  # a molecule effect the fixed effect must absorb
    scale = 0.05 * hardness * np.where(gap < 0.1, 1.0 + excess, 1.0)
    return target + rng.normal(0.0, 1.0, target.shape) * scale, target


def test_spin_report_finds_a_planted_excess_and_no_excess():
    pred, target = _synthetic(excess=1.0)
    hit = crowded.spin_report(pred, target, n_boot=200)
    assert hit["raw_headroom"] > 0.05 and hit["crowded_within_molecule_ci95"][0] > 0
    assert 0.4 < hit["crowded_within_molecule_excess"] < 1.6
    assert abs(sum(r["share_of_states"] for r in hit["bins"]) - 1.0) < 1e-9
    assert all(r["n_pairs"] > 0 for r in hit["pair_split"])
    pred, target = _synthetic(excess=0.0)
    flat = crowded.spin_report(pred, target, n_boot=200)
    assert abs(flat["raw_headroom"]) < 0.03
    low, high = flat["crowded_within_molecule_ci95"]
    assert low < 0.08 and high > -0.08


def test_decide_follows_the_written_rule():
    def part(headroom, low):
        return {"raw_headroom": headroom, "crowded_within_molecule_ci95": [low, low + 0.1]}

    assert crowded.decide(part(0.12, 0.05))["decision"] == "go_frozen_feature_readout_experiment"
    assert crowded.decide(part(0.12, -0.01))["decision"] == "between_lean_close"   # headroom without a within-molecule effect
    assert crowded.decide(part(0.07, 0.05))["decision"] == "between_lean_close"
    assert crowded.decide(part(0.04, 0.05))["decision"] == "close_coupled_readout_as_accuracy_lever"


def test_groups_partition_the_molecules():
    values = np.array([1.0, 2.0, 2.0, 3.0, 5.0, 8.0, 9.0, 9.0])
    quartiles = breakdown.quantile_groups(values, 4, "{:.0f}")
    assert sum(m.sum() for m in quartiles.values()) == len(values)
    assert np.all(sum(m.astype(int) for m in quartiles.values()) == 1)
    cuts = breakdown.cut_groups(np.array([-0.2, 0.05, 0.2, 0.5, 2.0]), [0.0, 0.1, 0.3, 0.7])
    assert list(cuts) == ["< 0", "0 to 0.1", "0.1 to 0.3", "0.3 to 0.7", ">= 0.7"]
    assert all(m.sum() == 1 for m in cuts.values())


def test_best_match_and_stratum_row():
    pred5 = np.array([[2.0, 3.0, 4.0, 5.0, 6.0], [1.0, 1.5, 2.0, 2.5, 3.0]])
    reference = np.array([[3.1, 5.2], [1.0, 1.4]])
    match = breakdown.best_match(pred5, reference)
    assert match["S1_matched_state_counts"] == [1, 1, 0, 0, 0] and match["S2_matched_state_counts"] == [0, 1, 0, 1, 0]
    assert match["S1_to_S1_mae_eV"] == pytest.approx((1.1 + 0.0) / 2)
    assert match["S1_best_match_mae_eV"] == pytest.approx((0.1 + 0.0) / 2)
    assert match["E_agg_best_assignment_eV"] == pytest.approx(((0.1 + 0.2) / 2 + (0.0 + 0.1) / 2) / 2)
    assert match["E_agg_best_assignment_eV"] <= match["E_agg_sorted_eV"]
    row = breakdown.stratum_row(np.array([True, False]), {"zero_shot": pred5[:, :2] - reference})
    assert row["n"] == 1 and row["zero_shot"]["S1_mae_eV"] == pytest.approx(1.1) and row["zero_shot"]["S2_signed_eV"] == pytest.approx(-2.2)
    assert breakdown.slope(np.array([1.0, 2.0, 3.0]) * 0.5, np.array([1.0, 2.0, 3.0])) == pytest.approx(0.5)
