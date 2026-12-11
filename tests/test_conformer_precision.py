"""Tests for the conformer precision report (TASK-377)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

pytest.importorskip("yaml")
import conformer_precision_report as report  # noqa: E402


def _rotation(seed: int) -> np.ndarray:
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else q[:, ::-1]


def _molecule(smiles: str, seed: int = 0):
    Chem = pytest.importorskip("rdkit.Chem")
    from rdkit.Chem import AllChem

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=seed) == 0
    AllChem.MMFFOptimizeMolecule(mol)
    return (np.array([a.GetAtomicNum() for a in mol.GetAtoms()]), np.array(mol.GetConformer().GetPositions(), dtype=np.float64))


def test_kabsch_rmsd_rotation_and_mirror():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(7, 3))
    moved = a @ _rotation(1) + np.array([1.0, -2.0, 0.5])
    assert report.kabsch_rmsd(a, moved) == pytest.approx((0.0, 0.0), abs=1e-6)
    mirror, proper = report.kabsch_rmsd(a, moved * np.array([-1.0, 1.0, 1.0]))
    assert mirror == pytest.approx(0.0, abs=1e-6) and proper > 0.1
    assert report.bin_label(0) == "0-0.05" and report.bin_label(len(report.EDGES) - 2) == "1+"


def test_unpack_copies_each_slice(tmp_path):
    path = tmp_path / "pool.npz"
    np.savez(path, molecule_key=np.array(["a:c0", "b:c0"]), atom_offsets=np.array([0, 2, 5]),
             numbers=np.array([6, 1, 8, 1, 1]), positions=np.arange(15, dtype=np.float32).reshape(5, 3))
    out = report.unpack(str(path))
    assert list(out) == ["a:c0", "b:c0"]
    assert out["b:c0"][0].tolist() == [8, 1, 1] and out["b:c0"][1].shape == (3, 3)
    # A slice (view) would keep the whole array of the archive alive, once per molecule.
    assert all(array.base is None for pair in out.values() for array in pair)


@pytest.mark.parametrize("smiles", ["CCO", "CC(N)O", "C", "CC", "CC#C", "CC(C)(C)O", "c1ccccc1"])
def test_matched_rmsd_ignores_rotation_and_atom_order(smiles):
    numbers, positions = _molecule(smiles)
    order = np.random.default_rng(3).permutation(len(numbers))
    probe = (positions @ _rotation(2) + 3.0)[order]
    found = report.matched_rmsd(numbers, positions, numbers[order], probe)
    assert found is not None
    assert max(found.values()) == pytest.approx(0.0, abs=1e-4)


def test_matched_rmsd_mirror_conformer_and_other_graph():
    numbers, positions = _molecule("CC(N)O")                       # one stereocentre
    mirrored = positions * np.array([-1.0, 1.0, 1.0])
    found = report.matched_rmsd(numbers, positions, numbers, mirrored)
    assert found["all"] == pytest.approx(0.0, abs=1e-4) and found["all_proper"] > 0.1
    butane_a, butane_b = _molecule("CCCC", seed=0), None
    for seed in range(1, 40):                                         # another conformer of the same molecule
        candidate = _molecule("CCCC", seed=seed)
        moved = report.matched_rmsd(*butane_a, *candidate)
        if moved["all"] > 0.3:
            butane_b = moved
            break
    assert butane_b is not None and butane_b["all"] <= butane_b["all_proper"] + 1e-9
    ethanol, ether = _molecule("CCO"), _molecule("COC")              # same formula, different graph
    assert report.matched_rmsd(*ethanol, *ether) is None
    assert report.matched_rmsd(*ethanol, *_molecule("CCN")) is None


def test_decide_follows_the_written_rule():
    def row(upper, diff, high, molecules=100):
        return {"upper_A": upper, "molecules": molecules, "target_minus_pipeline_eV": diff, "target_minus_pipeline_ci95": [diff - 0.01, high]}

    go = [row(0.05, -0.02, -0.01), row(0.1, -0.02, -0.01), row(0.2, -0.01, -0.002), row(0.3, 0.0, 0.01), row(float("inf"), 0.05, 0.06)]
    out = report.decide(go)
    assert (out["r_star_A"], out["decision"]) == (0.2, "go_build_generator") and out["gain_at_0.1_0.2_eV"] == pytest.approx(0.01)
    small_gain = [row(0.05, -0.02, -0.01), row(0.1, -0.02, -0.01), row(0.2, -0.004, -0.001)]
    assert report.decide(small_gain)["decision"] == "between_decide_with_user"   # passes at 0.2 A, gain under 0.0085 eV
    between = [row(0.05, -0.02, -0.01), row(0.1, -0.02, -0.01), row(0.2, -0.005, 0.002)]
    assert (report.decide(between)["r_star_A"], report.decide(between)["decision"]) == (0.1, "between_decide_with_user")
    stop = [row(0.05, -0.02, -0.01), row(0.1, -0.005, 0.003), row(0.2, -0.02, -0.01)]
    assert (report.decide(stop)["r_star_A"], report.decide(stop)["decision"]) == (0.05, "stop_cheap_path")   # a gap ends R*
    assert report.decide([row(0.05, 0.01, 0.02)])["decision"] == "stop_cheap_path"
    thin = [row(0.05, 0.01, 0.02, molecules=5), row(0.1, -0.02, -0.01), row(0.2, -0.02, -0.01)]
    assert report.decide(thin)["decision"] == "go_build_generator"               # a bin with too few molecules does not count
