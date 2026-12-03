"""Tests for the production inference entry point scripts/predict.py (TASK-365): XYZ parsing and pool packing,
routing, the paired guarded blend, conformer averaging and spreads, abstention, the output schema, and one
end-to-end run of both routes with the member models replaced by fixed predictions."""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import predict  # noqa: E402

FORMALDEHYDE_Z = np.array([6, 8, 1, 1], dtype=np.uint8)
FORMALDEHYDE_POS = np.array([[0, 0, 0], [0, 0, 1.205], [0, 0.936, -0.579], [0, -0.936, -0.579]], dtype=float)
FORMALDEHYDE_XYZ = "4\nformaldehyde\nC 0 0 0\nO 0 0 1.205\nH 0 0.936 -0.579\nH 0 -0.936 -0.579\n"


def test_parse_xyz_and_pool_packing(tmp_path):
    numbers, positions = predict.parse_xyz(FORMALDEHYDE_XYZ)
    assert numbers.tolist() == [6, 8, 1, 1] and positions.shape == (4, 3) and positions[2, 1] == pytest.approx(0.936)
    extended = '2\nProperties=species:S:1:pos:R:3 pbc="F F F"\nc 0.0 0.0 0.0 0.1 0.2 0.3\n8 0.0 0.0 1.2 0.0 0.0 0.0\n\n'
    assert predict.parse_xyz(extended)[0].tolist() == [6, 8]       # lower case, atomic numbers, extra columns
    assert predict.parse_xyz("1\n\nCL 0 0 0\n")[0].tolist() == [17]
    assert predict.ATOMIC_NUMBER["Br"] == 35 and predict.ATOMIC_NUMBER["Si"] == 14 and len(predict.SYMBOLS) == 86
    damaged = ["", "x\n\nH 0 0 0\n", "3\n\nH 0 0 0\nH 0 0 1\n", "1\n\nXx 0 0 0\n", "1\n\nH 0 0 nan\n",
               "1\n\nH 0 zero 0\n", "2\n\nH 0 0\nH 0 0 1\n", "1\n\nH 0 0 0\n1\n\nH 0 0 1\n"]
    for text in damaged:
        with pytest.raises(ValueError):
            predict.parse_xyz(text)

    pool = tmp_path / "pool.npz"
    predict.pack([("m0:c0", numbers, positions), ("m1:c0", *predict.parse_xyz(extended))], pool)
    arrays = np.load(pool, allow_pickle=False)
    assert arrays["atom_offsets"].tolist() == [0, 4, 6] and arrays["numbers"].tolist() == [6, 8, 1, 1, 6, 8]
    assert [str(k) for k in arrays["molecule_key"]] == ["m0:c0", "m1:c0"] and arrays["positions"].shape == (6, 3)


def test_geometry_problem_names_what_is_outside_the_training_range():
    he5, xtb = predict.RECIPES["he5"]["elements"], predict.RECIPES["xtb_supplied"]["elements"]
    z, pos = FORMALDEHYDE_Z, FORMALDEHYDE_POS
    assert predict.geometry_problem(z, pos, he5) is None and predict.geometry_problem(z, pos, xtb) is None
    thio = np.array([6, 16, 1, 1], dtype=np.uint8)
    assert predict.geometry_problem(thio, pos, he5) is None             # S is in the he families' aux data
    assert "unsupported element S:" in predict.geometry_problem(thio, pos, xtb)
    assert "unsupported element Se" in predict.geometry_problem(np.array([6, 34, 1, 1]), pos, he5)
    assert "odd electron" in predict.geometry_problem(z[:3], pos[:3], he5)
    assert "single atom" in predict.geometry_problem(z[:1], pos[:1], he5)
    close = pos.copy()
    close[3] = [0, 0.936, -0.079]                                       # 0.5 A from the other hydrogen
    assert "distance 0.50 A" in predict.geometry_problem(z, close, he5)
    assert predict.geometry_problem(z, close, he5, min_distance=0.0) is None
    assert predict.domain_warnings(z, "he5") == []
    warnings = predict.domain_warnings(np.array([6] * 10 + [16] + [1] * 4), "he5")
    assert len(warnings) == 2 and warnings[0].startswith("11 heavy atoms") and warnings[1].startswith("contains S")


def test_smiles_screening():
    pytest.importorskip("rdkit")
    chonf = predict.RECIPES["xtb_conformers"]["elements"]
    assert predict.smiles_problem("CCO", chonf) is None and predict.smiles_problem("C[N+](=O)[O-]", chonf) is None
    assert "invalid SMILES" in predict.smiles_problem("not a smiles", chonf)
    assert "disconnected" in predict.smiles_problem("CCO.O", chonf)
    assert "net charge +1" in predict.smiles_problem("C[N+](C)(C)C", chonf)
    assert "multiplicity 2" in predict.smiles_problem("[CH3]", chonf)
    assert "unsupported element S:" in predict.smiles_problem("CSC", chonf)


def test_routing_and_xtb_member_plan():
    assert predict.route("xyz", "dft") == "he5" and predict.route("xyz", "xtb") == "xtb_supplied"
    assert predict.route("smiles", "dft") == predict.route("smiles", "xtb") == "xtb_conformers"
    assert {name: r["models"] for name, r in predict.RECIPES.items()} == {
        "he5": "he5", "xtb_conformers": "xtb", "xtb_supplied": "xtb"}
    assert predict.RECIPES["he5"]["triplets"] and not predict.RECIPES["xtb_conformers"]["triplets"]
    assert all((ROOT / config).exists() for _, config, _ in predict.MEMBERS.values() if config)

    plan = predict.member_plan("xtb")
    assert plan["triplets"] == [] and len(plan["singlets"]) == 1
    assert plan["singlets"][0]["checkpoints"] == [f"checkpoints/uma_qm9gwbse_richind_xtb_s{s}.pt" for s in (17, 18, 19)]
    fast = predict.member_plan("xtb", max_seeds=1)
    assert fast["singlets"][0]["seeds"] == [17] and fast["singlets"][0]["seeds_available"] == 3
    info = predict.recipe_info("xtb_conformers", fast, conformers=2)
    assert info["triplet_members"] == [] and "GFN2-xTB" in info["triplets_note"] and info["conformers_requested"] == 2
    assert len(info["notes"]) == 2 and info["singlet_members"][0]["checkpoints"] == ["checkpoints/uma_qm9gwbse_richind_xtb_s17.pt"]
    assert predict.recipe_info("xtb_supplied", plan)["notes"] == []


def test_he5_plan_follows_the_production_spec():
    pytest.importorskip("yaml")
    plan = predict.member_plan("he5")
    for part in ("singlets", "triplets"):
        assert plan[part] and sum(f["weight"] for f in plan[part]) == pytest.approx(1.0)
        for family in plan[part]:
            assert family["family"] in predict.MEMBERS and family["seeds"] and family["kind"] in ("uma", "visnet")
            assert all(f"_s{seed}.pt" in path for seed, path in zip(family["seeds"], family["checkpoints"]))
    info = predict.recipe_info("he5", plan)
    assert info["triplets_note"] is None and info["notes"] == [] and info["guard_eV"] == [0.0, 30.0]
    assert all(len(f["seeds"]) == 1 for f in predict.member_plan("he5", max_seeds=1)["singlets"])


def test_blend_keeps_energy_strength_pairs_and_matches_guarded_blend():
    from head_to_head_report import guarded_blend

    # (seeds, rows, states). In row 0 state index 2 lies below state index 1, so sorting has to move a pair.
    a = np.array([[[3.0, 5.0, 4.0, 6.0, 7.0], [1.0, 2.0, 3.0, 4.0, 5.0]],
                  [[3.2, 5.2, 4.2, 6.2, 7.2], [1.0, 2.0, 3.0, 4.0, 5.0]]])
    b = np.array([[[3.5, 5.5, 3.9, 6.5, 7.5], [2.0, 3.0, 4.0, 5.0, 6.0]]])
    log_f = np.array([np.log1p(0.1), np.log1p(0.2), np.log1p(0.3), np.log1p(0.4), -0.05])
    blend = predict.blend_rows([a, b], [0.6, 0.4], [np.broadcast_to(log_f, a.shape), np.broadcast_to(log_f, b.shape)])
    assert blend["energy"][0].tolist() == pytest.approx([3.26, 5.26, 4.02, 6.26, 7.26])     # per state index, unsorted
    predict.assert_matches_guarded_blend([a, b], [0.6, 0.4], blend["energy"])
    with pytest.raises(RuntimeError):
        predict.assert_matches_guarded_blend([a, b], [0.6, 0.4], blend["energy"] + 0.01)

    part = predict.part_record(blend, [0], ["a", "b"], predict.SINGLET_STATES)
    assert part["status"] == "ok" and part["energy_eV"] == pytest.approx([3.26, 4.02, 5.26, 6.26, 7.26])
    assert part["oscillator_strength"] == pytest.approx([0.1, 0.3, 0.2, 0.4, 0.0], abs=1e-6)   # pairs moved together; f >= 0
    assert part["members"] == 3 and part["conformers_used"] == 1 and part["conformer_std_eV"] is None
    assert part["families_dropped"] == []
    members = np.array([[3.0, 5.0, 4.0, 6.0, 7.0], [3.2, 5.2, 4.2, 6.2, 7.2], [3.5, 5.5, 3.9, 6.5, 7.5]])
    assert part["ensemble_std_eV"] == pytest.approx(members.std(axis=0)[[0, 2, 1, 3, 4]].tolist(), abs=1e-6)

    groups = [[{"r0": seed[0], "r1": seed[1]} for seed in family] for family in (a, b)]
    reference, guarded = guarded_blend(groups, [0.6, 0.4], ["r0", "r1"])
    assert guarded == 0 and part["energy_eV"] == pytest.approx(reference[0].tolist())
    second = predict.part_record(blend, [1], ["a", "b"], predict.SINGLET_STATES)
    assert second["energy_eV"] == pytest.approx(reference[1].tolist())
    assert second["energy_eV"] == pytest.approx([1.4, 2.4, 3.4, 4.4, 5.4])


def test_guard_drops_a_failed_family_and_abstains_when_all_fail():
    good = np.array([[[3.0, 4.0, 5.0, 6.0, 7.0], [3.0, 4.0, 5.0, 6.0, 7.0], [-0.5, 1.0, 2.0, 3.0, 4.0]]])
    bad = np.array([[[1.0, 2.0, 3.0, 4.0, 5.0], [1e9, 2.0, 3.0, 4.0, 5.0], [np.nan, 2.0, 3.0, 4.0, 5.0]]])
    blend = predict.blend_rows([good, bad], [0.6, 0.4])
    assert blend["kept"].tolist() == [[True, True, False], [True, False, False]]
    predict.assert_matches_guarded_blend([good, bad], [0.6, 0.4], blend["energy"])

    both = predict.part_record(blend, [0], ["good", "bad"], predict.TRIPLET_STATES)
    assert both["energy_eV"] == pytest.approx([2.2, 3.2, 4.2, 5.2, 6.2]) and both["families_dropped"] == []
    assert "oscillator_strength" not in both and both["members"] == 2
    one = predict.part_record(blend, [1], ["good", "bad"], predict.TRIPLET_STATES)
    assert one["energy_eV"] == [3.0, 4.0, 5.0, 6.0, 7.0] and one["families_dropped"] == ["bad"]   # weight renormalised
    assert one["members"] == 1 and one["ensemble_std_eV"] is None
    none = predict.part_record(blend, [2], ["good", "bad"], predict.TRIPLET_STATES)
    assert none["status"] == "abstained" and none["energy_eV"] is None and none["states"] == predict.TRIPLET_STATES
    assert "guard" in none["reason"] and "-0.50 to 5.00 eV" in none["reason"]


def test_conformer_average_and_spreads():
    # One family, two seeds, four pool rows: conformers 0-2 of molecule A (conformer 2 fails the guard), then B.
    energy = np.array([[[4.0, 6.0, 5.0, 7.0, 8.0], [4.2, 6.2, 5.2, 7.2, 8.2], [99.0, 6.0, 5.0, 7.0, 8.0], [2.0, 3.0, 4.0, 5.0, 6.0]],
                       [[4.4, 6.4, 5.4, 7.4, 8.4], [4.6, 6.6, 5.6, 7.6, 8.6], [99.0, 6.0, 5.0, 7.0, 8.0], [2.0, 3.0, 4.0, 5.0, 6.0]]])
    log_f = [[0.0, 0.2, 0.6, 0.0, 0.0], [0.2, 0.2, 0.2, 0.0, 0.0], [0.0] * 5, [0.0] * 5]
    blend = predict.blend_rows([energy], [1.0], [np.array([log_f, log_f])])
    a = predict.part_record(blend, [0, 1, 2], ["xtb"], predict.SINGLET_STATES)
    assert a["energy_eV"] == pytest.approx([4.3, 5.3, 6.3, 7.3, 8.3])            # mean per state index, then sorted
    assert a["oscillator_strength"] == pytest.approx([np.expm1(0.1), np.expm1(0.4), np.expm1(0.2), 0.0, 0.0], abs=1e-6)
    assert a["conformers_used"] == 2 and a["members"] == 2 and a["families_dropped"] == []
    assert a["conformer_std_eV"] == pytest.approx([0.1] * 5)                     # conformers differ by 0.2 eV
    assert a["ensemble_std_eV"] == pytest.approx([0.2] * 5)                      # seeds differ by 0.4 eV
    b = predict.part_record(blend, [3], ["xtb"], predict.SINGLET_STATES)
    assert b["energy_eV"] == [2.0, 3.0, 4.0, 5.0, 6.0] and b["conformer_std_eV"] is None
    assert b["ensemble_std_eV"] == [0.0] * 5 and b["conformers_used"] == 1


def test_conformer_outcome_reports_failures():
    z, pos = np.array([6, 1, 1, 1, 1], dtype=np.uint8), np.zeros((5, 3))
    results = [(1, "ok", (z, pos)), (0, "xtb_failed", None), (2, "embed_failed", None), (3, "ok", (z, pos + 1.0))]
    built, info, reason = predict.conformer_outcome(results, 4)
    assert [seed for seed, _, _ in built] == [1, 3] and reason is None and built[1][2][0, 0] == 1.0
    assert info == {"conformers_requested": 4, "conformers_built": 2, "embed_failures": 1, "xtb_failures": 1}
    built, info, reason = predict.conformer_outcome([(0, "embed_failed", None), (1, "embed_failed", None)], 2)
    assert built == [] and info["conformers_built"] == 0 and "RDKit could not embed" in reason
    _, _, reason = predict.conformer_outcome([(0, "xtb_failed", None), (1, "embed_failed", None)], 2)
    assert "GFN2-xTB" in reason and "embedding failed for the other 1" in reason


def test_collect_inputs_reads_smiles_files_and_keeps_ids_unique(tmp_path):
    listing = tmp_path / "mols.smi"
    listing.write_text("smiles name\n# a comment\nCCO ethanol\n\nC#N\nCCO second ethanol\n", encoding="utf-8")
    items = predict.collect_inputs(["a/mol.xyz", "b/mol.xyz"], ["C#N"], str(listing))
    assert [i["id"] for i in items] == ["mol", "mol#2", "C#N", "ethanol", "C#N#2", "second ethanol"]
    assert [i["input"]["type"] for i in items] == ["xyz", "xyz", "smiles", "smiles", "smiles", "smiles"]
    assert items[4]["input"]["value"] == "C#N" and items[1]["input"]["value"] == "b/mol.xyz"
    assert predict.collect_inputs([], [], None) == []


def _molecule(identifier, kind, value, recipe, **fields):
    return {"id": identifier, "input": {"type": kind, "value": value}, "recipe": recipe,
            "geometry": {"method": predict.RECIPES[recipe]["geometry_method"], "atoms": 4, "heavy_atoms": 2},
            "reason": None, "warnings": [], "conformers": [], **fields}


def test_document_schema_never_drops_a_molecule():
    singlet = predict.blend_rows([np.array([[[3.0, 5.0, 4.0, 6.0, 7.0], [3.0, 5.0, 4.0, 6.0, 7.0], [60.0, 5.0, 4.0, 6.0, 7.0]]])],
                                 [1.0], [np.zeros((1, 3, 5))])
    triplet = predict.blend_rows([np.array([[[2.0, 3.0, 2.5, 4.0, 5.0], [-0.2, 3.0, 2.5, 4.0, 5.0], [45.0, 3.0, 2.5, 4.0, 5.0]]])], [1.0])
    geometry = (FORMALDEHYDE_Z, FORMALDEHYDE_POS)

    def parts(row):
        return {"singlets": predict.part_record(singlet, [row], ["f"], predict.SINGLET_STATES),
                "triplets": predict.part_record(triplet, [row], ["f"], predict.TRIPLET_STATES)}

    molecules = [
        _molecule("formaldehyde", "xyz", "formaldehyde.xyz", "he5", conformers=[(0, *geometry)], **parts(0)),
        _molecule("unstable", "xyz", "unstable.xyz", "he5", conformers=[(0, *geometry)], **parts(1)),
        _molecule("broken", "xyz", "broken.xyz", "he5", conformers=[(0, *geometry)], **parts(2)),
        _molecule("CCO", "smiles", "CCO", "xtb_conformers", conformers=[(0, *geometry), (1, *geometry)],
                  singlets=predict.part_record(singlet, [0, 2], ["f"], predict.SINGLET_STATES)),
        _molecule("C[Se]C", "smiles", "C[Se]C", "xtb_conformers", reason="unsupported element Se: this recipe covers H C N O F"),
        _molecule("missing", "xyz", "missing.xyz", "he5", reason="could not read the XYZ file: no such file"),
    ]
    recipes = {"he5": {"name": "he5"}, "xtb_conformers": predict.recipe_info("xtb_conformers", predict.member_plan("xtb"))}
    document = json.loads(json.dumps(predict.build_document(molecules, recipes, {"device": "cpu"}), allow_nan=False))

    assert set(document) == {"schema", "created_utc", "arguments", "recipes", "molecules", "summary"}
    assert document["schema"] == predict.SCHEMA
    assert [m["id"] for m in document["molecules"]] == ["formaldehyde", "unstable", "broken", "CCO", "C[Se]C", "missing"]
    assert document["summary"] == {"molecules": 6, "predicted": 3, "abstained": 3, "triplets_predicted": 1,
                                   "by_recipe": {"he5": 4, "xtb_conformers": 2}}
    part_keys = {"status", "reason", "states", "energy_eV", "ensemble_std_eV", "conformer_std_eV", "members",
                 "conformers_used", "families_dropped"}
    for m in document["molecules"]:
        assert set(m) == {"id", "input", "status", "reason", "recipe", "geometry", "singlets", "triplets", "warnings"}
        assert {"method", "atoms", "heavy_atoms", "conformers"} <= set(m["geometry"])
        assert set(m["singlets"]) == part_keys | {"oscillator_strength"} and set(m["triplets"]) == part_keys
        assert (m["status"] == "ok") == (m["reason"] is None) == (m["singlets"]["energy_eV"] is not None)
        assert m["status"] in ("ok", "abstained") and m["triplets"]["status"] in ("ok", "abstained", "not_available")

    by_id = {m["id"]: m for m in document["molecules"]}
    first = by_id["formaldehyde"]
    assert first["singlets"]["energy_eV"] == [3.0, 4.0, 5.0, 6.0, 7.0] and first["singlets"]["oscillator_strength"] == [0.0] * 5
    assert first["singlets"]["states"] == ["S1", "S2", "S3", "S4", "S5"] and first["warnings"] == []
    assert first["triplets"]["energy_eV"] == [2.0, 2.5, 3.0, 4.0, 5.0] and first["geometry"]["conformers"] == 1
    assert by_id["unstable"]["status"] == "ok" and by_id["unstable"]["triplets"]["status"] == "abstained"
    assert any(w.startswith("triplets: every model family") for w in by_id["unstable"]["warnings"])
    assert by_id["broken"]["status"] == "abstained" and "guard" in by_id["broken"]["reason"]
    assert by_id["CCO"]["triplets"]["status"] == "not_available" and "GFN2-xTB" in by_id["CCO"]["triplets"]["reason"]
    assert by_id["CCO"]["geometry"]["conformers"] == 1 and "1 of 2 conformers" in by_id["CCO"]["warnings"][0]
    assert by_id["C[Se]C"]["reason"].startswith("unsupported element Se") and by_id["C[Se]C"]["geometry"]["conformers"] == 0
    assert by_id["missing"]["triplets"]["status"] == "abstained" and by_id["missing"]["singlets"]["members"] == 0

    header, rows = predict.csv_table(document)
    assert len(rows) == 6 and all(len(row) == len(header) for row in rows) and len(set(header)) == len(header)
    row = dict(zip(header, rows[0]))
    assert row["S1_eV"] == 3.0 and row["S2_f"] == 0.0 and row["T2_eV"] == 2.5 and row["triplet_status"] == "ok"
    assert row["S1_conformer_std_eV"] == "" and row["S1_ensemble_std_eV"] == ""          # one member, one conformer
    last = dict(zip(header, rows[5]))
    assert last["status"] == "abstained" and last["S1_eV"] == "" and last["reason"].startswith("could not read")


@pytest.mark.skipif(os.name != "posix", reason="POSIX paths")
def test_uma_steps_leave_the_calling_venv(monkeypatch):
    monkeypatch.setenv("VIRTUAL_ENV", "/venv")
    monkeypatch.setenv("PATH", os.pathsep.join(["/venv/bin", "/usr/bin"]))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/lib")
    command, env = predict.uma_command(SimpleNamespace(uma_python=None, uma_env="/envs/uma"))
    assert command[:2] == ["bash", "-c"] and "conda activate" in command[2] and "$CONDA_PREFIX/lib" in command[2]
    assert env["UMA_ENV"] == "/envs/uma" and "VIRTUAL_ENV" not in env
    assert "/venv/bin" not in env["PATH"].split(os.pathsep) and "/usr/bin" in env["PATH"].split(os.pathsep)
    command, env = predict.uma_command(SimpleNamespace(uma_python="/envs/uma/bin/python", uma_env="unused"))
    assert command == ["/envs/uma/bin/python"] and env["LD_LIBRARY_PATH"] == "/envs/uma/lib" + os.pathsep + "/opt/lib"


def _fixed_family(family, pool, out_dir, args):
    """Stands in for a member run: writes the CSVs the real scripts write, with predictions fixed by pool row and
    seed. State index 2 lies below state index 1, so sorting has to move a pair."""
    keys = [str(k) for k in np.load(pool, allow_pickle=False)["molecule_key"]]
    columns = [c for pair in zip(predict.ENERGY, predict.STRENGTH) for c in pair] + predict.TRIPLET
    out_dir.mkdir(parents=True, exist_ok=True)
    outs = []
    for n, seed in enumerate(family["seeds"]):
        outs.append(out_dir / f"{family['family']}_s{seed}.csv")
        with open(outs[-1], "w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["molecule_key", *[f"prediction_{c}" for c in columns]])
            for row, key in enumerate(keys):
                shift = 0.1 * row + 0.01 * n
                singlet = [v for e, f in zip([4.0, 6.0, 5.0, 7.0, 8.0], [0.1, 0.2, 0.3, 0.4, 0.5]) for v in (e + shift, np.log1p(f))]
                writer.writerow([key, *(f"{v:.6f}" for v in [*singlet, *(t + shift for t in [2.0, 3.0, 2.5, 4.0, 5.0])])])
    return outs


def test_main_runs_both_routes_end_to_end(tmp_path, monkeypatch):
    pytest.importorskip("yaml")

    def conformers(jobs, n_conf, xtb, workers=1):
        return {index: [(seed, "embed_failed", None) if smiles == "fails" else (seed, "ok", (FORMALDEHYDE_Z, FORMALDEHYDE_POS))
                        for seed in range(n_conf)] for index, smiles in jobs}

    monkeypatch.setattr(predict, "run_family", _fixed_family)
    monkeypatch.setattr(predict, "preflight", lambda model_sets, smiles, args: None)
    monkeypatch.setattr(predict, "smiles_problem", lambda smiles, elements: "unsupported element Se" if "Se" in smiles else None)
    monkeypatch.setattr(predict, "build_conformers", conformers)
    (tmp_path / "good.xyz").write_text(FORMALDEHYDE_XYZ)
    (tmp_path / "short.xyz").write_text("2\n\nH 0 0 0\nH 0 0 0.5\n")
    (tmp_path / "bad.xyz").write_text("not an xyz file\n")
    out, table, work = tmp_path / "out" / "pred.json", tmp_path / "pred.csv", tmp_path / "work"
    predict.main(["--xyz", str(tmp_path / "good.xyz"), str(tmp_path / "short.xyz"), str(tmp_path / "bad.xyz"),
                  "--smiles", "C=O", "fails", "C[Se]C", "--conformers", "3", "--max-seeds", "2",
                  "--out", str(out), "--csv", str(table), "--work-dir", str(work)])
    document = json.loads(out.read_text(encoding="utf-8"))
    by_id = {m["id"]: m for m in document["molecules"]}
    assert list(by_id) == ["good", "short", "bad", "C=O", "fails", "C[Se]C"]             # nothing dropped
    assert document["summary"]["predicted"] == 2 and document["summary"]["abstained"] == 4

    plan = predict.member_plan("he5", max_seeds=2)
    good = by_id["good"]                    # seeds shift the energies by 0 and 0.01 eV in every family
    assert good["recipe"] == "he5" and good["status"] == "ok" and good["geometry"]["conformers"] == 1
    assert good["singlets"]["energy_eV"] == pytest.approx([4.005, 5.005, 6.005, 7.005, 8.005])
    assert good["singlets"]["oscillator_strength"] == pytest.approx([0.1, 0.3, 0.2, 0.4, 0.5], abs=1e-5)
    assert good["triplets"]["energy_eV"] == pytest.approx([2.005, 2.505, 3.005, 4.005, 5.005])
    assert good["singlets"]["members"] == sum(len(f["seeds"]) for f in plan["singlets"])
    assert good["singlets"]["ensemble_std_eV"] == pytest.approx([0.005] * 5) and good["singlets"]["conformer_std_eV"] is None

    smiles = by_id["C=O"]                   # three conformers = pool rows 0-2, each 0.1 eV above the last
    assert smiles["recipe"] == "xtb_conformers" and smiles["triplets"]["status"] == "not_available"
    assert smiles["singlets"]["energy_eV"] == pytest.approx([4.105, 5.105, 6.105, 7.105, 8.105])
    assert smiles["singlets"]["oscillator_strength"] == pytest.approx([0.1, 0.3, 0.2, 0.4, 0.5], abs=1e-5)
    assert smiles["geometry"]["conformers"] == 3 and smiles["geometry"]["conformers_built"] == 3
    assert smiles["singlets"]["conformer_std_eV"] == pytest.approx([float(np.std([0.0, 0.1, 0.2]))] * 5, abs=1e-6)
    assert smiles["singlets"]["ensemble_std_eV"] == pytest.approx([0.005] * 5) and smiles["singlets"]["members"] == 2

    assert "distance 0.50 A" in by_id["short"]["reason"] and by_id["short"]["recipe"] == "he5"
    assert by_id["bad"]["reason"].startswith("could not read the XYZ file")
    assert "RDKit could not embed" in by_id["fails"]["reason"] and by_id["fails"]["geometry"]["conformers_built"] == 0
    assert by_id["C[Se]C"]["reason"] == "unsupported element Se" and by_id["C[Se]C"]["status"] == "abstained"

    assert set(document["recipes"]) == {"he5", "xtb_conformers"}
    assert any("reduced ensemble" in note for note in document["recipes"]["he5"]["notes"])
    assert document["recipes"]["xtb_conformers"]["conformers_requested"] == 3
    assert all(len(f["checkpoints"]) == 2 for f in document["recipes"]["he5"]["singlet_members"])
    assert (work / "he5_pool.npz").exists() and (work / "xtb_pool.npz").exists()
    assert [str(k) for k in np.load(work / "xtb_pool.npz", allow_pickle=False)["molecule_key"]] == ["m0:c0", "m0:c1", "m0:c2"]
    with open(table, newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert [r["id"] for r in rows] == list(by_id) and float(rows[0]["S1_eV"]) == pytest.approx(4.005)
    assert rows[1]["S1_eV"] == "" and rows[3]["triplet_status"] == "not_available"


def test_stale_interface_is_retired():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "\npredict-smiles =" not in text and "legacy-dimenet-predict-smiles =" in text
    assert not (ROOT / "scripts" / "predict_smiles.py").exists()
    source = (ROOT / "src" / "gnn_excited" / "cli" / "legacy_predict_smiles.py").read_text(encoding="utf-8")
    assert "LEGACY" in source and "scripts/predict.py" in source
