"""Tests for the freeze and the one-time final scoring of the locked benchmarks (TASK-376)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

pytest.importorskip("yaml")
import benchmark_lock  # noqa: E402
import build_bs1500_fewshot as build  # noqa: E402
import fewshot_bs1500_report as report  # noqa: E402
import freeze_recipe  # noqa: E402
from fewshot_qm8_report import PRED  # noqa: E402


def test_freeze_detects_a_changed_or_missing_file(tmp_path):
    (tmp_path / "a.yaml").write_text("weights: 1\n")
    (tmp_path / "b.pt").write_bytes(b"\x00" * 1000)
    manifest = {"sha256": freeze_recipe.hashes(["a.yaml", "b.pt"], tmp_path)}
    assert freeze_recipe.differences(manifest, tmp_path) == []
    (tmp_path / "a.yaml").write_text("weights: 2\n")
    (tmp_path / "b.pt").unlink()
    problems = freeze_recipe.differences(manifest, tmp_path)
    assert problems == ["a.yaml: content changed since the freeze", "b.pt: missing"]
    with pytest.raises(SystemExit, match="missing"):
        freeze_recipe.hashes(["gone.pt"], tmp_path)


def test_final_configs_add_the_test_pool_and_nothing_else():
    lock = {"molecules": [{"id": "AAA", "split": "shot_pool"}, {"id": "TTT", "split": "test"}, {"id": "DDD", "split": "dev"}]}
    assert [m["id"] for m in build.final_molecules(lock)] == ["TTT"]
    assert [m["id"] for m in build.open_molecules(lock)] == ["AAA", "DDD"]
    template = {"model": {"checkpoint_path": "x.pt", "readout": "rich"}, "dataset": {"packed_path": "q.npz"},
                "targets": {"columns": ["S1_eV", "log1p_S1_f", "S2_eV", "log1p_S2_f"]},
                "training": {"init_checkpoint": "gw.pt", "epochs": 2, "batch_size": 64, "backbone_lr": 5e-5, "head_lr": 2e-4},
                "wandb": {"name": "x", "group": "g", "tags": ["a"]}, "aux": {"packed_path": "aux.npz"},
                "shots": {"packed_path": "SHOTS", "columns": ["S1_eV", "S2_eV"], "head": "copy", "batch_size": 8},
                "post_inference": [{"pool_path": "old.npz", "out_csv": "x.csv", "fidelity": "shots"}]}
    open_gw = build.gw_config(template, "gw_d0_k25", "s.npz", "runs/b", "pool.npz")
    final_gw = build.gw_config(template, "gw_d0_k25", "s.npz", "runs/f", "pool.npz", "test.npz")
    assert final_gw["post_inference"] == [{"pool_path": "pool.npz", "out_csv": "runs/f/pool_gw_d0_k25.csv", "fidelity": "shots"},
                                          {"pool_path": "pool.npz", "out_csv": "runs/f/poolgw_gw_d0_k25.csv"},
                                          {"pool_path": "test.npz", "out_csv": "runs/f/testpool_gw_d0_k25.csv", "fidelity": "shots"}]
    assert final_gw["wandb"]["name"] == "fewshot_bs1500_final_gw_d0_k25" and "TASK-376" in final_gw["wandb"]["tags"]
    for section in ("model", "dataset", "targets", "aux", "shots"):                      # the recipe itself is unchanged
        assert final_gw[section] == open_gw[section]
    changed = {k for k in final_gw["training"] if final_gw["training"][k] != open_gw["training"].get(k)}
    assert changed <= {"metrics_csv_path", "summary_json_path"}
    open_raw = build.raw_config(template, "raw_d0_k400", "c.npz", 400, "runs/b", "pool.npz")
    final_raw = build.raw_config(template, "raw_d0_k400", "c.npz", 400, "runs/f", "pool.npz", "test.npz")
    assert final_raw["post_inference"] == [{"pool_path": "pool.npz", "out_csv": "runs/f/pool_raw_d0_k400.csv"},
                                           {"pool_path": "test.npz", "out_csv": "runs/f/testpool_raw_d0_k400.csv"}]
    assert final_raw["training"]["epochs"] == open_raw["training"]["epochs"] == build.LONG_EPOCHS
    assert final_raw["dataset"] == open_raw["dataset"] and final_raw["model"] == open_raw["model"]


def _open_files(tmp_path):
    lock = {"benchmark": "bs1500", "sha256": "x", "source": {"raw_dir": "bs1500", "table": "table.csv"},
            "molecules": [{"id": "AAA", "split": "shot_pool"}, {"id": "DDD", "split": "dev"}, {"id": "TTT", "split": "test"}],
            "few_shot_draws": [{"25": ["AAA"]}]}
    (tmp_path / "lock.json").write_text(json.dumps(lock))
    with open(tmp_path / "labels.csv", "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerows([["molecule_key", "split", "S1_ref_eV", "S2_ref_eV"], ["AAA", "shot_pool", 3.0, 3.5], ["DDD", "dev", 4.0, 4.5]])
    with open(tmp_path / "pool_k0.csv", "w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerows([["molecule_key", *PRED], ["AAA", *[3.1] * len(PRED)], ["DDD", *[4.1] * len(PRED)]])
    return ["--lock", str(tmp_path / "lock.json"), "--labels", str(tmp_path / "labels.csv"), "--k0", str(tmp_path / "pool_k0.csv"),
            "--raw", str(tmp_path / "no_such_raw_dir"), "--run-dir", str(tmp_path / "final"), "--freeze", str(tmp_path / "freeze.json"),
            "--features", str(tmp_path / "f"), "--features-uma", str(tmp_path / "fu"),
            "--features-test", str(tmp_path / "ft"), "--features-uma-test", str(tmp_path / "fut")]


def test_test_half_needs_confirmation_every_run_and_runs_once(tmp_path):
    base = _open_files(tmp_path)
    out = tmp_path / "report_test.json"
    with pytest.raises(SystemExit, match="confirm-final"):
        report.main([*base, "--half", "test", "--report", str(out)])
    # Every run must be present before a label is read: the raw table does not exist here, so reaching it would
    # raise FileNotFoundError instead of this SystemExit.
    with pytest.raises(SystemExit, match="missing"):
        report.main([*base, "--half", "test", "--confirm-final", "--report", str(out)])
    assert not out.exists()
    out.write_text("{}")
    with pytest.raises(SystemExit, match="already scored"):
        report.main([*base, "--half", "test", "--confirm-final", "--report", str(out)])


def test_final_inputs_lists_every_run():
    lock = {"few_shot_draws": [{"25": [], "100": []}, {"25": [], "100": []}]}
    names = [p.name for p in report.final_inputs(Path("r"), lock, ["feat/a"])]
    assert names[0] == "testpool_k0.csv" and names[-1] == "a.meta.npz" and len(names) == 1 + 2 * 2 * 2 + 1
    assert "testpool_gw_d1_k100.csv" in names and "testpool_raw_d0_k25.csv" in names


def test_lock_paths_and_coverage(tmp_path):
    lock = {"benchmark": "bs1500", "source": {"raw_dir": "bs1500"},
            "molecules": [{"id": "AAA", "split": "dev", "xyz": "xyz/AAA.xyz"}, {"id": "TTT", "split": "test", "xyz": "xyz/TTT.xyz"}]}
    assert benchmark_lock.xyz_paths(lock, tmp_path, "test") == [tmp_path / "bs1500/xyz/TTT.xyz"]
    with pytest.raises(SystemExit, match="split"):
        benchmark_lock.xyz_paths(lock, tmp_path)
    lock["molecules"][1]["xyz"] = "xyz/other.xyz"
    with pytest.raises(SystemExit, match="stem"):
        benchmark_lock.xyz_paths(lock, tmp_path, "test")
    ok, failed = {"status": "ok"}, {"status": "abstained"}
    predictions = {"AAA": {"singlets": ok, "triplets": failed}}
    assert benchmark_lock.coverage(lock, predictions, "dev") == {"molecules": 1, "missing": [], "abstained": [], "without_triplets": 1}
    assert benchmark_lock.coverage(lock, predictions, "test")["missing"] == ["TTT"]
    quest = {"benchmark": "quest2025", "source": {"raw_dir": "Q"}, "molecules": [{"id": "water", "xyz": "geometries/xyz/water.xyz"}]}
    assert benchmark_lock.xyz_paths(quest, tmp_path) == [tmp_path / "Q/geometries/xyz/water.xyz"]
