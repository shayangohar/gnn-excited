"""Tests for the BenchmarkSet1500 few-shot build and dev report (TASK-370)."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

pytest.importorskip("yaml")
import build_bs1500_fewshot as build  # noqa: E402
from benchmark_lock import BS1500_REFERENCE  # noqa: E402


def test_open_molecules_pool_labels_and_holdout(tmp_path):
    lock = {"molecules": [{"id": "AAA", "split": "shot_pool", "xyz": "xyz/AAA.xyz"}, {"id": "BBB", "split": "dev", "xyz": "xyz/BBB.xyz"},
                          {"id": "CCC", "split": "shot_pool", "xyz": "xyz/CCC.xyz"}, {"id": "TTT", "split": "test", "xyz": "xyz/TTT.xyz"}]}
    entries = build.open_molecules(lock)
    assert [e["id"] for e in entries] == ["AAA", "BBB", "CCC"]                 # the test split never leaves the lock
    (tmp_path / "xyz").mkdir()
    (tmp_path / "xyz/AAA.xyz").write_text("3\nwater\nO 0 0 0\nH 0 0 0.96\nH 0.93 0 -0.24\n")
    (tmp_path / "xyz/BBB.xyz").write_text("2\nCO\nC 0 0 0\nO 0 0 1.13\n")
    (tmp_path / "xyz/CCC.xyz").write_text("2\nN2\nN 0 0 0\nN 0 0 1.10\n")
    packed = build.pack_pool(entries, tmp_path)
    assert packed["atom_offsets"].tolist() == [0, 3, 5, 7] and packed["numbers"].tolist() == [8, 1, 1, 6, 8, 7, 7]
    assert packed["molecule_key"].tolist() == ["AAA", "BBB", "CCC"] and packed["positions"].dtype == np.float32
    assert packed["positions"][4].tolist() == pytest.approx([0.0, 0.0, 1.13])

    table = tmp_path / "table.csv"
    with open(table, "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ID", *BS1500_REFERENCE.values()])
        writer.writerows([["AAA", 3.0, 2.5, 1.0, 1.5], ["BBB", 4.0, 4.5, 2.0, 2.5], ["TTT", 9.0, 9.5, 8.0, 8.5]])
    labels = build.reference_labels(table, {"AAA", "BBB"})
    assert set(labels) == {"AAA", "BBB"} and labels["AAA"] == (2.5, 3.0) and labels["BBB"] == (4.0, 4.5)

    assert build.unused_shot_pool(entries, [{"1": ["AAA"]}, {"1": ["AAA"]}]) == ["CCC"]   # dev molecules are never the val split
    assert build.unused_shot_pool(entries, [{"1": ["AAA"], "2": ["AAA", "CCC"]}]) == []


def test_run_configs():
    from build_qm8_controls import LR, RAW_UMA

    template = {"model": {"checkpoint_path": "x.pt", "readout": "rich"}, "dataset": {"packed_path": "q.npz"},
                "targets": {"columns": ["S1_eV", "log1p_S1_f", "S2_eV", "log1p_S2_f"]},
                "training": {"init_checkpoint": "gw.pt", "epochs": 2, "batch_size": 64, "backbone_lr": 5e-5, "head_lr": 2e-4},
                "wandb": {"name": "x", "group": "g", "tags": ["a"]}, "aux": {"packed_path": "aux.npz"},
                "shots": {"packed_path": "SHOTS", "columns": ["S1_eV", "S2_eV"], "head": "copy", "batch_size": 8},
                "post_inference": [{"pool_path": "old.npz", "out_csv": "x.csv", "fidelity": "shots"}]}
    gw = build.gw_config(template, "gw_d0_k25", "s.npz", "runs/b", "pool.npz")
    assert gw["shots"]["packed_path"] == "s.npz" and gw["shots"]["head"] == "copy" and "aux" in gw
    assert gw["training"]["init_checkpoint"] == "gw.pt" and gw["training"]["checkpoint_path"] == "checkpoints/fewshot_bs1500/gw_d0_k25.pt"
    assert gw["training"]["metrics_csv_path"] == "runs/b/gw_d0_k25.metrics.csv" and gw["wandb"]["name"] == "fewshot_bs1500_gw_d0_k25"
    assert gw["post_inference"] == [{"pool_path": "pool.npz", "out_csv": "runs/b/pool_gw_d0_k25.csv", "fidelity": "shots"},
                                    {"pool_path": "pool.npz", "out_csv": "runs/b/poolgw_gw_d0_k25.csv"}]

    raw = build.raw_config(template, "raw_d0_k25", "c.npz", 25, "runs/b", "pool.npz")
    t = raw["training"]
    assert (t["epochs"], t["batch_size"], t["checkpoint_metric"]) == (2, 8, "last_epoch") and "init_checkpoint" not in t
    assert (t["backbone_lr"], t["head_lr"]) == LR["hi"] and raw["model"]["checkpoint_path"] == RAW_UMA
    assert "shots" not in raw and "aux" not in raw and raw["dataset"]["packed_path"] == "c.npz"
    assert raw["post_inference"] == [{"pool_path": "pool.npz", "out_csv": "runs/b/pool_raw_d0_k25.csv"}]
    assert raw["training"]["metrics_csv_path"] == "runs/b/raw_d0_k25.metrics.csv"
    long = build.raw_config(template, "raw_d0_k400", "c.npz", 400, "runs/b", "pool.npz")
    assert long["training"]["epochs"] == build.LONG_EPOCHS and long["training"]["scheduler"]["warmup_epochs"] == 0.5
    assert template["shots"]["packed_path"] == "SHOTS" and template["post_inference"][0]["pool_path"] == "old.npz"

    member = {"training": {"device": "cuda", "batch_size": 64, "init_checkpoint": "pre.pt", "num_workers": 8},
              "shots": {"packed_path": "s.npz"}, "wandb": {"enabled": True}, "post_inference": [{"pool_path": "p", "out_csv": "o"}]}
    k0 = build.k0_config(member, "gw.pt", "pool.npz", "runs/b/pool_k0.csv")
    assert k0["inference"] == {"pool_path": "pool.npz", "checkpoint_paths": ["gw.pt"], "out_csvs": ["runs/b/pool_k0.csv"], "batch_size": 16}
    assert (k0["training"]["device"], k0["training"]["num_workers"]) == ("cpu", 4) and k0["wandb"]["enabled"] is False
    assert not {"shots", "post_inference"} & set(k0) and "init_checkpoint" not in k0["training"]


def test_reading_rule():
    from fewshot_bs1500_report import verdict

    def row(low):
        return {"minus_finetune_ci95": [low, low + 0.01]}

    rows = {"25": {"uma_finetune": row(-0.02), "shift_global": row(-0.01)},     # k = 25 is not part of the rule
            "100": {"uma_finetune": row(0.05), "shift_global": row(0.02)}, "400": {"uma_finetune": row(0.03), "shift_global": row(0.01)}}
    assert verdict(rows) == {"ks": ["100", "400"], "finetune_beats_raw_control": True, "finetune_beats_constant_shift": True,
                             "claim": "transfer_holds_new_simulator_new_chemistry"}
    rows["400"]["shift_global"] = row(-0.005)                                    # the interval includes 0
    out = verdict(rows)
    assert out["finetune_beats_raw_control"] and not out["finetune_beats_constant_shift"] and out["claim"] == "report_as_limit"
    del rows["100"]["uma_finetune"]                                              # a missing arm fails its part
    assert verdict(rows)["finetune_beats_raw_control"] is False
    assert verdict({})["claim"] == "report_as_limit"
