"""Wave N (TASK-392): the builder of the supervision ablation and the OE62H locked-half runs."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

yaml = pytest.importorskip("yaml")
import build_wave_n as build  # noqa: E402


def _template(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


def test_sources_differ_only_in_their_label_file():
    template = _template("uma_fewshot_qm8cc2.yaml")
    a = build.source_config(template, "src_gw2", "d/src_gw2_train.npz", "runs/wave_n", "checkpoints/wave_n", "pool.npz")
    b = build.source_config(template, "src_pbe2", "d/src_pbe2_train.npz", "runs/wave_n", "checkpoints/wave_n", "pool.npz")
    for cfg in (a, b):
        assert cfg["model"]["checkpoint_path"].endswith("uma-s-1p2p1.pt") and "init_checkpoint" not in cfg["training"]
        assert "aux" not in cfg and "shots" not in cfg and cfg["targets"]["columns"] == ["S1_eV", "S2_eV"]
        t = cfg["training"]
        assert (t["epochs"], t["batch_size"], t["checkpoint_metric"]) == (40, 64, "val_energy_eV_mae")
        assert (t["backbone_lr"], t["head_lr"]) == (2e-4, 1e-3)
        assert "TASK-392" in cfg["wandb"]["tags"]
    strip = lambda c: {**c, "dataset": None, "post_inference": None, "wandb": None,  # noqa: E731
                       "training": {k: v for k, v in c["training"].items() if not k.endswith("_path")}}
    assert strip(a) == strip(b) and a["dataset"] != b["dataset"]
    assert a["training"]["checkpoint_path"] == "checkpoints/wave_n/src_gw2.pt"
    assert a["post_inference"] == [{"pool_path": "pool.npz", "out_csv": "runs/wave_n/qm8_src_gw2.csv"}]


def test_fine_tune_is_the_raw_control_recipe_with_a_source_start():
    from build_qm8_controls import control_config

    template = _template("uma_fewshot_qm8cc2.yaml")
    cfg = build.target_config(template, "ft_pbe2_d1_k100", "src_pbe2", "c/ctrl_d1_k100.npz", "runs/wave_n", "checkpoints/wave_n",
                              "pool.npz")
    raw = control_config(template, "ctrl_lo_d1_k100", "c/ctrl_d1_k100.npz", "lo", "runs/fewshot_qm8", "pool.npz")
    assert cfg["training"]["init_checkpoint"] == "checkpoints/wave_n/src_pbe2.pt"
    same = [k for k in raw["training"] if not k.endswith("_path")]
    assert {k: cfg["training"][k] for k in same} == {k: raw["training"][k] for k in same}
    assert cfg["dataset"] == raw["dataset"] and cfg["targets"] == raw["targets"] and cfg["loss"] == raw["loss"]
    assert cfg["post_inference"][0]["out_csv"] == "runs/wave_n/qm8_ft_pbe2_d1_k100.csv"
    assert set(build.TARGETS.values()) == set(build.SOURCES)


def test_oe62h_draws_are_nested_seeded_and_stay_in_the_development_half():
    dev = [f"OE62H:D{i:03d}" for i in range(287)]
    draws = build.oe62h_dev_draws(dev)
    assert len(draws) == 3 and all(sorted(d) == [25, 50, 100, 200] for d in draws)
    for shots in draws:
        assert all(shots[a] == shots[b][:a] for a, b in ((25, 50), (50, 100), (100, 200)))
        assert set(shots[200]) <= set(dev) and len(set(shots[200])) == 200
    assert draws[0][200] != draws[1][200] and build.oe62h_dev_draws(dev) == draws
    assert build.oe62h_dev_draws(list(reversed(dev))) == draws  # the order of the input does not matter


def test_oe62h_configs_keep_the_wave_f_recipe_and_the_raw_control_has_no_gw():
    from build_oe62h_shots import run_config

    template = _template("uma_fewshot_oe62h.yaml")
    cfg = build.oe62h_gw_config(template, "oe62h_d0_k25", "d/oe62h_d0_k25.npz", "runs/wave_n", "checkpoints/wave_n")
    old = run_config(template, "f0_k25", "d/oe62h_d0_k25.npz", "runs/fewshot_oe62h")
    same = [k for k in old["training"] if not k.endswith("_path")]
    assert {k: cfg["training"][k] for k in same} == {k: old["training"][k] for k in same}
    assert cfg["shots"] == old["shots"] and cfg["aux"] == old["aux"] and cfg["loss"] == old["loss"] and cfg["targets"] == old["targets"]
    assert cfg["post_inference"] == {"pool_path": template["post_inference"]["pool_path"], "out_csv": "runs/wave_n/ext_oe62h_d0_k25.csv"}

    raw = build.oe62h_raw_config(template, "oe62h_raw_d0_k25", "d/oe62h_raw_d0_k25.npz", "runs/wave_n", "checkpoints/wave_n")
    assert "aux" not in raw and "shots" not in raw and "init_checkpoint" not in raw["training"]
    assert raw["targets"]["columns"] == [f"S{i}_eV" for i in range(1, 6)]
    assert raw["dataset"] == {"packed_path": "d/oe62h_raw_d0_k25.npz"}
    assert (raw["training"]["epochs"], raw["training"]["batch_size"], raw["training"]["checkpoint_metric"]) == (2, 8, "last_epoch")
    assert raw["post_inference"]["out_csv"] == "runs/wave_n/ext_oe62h_raw_d0_k25.csv"


def test_raw_training_file_tiles_the_shots_and_validates_on_them():
    pool = {"numbers": np.array([6, 1, 8, 1, 1], dtype=np.uint8), "positions": np.arange(15, dtype=np.float32).reshape(5, 3),
            "atom_offsets": np.array([0, 2, 5]), "molecule_key": np.array(["a", "b"])}
    targets = {"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [2.0, 3.0, 4.0, 5.0, 6.0]}
    out = build.raw_training_file(["b", "a"], 5, pool, {"a": 0, "b": 1}, targets)
    assert out["molecule_key"].tolist() == ["b", "a", "b", "a", "b", "b", "a"]
    assert out["split"].tolist() == ["train"] * 5 + ["val"] * 2
    assert out["targets"].shape == (7, 5) and out["targets"][0].tolist() == targets["b"]
    assert out["atom_offsets"].tolist() == [0, 3, 5, 8, 10, 13, 16, 18]


def test_visnet_manifest_tiles_the_shots_and_keeps_roles_apart():
    import build_wave_n_visnet as visnet

    base = {k: {"molecule_key": k, "S1_eV": "9", "S2_eV": "9", "status": "ok", "qm9_id": k} for k in "abcdefg"}
    cc2 = {k: (5.0 + i, 4.0 + i) for i, k in enumerate("abcdefg")}          # deliberately unsorted
    rows, roles = visnet.manifest_rows(base, cc2, ["a", "b", "c"], ["d", "e"], ["f", "g"], rows_per_epoch=7)
    assert [r["molecule_key"] for r in rows] == ["a", "b", "c", "a", "b", "c", "a", "d", "e", "f", "g"]
    assert (rows[0]["S1_eV"], rows[0]["S2_eV"]) == ("4.000000", "5.000000") and rows[0]["qm9_id"] == "a"
    assert roles == [("a", "train"), ("b", "train"), ("c", "train"), ("d", "val"), ("e", "val"), ("f", "test"), ("g", "test")]
    assert base["a"]["S1_eV"] == "9"                                         # the source rows are not changed
    with pytest.raises(ValueError):
        visnet.manifest_rows(base, cc2, ["a", "b"], ["b"], ["f"])
    assert visnet.ROWS_PER_EPOCH * visnet.EPOCHS == 2 * 13384                # the sample count of the UMA runs


def test_visnet_configs_differ_only_in_the_encoder_source():
    import build_wave_n_visnet as visnet

    template = _template("pubchemqc_e20_enc_qm9gwbse_full_finetune_s17.yaml")
    cfgs = {s: visnet.run_config(template, f"visnet_{s}_d0_k25", s, "m.csv", "s.csv", "runs/wave_n/visnet", "checkpoints/wave_n")
            for s in visnet.SOURCES}
    assert "transfer" not in cfgs["raw"]
    assert cfgs["tddft"]["transfer"] == {"checkpoint_path": "checkpoints/pubchemqc_s5_pretrain_e20.pt", "mode": "encoder_finetune"}
    assert cfgs["gw"]["transfer"]["checkpoint_path"].endswith("pubchemqc_e20_enc_qm9gwbse_full_finetune_s17.pt")
    strip = lambda c: {k: v for k, v in c.items() if k not in ("transfer", "wandb", "evaluation")} | {  # noqa: E731
        "training": {k: v for k, v in c["training"].items() if not k.endswith("_path")}}
    assert strip(cfgs["raw"]) == strip(cfgs["tddft"]) == strip(cfgs["gw"])
    cfg = cfgs["gw"]
    assert cfg["model"] == template["model"] and cfg["targets"]["columns"] == ["S1_eV", "S2_eV"]
    assert cfg["dataset"]["manifest_path"] == "m.csv" and cfg["dataset"]["split_path"] == "s.csv"
    assert (cfg["training"]["epochs"], cfg["training"]["batch_size"]) == (4, 8)
    assert cfg["evaluation"]["predictions_csv_path"] == "runs/wave_n/visnet/visnet_gw_d0_k25.dev_predictions.csv"
    tiny = visnet.smoke_config(cfg, "runs/wave_n/visnet/smoke/gw")
    for c in (cfg, tiny):   # build_scheduler rejects warmup_epochs >= epochs
        assert 0 < c["training"]["scheduler"]["warmup_epochs"] < c["training"]["epochs"]
    assert tiny["training"]["device"] == "cpu" and tiny["training"]["epochs"] == 2 and tiny["wandb"]["enabled"] is False
    assert cfg["training"]["device"] == "cuda" and cfg["training"]["epochs"] == 4


def test_visnet_controls_change_one_thing_each():
    import build_visnet_controls as controls
    import build_wave_n_visnet as visnet

    template = _template("pubchemqc_e20_enc_qm9gwbse_full_finetune_s17.yaml")
    dirs = ("runs/wave_n/visnet", "checkpoints/wave_n")
    plain = lambda c: {k: v for k, v in c.items() if k not in ("transfer", "wandb", "evaluation")} | {  # noqa: E731
        "training": {k: v for k, v in c["training"].items() if not k.endswith("_path")}}
    raw = visnet.run_config(template, "visnet_raw_d0_k400", "raw", "m.csv", "s.csv", *dirs)
    long = controls.long_config(template, "visnet_rawlong_d0_k400", "m.csv", "s.csv", *dirs)
    assert long["training"]["epochs"] == 8 * raw["training"]["epochs"] and "transfer" not in long
    long["training"]["epochs"] = raw["training"]["epochs"]
    assert plain(long) == plain(raw)

    tddft = visnet.run_config(template, "visnet_tddft_d0_k25", "tddft", "m.csv", "s.csv", *dirs)
    target = controls.target_config(template, "visnet_gw17_d0_k25", "checkpoints/wave_n/visnet_src17_gw.pt", "m.csv", "s.csv", *dirs)
    assert plain(target) == plain(tddft)
    assert target["transfer"] == {"checkpoint_path": "checkpoints/wave_n/visnet_src17_gw.pt", "mode": "encoder_finetune"}

    a = controls.source_config(template, "visnet_src17_gw", "gw.csv", "gw_s.csv", *dirs)
    b = controls.source_config(template, "visnet_src17_pbe", "pbe.csv", "pbe_s.csv", *dirs)
    for cfg in (a, b):
        assert "transfer" not in cfg and cfg["targets"]["columns"] == ["S1_eV", "S2_eV"]
        t = cfg["training"]
        assert (t["epochs"], t["batch_size"], t["scheduler"]) == (50, 16, template["training"]["scheduler"])
        cfg["dataset"].update(manifest_path="x", split_path="x")
    assert plain(a) == plain(b)
    # the fine-tunes load the file their source writes
    assert a["training"]["checkpoint_path"] == target["transfer"]["checkpoint_path"]
