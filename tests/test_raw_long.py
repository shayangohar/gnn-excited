"""TASK-404: the longer raw UMA-S controls, their development gate and the one test pass (synthetic data)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

yaml = pytest.importorskip("yaml")
import build_raw_long as build  # noqa: E402
import raw_long_report as report  # noqa: E402

ENERGY = [f"S{i}_eV" for i in range(1, 6)]
CHANGED = {"epochs", "max_hours", "checkpoint_metric", "checkpoint_path", "metrics_csv_path", "summary_json_path", "scheduler"}


def _template(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


def test_long_controls_change_only_the_schedule_and_the_checkpoint_choice():
    from build_bs1500_fewshot import raw_config
    from build_wave_n import oe62h_raw_config

    oe, qm8 = _template("uma_fewshot_oe62h.yaml"), _template("uma_fewshot_qm8cc2.yaml")
    pairs = [(oe62h_raw_config(oe, "s", "d.npz", "r", "c"), build.oe62h_config(oe, "l", "d.npz", "r", "c")),
             (raw_config(qm8, "s", "d.npz", 25, "r", "p", "t"), build.bs1500_config(qm8, "l", "d.npz", 25, "r", "c", "p", "t"))]
    for short, long in pairs:
        a, b = short["training"], long["training"]
        assert set(a) == set(b) and {k for k in a if a[k] != b[k]} <= CHANGED
        assert (a["epochs"], b["epochs"]) == (2, 6) and b["checkpoint_metric"] == "val_energy_eV_mae"
        assert {k: v for k, v in a["scheduler"].items() if k != "warmup_epochs"} == {k: v for k, v in b["scheduler"].items() if k != "warmup_epochs"}
        for key in ("model", "dataset", "targets", "loss"):
            assert short[key] == long[key]
        assert "init_checkpoint" not in b and "aux" not in long and "shots" not in long
        assert "TASK-404" in long["wandb"]["tags"]
    outs = [p["out_csv"] for p in pairs[1][1]["post_inference"]]
    assert outs == ["r/pool_l.csv", "r/testpool_l.csv"] and pairs[0][1]["post_inference"]["out_csv"] == "r/ext_l.csv"


def test_held_back_molecules_are_never_shots_and_the_training_rows_match_the_short_control():
    from build_wave_n import raw_training_file

    keys = [f"m{i}" for i in range(12)]
    pool = {"numbers": np.arange(24, dtype=np.uint8), "positions": np.arange(72, dtype=np.float32).reshape(24, 3),
            "atom_offsets": np.arange(0, 25, 2)}
    index, targets = {k: i for i, k in enumerate(keys)}, {k: [i + s / 10 for s in range(5)] for i, k in enumerate(keys)}
    val = build.held_back(keys, keys[:8])
    assert val == sorted(keys[8:])
    long, short = build.oe62h_file(keys[:4], 10, val, pool, index, targets), raw_training_file(keys[:4], 10, pool, index, targets)
    assert build.same_training_data(long, short)
    split = long["split"].astype(str)
    assert (split == "train").sum() == 10 and list(long["molecule_key"][split == "val"]) == val
    assert not set(long["molecule_key"][split == "train"]) & set(val)
    assert not build.same_training_data(build.oe62h_file(keys[1:5], 10, val, pool, index, targets), short)


def test_gate_needs_every_run_the_stored_numbers_and_a_flat_curve():
    assert report.late_gain([0.5, 0.3, 0.2, 0.2, 0.2, 0.2]) == 0.0
    assert report.late_gain([0.5, 0.4, 0.35, 0.30, 0.27, 0.25]) == pytest.approx(0.05)
    flat = {"oe62h_k25": 0.002}
    assert report.gate([], flat, {})["pass"]
    assert not report.gate(["x.csv"], flat, {})["pass"]
    assert not report.gate([], flat, {"oe62h_k25": {"raw": 0.1}})["pass"]
    assert not report.gate([], {"oe62h_k25": 0.002, "bs1500_k25": 0.011}, {})["pass"]
    assert not report.gate([], {}, {})["pass"]


def _project(root: Path, late_drop: float = 0.0) -> None:
    """A tiny project tree: 6 OE62H dev + 4 test molecules, 4 BS1500 dev + 5 test, every prediction file."""
    rng = np.random.default_rng(0)
    write = lambda path, text: (path.parent.mkdir(parents=True, exist_ok=True), path.write_text(text, encoding="utf-8"))  # noqa: E731

    def table(path: Path, header: list[str], rows: list[list]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerows([header, *rows])

    oe = {f"D{i}": "dev" for i in range(6)} | {f"T{i}": "test" for i in range(4)}
    oe_y = {k: np.sort(rng.uniform(2, 6, 5)) for k in oe}
    table(root / "configs/splits/external_dev_test.csv", ["set", "molecule_key", "half"], [["OE62H", k, h] for k, h in oe.items()])
    table(root / "data/processed/external_testsets/labels.csv", ["set", "molecule_key", *ENERGY], [["OE62H", k, *y] for k, y in oe_y.items()])
    ks = [25, 50, 100, 200]
    shots = [{str(k): ["D0", "D1"] for k in ks} for _ in range(3)]
    write(root / "data/processed/wave_n/manifest.json", json.dumps({"oe62h": {"ks": ks, "shots": shots, "test_keys": ["T0", "T1", "T2", "T3"]}}))
    bs = {f"V{i}": "dev" for i in range(4)} | {f"X{i}": "test" for i in range(5)}
    bs_y = {k: np.sort(rng.uniform(2, 6, 2)) for k in bs}
    from benchmark_lock import BS1500_REFERENCE

    write(root / "configs/benchmarks/bs1500.lock.json", json.dumps({"source": {"raw_dir": "bs", "table": "t.csv"},
                                                                    "molecules": [{"id": k, "split": s} for k, s in bs.items()]}))
    table(root / "data/raw/benchmarks/bs/t.csv", ["ID", BS1500_REFERENCE["S1"], BS1500_REFERENCE["S2"]], [[k, *y] for k, y in bs_y.items()])
    table(root / "data/processed/bs1500_fewshot/labels.csv", ["molecule_key", "split", "S1_ref_eV", "S2_ref_eV"],
          [[k, "dev", *bs_y[k]] for k, s in bs.items() if s == "dev"])

    def pred(path: Path, truth: dict, keys: list[str], off: float) -> None:
        n = len(next(iter(truth.values())))
        table(path, ["molecule_key", *(f"prediction_{c}" for c in ENERGY[:n])], [[k, *(truth[k] + off)] for k in keys])

    run, off = root / "runs/wave_n", {"k0": 0.4, "raw": 0.3, "rawlong": 0.25, "finetune": 0.1}
    pred(root / "runs/fewshot_oe62h/ext_k0.csv", oe_y, list(oe), off["k0"])
    curve = [0.5, 0.3, 0.25, 0.25, 0.25, 0.25 - late_drop]

    def metrics(name: str) -> None:
        table(run / f"{name}.metrics.csv", ["epoch", "val_energy_eV_mae"], [[i + 1, v] for i, v in enumerate(curve)])

    for d in range(3):
        for k in ks:
            pred(run / f"ext_oe62h_d{d}_k{k}.csv", oe_y, list(oe), off["finetune"])
            pred(run / f"ext_oe62h_raw_d{d}_k{k}.csv", oe_y, list(oe), off["raw"])
            pred(run / f"ext_oe62h_rawlong_d{d}_k{k}.csv", oe_y, list(oe), off["rawlong"])
            metrics(f"oe62h_rawlong_d{d}_k{k}")
        for k in (25, 100):
            for prefix, folder, split in (("pool", "fewshot_bs1500", "dev"), ("testpool", "fewshot_bs1500_final", "test")):
                keys = [m for m, s in bs.items() if s == split]
                pred(root / f"runs/{folder}/{prefix}_k0.csv", bs_y, keys, off["k0"])
                pred(root / f"runs/{folder}/{prefix}_gw_d{d}_k{k}.csv", bs_y, keys, off["finetune"])
                pred(root / f"runs/{folder}/{prefix}_raw_d{d}_k{k}.csv", bs_y, keys, off["raw"])
                pred(run / f"{prefix}_bs1500_rawlong_d{d}_k{k}.csv", bs_y, keys, off["rawlong"])
            metrics(f"bs1500_rawlong_d{d}_k{k}")
    oe_rows = {str(k): {arm: {"S1_mae_eV": off[arm]} for arm in report.STORED} for k in ks}
    bs_rows = {str(k): {name: {"E_agg_eV": off[arm]} for name, arm in (("k0", "k0"), ("uma_finetune", "raw"), ("finetune", "finetune"))} for k in (25, 100)}
    for half, path in (("dev", "fewshot_bs1500_report.json"), ("test", "fewshot_bs1500_report_test.json")):
        write(run / f"oe62h_report_{half}.json", json.dumps({"k": oe_rows}))
        write(root / "runs" / path, json.dumps({"k": bs_rows}))


def _run(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["raw_long_report.py", *argv])
    report.main()


def test_the_test_halves_are_read_once_and_only_after_a_passed_gate(tmp_path, monkeypatch):
    _project(tmp_path)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="gate has not passed"):
        _run(monkeypatch, "--half", "test", "--confirm-final")
    _run(monkeypatch, "--half", "dev")
    dev = json.loads(Path("runs/wave_n/raw_long_report_dev.json").read_text(encoding="utf-8"))
    assert dev["gate"]["pass"] and dev["oe62h"]["25"]["molecules"] == [4, 4, 4]
    with pytest.raises(SystemExit, match="confirm-final"):
        _run(monkeypatch, "--half", "test")
    _run(monkeypatch, "--half", "test", "--confirm-final")
    out = json.loads(Path("runs/wave_n/raw_long_report_test.json").read_text(encoding="utf-8"))
    row = out["oe62h"]["200"]
    assert row["raw_best"]["run"] == "raw_long" and row["raw_long"]["mae_eV"] == pytest.approx(0.25)
    assert row["differences"]["finetune_minus_raw_best"]["relative"] == pytest.approx(-0.6) and out["bs1500"]["25"]["molecules"] == [5, 5, 5]
    p = out["predictions"]
    assert not any(p["R1_long_changes_oe62h_raw_by_under_15pct"].values()) and p["R4_long_cuts_bs1500_raw_by_5pct_at_100"]
    assert all(all(p[name].values()) for name in p if name.startswith(("R2", "R3")))
    with pytest.raises(SystemExit, match="already scored"):
        _run(monkeypatch, "--half", "test", "--confirm-final")


def test_an_unconverged_run_or_a_changed_stored_number_keeps_the_test_halves_unread(tmp_path, monkeypatch):
    _project(tmp_path, late_drop=0.05)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="GATE FAILED"):
        _run(monkeypatch, "--half", "dev")
    with pytest.raises(SystemExit, match="gate has not passed"):
        _run(monkeypatch, "--half", "test", "--confirm-final")
    _project(tmp_path)
    _run(monkeypatch, "--half", "dev")
    stored = Path("runs/fewshot_bs1500_report_test.json")
    rows = json.loads(stored.read_text(encoding="utf-8"))
    rows["k"]["25"]["finetune"]["E_agg_eV"] = 0.2
    stored.write_text(json.dumps(rows), encoding="utf-8")
    with pytest.raises(SystemExit, match="stays unscored"):
        _run(monkeypatch, "--half", "test", "--confirm-final")
    assert not Path("runs/wave_n/raw_long_report_test.json").exists()
