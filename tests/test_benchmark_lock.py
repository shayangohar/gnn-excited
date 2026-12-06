"""Tests for the benchmark locks (TASK-367): QUEST 2025 and BenchmarkSet1500 selection, split and scoring rules."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

pytest.importorskip("yaml")
import benchmark_lock as bl  # noqa: E402

BENZENE = np.array([6] * 6 + [1] * 6, dtype=np.uint8)
RING = np.array([[1.39 * np.cos(a), 1.39 * np.sin(a), 0.0] for a in np.arange(6) * np.pi / 3]
                + [[2.48 * np.cos(a), 2.48 * np.sin(a), 0.0] for a in np.arange(6) * np.pi / 3])


def _xyz(numbers, positions) -> str:
    return f"{len(numbers)}\ncomment\n" + "\n".join(f"{bl.symbol(int(z))} {x:.6f} {y:.6f} {w:.6f}" for z, (x, y, w) in zip(numbers, positions)) + "\n"


def _chain(n_heavy: int, element: int = 6):
    """A zig-zag chain of heavy atoms 1.5 A apart: enough for the element, size and contact rules."""
    numbers = np.array([element] * n_heavy, dtype=np.uint8)
    positions = np.array([[1.3 * i, 0.75 * (i % 2), 0.0] for i in range(n_heavy)])
    return numbers, positions


def test_small_helpers():
    assert bl.strip_stereo("InChI=1S/C4H8/c1-3-4-2/h3-4H,1-2H3/b4-3+") == "InChI=1S/C4H8/c1-3-4-2/h3-4H,1-2H3"
    assert bl.strip_stereo("InChI=1S/BrH/h1H") == "InChI=1S/BrH/h1H"          # a formula may start with B
    assert bl.formula(BENZENE) == "C6H6" and bl.formula(np.array([1, 17])) == "ClH"
    assert bl.group_of(_chain(10)[0]) == "primary" and bl.group_of(_chain(9)[0]) == "small_chonf"
    assert bl.group_of(np.array([6, 6, 16, 1])) == "small_heavy_element"
    assert bl.reason_class("unsupported element Se: this recipe covers H B C") == "unsupported element"
    assert bl.reason_class("shortest interatomic distance 0.75 A is below 0.9 A; ...") == "short contact"
    assert bl.reason_class("charged (odd electron count as a neutral molecule)") == "charged"
    assert bl.refcode_family("zzzawp10") == "ZZZAWP" and bl.formula_elements("C10 H8 S6") == {"C", "H", "S"}
    splits = [bl.split_of(f"FAM{i:03d}") for i in range(2000)]
    assert bl.split_of("ABAROL") == bl.split_of("ABAROL") and set(splits) == {"shot_pool", "dev", "test"}
    assert 0.44 < splits.count("shot_pool") / 2000 < 0.56 and 0.20 < splits.count("test") / 2000 < 0.30
    lock = {"benchmark": "x", "molecules": [{"id": "a"}], "sha256": "old", "locked_utc": "t"}
    digest = bl.lock_sha256(lock)
    assert digest == bl.lock_sha256({**lock, "sha256": "new", "locked_utc": "later"})
    assert digest != bl.lock_sha256({**lock, "molecules": [{"id": "b"}]})


def test_quest_geometry_mapping_and_reference_states():
    registry = {"geometries": {
        "acetylene_GS": {"species": "acetylene", "xyz": "geometries/xyz/acetylene_1.xyz", "variant": "GS", "default": True},
        "acetylene_ES1": {"species": "acetylene", "xyz": "geometries/xyz/acetylene_2.xyz", "variant": "ES1"},
        "water": {"species": "water", "xyz": "geometries/xyz/water.xyz"},
        "pentalene_unconstrained": {"species": "pentalene", "xyz": "geometries/xyz/pentalene_1.xyz", "variant": "unconstrained", "default": True},
        "pentalene_D2h": {"species": "pentalene", "xyz": "geometries/xyz/pentalene_2.xyz", "variant": "D2h"},
        "BH3": {"species": "BH3", "xyz": "charged/valence_IPs/geometries/BH3.xyz"}}}
    geometries = bl.quest_geometries(registry)
    assert len(geometries) == 5                                               # the charged-set geometry is not used
    assert bl.quest_geometry_for("Acetylene", geometries)["stem"] == "acetylene_1"
    assert bl.quest_geometry_for("Water ", geometries)["stem"] == "water"
    assert bl.quest_geometry_for("Pentalene (D2h)", geometries)["variant"] == "D2h"
    with pytest.raises(ValueError):
        bl.quest_geometry_for("Benzene", geometries)

    records = [{"Molecule": "X", "State": "^1B_2", "Spin": 1, "V/R": "R", "TBE/AVTZ": 5.0},
               {"Molecule": "X", "State": "^1A_1 [F]", "Spin": 1, "V/R": "V", "Special ?": "FL", "TBE/AVTZ": 3.0},
               {"Molecule": "X", "State": "^1A_2", "Spin": 1, "V/R": "V", "TBE/AVTZ": 5.5},
               {"Molecule": "X", "State": "^1B_1", "Spin": 3, "V/R": "V", "TBE/AVTZ": 4.0},   # label says singlet, Spin says triplet
               {"Molecule": "X", "State": "^1B_1", "Spin": 1, "V/R": "V", "TBE/AVTZ": 6.0}]
    assert bl.lowest_state(records, 1)[0] == 0 and bl.lowest_state(records, 3)[0] == 3 and bl.lowest_state(records, 2) is None
    assert bl.valence_singlets(records) == [2, 4]                             # the fluorescence record is not used

    numbers, positions = _chain(10)
    default = {"stem": "big", "xyz": "geometries/xyz/big.xyz", "variant": "", "default": False}
    entry, reason = bl.quest_entry("Big ", "CHROM", records, default, numbers, positions)
    assert reason is None and entry["id"] == "big" and entry["group"] == "primary" and entry["heavy_atoms"] == 10
    assert entry["S1"] == {"index": 0, "state": "^1B_2", "character": "R", "scored": False}   # lowest singlet is Rydberg
    assert entry["T1"]["index"] == 3 and entry["T1"]["scored"] is True and entry["valence_singlets"] == [2, 4]
    twisted = {**default, "variant": "twisted"}
    assert bl.quest_entry("Big", "MAIN", records, twisted, numbers, positions) == (None, "non-default geometry (twisted)")
    assert bl.quest_entry("Big", "MAIN", records, {**twisted, "default": True}, numbers, positions)[1] is None
    ion = np.array([6] * 9 + [7], dtype=np.uint8)
    assert bl.quest_entry("Ion", "MAIN", records, default, ion, positions)[1].startswith("charged")
    beryllium = np.array([6] * 8 + [4, 4], dtype=np.uint8)
    assert bl.quest_entry("Be", "MAIN", records, default, beryllium, positions)[1].startswith("unsupported element Be")
    assert bl.quest_entry("None", "MAIN", [], default, numbers, positions)[1].startswith("no singlet")


def _prediction(mid, singlets, triplets=None, reason=None):
    def part(values):
        ok = values is not None
        return {"status": "ok" if ok else "abstained", "energy_eV": values, "oscillator_strength": [0.1] * 5 if ok else None}
    return {"id": mid, "status": "ok" if singlets else "abstained", "reason": reason, "singlets": part(singlets), "triplets": part(triplets)}


def test_scoring_rules(tmp_path):
    assert bl.assignment_bound([4.0, 5.0, 6.0, 7.0, 8.0], [5.1, 6.9]) == pytest.approx(0.1)
    assert bl.assignment_bound([4.0, 5.0, 6.0, 7.0, 8.0], [4.4, 4.5]) == pytest.approx((0.4 + 0.5) / 2)   # one state each
    assert bl.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert bl.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert bl.spearman([1, 2], [2, 1]) is None and bl.spearman([1, 1, 1], [1, 2, 3]) is None
    assert bl.error_summary([], []) == {"n": 0, "mae_eV": None, "signed_eV": None, "spearman": None}

    # QUEST: molecule a is scored on S1 and T1; b's lowest singlet is Rydberg (S1 not scored); c abstains
    raw = tmp_path / "raw"
    (raw / "Q/data").mkdir(parents=True)
    states = [{"Spin": 1, "V/R": "V", "TBE/AVTZ": 4.0, "Safe ? (~50 meV)": "Y", "f [LR-CC3/AVTZ]": 0.3},
              {"Spin": 1, "V/R": "V", "TBE/AVTZ": 5.0}, {"Spin": 3, "V/R": "V", "TBE/AVTZ": 3.0}]
    for name in "abc":
        (raw / f"Q/data/{name}.json").write_text(json.dumps(states))
    def entry(mid, s1_scored=True):
        return {"id": mid, "group": "primary", "data": f"data/{mid}.json", "valence_singlets": [0, 1],
                "S1": {"index": 0, "scored": s1_scored}, "T1": {"index": 2, "scored": True}}
    lock = {"benchmark": "quest2025", "sha256": "h", "source": {"raw_dir": "Q"}, "molecules": [entry("a"), entry("b", False), entry("c")]}
    predictions = {"a": _prediction("a", [4.2, 5.1, 6, 7, 8], [2.9, 4, 5, 6, 7]),
                   "b": _prediction("b", [4.4, 5.0, 6, 7, 8], [3.3, 4, 5, 6, 7]),
                   "c": _prediction("c", None, None, reason="short contact")}
    report = bl.score_quest(lock, predictions, raw)
    primary = report["groups"]["primary"]
    assert (primary["molecules"], primary["abstained"]) == (3, 1)
    assert primary["S1"]["n"] == 1 and primary["S1"]["mae_eV"] == pytest.approx(0.2) and primary["S1"]["signed_eV"] == pytest.approx(0.2)
    assert primary["T1"]["n"] == 2 and primary["T1"]["mae_eV"] == pytest.approx(0.2) and primary["S1_safe"]["n"] == 1
    assert primary["assignment_bound_mae_eV"] == pytest.approx((0.15 + 0.2) / 2) and primary["S1_f_mae"] == pytest.approx(0.2)
    assert [m["abstained"] for m in report["molecules"]] == [None, None, "short contact"]

    # BenchmarkSet1500: only the requested split is scored
    (raw / "B").mkdir()
    with open(raw / "B/table.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ID", *bl.BS1500_REFERENCE.values()])
        writer.writerows([["AAA", 3.0, 4.0, 2.0, 2.5], ["BBB", 3.5, 4.5, 2.5, 3.0], ["CCC", 5.0, 6.0, 4.0, 4.5], ["DDD", 1, 1, 1, 1]])
    lock = {"benchmark": "bs1500", "sha256": "h", "source": {"raw_dir": "B", "table": "table.csv"},
            "molecules": [{"id": mid, "split": split} for mid, split in (("AAA", "dev"), ("BBB", "dev"), ("CCC", "dev"), ("DDD", "test"))]}
    predictions = {"AAA": _prediction("AAA", [3.1, 4.0, 5, 6, 7], [2.0, 2.6, 3, 4, 5]),
                   "BBB": _prediction("BBB", [3.4, 4.5, 5, 6, 7], [2.5, 3.1, 4, 5, 6]),
                   "CCC": _prediction("CCC", [5.3, 6.0, 7, 8, 9], None)}
    dev = bl.score_bs1500(lock, predictions, raw, "dev")
    assert dev["molecules"] == 3 and dev["abstained"] == 0
    assert dev["states"]["S1"]["mae_eV"] == pytest.approx((0.1 + 0.1 + 0.3) / 3) and dev["states"]["S1"]["spearman"] == pytest.approx(1.0)
    assert dev["states"]["T2"]["n"] == 2 and dev["states"]["T2"]["mae_eV"] == pytest.approx(0.1)
    test = bl.score_bs1500(lock, predictions, raw, "test")
    assert test["molecules"] == 1 and test["abstained"] == 1 and test["states"]["S1"]["n"] == 0


def test_bs1500_build_verify_and_final_guard(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    base = raw / "bs1500"
    (base / "xyz").mkdir(parents=True)
    (base / "ffxg4-z2e65").mkdir()
    rows = [("GOODAA", "C10", _chain(10), "InChI=1S/x"), ("GOODBB", "C12", _chain(12), "InChI=1S/y"),
            ("SELENA", "C8 Se2", (np.array([6] * 8 + [34, 34], dtype=np.uint8), _chain(10)[1]), "InChI=1S/z"),
            ("OEPOOL01", "C10", _chain(10), "InChI=1S/w"), ("INQM9A", "C10", _chain(10), "InChI=1S/q/t1-"),
            ("SHORTA", "C10", (_chain(10)[0], _chain(10)[1] * 0.5), "InChI=1S/v")]
    with open(base / "ffxg4-z2e65/BenchmarkSet1500.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["ID", "InChI", "formula", *bl.BS1500_REFERENCE.values()])
        for refcode, formula, (numbers, positions), inchi in rows:
            writer.writerow([refcode, inchi, formula, 3.0, 4.0, 2.0, 2.5])
            (base / "xyz" / f"{refcode}.xyz").write_text(_xyz(numbers, positions))
    monkeypatch.setattr(bl, "BS1500_KS", (1,))
    monkeypatch.setattr(bl, "split_of", lambda family: "shot_pool")
    lock = bl.build_bs1500(raw, {"OEPOOL"}, {"InChI=1S/q": "123"})
    assert [m["id"] for m in lock["molecules"]] == ["GOODAA", "GOODBB"]
    reasons = {e["id"]: bl.reason_class(e["reason"]) for e in lock["excluded"]}
    assert reasons == {"SELENA": "unsupported element", "OEPOOL01": "in the project's external pools",
                       "INQM9A": "in QM9GWBSE", "SHORTA": "short contact"}
    assert lock["counts"]["kept"] == 2 and lock["counts"]["splits"] == {"shot_pool": 2}
    assert len(lock["few_shot_draws"]) == 3 and all(len(d["1"]) == 1 for d in lock["few_shot_draws"])
    lock["sha256"] = bl.lock_sha256(lock)
    assert bl.verify(lock, raw) == []
    (base / "xyz/GOODAA.xyz").write_text(_xyz(*_chain(11)))
    assert bl.verify(lock, raw) == ["xyz/GOODAA.xyz: checksum differs or file missing"]
    lock["molecules"][0]["split"] = "test"
    assert bl.verify(lock, raw)[0].startswith("the lock's sha256")

    assert bl.is_final({"benchmark": "quest2025"}, None) and bl.is_final({"benchmark": "bs1500"}, "test")
    assert not bl.is_final({"benchmark": "bs1500"}, "dev")
    path = tmp_path / "quest.lock.json"
    quest = {"benchmark": "quest2025", "source": {"raw_dir": "Q"}, "molecules": [], "files": {}}
    quest["sha256"] = bl.lock_sha256(quest)
    path.write_text(json.dumps(quest))
    with pytest.raises(SystemExit, match="confirm-final"):
        bl.main(["score", "--lock", str(path), "--raw", str(raw), "--predictions", "p.json"])
    report = tmp_path / "final.json"
    report.write_text("{}")
    with pytest.raises(SystemExit, match="already scored"):
        bl.main(["score", "--lock", str(path), "--raw", str(raw), "--predictions", "p.json", "--confirm-final", "--report", str(report)])
