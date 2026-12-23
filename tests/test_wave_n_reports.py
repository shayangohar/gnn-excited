"""Wave N (TASK-392): the rules inside the report scripts, on synthetic numbers (no project data, no torch)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


def test_delta_arms_correct_a_cheap_base_and_the_control_curve_takes_the_better_run():
    import qm8_wave_n_report as report

    rng = np.random.default_rng(0)
    y = np.sort(rng.uniform(4, 8, size=(200, 2)), axis=1)
    base = y * 1.05 + 0.2                                    # a cheap method: scaled and shifted
    shots = slice(0, 50)
    plain = report.delta_prediction("tddft_as_cc2", base[shots], y[shots], base)
    shifted = report.delta_prediction("delta_shift_per_state", base[shots], y[shots], base)
    affine = report.delta_prediction("delta_affine_per_state", base[shots], y[shots], base)
    errors = [float(np.abs(p - y).mean()) for p in (plain, shifted, affine)]
    assert errors[0] > errors[1] > errors[2] and errors[2] < 1e-6
    row, per_molecule = report.arm_row([np.abs(plain - y), np.abs(shifted - y)])
    assert row["draws"] == 2 and row["E_agg_eV"] == pytest.approx((errors[0] + errors[1]) / 2)
    assert per_molecule.shape == (200,) and row["E_agg_per_draw_eV"] == pytest.approx(errors[:2])
    rows = {"25": {"uma_finetune": 0.37, "uma_finetune_long": None}, "400": {"uma_finetune": 0.23, "uma_finetune_long": 0.19},
            "1600": {"uma_finetune": 0.20, "uma_finetune_long": 0.13}}
    assert report.best_control_curve(rows, 17234, 0.076) == [(25, 0.37), (400, 0.19), (1600, 0.13), (17234, 0.076)]
    assert set(report.NEVER_SCORED_ON_TEST) == {"uma_finetune_long", "finetune_noreplay", *report.DELTA_ARMS}
    assert report.APPROVED_ON_TEST == ("uma_finetune_long",)  # the one arm the user approved for the locked half


def _supervision_rows(gw2: float, pbe2: float, ci_pbe_minus_gw: list[float]) -> dict:
    def cell(a: float, b: float, ci=None) -> dict:
        return {"eV": a - b, "ci95": ci or [a - b - 0.002, a - b + 0.002]}

    rows = {}
    for k, scale in (("25", 1.0), ("100", 0.8), ("400", 0.6), ("1600", 0.5)):
        g, p, raw, full = gw2 * scale, pbe2 * scale, 0.35 * scale, 0.16 * scale
        rows[k] = {"src_gw2": {"E_agg_eV": g}, "src_pbe2": {"E_agg_eV": p}, "raw_best": {"E_agg_eV": raw}, "gw_full": {"E_agg_eV": full},
                   "differences": {"src_pbe2_minus_src_gw2": cell(p, g, [c * scale for c in ci_pbe_minus_gw]),
                                   "src_gw2_minus_src_pbe2": cell(g, p, [-c * scale for c in reversed(ci_pbe_minus_gw)]),
                                   "src_gw2_minus_raw_best": cell(g, raw), "src_pbe2_minus_raw_best": cell(p, raw)}}
    return rows


def test_supervision_reading_rule():
    import supervision_report as report

    zero = {"src_gw2": 0.30, "src_pbe2": 0.20, "gw_full": 0.287}
    same = report.verdicts(_supervision_rows(0.20, 0.19, [-0.02, 0.0]), zero)
    assert same["P1_pbe2_not_worse_than_gw2_at_25_and_100"] and same["reading"] == "excited_state_pretraining"
    assert same["P2_both_sources_beat_best_raw_at_every_k"] and same["P4_pbe2_zero_shot_below_gw_full_zero_shot"]
    assert same["P3_gw2_at_least_10pct_worse_than_gw_full_at_25"]              # 0.20 against 0.16
    gw_wins = report.verdicts(_supervision_rows(0.18, 0.22, [0.03, 0.05]), zero)
    assert not gw_wins["P1_pbe2_not_worse_than_gw2_at_25_and_100"]
    assert gw_wins["reading"] == "higher_fidelity_pretraining_transfers_better"
    close = report.verdicts(_supervision_rows(0.200, 0.202, [-0.001, 0.005]), zero)  # GW ahead by 1%, interval spans zero
    assert close["reading"] == "no_detectable_difference"


def test_screening_recall_and_family_spread():
    import external_locked_report as report

    reference = np.arange(20, dtype=float)
    assert report.screening_recall(reference, reference) == {"hits": 2, "shortlist": 4, "recovered": 2}
    assert report.screening_recall(reference, -reference)["recovered"] == 0
    keys = ["a", "b"]
    family = lambda s1: [{"a": np.array([s1[0], 9, 9, 9, 9.0]), "b": np.array([s1[1], 9, 9, 9, 9.0])}]  # noqa: E731
    spread = report.family_spread([family((3.0, 4.0)), family((3.2, 4.0)), family((1e9, 4.0))], [0.5, 0.25, 0.25], keys)
    # molecule a: the third family is invalid, so weights 2/3 and 1/3 on 3.0 and 3.2
    assert spread[0] == pytest.approx(np.sqrt(2 / 3 * (3.0 - 3.2 / 3 - 2.0) ** 2 + 1 / 3 * (3.2 - 3.2 / 3 - 2.0) ** 2))
    assert spread[1] == pytest.approx(0.0)
    assert set(report.DEV_EXPECTED) == set(report.SETS) and "QM9" not in report.SETS


def test_oe62h_rows_and_verdicts():
    import oe62h_locked_report as report

    rng = np.random.default_rng(1)
    n = 287
    noise = np.abs(rng.normal(0, 1, size=(3, n, 5)))
    scale = {"k0": 0.30, "shift_global": 0.24, "shift_per_state": 0.24, "affine_per_state": 0.23, "element_offsets": 0.20,
             "feature_ridge": 0.17, "raw": 0.60, "finetune": 0.12}
    errors = {arm: [s * noise[d] for d in range(3)] for arm, s in scale.items()}
    signed = {arm: [0.0, 0.0, 0.0] for arm in scale}
    rows = report.rows_from_errors(errors, signed, paired=True)
    assert rows["finetune"]["S1_mae_eV"] == pytest.approx(0.12 * noise[:, :, 0].mean())
    assert rows["feature_ridge"]["minus_finetune_ci95"][0] > 0 and rows["raw"]["minus_k0_eV"] > 0
    assert "minus_finetune_eV" not in rows["finetune"] and "minus_k0_eV" not in rows["k0"]
    unpaired = report.rows_from_errors({a: [e[: 80 + i] for i, e in enumerate(v)] for a, v in errors.items()}, signed, paired=False)
    assert "minus_k0_eV" not in unpaired["finetune"] and len(unpaired["finetune"]["S1_mae_per_draw_eV"]) == 3
    by_k = {k: {arm: {**row, "S1_mae_eV": report.CROSS_FITTED[k] + 0.01} if arm == "finetune" else row for arm, row in rows.items()}
            for k in report.CROSS_FITTED}
    verdict = report.verdicts(by_k)
    assert all(verdict["finetune_within_0.02_of_cross_fitted"].values()) and all(verdict["finetune_beats_every_recalibration"].values())
    assert all(verdict["raw_control_worse_than_k0"].values())
    by_k["25"]["finetune"]["S1_mae_eV"] = report.CROSS_FITTED["25"] + 0.05
    assert not report.verdicts(by_k)["finetune_within_0.02_of_cross_fitted"]["25"]


def test_method_tables():
    import method_disagreement_report as report

    rng = np.random.default_rng(2)
    a = np.sort(rng.uniform(4, 8, size=(500, 2)), axis=1)
    row = report.pair_row(a + 0.3, a)
    assert row["signed_eV"] == [0.3, 0.3] and row["mae_eV"] == [0.3, 0.3] and row["mae_after_median_shift_eV"] == [0.0, 0.0]
    assert row["spearman"] == [1.0, 1.0]
    molecules = [{"qm9gwbse": "member:7", "S1_pred": 5.1, "S1_ref": 4.8, "T1_pred": 3.0, "T1_ref": 3.4},
                 {"qm9gwbse": "member:9", "S1_pred": 6.0, "S1_ref": 5.8, "T1_pred": None, "T1_ref": 4.0},
                 {"qm9gwbse": None, "S1_pred": 2.0, "S1_ref": 9.0, "T1_pred": 1.0, "T1_ref": 9.0}]
    gw = {"7": {"S1": 5.0, "T1": 3.1}, "9": {"S1": 6.1, "T1": 3.5}}
    out = report.quest_rows(molecules, gw)
    assert out["S1"]["molecules"] == 2 and out["T1"]["molecules"] == 1
    assert out["S1"]["label_minus_reference"]["mae_eV"] == pytest.approx(0.25)       # (0.2 + 0.3) / 2
    assert out["S1"]["prediction_minus_label"]["signed_eV"] == pytest.approx(0.0)     # +0.1 and -0.1
    assert out["T1"]["label_minus_reference"]["signed_eV"] == pytest.approx(-0.3)


def test_selection_rules_are_label_free_and_cover_the_pool():
    import selection_study as study

    rng = np.random.default_rng(3)
    x = np.vstack([rng.normal(0, 0.1, size=(40, 3)), rng.normal(5, 0.1, size=(40, 3)), rng.normal(-5, 0.1, size=(20, 3))])
    order = study.farthest_point_order(x, 3)
    assert len(set(order)) == 3 and {i // 40 if i < 80 else 2 for i in order} == {0, 1, 2}   # one point per cluster
    assert study.farthest_point_order(x, 0) == [] and len(study.farthest_point_order(x[:2], 5)) == 2
    lev = study.leverage_order(study.principal_scores(x, rank=3), 10)
    assert len(set(lev)) == 10
    assert study.allocate({"a": 100, "b": 25, "c": 1}, 16) == {"a": 10, "b": 5, "c": 1}       # sqrt weights 10 : 5 : 1
    quota = study.allocate({"a": 100, "b": 4, "c": 1}, 50)
    assert sum(quota.values()) == 50 and quota["b"] == 4 and quota["c"] == 1                 # small strata are capped
    assert sum(study.allocate({"a": 3, "b": 3}, 10).values()) == 6
    strata = ["A"] * 40 + ["B"] * 40 + ["C"] * 20
    chosen = study.stratified_selection(x, strata, 12)
    assert len(set(chosen)) == 12 and {strata[i] for i in chosen} == {"A", "B", "C"}
    assert study.stratum_of(np.array([6, 1, 1, 16, 35])) == "Z16-35" and study.stratum_of(np.array([6, 6, 8, 1, 1])) == "heavy3"
    picks = study.selections(x, x + 1.0, strata, (10, 25), seed=0)
    assert set(picks) == {"random", "fps_raw", "fps_gw", "leverage_gw", "centres_gw", "stratified_fps"}
    assert len(picks["random"][25]) == study.RANDOM_DRAWS and picks["random"][10][0] == picks["random"][25][0][:10]
    assert all(len(set(sel)) == b for rule in picks for b, sels in picks[rule].items() for sel in sels)


def test_selection_gate_needs_both_budgets_on_two_pools():
    import selection_study as study

    rng = np.random.default_rng(4)
    base = np.abs(rng.normal(0.2, 0.05, size=400))

    def pool(candidate_factor: float) -> dict:
        errors = {rule: {b: base * (1.0 / np.sqrt(b / 10)) * f for b in study.BUDGETS}
                  for rule, f in (("random", 1.0), ("fps_raw", 0.98), ("fps_gw", 0.97), ("centres_gw", 0.99), ("leverage_gw", 0.96),
                                  ("stratified_fps", candidate_factor))}
        return study.summarise(errors, base * 2)

    good, bad = pool(0.85), pool(0.975)                     # 0.975 beats random but not the best diversity rule (0.97)
    assert good["pool_passes"] and good["budgets"]["25"]["best_diversity_rule"] == "fps_gw"
    assert good["budgets"]["100"]["stratified_fps"]["saving_factor"] > 1.2
    assert not bad["pool_passes"] and bad["budgets"]["25"]["stratified_fps"]["minus_random_ci95"][1] < 0
    assert study.gate({"a": good, "b": good, "c": bad})["decision"] == "go_fine_tune_confirmation"
    assert study.gate({"a": good, "b": bad, "c": bad}) == {"pools_passing": ["a"], "decision": "report_as_negative_result"}
    assert study.labels_random_needs({10: 0.4, 100: 0.2}, 0.3) == pytest.approx(np.sqrt(1000))
    assert study.labels_random_needs({10: 0.4, 100: 0.2}, 0.1) is None


def test_visnet_report_reads_sorted_errors_and_judges_the_sources(tmp_path):
    import visnet_supervision_report as report

    path = tmp_path / "p.csv"
    path.write_text("molecule_key,target_S1_eV,prediction_S1_eV,target_S2_eV,prediction_S2_eV\n"
                    "a,5.0,6.2,6.0,5.1\nb,4.0,4.0,4.5,4.9\n", encoding="utf-8")
    err = report.read_errors(path, ["b", "a"])
    assert np.allclose(err, [[0.0, 0.4], [0.1, 0.2]])          # molecule a: predictions sorted to (5.1, 6.2)
    assert report.read_errors(path, ["a", "missing"]) is None and report.read_errors(tmp_path / "none.csv", ["a"]) is None

    def rows(gw_minus_tddft: list[float]) -> dict:
        return {"differences": {"tddft_minus_raw": {"ci95": [-0.2, -0.1]}, "gw_minus_raw": {"ci95": [-0.2, -0.1]},
                                "gw_minus_tddft": {"ci95": gw_minus_tddft}}}

    same = report.verdicts({"25": rows([-0.01, 0.01]), "100": rows([-0.02, 0.0])})
    assert same == {"both_pretrained_beat_raw_at_every_k": True, "gw_not_worse_than_tddft_at_every_k": True,
                    "gw_better_than_tddft_at_every_k": False}
    worse = report.verdicts({"25": rows([0.01, 0.03])})
    assert not worse["gw_not_worse_than_tddft_at_every_k"]


def test_visnet_controls_interval_counts_the_draws():
    import visnet_controls_report as report

    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.02, size=(3, 400))
    same = report.joint_interval(noise - 0.05)
    assert same[1] < 0                                                 # every draw agrees
    split = report.joint_interval(noise + np.array([[-0.01], [0.0], [0.05]]))
    assert split[0] < 0 < split[1]                                     # one draw of three carries the mean
    a, b = np.full((3, 5, 2), 0.2), np.full((3, 5, 2), 0.25)
    d = report.difference(a, b)
    assert d["eV"] == pytest.approx(-0.05) and d["relative"] == pytest.approx(-0.2) and len(d["per_draw_eV"]) == 3


def test_visnet_controls_convergence_and_reading_rules():
    import visnet_controls_report as report

    curve = lambda values: [{"val_energy_eV_mae": str(v)} for v in values]  # noqa: E731
    flat = report.convergence(curve([0.5, 0.3, 0.2, 0.2, 0.198, 0.199, 0.2, 0.2]))
    assert flat["converged"] and flat["best_epoch"] == 5 and flat["epochs"] == 8
    assert not report.convergence(curve([0.5, 0.4, 0.35, 0.3, 0.28, 0.26, 0.22, 0.2]))["converged"]

    def d(ev: float, per_draw: list[float], relative: float = -0.3) -> dict:
        return {"eV": ev, "relative": relative, "per_draw_eV": per_draw, "ci95_draws_and_molecules": [ev - 0.01, ev + 0.01]}

    def table(pbe_minus_gw: float) -> dict:
        rows = {}
        for k in ("25", "100", "400", "1600"):
            diffs = {f"{a}_minus_raw_best": d(-0.1, [-0.1] * 3) for a in report.PRETRAINED}
            diffs.update({"pbe17_minus_gw17": d(pbe_minus_gw, [pbe_minus_gw] * 3), "gw17_minus_gw": d(0.02, [0.02] * 3),
                          "raw_long_minus_raw": d(-0.05, [-0.05] * 3)})
            rows[k] = {"differences": diffs}
        return rows

    out = report.verdicts(table(-0.02))
    assert out["supervision_reading"] == "td_pbe0_start_better_as_on_uma" and out["pbe17_better_pairs"] == "12 of 12"
    assert out["S1_pbe17_not_worse_than_gw17_at_25_and_100"] and out["S3_gw17_worse_than_gw_from_100"]
    assert all(out["L2_tddft_and_gw_beat_best_raw"].values()) and out["L1_long_cuts_raw_by_10pct_at_400_and_25pct_at_1600"]
    assert report.verdicts(table(0.02))["supervision_reading"] == "gw_start_better_unlike_uma"
    mixed = table(-0.02)
    for k in ("400", "1600"):
        mixed[k]["differences"]["pbe17_minus_gw17"] = d(0.01, [0.01] * 3)
    assert report.verdicts(mixed)["supervision_reading"] == "no_detectable_difference"
