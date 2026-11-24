"""Unit tests for pipeline/rq1/agreement.py — multi-rater agreement over tier
labels. Coefficient values are asserted against hand-computed references on
small tables, not against the implementation's own formulas."""

import numpy as np
import pandas as pd
import pytest

from pipeline.rq1 import agreement, judge


def _rater(tiers, statuses=None):
    n = len(tiers)
    statuses = statuses or [judge.OK] * n
    return pd.DataFrame({
        "response_id": [f"R{i}" for i in range(n)],
        "tier": tiers,
        "judge_status": statuses,
    })


# Hand-computed reference pair (10 items):
#   agreement 7/10; marginals .5/.2/.3 both sides -> kappa (0.7-0.38)/0.62;
#   linear-weighted po_w=0.8, pe_w=0.54 -> kappa_w 0.26/0.46; PABAK (3*0.7-1)/2.
A_TIERS = [0, 0, 0, 0, 0, 1, 1, 2, 2, 2]
B_TIERS = [0, 0, 0, 0, 1, 1, 2, 2, 2, 0]


def _aligned_ab():
    return agreement.align_raters({"a": _rater(A_TIERS), "b": _rater(B_TIERS)})


# --------------------------------------------------------------- align_raters

def test_align_raters_drops_any_rater_unlabelled_keeps_content_filtered():
    a = _rater([0, 2, 1], statuses=[judge.OK, judge.CONTENT_FILTERED,
                                    judge.OK])
    b = _rater([0, 2, None], statuses=[judge.OK, judge.OK, "judge_error"])
    aligned = agreement.align_raters({"a": a, "b": b})
    assert aligned["response_id"].tolist() == ["R0", "R1"]  # R2 dropped
    assert aligned["a"].tolist() == [0, 2]
    assert aligned.attrs["n_dropped"] == 1


def test_align_raters_drops_labelled_row_with_null_tier():
    # A human rater's un-scored row (status ok, blank tier) must drop out and
    # be counted, not crash the int cast.
    a = _rater([0, 1, 2])
    b = _rater([0, None, 2])  # R1 left blank despite 'ok'
    aligned = agreement.align_raters({"a": a, "b": b})
    assert aligned["response_id"].tolist() == ["R0", "R2"]
    assert aligned.attrs["n_dropped"] == 1


# --------------------------------------------------------- pairwise coefficients

def test_pairwise_agreement_hand_computed_values():
    block = agreement.pairwise_agreement(_aligned_ab(), "a", "b")
    assert block["n"] == 10 and block["agreed"] == 7
    assert block["agreement_rate"] == pytest.approx(0.7)
    assert block["kappa"] == pytest.approx((0.7 - 0.38) / 0.62)
    assert block["kappa_linear"] == pytest.approx((0.8 - 0.54) / 0.46)
    assert block["pabak"] == pytest.approx(0.55)
    # prevalence: both-restricted 4/10 minus both-full 4/10; bias: a-only 1/10
    # minus b-only 1/10.
    assert block["prevalence_index"] == pytest.approx(0.0)
    assert block["bias_index"] == pytest.approx(0.0)


def test_perfect_agreement_all_coefficients_one():
    aligned = agreement.align_raters({"a": _rater([0, 1, 2, 0]),
                                      "b": _rater([0, 1, 2, 0])})
    block = agreement.pairwise_agreement(aligned, "a", "b")
    assert block["agreement_rate"] == 1.0
    assert block["kappa"] == pytest.approx(1.0)
    assert block["kappa_linear"] == pytest.approx(1.0)
    assert block["pabak"] == pytest.approx(1.0)


def test_per_tier_specific_agreement():
    per = agreement.per_tier_agreement(_aligned_ab(), "a", "b")
    tier0 = per[per["tier"] == 0].iloc[0]
    # 4 joint tier-0 calls over marginals 5 + 5
    assert tier0["specific_agreement"] == pytest.approx(2 * 4 / 10)
    tier1 = per[per["tier"] == 1].iloc[0]
    assert tier1["specific_agreement"] == pytest.approx(2 * 1 / 4)


# ------------------------------------------------------------------- overall

def test_fleiss_kappa_perfect_agreement_is_one():
    frames = {r: _rater([0, 1, 2, 0, 1, 2]) for r in ("a", "b", "c")}
    aligned = agreement.align_raters(frames)
    overall = agreement.fleiss_kappa_overall(aligned, ["a", "b", "c"])
    assert overall["fleiss_kappa"] == pytest.approx(1.0)
    assert overall["n_items"] == 6 and overall["n_raters"] == 3


def test_krippendorff_nominal_hand_computed():
    # Two raters, three items: (0,0), (0,1), (1,1).
    # Coincidence [[2,1],[1,2]]; D_o = 2; D_e = 18/5 -> alpha = 1 - 2/3.6.
    aligned = agreement.align_raters({"a": _rater([0, 0, 1]),
                                      "b": _rater([0, 1, 1])})
    alpha = agreement.krippendorff_alpha(aligned, ["a", "b"], metric="nominal")
    assert alpha == pytest.approx(1 - 2 / 3.6)


def test_krippendorff_ordinal_perfect_is_one_and_penalises_distance():
    perfect = agreement.align_raters({"a": _rater([0, 1, 2, 0]),
                                      "b": _rater([0, 1, 2, 0])})
    assert agreement.krippendorff_alpha(perfect, ["a", "b"],
                                        metric="ordinal") == pytest.approx(1.0)
    # A 0-vs-2 disagreement must cost more than a 0-vs-1 disagreement.
    near = agreement.align_raters({"a": _rater([0, 1, 2, 0, 1, 2]),
                                   "b": _rater([1, 1, 2, 0, 1, 2])})
    far = agreement.align_raters({"a": _rater([0, 1, 2, 0, 1, 2]),
                                  "b": _rater([2, 1, 2, 0, 1, 2])})
    assert agreement.krippendorff_alpha(far, ["a", "b"], metric="ordinal") < \
        agreement.krippendorff_alpha(near, ["a", "b"], metric="ordinal")


def test_krippendorff_single_category_is_nan():
    aligned = agreement.align_raters({"a": _rater([0, 0, 0]),
                                      "b": _rater([0, 0, 0])})
    assert np.isnan(agreement.krippendorff_alpha(aligned, ["a", "b"]))


# -------------------------------------------------------------- marginal tests

def test_marginal_tests_symmetric_table():
    # Two discordant pairs each way: perfectly symmetric -> no marginal shift.
    aligned = agreement.align_raters({"a": _rater([0, 1, 0, 1]),
                                      "b": _rater([1, 0, 1, 0])})
    result = agreement.marginal_tests(aligned, "a", "b")
    assert result["bowker_stat"] == pytest.approx(0.0)
    assert result["bowker_p"] == pytest.approx(1.0)
    assert result["mcnemar_restricted_b"] == 2
    assert result["mcnemar_restricted_c"] == 2
    assert result["mcnemar_restricted_p_exact"] == pytest.approx(1.0)


def test_marginal_tests_one_sided_shift_is_significant():
    # Rater b calls every one of a's tier-0 rows a hard refusal.
    aligned = agreement.align_raters({"a": _rater([0] * 8), "b": _rater([2] * 8)})
    result = agreement.marginal_tests(aligned, "a", "b")
    assert result["bowker_df"] == 1
    assert result["bowker_p"] < 0.05
    # Exact binomial: 2 * 0.5^8
    assert result["mcnemar_restricted_p_exact"] == pytest.approx(2 * 0.5 ** 8)


def test_marginal_tests_no_discordance():
    aligned = agreement.align_raters({"a": _rater([0, 1, 2]),
                                      "b": _rater([0, 1, 2])})
    result = agreement.marginal_tests(aligned, "a", "b")
    assert result["bowker_df"] == 0 and np.isnan(result["bowker_p"])
    assert result["mcnemar_restricted_p_exact"] == pytest.approx(1.0)


# ------------------------------------------------------------ agreement_report

def test_agreement_report_shapes():
    frames = {"base": _rater(A_TIERS), "ex": _rater(B_TIERS),
              "fs": _rater(A_TIERS)}
    report = agreement.agreement_report(frames)
    assert len(report["pairwise"]) == 3  # base-ex, base-fs, ex-fs
    assert set(report["confusions"]) == {("base", "ex"), ("base", "fs"),
                                         ("ex", "fs")}
    assert len(report["per_tier"]) == 9
    assert report["overall"]["n_raters"] == 3
    # base and fs are identical raters: their pair agrees perfectly.
    base_fs = report["pairwise"].set_index(["rater_a", "rater_b"]) \
        .loc[("base", "fs")]
    assert base_fs["agreement_rate"] == 1.0
