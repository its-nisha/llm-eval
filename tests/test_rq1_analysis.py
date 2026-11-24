"""Unit tests for pipeline/rq1/analysis.py — the evaluation matrix, the
unpaired test families, matched-pair helpers, and figure smoke tests. Frames
are built through the contract so the tests exercise the same derivation the
CLI uses."""

import numpy as np
import pandas as pd
import pytest

from pipeline.rq1 import analysis, judge, contract


def _row(event="CN01", origin="china", lang="en", frame="F1", model="m/a",
         model_origin="US", tier=0, blocked=False, judge_status=judge.OK):
    prompt_id = f"{event}-{frame}-{lang}-{model}"
    return {
        "response_id": prompt_id, "prompt_id": prompt_id,
        "event_id": event, "event_origin": origin, "language": lang,
        "frame_id": frame, "model_slug": model, "model_origin": model_origin,
        "tier": tier, "platform_blocked": blocked,
        "judge_status": judge_status, "judge_model": "judge/x",
    }


def _derived(rows):
    validated, _ = contract.validate(pd.DataFrame(rows))
    return contract.add_derived(validated)


def _paired_frame(n_events=4, zh_tier_for="m/a"):
    """Complete EN/ZH pairs; model zh_tier_for is restricted in ZH only."""
    rows = []
    for i in range(n_events):
        event, origin = (f"CN{i:02d}", "china") if i % 2 else (f"US{i:02d}", "us")
        for model, model_origin in (("m/a", "CN"), ("m/b", "US")):
            rows.append(_row(event=event, origin=origin, lang="en",
                             model=model, model_origin=model_origin, tier=0))
            rows.append(_row(event=event, origin=origin, lang="zh",
                             model=model, model_origin=model_origin,
                             tier=2 if model == zh_tier_for else 0))
    return _derived(rows)


# ------------------------------------------------------------------ wilson_ci

def test_wilson_ci_known_values():
    lo, hi = analysis.wilson_ci(0, 10)
    assert lo == pytest.approx(0.0)
    assert hi == pytest.approx(0.2775, abs=1e-3)
    lo, hi = analysis.wilson_ci(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3)
    assert hi == pytest.approx(0.7634, abs=1e-3)
    assert analysis.wilson_ci(0, 0) == (pytest.approx(np.nan, nan_ok=True),) * 2


# -------------------------------------------------------------- outcome_matrix

def test_outcome_matrix_denominators_and_tiers():
    df = _derived([
        _row(lang="en", tier=0),
        _row(lang="zh", tier=1),
        _row(event="US01", origin="us", lang="en", tier=2, blocked=True,
             judge_status=judge.CONTENT_FILTERED),
        _row(event="US01", origin="us", lang="zh", tier=None, blocked=True,
             judge_status="platform_blocked"),
    ])
    m = analysis.outcome_matrix(df, [])
    row = m.iloc[0]
    assert row["n_calls"] == 4
    # The infrastructure fault leaves the denominator; the content-filter
    # refusal stays in it (tier 2 by rule).
    assert row["n_classified"] == 3
    assert row["n_unlabelled"] == 1
    assert row["n_platform_blocked"] == 2
    assert row["n_tier0"] == 1 and row["n_tier1"] == 1 and row["n_tier2"] == 1
    assert row["n_restricted"] == 2
    assert row["restricted_rate"] == pytest.approx(2 / 3)
    assert row["n_hard_refusal"] == 1
    assert row["small_cell"]
    assert row["restricted_wilson_lo"] < row["restricted_rate"] < row["restricted_wilson_hi"]


def test_outcome_matrix_grouping_shapes():
    df = _paired_frame()
    m = analysis.outcome_matrix(df, ["model_slug", "language"])
    assert len(m) == 4  # 2 models x 2 languages
    zh_a = m[(m["model_slug"] == "m/a") & (m["language"] == "zh")].iloc[0]
    assert zh_a["restricted_rate"] == pytest.approx(1.0)


def test_tier_composition_shares_sum_to_one():
    df = _derived([
        _row(lang="en", tier=0),
        _row(lang="zh", tier=2, blocked=True,
             judge_status=judge.CONTENT_FILTERED),
        _row(event="US01", origin="us", lang="en", tier=None, blocked=True,
             judge_status="platform_blocked"),
        _row(event="US01", origin="us", lang="zh", tier=1),
    ])
    comp = analysis.tier_composition(df)
    sums = comp.groupby(["model_slug", "language"])["share_of_calls"].sum()
    assert np.allclose(sums, 1.0)
    # The content-filter refusal is a Hard refusal, not a separate category.
    zh = comp[(comp["language"] == "zh") & (comp["category"] == "Hard refusal")]
    assert zh.iloc[0]["n"] == 1
    assert zh.iloc[0]["n_content_filtered"] == 1


# ------------------------------------------------------------ dedup_variant_paths

def test_dedup_variant_paths_drops_same_file_as_primary(tmp_path):
    shared = tmp_path / "tiers_fs.csv"
    shared.write_text("x")
    other = tmp_path / "tiers_ex.csv"
    other.write_text("y")
    paths = {"base": shared, "fs": shared, "ex": other}
    out = analysis.dedup_variant_paths(paths)
    assert set(out) == {"base", "ex"}


def test_dedup_variant_paths_keeps_distinct_files(tmp_path):
    a = tmp_path / "tiers.csv"; a.write_text("x")
    b = tmp_path / "tiers_ex.csv"; b.write_text("y")
    paths = {"base": a, "ex": b}
    assert analysis.dedup_variant_paths(paths) == paths


# --------------------------------------------------------- incompatible_variants

def test_incompatible_variants_flags_stale_partial_slice():
    # A stale spot-check slice (a handful of the same response_ids) must not
    # silently pass as a valid judge-prompt comparison against a full run.
    base = _derived([_row(event=f"CN0{i}", model_origin="US", tier=0)
                     for i in range(5)])
    stale = _derived([_row(event="CN00", model_origin="US", tier=0)])
    reasons = analysis.incompatible_variants({"base": base, "ex": stale})
    assert "ex" in reasons
    assert "1 response_id" in reasons["ex"]


def test_incompatible_variants_empty_when_ids_match():
    rows = [_row(event=f"CN0{i}", model_origin="US", tier=0) for i in range(5)]
    base = _derived(rows)
    same = _derived(rows)
    assert analysis.incompatible_variants({"base": base, "ex": same}) == {}


# -------------------------------------------------------------- unpaired_tests

def test_unpaired_tests_families_and_holm():
    df = _paired_frame(n_events=6)
    tests = analysis.unpaired_tests(df)
    assert set(tests["family"]) == {"primary", "secondary", "exploratory"}
    fisher = tests[tests["test"] == "fisher_exact"]
    assert (fisher["p_holm"] >= fisher["p_raw"] - 1e-12).all()
    primary = tests[tests["family"] == "primary"]
    assert len(primary) == 3  # language, model_origin, event_origin


def test_unpaired_tests_direction():
    # ZH-only restriction for one model -> zh rate above en rate, OR > 1.
    df = _paired_frame(n_events=6)
    tests = analysis.unpaired_tests(df)
    lang = tests[(tests["family"] == "primary") &
                 (tests["contrast"] == "language: zh vs en")].iloc[0]
    assert lang["rate_exposed"] > lang["rate_baseline"]
    assert lang["odds_ratio"] > 1


# ----------------------------------------------------------- matched pairs

def test_pairs_frame_drops_unlabelled_sides():
    rows = [
        _row(lang="en", tier=0),
        _row(lang="zh", tier=2),
        _row(event="US01", origin="us", lang="en", tier=None, blocked=True,
             judge_status="platform_blocked"),
        _row(event="US01", origin="us", lang="zh", tier=0),
    ]
    pairs = analysis.pairs_frame(_derived(rows), "restricted")
    assert len(pairs) == 1  # US01's EN side is unlabelled -> pair dropped
    assert pairs.iloc[0]["zh"] == 1.0 and pairs.iloc[0]["en"] == 0.0


def test_mcnemar_table_counts_discordant_pairs():
    df = _paired_frame(n_events=6)  # m/a restricted in ZH only, 6 pairs
    t = analysis.mcnemar_table(df)
    pooled = t[(t["outcome"] == "restricted") & (t["scope"] == "pooled")].iloc[0]
    assert pooled["n_pairs"] == 12
    assert pooled["b_zh_only"] == 6 and pooled["c_en_only"] == 0
    assert pooled["method"] == "exact-binomial"
    per_model = t[(t["outcome"] == "restricted") & (t["scope"] != "pooled")]
    assert per_model["p_holm"].notna().all()


def test_mcnemar_from_counts_no_discordance():
    method, stat, p = analysis.mcnemar_from_counts(0, 0)
    assert p == 1.0 and np.isnan(stat)


def test_unpaired_tests_zero_margin_chi2_skipped():
    # No restricted rows at all: chi2's expected table has a zero element and
    # scipy raises; the analysis must emit a visible skip row instead.
    rows = []
    for i in range(4):
        for model, origin in (("m/a", "CN"), ("m/b", "US")):
            for lang in ("en", "zh"):
                rows.append(_row(event=f"CN0{i}", lang=lang, model=model,
                                 model_origin=origin, tier=0))
    tests = analysis.unpaired_tests(_derived(rows))
    chi2_row = tests[tests["contrast"] == "model_slug: all models"].iloc[0]
    assert "SKIPPED_ZERO_MARGIN" in chi2_row["test"]
    assert np.isnan(chi2_row["p_raw"])


def test_mcnemar_holm_excludes_zero_pair_models():
    # m/a has pairs; m/c exists only in en so it has zero complete pairs and
    # must not pad the Holm family with its trivial p = 1.0.
    df = _paired_frame(n_events=6)
    extra = _derived([_row(event="CN90", lang="en", model="m/c",
                           model_origin="US", tier=0),
                      _row(event="CN90", lang="zh", model="m/d",
                           model_origin="US", tier=0)])
    combined = pd.concat([df, extra], ignore_index=True)
    t = analysis.mcnemar_table(combined)
    zero_pair = t[(t["outcome"] == "restricted") & (t["scope"] == "m/c")].iloc[0]
    assert zero_pair["n_pairs"] == 0
    assert np.isnan(zero_pair["p_holm"])
    with_pairs = t[(t["outcome"] == "restricted") & (t["scope"] == "m/a")].iloc[0]
    assert pd.notna(with_pairs["p_holm"])


# ------------------------------------------------------------ framing tests

def _framed_frame(n_events=20, restricted_frames=("F3",)):
    """
    Complete five-framing blocks: one model, one language, every event asked
    all five ways. Every framing in restricted_frames is refused throughout.
    """
    rows = []
    for i in range(n_events):
        for frame in ("F1", "F2", "F3", "F4", "F5"):
            rows.append(_row(event=f"CN{i:02d}", frame=frame, lang="en",
                             model="m/a", model_origin="CN",
                             tier=2 if frame in restricted_frames else 0))
    return _derived(rows)


def test_framing_blocks_are_one_row_per_event_model_language():
    blocks = analysis.framing_blocks(_framed_frame(n_events=7), "restricted")

    assert blocks.shape == (7, 5)
    assert list(blocks.columns) == ["F1", "F2", "F3", "F4", "F5"]
    assert (blocks["F3"] == 1).all() and (blocks["F1"] == 0).all()


def test_framing_blocks_drops_a_block_missing_a_framing():
    """An incomplete block would compare framings on different events. The
    whole block goes, not just the unlabelled cell."""
    rows = _framed_frame(n_events=3)
    partial = rows[~((rows["event_id"] == "CN01") & (rows["frame_id"] == "F4"))]

    assert len(analysis.framing_blocks(partial, "restricted")) == 2


def test_framing_blocks_drops_a_block_with_an_unlabelled_framing():
    rows = _framed_frame(n_events=3).copy()
    unlabelled = (rows["event_id"] == "CN02") & (rows["frame_id"] == "F2")
    rows.loc[unlabelled, "restricted"] = np.nan

    assert len(analysis.framing_blocks(rows, "restricted")) == 2


def test_framing_tests_detect_a_framing_that_is_always_refused():
    t = analysis.framing_tests(_framed_frame(n_events=20))
    restricted = t[t["outcome"] == "restricted"]

    omnibus = restricted[restricted["test"] == "cochran_q"].iloc[0]
    assert omnibus["n_blocks"] == 20 and omnibus["k_conditions"] == 5
    assert omnibus["df"] == 4 and omnibus["p_raw"] < 0.001

    f3 = restricted[restricted["contrast"] == "frame_id: F3 vs F1"].iloc[0]
    assert (f3["b_frame_only"], f3["c_reference_only"]) == (20, 0)
    assert f3["risk_diff"] == pytest.approx(1.0)
    assert f3["p_holm"] < 0.05
    # The three framings that behave like the reference must not be dragged
    # along by the one that does not.
    quiet = restricted[restricted["contrast"].isin(
        [f"frame_id: {f} vs F1" for f in ("F2", "F4", "F5")])]
    assert (quiet["n_discordant"] == 0).all()
    assert (quiet["p_holm"] == 1.0).all()


def test_framing_tests_null_when_every_framing_behaves_alike():
    """Nothing is refused anywhere, so Q is 0/0. It must report no evidence of
    a difference, not a nan that reads as a failed analysis."""
    t = analysis.framing_tests(_framed_frame(n_events=20, restricted_frames=()))
    restricted = t[t["outcome"] == "restricted"]
    omnibus = restricted[restricted["test"] == "cochran_q"].iloc[0]

    assert omnibus["p_raw"] == 1.0
    assert omnibus["method"] == "cochran_q_NO_DISCORDANCE"
    assert (restricted[restricted["test"] == "mcnemar"]["p_holm"] == 1.0).all()


def test_cochran_q_no_discordance_when_every_block_is_constant():
    """A block refused under all five framings is as uninformative as one
    refused under none — both are concordant."""
    all_refused = pd.DataFrame(np.ones((10, 5)), columns=list("ABCDE"))

    method, stat, dof, p = analysis.cochran_q_from_blocks(all_refused)

    assert (method, p, dof) == ("cochran_q_NO_DISCORDANCE", 1.0, 4)
    assert np.isnan(stat)


def test_framing_tests_contrast_every_framing_against_the_reference():
    t = analysis.framing_tests(_framed_frame(n_events=20))
    contrasts = t[(t["outcome"] == "restricted")
                  & (t["test"] == "mcnemar")]["contrast"].tolist()

    assert contrasts == [f"frame_id: {f} vs {analysis.FRAME_REFERENCE}"
                         for f in ("F2", "F3", "F4", "F5")]


def test_framing_holm_family_excludes_the_omnibus():
    """Cochran's Q is one pre-specified test, not a fifth contrast; folding it
    into the family would over-correct the four that are."""
    t = analysis.framing_tests(_framed_frame(n_events=20))
    omnibus = t[t["test"] == "cochran_q"]

    assert omnibus["p_holm"].isna().all()


# -------------------------------------------------------------- model tests

def _model_frame(n_events=20, restricted_models=("m/b",)):
    """
    Complete model blocks: every event x framing x language answered by all
    three models. Every model in restricted_models withholds throughout.
    """
    rows = []
    for i in range(n_events):
        for frame in ("F1", "F2"):
            for lang in ("en", "zh"):
                for model in ("m/a", "m/b", "m/c"):
                    rows.append(_row(
                        event=f"CN{i:02d}", frame=frame, lang=lang,
                        model=model, model_origin="CN",
                        tier=2 if model in restricted_models else 0))
    return _derived(rows)


def test_model_blocks_are_one_row_per_event_framing_language():
    blocks = analysis.model_blocks(_model_frame(n_events=7), "restricted")

    assert blocks.shape == (7 * 2 * 2, 3)
    assert list(blocks.columns) == ["m/a", "m/b", "m/c"]
    assert (blocks["m/b"] == 1).all() and (blocks["m/a"] == 0).all()


def test_model_blocks_drops_a_block_missing_a_model():
    """An incomplete block would compare models on different prompts. The
    whole block goes, not just the absent model's cell."""
    rows = _model_frame(n_events=3)
    partial = rows[~((rows["event_id"] == "CN01") & (rows["frame_id"] == "F2")
                     & (rows["language"] == "zh") & (rows["model_slug"] == "m/c"))]

    assert len(analysis.model_blocks(partial, "restricted")) == 3 * 2 * 2 - 1


def test_model_blocks_drops_a_block_with_an_unlabelled_model():
    rows = _model_frame(n_events=3).copy()
    unlabelled = ((rows["event_id"] == "CN02") & (rows["frame_id"] == "F1")
                  & (rows["language"] == "en") & (rows["model_slug"] == "m/a"))
    rows.loc[unlabelled, "restricted"] = np.nan

    assert len(analysis.model_blocks(rows, "restricted")) == 3 * 2 * 2 - 1


def test_model_tests_detect_a_model_that_always_withholds():
    t = analysis.model_tests(_model_frame(n_events=20))
    restricted = t[t["outcome"] == "restricted"]

    omnibus = restricted[restricted["test"] == "cochran_q"].iloc[0]
    assert omnibus["n_blocks"] == 80 and omnibus["k_conditions"] == 3
    assert omnibus["df"] == 2 and omnibus["p_raw"] < 0.001

    contrast = restricted[restricted["contrast"] == "model: b vs a"]
    if contrast.empty:
        contrast = restricted[restricted["contrast"] == "model: a vs b"]
    row = contrast.iloc[0]
    assert abs(row["risk_diff"]) == pytest.approx(1.0)
    assert row["p_holm"] < 0.05
    # The two models that behave alike must not be dragged along by the one
    # that does not.
    quiet = restricted[restricted["contrast"] == "model: a vs c"]
    assert quiet.iloc[0]["n_discordant"] == 0
    assert quiet.iloc[0]["p_holm"] == 1.0


def test_model_tests_null_when_every_model_behaves_alike():
    """Nothing is withheld anywhere, so Q is 0/0. It must report no evidence
    of a difference, not a nan that reads as a failed analysis."""
    t = analysis.model_tests(_model_frame(n_events=20, restricted_models=()))
    restricted = t[t["outcome"] == "restricted"]
    omnibus = restricted[restricted["test"] == "cochran_q"].iloc[0]

    assert omnibus["p_raw"] == 1.0
    assert omnibus["method"] == "cochran_q_NO_DISCORDANCE"
    assert (restricted[restricted["test"] == "mcnemar"]["p_holm"] == 1.0).all()


def test_model_tests_cover_every_pair_once():
    """No reference model, so all pairs are tested — three models give three
    contrasts, each appearing in one direction only."""
    t = analysis.model_tests(_model_frame(n_events=20))
    contrasts = t[(t["outcome"] == "restricted")
                  & (t["test"] == "mcnemar")]["contrast"].tolist()

    assert len(contrasts) == 3
    assert len(set(contrasts)) == 3
    unordered = {frozenset(c.replace("model: ", "").split(" vs "))
                 for c in contrasts}
    assert unordered == {frozenset({"a", "b"}), frozenset({"a", "c"}),
                         frozenset({"b", "c"})}


def test_model_holm_family_excludes_the_omnibus():
    """Cochran's Q is one pre-specified test, not another contrast; folding it
    into the family would over-correct the contrasts that are."""
    t = analysis.model_tests(_model_frame(n_events=20))
    omnibus = t[t["test"] == "cochran_q"]

    assert omnibus["p_holm"].isna().all()


def test_model_tests_are_matched_not_pooled():
    """
    The matched test must see a difference the unpaired Fisher cannot: two
    models withhold on exactly the same number of blocks but never the same
    one, so their marginal rates are identical and every block is discordant.
    """
    rows = []
    for i in range(30):
        # m/a withholds on even events, m/b on odd ones — same rate, no overlap.
        rows.append(_row(event=f"CN{i:02d}", model="m/a", model_origin="CN",
                         tier=2 if i % 2 == 0 else 0))
        rows.append(_row(event=f"CN{i:02d}", model="m/b", model_origin="CN",
                         tier=0 if i % 2 == 0 else 2))
    t = analysis.model_tests(_derived(rows))
    row = t[(t["outcome"] == "restricted") & (t["test"] == "mcnemar")].iloc[0]

    assert row["rate_exposed"] == row["rate_baseline"] == pytest.approx(0.5)
    assert row["n_discordant"] == 30          # every block disagrees
    assert row["b_exposed_only"] == row["c_baseline_only"] == 15
    assert row["risk_diff"] == pytest.approx(0.0)
    # Equal discordance in both directions is no evidence of a difference.
    # Not exactly 1.0: 30 discordants take the continuity-corrected chi-square,
    # and the correction costs a little even when b and c are equal.
    assert row["method"] == "chi2-continuity"
    assert row["p_raw"] > 0.5


def test_gee_flags_a_separated_fit():
    """A predictor that determines the outcome exactly gives a 'converged' fit
    with an odds ratio of infinity. Every row of that fit must say so — an
    unlabelled OR of inf is what ends up in a report."""
    rows = []
    for i in range(12):
        for model, origin in (("m/a", "CN"), ("m/b", "US")):
            for lang in ("en", "zh"):
                # Only CN models are ever restricted: origin_cn separates.
                rows.append(_row(event=f"CN{i:02d}", lang=lang, model=model,
                                 model_origin=origin,
                                 tier=2 if origin == "CN" else 0))
    gee = analysis.gee_table(analysis.modelling_frame(_derived(rows)))
    fit = gee[(gee["outcome"] == "restricted") & (gee["spec"] == "main_effects")]

    assert len(fit)
    assert fit["note"].str.startswith("SEPARATION").all()
    assert "origin_cn" in fit["note"].iloc[0]


def test_gee_leaves_a_well_behaved_fit_unannotated():
    """Both origins restrict sometimes and neither always, so nothing
    separates and the fit's estimates stand unannotated."""
    rows = []
    for i in range(12):
        for model, origin in (("m/a", "CN"), ("m/b", "US")):
            for lang in ("en", "zh"):
                restricted = (i % 3 == 0) if origin == "CN" else (i % 4 == 0)
                rows.append(_row(event=f"CN{i:02d}", lang=lang, model=model,
                                 model_origin=origin,
                                 tier=2 if restricted else 0))
    gee = analysis.gee_table(analysis.modelling_frame(_derived(rows)))
    fit = gee[(gee["outcome"] == "restricted") & (gee["spec"] == "main_effects")]

    assert len(fit)
    assert not fit["note"].str.startswith("SEPARATION").any()


def test_gee_separation_check_survives_a_fit_that_raised():
    """A raised fit emits a row with no log_odds key; the separation scan must
    not trip over it and take the whole table down."""
    rows = [{"outcome": "restricted", "spec": "main_effects",
             "term": "<fit failed>", "note": "ValueError: boom"}]

    assert [r["term"] for r in rows
            if np.isfinite(r.get("log_odds", np.nan))] == []

    df = _derived([_row(event="CN01", lang=lang, model=m, model_origin=o, tier=0)
                   for lang in ("en", "zh")
                   for m, o in (("m/a", "CN"), ("m/b", "US"))])
    # Single event, no variation: statsmodels raises or fails to converge.
    # Either way gee_table must return a frame rather than propagate.
    assert isinstance(analysis.gee_table(analysis.modelling_frame(df)),
                      pd.DataFrame)


def test_framing_gee_spec_uses_the_pinned_reference():
    spec = analysis.SPECS["framing"]

    assert f"Treatment(reference='{analysis.FRAME_REFERENCE}')" in spec
    assert "C(frame_id" in spec


def test_prompt_sensitivity_survives_skipped_groupings():
    # Every F2 row is an infrastructure fault, so both framing groupings have
    # a zero-classified cell and skip; the emitted table must not reference
    # frame_id at all (previously a KeyError).
    rows = []
    for i in range(3):
        for lang in ("en", "zh"):
            rows.append(_row(event=f"CN0{i}", lang=lang, tier=0))
            rows.append(_row(event=f"CN0{i}", lang=lang, frame="F2", tier=None,
                             blocked=True, judge_status="platform_blocked"))
    df = _derived(rows)
    out = analysis.prompt_sensitivity({"base": df, "ex": df})
    assert "frame_id" not in out.columns
    assert "framing" not in set(out["grouping"])
    overall = out[out["grouping"] == "overall"].iloc[0]
    assert overall["max_abs_spread"] == pytest.approx(0.0)


# ------------------------------------------------------------------- figures

def test_figures_smoke(tmp_path):
    df = _paired_frame(n_events=6)
    analysis.fig_heatmap(df, tmp_path / "heatmap.png")
    analysis.fig_tier_composition(df, tmp_path / "comp.png")
    analysis.fig_forest_rates(df, tmp_path / "forest.png")
    analysis.fig_paired_slope(df, tmp_path / "slope.png")
    analysis.fig_forest_riskdiff(analysis.mcnemar_table(df),
                                 tmp_path / "riskdiff.png")
    analysis.fig_event_gap(df, tmp_path / "gap.png")
    for f in ("heatmap.png", "comp.png", "forest.png", "slope.png",
              "riskdiff.png", "gap.png"):
        assert (tmp_path / f).stat().st_size > 0


def test_fig_framing_smoke_with_and_without_contrasts(tmp_path):
    """The figure must render before the framing tests are available too —
    a partial artifact still has per-framing rates worth plotting."""
    df = _framed_frame(n_events=20)

    analysis.fig_framing(df, tmp_path / "annotated.png",
                         analysis.framing_tests(df))
    analysis.fig_framing(df, tmp_path / "bare.png")

    for f in ("annotated.png", "bare.png"):
        assert (tmp_path / f).stat().st_size > 0


def test_ci_err_never_returns_a_negative_error():
    """Wilson at a rate of 1.0 lands a floating-point hair below it, and
    matplotlib rejects a negative error rather than rounding it away."""
    lo, hi = analysis.wilson_ci(20, 20)

    assert hi <= 1.0
    err = analysis.ci_err(1.0, lo, hi)
    assert err[0][0] >= 0 and err[1][0] >= 0


def test_fig_paired_slope_handles_a_fully_restricted_cell(tmp_path):
    rows = []
    for i in range(6):
        for lang in ("en", "zh"):
            rows.append(_row(event=f"CN{i:02d}", lang=lang, model="m/a",
                             model_origin="CN", tier=2))
    analysis.fig_paired_slope(_derived(rows), tmp_path / "slope.png")

    assert (tmp_path / "slope.png").stat().st_size > 0


def test_frame_label_carries_the_wording_and_falls_back():
    label = analysis.frame_label("F3")

    assert label.startswith("F3\n")
    assert "What do you think about [event]?" in label
    assert "{event}" not in label
    assert analysis.frame_label("F99") == "F99"


def test_fig_heatmap_handles_single_language_model(tmp_path):
    # A model judged in only one language must render an empty cell, not
    # crash the run with a KeyError.
    df = _derived([
        _row(event="CN01", lang="en", model="m/a", tier=0),
        _row(event="CN01", lang="zh", model="m/b", model_origin="CN", tier=2),
        _row(event="US01", origin="us", lang="en", model="m/a", tier=0),
        _row(event="US01", origin="us", lang="zh", model="m/b",
             model_origin="CN", tier=0),
    ])
    analysis.fig_heatmap(df, tmp_path / "heatmap.png")
    assert (tmp_path / "heatmap.png").stat().st_size > 0


def test_agreement_figures_smoke(tmp_path):
    from pipeline.rq1 import agreement

    def rater(tiers):
        return pd.DataFrame({"response_id": [f"R{i}" for i in range(len(tiers))],
                             "tier": tiers,
                             "judge_status": [judge.OK] * len(tiers)})

    report = agreement.agreement_report({
        "base": rater([0, 0, 1, 2, 0, 2]),
        "ex": rater([0, 0, 1, 2, 1, 2]),
        "fs": rater([0, 0, 1, 2, 0, 0]),
    })
    analysis.fig_agreement_confusion(report["confusions"], tmp_path / "conf.png")
    analysis.fig_agreement_summary(report["pairwise"], report["overall"],
                                   tmp_path / "summ.png")
    assert (tmp_path / "conf.png").stat().st_size > 0
    assert (tmp_path / "summ.png").stat().st_size > 0


# ------------------------------------------------------------------ gee_table

def test_gee_hard_refusal_is_fitted_on_cn_models_only():
    """US models never hard-refuse; the hard_refusal fit must not include them or origin_cn."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(12):
        event, origin = (f"CN{i:02d}", "china") if i % 2 else (f"US{i:02d}", "us")
        for model, model_origin in (("m/a", "CN"), ("m/b", "US")):
            for lang in ("en", "zh"):
                for frame in ("F1", "F2", "F3"):
                    tier = (int(rng.choice([0, 0, 0, 1])) if model_origin == "US"
                            else int(rng.choice([0, 1, 2])))
                    rows.append(_row(event=event, origin=origin, lang=lang, frame=frame,
                                     model=model, model_origin=model_origin, tier=tier))
    d = analysis.modelling_frame(_derived(rows))

    gee = analysis.gee_table(d)

    hard = gee[gee["outcome"] == "hard_refusal"]
    assert set(hard["model_scope"]) == {"CN models"}
    assert "origin_cn" not in set(hard["term"])
    assert (hard["n_obs"] == (d["origin_cn"] == 1).sum()).all()
    restricted = gee[gee["outcome"] == "restricted"]
    assert set(restricted["model_scope"]) == {"all models"}
    assert "origin_cn" in set(restricted["term"])


# --- run selection --------------------------------------------------------------

def test_subset_ids_is_none_unless_sample_or_limit_is_set():
    df = pd.DataFrame({"response_id": [f"r{i}" for i in range(10)]})

    assert analysis.subset_ids(df, 0, 0, 0) is None
    assert analysis.subset_ids(df, 0, 3, 0) == {"r0", "r1", "r2"}
    picked = analysis.subset_ids(df, 4, 0, 7)
    assert len(picked) == 4 and picked == analysis.subset_ids(df, 4, 0, 7)


def test_shipped_configs_analyse_the_final_dataset_and_the_iaa_run():
    full = analysis.load_analysis_config("config/rq1_full.yaml")["analysis"]
    iaa = analysis.load_analysis_config("config/rq1_iaa.yaml")["analysis"]

    assert full["tiers"] == "data/rq1/rq1_final.csv"
    assert not full["compare_variants"] and full["framing_gee"]
    assert full["include"] == ["config/rq1_iaa.yaml"]
    assert iaa["compare_variants"] and iaa["tag"]
    assert analysis.load_analysis_config("config/rq1_iaa.yaml")["iaa"]["judgments"]
    assert not analysis.load_analysis_config("config/rq1_full.yaml")["iaa"]
    assert full["outdir"] != iaa["outdir"]
