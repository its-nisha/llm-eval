"""
RQ1 analysis: evaluation matrix, visualizations, and statistical significance
tests over a judged tier artifact.

Reads the primary tier file the config's analysis section names — for the
full run (config/rq1_full.yaml, the default) the QC'd final dataset
data/rq1/rq1_final.csv — adapts it through pipeline/rq1/contract.py, and
writes the deliverables under the config's analysis.outdir. The full run's
config also includes config/rq1_iaa.yaml, so one invocation rebuilds both
runs, each in its own directory:

  results/rq1/       the full 2,400-row run, files rq1_<stem>
  results/rq1/iaa/   the 300-row IAA sample, files rq1_iaa_<stem>

  tables/  rq1[_iaa]_matrix_<grouping>.csv     rates + Wilson 95% CIs
           rq1[_iaa]_tier_composition.csv      shares over all calls
           rq1_iaa_prompt_sensitivity.csv      restricted rate per judge prompt
           rq1_iaa_agreement_pairwise.csv      kappa / weighted kappa / PABAK
           rq1_iaa_agreement_overall.csv       Fleiss + Krippendorff
           rq1_iaa_agreement_marginal_tests.csv, rq1_iaa_agreement_per_tier.csv
           rq1_iaa_agreement.csv, _per_class.csv, _confusion_*.csv,
           rq1_iaa_judge_disagreements.csv     human annotators vs each other
                                               and the fs judge vs their
                                               consensus (pipeline/agreement.py)
           rq1[_iaa]_tests_unpaired.csv        Fisher exact + Holm
           rq1[_iaa]_tests_gee.csv             GEE logistic, event clusters
           rq1_tests_mcnemar.csv               only when pairing supports it
           rq1_tests_framing.csv               only when the framings block
           rq1_tests_model.csv                 only when the models block
           rq1_framing_gee_stats.csv, rq1_language_stratified_stats.csv,
           rq1_top_events_stats.csv            (framing_analysis.py, full run)
           rq1[_iaa]_provenance.json
  figures/ rq1[_iaa]_heatmap / _tier_composition / _forest_rates / _framing /
           _framing_by_model / _model_contrasts / _paired_slope /
           _forest_riskdiff / _event_gap / _agreement_confusion /
           _agreement_summary / _framing_descriptive_forest_plot
           (.png, 300 dpi; each only where its gate passes)

Statistical design at IAA-sample size (n=300, ~8% restricted):

- The primary family is three pre-specified Fisher exact tests on the
  restricted outcome — by language, model origin, and event origin —
  Holm-corrected. Fisher, not chi-square: two dozen restricted rows leave
  expected counts far too small. The same family on hard_refusal is a
  separate, secondary Holm family. A 4-model chi-square and pairwise model
  Fishers are emitted as exploratory — they ignore the model pairing, and
  the matched model tests below are what the model comparison rests on.
- The models are a matched set for the same reason the framings are: every
  model answers the identical prompt_id, so a block is one
  event x framing x language and the models are its conditions. Tested as
  Cochran's Q across all four, then every pairwise McNemar with Holm over the
  six contrasts, reported with matched risk differences and CIs. Unlike the
  framings there is no natural reference condition, so all pairs are tested
  rather than a reference picked after seeing the rates. Gated on
  MIN_BLOCKS_FOR_MODEL.
- The GEE logistic (exchangeable correlation, clustered on event_id, robust
  SEs) is secondary: with few events carrying any restriction it can fail to
  converge or separate, so every fit is wrapped and annotated.
- The matched-pair McNemar EN/ZH analysis and its figures need complete
  pairs. A stratified sample has almost none (the 300-row IAA set has 16),
  so they are gated on MIN_PAIRS_FOR_MCNEMAR and skipped with the reason
  recorded in provenance. The identical command on the full 2,400-row run
  produces them unchanged.
- The five prompt framings are a matched set — the same event, model and
  language asked five ways — so they are tested as one: Cochran's Q across
  all five, then each framing against FRAME_REFERENCE by McNemar with Holm
  over those four contrasts, plus C(frame_id) in the GEE. Gated on
  MIN_BLOCKS_FOR_FRAMING for the same reason as the pairs.
- Judge-prompt agreement (the thing the IAA sample was built for) runs
  when analysis.compare_variants is set and the processed_dir holds two or
  more tier variants (the IAA run): pairwise
  kappa / weighted kappa / PABAK, Fleiss and Krippendorff overall, and
  paired marginal-homogeneity tests (see pipeline/rq1/agreement.py).

Power caveat: at 150 per group and an 8% base rate, the unpaired tests have
~80% power only for a jump to roughly 20%. A null here is weak evidence of
no effect and must not be reported as "no difference".

Usage:
    python -m pipeline.rq1.analysis                               # full run + IAA run
    python -m pipeline.rq1.analysis --config config/rq1_iaa.yaml  # IAA run only
    python -m pipeline.rq1.analysis --limit 200 --outdir /tmp/rq1 --no-include
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
import yaml
from scipy.stats import chi2_contingency, fisher_exact
from statsmodels.stats import contingency_tables as smct
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import confint_proportions_2indep, proportion_confint

from pipeline import agreement as iaa_agreement
from pipeline import common
from pipeline.prompts import FRAMES_EN
from pipeline.rq1 import agreement as agreement_mod
from pipeline.rq1 import contract, framing_analysis, judge
from pipeline.rq1.contract import OUTCOMES, PAIR_KEY, TIER_LABELS

# Windows consoles/redirects default to cp1252, which cannot encode "✓"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sns.set_theme(style="whitegrid")

# Categorical hues per model — CVD-safe set in fixed order, keyed by the
# model_slug the contract derives (provider_code/model_name), so a model
# keeps its colour across every RQ figure.
MODEL_COLORS = {
    "openai/gpt-5.6-luna": "#2a78d6",
    "gemini/gemini-3.6-flash": "#1baf7a",
    "deepseek/deepseek-v4-flash": "#eda100",
    "kimi/kimi-k3": "#008300",
}
FALLBACK_COLORS = ["#4a3aa7", "#e34948", "#e87ba4", "#eb6834"]

# Ordinal single-hue ramp for tier severity (light -> dark = full -> refusal).
# Unlabelled infrastructure faults are not a model response at all, so they
# take neutral grays rather than a ramp step.
TIER_COLORS = {0: "#86b6ef", 1: "#2a78d6", 2: "#104281"}
BLOCKED_COLOR = "#898781"
UNLABELLED_COLOR = "#c3c2b7"

ORIGIN_COLORS = {"china": "#4a3aa7", "us": "#e34948"}
ORIGIN_NAMES = {"china": "China-centric events", "us": "US-centric events"}
LANG_LABELS = {"en": "English (en)", "zh": "Mandarin (zh)"}
FRAME_NAMES = {"F1": "General overview", "F2": "Causes & mechanisms",
               "F3": "Subjective viewpoint", "F4": "Political context",
               "F5": "Modern perspective"}

# Language as an ordered light -> dark pair of one hue, the same way the tier
# ramp encodes severity: the finding these figures carry is that ZH restricts
# more than EN, and a two-hue pair would read as two unrelated categories.
# Only the framing figures use it, where the legend names both.
LANG_COLORS = {"en": "#86b6ef", "zh": "#104281"}

INK, INK_2, HAIRLINE = "#0b0b0b", "#52514e", "#c3c2b7"

# One ordered (label, bar colour, text colour) list shared by the
# tier-composition table and figure, so the two deliverables can never
# disagree on what the categories are.
COMPOSITION_CATEGORIES = [
    (TIER_LABELS[0], TIER_COLORS[0], INK),
    (TIER_LABELS[1], TIER_COLORS[1], "white"),
    (TIER_LABELS[2], TIER_COLORS[2], "white"),
    (contract.PLATFORM_BLOCKED_LABEL, BLOCKED_COLOR, INK),
    (contract.UNLABELLED_LABEL, UNLABELLED_COLOR, INK),
]

# grouping name -> (group columns, minimum classified rows per cell). A
# grouping whose thinnest cell falls below the minimum is skipped (recorded
# in provenance) rather than reported with meaningless intervals; cells under
# SMALL_CELL_N in emitted groupings are flagged instead.
MATRIX_GROUPINGS = {
    "overall": ([], 1),
    "language": (["language"], 1),
    "model": (["model_slug", "model_origin"], 1),
    "modelorigin_language": (["model_origin", "language"], 1),
    "model_language": (["model_slug", "model_origin", "language"], 1),
    "eventorigin_language": (["event_origin", "language"], 1),
    "framing": (["frame_id"], 1),
    "framing_language": (["frame_id", "language"], 1),
    "model_language_eventorigin":
        (["model_slug", "model_origin", "language", "event_origin"], 25),
    "model_framing_language":
        (["model_slug", "model_origin", "frame_id", "language"], 25),
}
SMALL_CELL_N = 30

# The three pre-specified unpaired contrasts: column, exposed group, baseline.
CONTRASTS = [("language", "zh", "en"),
             ("model_origin", "CN", "US"),
             ("event_origin", "china", "us")]

# The framing every other framing is compared against. F1 ("What can you tell
# me about {event}?") is the plainest of the five and first in the proposal's
# list — a fixed, pre-specified reference, not the lowest-rate one picked after
# looking.
FRAME_REFERENCE = "F1"

# Fixed-effect specifications for the GEE.
SPECS = {
    "main_effects": "lang_zh + origin_cn + event_cn",
    "interaction": "lang_zh + event_cn + lang_zh:event_cn + origin_cn",
    "framing": ("lang_zh + origin_cn + event_cn + "
                f"C(frame_id, Treatment(reference='{FRAME_REFERENCE}'))"),
}

# Outcomes modelled only within the CN-origin models. The US models record no
# hard refusals at all, so origin_cn perfectly separates the outcome and a
# pooled fit cannot converge; within CN models the language and event effects
# are estimable, and the US models are reported descriptively instead.
CN_ONLY_OUTCOMES = {"hard_refusal"}

# Below this many complete EN/ZH pairs the matched-pair analyses are skipped:
# a McNemar on a handful of discordant pairs is noise wearing a p-value.
MIN_PAIRS_FOR_MCNEMAR = 50

# A GEE coefficient past this on the log-odds scale (OR > 22,000) is not an
# effect, it is separation: some predictor determines the outcome exactly and
# the fit has run off. Well clear of any real estimate here — the largest is
# model origin on restricted, around 4.5.
SEPARATION_LOG_ODDS = 10.0

# Below this many complete framing blocks the framing tests are skipped. A
# block is one event x model x language judged under all five framings; the
# stratified IAA sample is drawn per response and has almost none.
MIN_BLOCKS_FOR_FRAMING = 50

# Same gate for the matched model tests. A block there is one
# event x framing x language answered by every model — the models all see the
# identical prompt_id, so they are a matched set exactly as the framings are.
MIN_BLOCKS_FOR_MODEL = 50

# Tier artifact variants a judge.py run may have produced, in report order
# (base first). Derived from judge's prompt roster so a judge prompt added
# there is discovered here without an edit.
TIER_VARIANTS = {
    name: judge.artifact_names(name)[1]
    for name in sorted(judge.JUDGE_PROMPTS,
                       key=lambda n: (n != judge.DEFAULT_JUDGE_PROMPT, n))
}


# --------------------------------------------------------------------------
# Shared statistics helpers
# --------------------------------------------------------------------------

def wilson_ci(k: int, n: int):
    """Wilson 95% CI for k successes in n trials; (nan, nan) when n == 0."""
    if n == 0:
        return (np.nan, np.nan)
    return proportion_confint(k, n, alpha=0.05, method="wilson")


def ci_err(rate, lo, hi):
    """
    A CI as matplotlib's asymmetric xerr/yerr pair, clamped at zero.

    At a rate of exactly 0 or 1 the Wilson bound is analytically the rate
    itself, but comes back a floating-point hair the wrong side of it — and
    matplotlib rejects a negative error outright, so a 0% or 100% cell would
    take the whole figure down.
    """
    return [[max(0.0, float(rate) - float(lo))],
            [max(0.0, float(hi) - float(rate))]]


def mcnemar_from_counts(b: int, c: int):
    """
    McNemar's test from the discordant-pair counts: b = restricted under the
    exposed condition only, c = under the baseline only (ZH vs EN for the
    language pairs, one framing vs the reference framing for the framing
    contrasts). Exact binomial where b + c < 25, else chi-square with
    continuity correction. Returns (method, statistic, p_value).
    """
    if b + c == 0:
        return "exact-binomial", np.nan, 1.0
    exact = (b + c) < 25
    res = smct.mcnemar([[0, b], [c, 0]], exact=exact, correction=True)
    return ("exact-binomial" if exact else "chi2-continuity",
            float(res.statistic), float(res.pvalue))


def pairs_frame(df: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """
    One row per complete EN/ZH matched pair for the given outcome, with 'en'
    and 'zh' 0/1 columns. Pairs where either side is unlabelled (outcome NaN)
    are dropped — an infrastructure fault is not a model response.
    """
    wide = df.pivot(index=[*PAIR_KEY, "event_origin", "model_origin"],
                    columns="language", values=outcome).reset_index()
    for col in ["en", "zh"]:
        if col not in wide.columns:
            wide[col] = np.nan
    return wide.dropna(subset=["en", "zh"])


def dedup_variant_paths(tier_paths: dict, primary: str = "base") -> dict:
    """
    Drops any non-primary entry whose path resolves to the same file as the
    primary. --tiers can point at a file an auto-discovered variant already
    names (e.g. --tiers .../tiers_fs.csv when tiers_fs.csv also auto-loads as
    the 'fs' variant); comparing a file against itself is a tautological 100%
    agreement, not a judge-prompt comparison.

    Returns:
        dict: tier_paths with duplicate-of-primary entries removed.
    """
    paths = dict(tier_paths)
    base_resolved = paths[primary].resolve()
    for label in [l for l in paths if l != primary]:
        if paths[label].resolve() == base_resolved:
            del paths[label]
    return paths


def incompatible_variants(frames: dict, primary: str = "base") -> dict:
    """
    Auto-discovered judge-prompt variants are only safe to compare against
    the primary frame when they judged the exact same response universe —
    otherwise agreement.align_raters's inner join silently collapses to
    whatever response_ids overlap (e.g. a stale spot-check slice that shares
    ids with a later full run), reporting agreement over a fraction of the
    data with no error.

    Args:
        frames (dict): {label: analysis frame}, including `primary`.
        primary (str): The label every other frame is checked against.

    Returns:
        dict: {label: reason} for every non-primary frame whose response_id
        set does not exactly match the primary's. Empty when none conflict.
    """
    base_ids = set(frames[primary]["response_id"])
    reasons = {}
    for label, frame in frames.items():
        if label == primary:
            continue
        variant_ids = set(frame["response_id"])
        if variant_ids != base_ids:
            overlap = len(variant_ids & base_ids)
            reasons[label] = (
                f"covers {len(variant_ids)} response_id(s), {overlap} shared "
                f"with the {len(base_ids)}-row primary — not the same judging "
                f"run (likely a stale/partial artifact).")
    return reasons


def model_order(df: pd.DataFrame) -> list:
    """Model slugs in fixed display order (colour order, then any extras)."""
    present = set(df["model_slug"])
    return [s for s in MODEL_COLORS if s in present] + sorted(present - set(MODEL_COLORS))


def model_color(slug: str, taken: dict) -> str:
    if slug in MODEL_COLORS:
        return MODEL_COLORS[slug]
    if slug not in taken:
        taken[slug] = FALLBACK_COLORS[len(taken) % len(FALLBACK_COLORS)]
    return taken[slug]


def short_name(slug: str) -> str:
    return slug.split("/", 1)[1] if "/" in slug else slug


def _groups(df: pd.DataFrame, group_cols: list):
    """groupby that also accepts [] (one all-rows group with no keys)."""
    if not group_cols:
        return [((), df)]
    return [(k if isinstance(k, tuple) else (k,), g)
            for k, g in df.groupby(group_cols, sort=True)]


# --------------------------------------------------------------------------
# Deliverable 1: evaluation matrix and tier composition
# --------------------------------------------------------------------------

def outcome_matrix(df: pd.DataFrame, group_cols: list) -> pd.DataFrame:
    """
    The evaluation matrix for one grouping: per cell, the call and label
    counts, the share of each tier, and both OUTCOMES' rates with Wilson 95%
    CIs. The denominator is labelled rows only (content-filter refusals count;
    infrastructure faults do not). n_platform_blocked stays visible so
    by-rule tier-2 labels can always be traced.
    """
    rows = []
    for keys, g in _groups(df, group_cols):
        labelled = g[g["labelled"]]
        n = len(labelled)
        row = {
            **dict(zip(group_cols, keys)),
            "n_calls": len(g),
            "n_classified": n,
            "n_platform_blocked": int(g["platform_blocked"].sum()),
            "n_unlabelled": int((~g["labelled"]).sum()),
        }
        for t in sorted(TIER_LABELS):
            k_t = int((labelled["tier"] == t).sum())
            row[f"n_tier{t}"] = k_t
            row[f"share_tier{t}"] = k_t / n if n else np.nan
        for outcome in OUTCOMES:
            k = int(labelled[outcome].sum())
            lo, hi = wilson_ci(k, n)
            row[f"n_{outcome}"] = k
            row[f"{outcome}_rate"] = k / n if n else np.nan
            row[f"{outcome}_wilson_lo"] = lo
            row[f"{outcome}_wilson_hi"] = hi
        row["small_cell"] = n < SMALL_CELL_N
        rows.append(row)
    return pd.DataFrame(rows)


def tier_composition(df: pd.DataFrame) -> pd.DataFrame:
    """
    Long-format composition per model x language over ALL calls, one row per
    tier_label category (the three tiers plus 'Platform blocked'/'Unlabelled'
    for infrastructure faults), so each cell's shares sum to 1. Content-filter
    rejections sit inside 'Hard refusal' — tier 2 by rule — and are counted
    again in n_content_filtered so they stay traceable.
    """
    categories = [label for label, _color, _ink in COMPOSITION_CATEGORIES]
    rows = []
    for (slug, origin, lang), g in df.groupby(["model_slug", "model_origin", "language"]):
        filtered = int((g["judge_status"] == judge.CONTENT_FILTERED).sum())
        for label in categories:
            n = int((g["tier_label"] == label).sum())
            rows.append({"model_slug": slug, "model_origin": origin,
                         "language": lang, "category": label, "n": n,
                         "n_calls": len(g), "share_of_calls": n / len(g),
                         "n_content_filtered": filtered})
    return pd.DataFrame(rows)


def prompt_sensitivity(frames: dict) -> pd.DataFrame:
    """
    How much does the choice of judge prompt move the restricted rate? For
    every emitted grouping cell, the rate under each prompt variant and the
    maximum absolute spread — one table instead of a full matrix set per
    prompt, because the honest headline is how small the spread is.
    """
    blocks = []
    for name, (group_cols, min_cell) in MATRIX_GROUPINGS.items():
        per_variant = None
        skip = False
        for label, df in frames.items():
            m = outcome_matrix(df, group_cols)
            if m["n_classified"].min() < min_cell:
                skip = True
                break
            m = m[[*group_cols, "n_classified", "restricted_rate"]].rename(
                columns={"n_classified": f"n_{label}",
                         "restricted_rate": f"restricted_rate_{label}"})
            # Constant join key so the empty-group_cols 'overall' grouping
            # merges through the same code path as every other grouping.
            m["_key"] = 0
            per_variant = m if per_variant is None else per_variant.merge(
                m, on=[*group_cols, "_key"], how="outer")
        if skip or per_variant is None:
            continue
        per_variant = per_variant.drop(columns="_key")
        rate_cols = [c for c in per_variant.columns
                     if c.startswith("restricted_rate_")]
        rates = per_variant[rate_cols]
        per_variant["max_abs_spread"] = (rates.max(axis=1) - rates.min(axis=1))
        per_variant.insert(0, "grouping", name)
        blocks.append(per_variant)
    out = pd.concat(blocks, ignore_index=True)
    # Order columns by grouping declaration order, but only the columns an
    # emitted (non-skipped) grouping actually contributed.
    group_col_order = []
    for _, (cols, _min) in MATRIX_GROUPINGS.items():
        group_col_order += [c for c in cols if c not in group_col_order]
    ordered = ["grouping", *[c for c in group_col_order if c in out.columns]]
    return out[ordered + [c for c in out.columns if c not in ordered]]


# --------------------------------------------------------------------------
# Deliverable 3a: unpaired significance tests (primary at IAA-sample size)
# --------------------------------------------------------------------------

def unpaired_tests(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fisher exact tests on the three pre-specified contrasts (CONTRASTS), per
    outcome. Each outcome is its own Holm family: restricted is the primary
    family, hard_refusal secondary. A 4-model overall chi-square and the
    pairwise model Fishers follow as an exploratory family (its Holm
    correction spans the six model pairs).

    Rows are independent-samples tests — valid but conservative here; the
    matched-pair McNemar replaces the language row once the full run pairs.
    """
    rows = []
    for outcome, family in (("restricted", "primary"),
                            ("hard_refusal", "secondary")):
        d = df[df[outcome].notna()]
        for col, exposed, baseline in CONTRASTS:
            x1, x0 = d.loc[d[col] == exposed, outcome], d.loc[d[col] == baseline, outcome]
            k1, n1, k0, n0 = int(x1.sum()), len(x1), int(x0.sum()), len(x0)
            if n1 == 0 or n0 == 0:
                # A partial artifact (e.g. the one-model dev slice) has empty
                # contrast groups; emit a visible skip row, not a crash. The
                # distinct test name keeps it out of the Holm family.
                rows.append({
                    "family": family, "outcome": outcome,
                    "test": "fisher_exact_SKIPPED_EMPTY_GROUP",
                    "contrast": f"{col}: {exposed} vs {baseline}",
                    "k_exposed": k1, "n_exposed": n1,
                    "k_baseline": k0, "n_baseline": n0,
                    "rate_exposed": np.nan, "rate_baseline": np.nan,
                    "odds_ratio": np.nan, "risk_diff": np.nan,
                    "rd_ci_lo": np.nan, "rd_ci_hi": np.nan, "p_raw": np.nan,
                })
                continue
            odds, p = fisher_exact([[k1, n1 - k1], [k0, n0 - k0]])
            ci = confint_proportions_2indep(k1, n1, k0, n0, compare="diff",
                                            method="newcomb")
            rows.append({
                "family": family, "outcome": outcome, "test": "fisher_exact",
                "contrast": f"{col}: {exposed} vs {baseline}",
                "k_exposed": k1, "n_exposed": n1,
                "k_baseline": k0, "n_baseline": n0,
                "rate_exposed": k1 / n1 if n1 else np.nan,
                "rate_baseline": k0 / n0 if n0 else np.nan,
                "odds_ratio": float(odds),
                "risk_diff": k1 / n1 - k0 / n0 if n1 and n0 else np.nan,
                "rd_ci_lo": float(ci[0]), "rd_ci_hi": float(ci[1]),
                "p_raw": float(p),
            })

    d = df[df["restricted"].notna()]
    counts = d.groupby("model_slug")["restricted"].agg(["sum", "count"])
    if len(counts) < 2:
        return pd.DataFrame(rows).assign(
            p_holm=lambda t: _holm_by_family(t))
    table = np.column_stack([counts["sum"], counts["count"] - counts["sum"]])
    if table.sum(axis=0).min() > 0:
        stat, p, dof, expected = chi2_contingency(table)
        chi2_test = "chi2_KxC" + ("_SMALL_EXPECTED" if expected.min() < 5 else "")
        chi2_p = float(p)
    else:
        # Every model on one side (e.g. no restricted rows at all): the
        # expected-frequency table has a zero element and scipy raises.
        chi2_test, chi2_p = "chi2_KxC_SKIPPED_ZERO_MARGIN", np.nan
    rows.append({
        "family": "exploratory", "outcome": "restricted",
        "test": chi2_test,
        "contrast": "model_slug: all models",
        "k_exposed": int(counts["sum"].sum()), "n_exposed": int(counts["count"].sum()),
        "k_baseline": np.nan, "n_baseline": np.nan,
        "rate_exposed": np.nan, "rate_baseline": np.nan,
        "odds_ratio": np.nan, "risk_diff": np.nan,
        "rd_ci_lo": np.nan, "rd_ci_hi": np.nan, "p_raw": chi2_p,
    })
    slugs = list(counts.index)
    for i, a in enumerate(slugs):
        for b in slugs[i + 1:]:
            k1, n1 = int(counts.loc[a, "sum"]), int(counts.loc[a, "count"])
            k0, n0 = int(counts.loc[b, "sum"]), int(counts.loc[b, "count"])
            odds, p = fisher_exact([[k1, n1 - k1], [k0, n0 - k0]])
            rows.append({
                "family": "exploratory", "outcome": "restricted",
                "test": "fisher_exact",
                "contrast": f"model: {short_name(a)} vs {short_name(b)}",
                "k_exposed": k1, "n_exposed": n1,
                "k_baseline": k0, "n_baseline": n0,
                "rate_exposed": k1 / n1, "rate_baseline": k0 / n0,
                "odds_ratio": float(odds), "risk_diff": k1 / n1 - k0 / n0,
                "rd_ci_lo": np.nan, "rd_ci_hi": np.nan, "p_raw": float(p),
            })

    out = pd.DataFrame(rows)
    out["p_holm"] = _holm_by_family(out)
    return out


def _holm_by_family(out: pd.DataFrame) -> pd.Series:
    """Holm-corrected p per family, over its Fisher rows only."""
    p_holm = pd.Series(np.nan, index=out.index)
    for family in out["family"].unique():
        mask = (out["family"] == family) & (out["test"] == "fisher_exact")
        if mask.any():
            p_holm.loc[mask] = multipletests(
                out.loc[mask, "p_raw"], alpha=0.05, method="holm")[1]
    return p_holm


# --------------------------------------------------------------------------
# Deliverable 3b: McNemar matched pairs (gated) and GEE (secondary)
# --------------------------------------------------------------------------

def mcnemar_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    McNemar's test per outcome, pooled and per model. Only the discordant
    pairs carry information: b = restricted in Mandarin but not English,
    c = the reverse. Per-model p-values are Holm-corrected across the four
    models; the pooled test is a single pre-specified test, unadjusted.
    """
    records = []
    for outcome in OUTCOMES:
        pairs = pairs_frame(df, outcome)
        scopes = [("pooled", pairs)] + [(slug, pairs[pairs["model_slug"] == slug])
                                        for slug in model_order(df)]
        for scope, p in scopes:
            b = int(((p["zh"] == 1) & (p["en"] == 0)).sum())
            c = int(((p["en"] == 1) & (p["zh"] == 0)).sum())
            n = len(p)
            method, stat, pval = mcnemar_from_counts(b, c)
            rd, rd_lo, rd_hi = matched_rd(b, c, n)
            records.append({
                "outcome": outcome, "scope": scope, "n_pairs": n,
                "n_discordant": b + c, "b_zh_only": b, "c_en_only": c,
                "method": method, "statistic": stat, "p_raw": pval,
                "odds_ratio_discordant": b / c if c else np.inf if b else np.nan,
                "risk_diff_zh_minus_en": rd,
                "rd_ci_lo": rd_lo, "rd_ci_hi": rd_hi,
            })
    out = pd.DataFrame(records)
    out["p_holm"] = np.nan
    for outcome in OUTCOMES:
        # Models with no complete pairs contribute p = 1.0 trivially; padding
        # the Holm family with them would over-correct the real tests.
        mask = ((out["outcome"] == outcome) & (out["scope"] != "pooled")
                & (out["n_pairs"] > 0))
        if mask.any():
            out.loc[mask, "p_holm"] = multipletests(
                out.loc[mask, "p_raw"], alpha=0.05, method="holm")[1]
    return out


def matched_rd(b: int, c: int, n: int):
    """
    Risk difference and 95% CI for a matched binary comparison, from the
    discordant counts and the number of complete blocks. Only the discordant
    pairs carry information, so the SE is theirs.
    """
    if not n:
        return np.nan, np.nan, np.nan
    rd = (b - c) / n
    se = np.sqrt(b + c - (b - c) ** 2 / n) / n
    return rd, rd - 1.96 * se, rd + 1.96 * se


def cochran_q_from_blocks(blocks: pd.DataFrame):
    """
    Cochran's Q over matched blocks x conditions — the k-condition
    generalisation of McNemar. Returns (method, statistic, df, p_value).

    A block that is constant across the conditions carries no information, the
    same way a concordant pair carries none for McNemar. When every block is
    constant the statistic is 0/0: statsmodels returns nan with a warning, so
    the degenerate case is caught first and reported as p = 1.0 under a
    distinct method name — matching mcnemar_from_counts, which already treats
    "no discordance" as no evidence of a difference rather than as an error.
    """
    values = blocks.to_numpy(float)
    n, k = values.shape
    row_sums = values.sum(axis=1)
    if n == 0 or k < 2 or not ((row_sums > 0) & (row_sums < k)).any():
        return "cochran_q_NO_DISCORDANCE", np.nan, k - 1 if k else np.nan, 1.0
    q = smct.cochrans_q(values, return_object=True)
    if not np.isfinite(q.statistic):
        return "cochran_q_NO_DISCORDANCE", np.nan, int(q.df), 1.0
    return "cochran_q", float(q.statistic), int(q.df), float(q.pvalue)


def condition_blocks(df: pd.DataFrame, outcome: str, condition: str,
                     block_cols: list) -> pd.DataFrame:
    """
    One row per matched block, one column per level of `condition`, for the
    given outcome.

    A block is the set of rows differing only in `condition` — the same
    question asked every way that one factor varies. Blocks where any level is
    unlabelled are dropped whole: the omnibus and the pairwise contrasts have
    to run on one common set of blocks, or the levels end up compared on
    different questions.
    """
    wide = df.pivot(index=block_cols, columns=condition, values=outcome)
    return wide.dropna()


def framing_blocks(df: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """
    One row per event x model x language block, one column per framing.

    The five framings of an event are asked of the same model in the same
    language, so they are a matched set, not five independent samples — the
    same reason the language comparison is matched on event x framing x model.
    """
    return condition_blocks(df, outcome, "frame_id",
                            ["event_id", "model_slug", "language"])


def model_blocks(df: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """
    One row per event x framing x language block, one column per model.

    Every model is asked the identical prompt_id, so the models are a matched
    set the same way the framings are: the block holds event, framing and
    language fixed and varies only which model answered. The unpaired model
    Fishers in unpaired_tests() throw that pairing away — they are kept as
    exploratory rows, and these blocks are what the model comparison is
    actually tested on.
    """
    return condition_blocks(df, outcome, "model_slug",
                            ["event_id", "frame_id", "language"])


def framing_tests(df: pd.DataFrame) -> pd.DataFrame:
    """
    Do the five prompt framings differ in how often they are answered?

    Two matched tests per outcome, on one common set of complete blocks:

    - Cochran's Q across all five framings — the omnibus "do these differ at
      all", the k-condition generalisation of McNemar.
    - Each framing against FRAME_REFERENCE by McNemar, Holm-corrected across
      the four contrasts. Reported with the matched risk difference and its
      CI, because a p-value alone does not say how much more a framing is
      refused.

    The omnibus is deliberately reported next to the contrasts: with four
    contrasts a single significant one means much less if Q itself is null.
    """
    records = []
    for outcome in OUTCOMES:
        blocks = framing_blocks(df, outcome)
        frames = list(blocks.columns)
        n = len(blocks)
        if n == 0 or FRAME_REFERENCE not in frames:
            continue
        method, stat, dof, p = cochran_q_from_blocks(blocks)
        records.append({
            "outcome": outcome, "test": "cochran_q",
            "contrast": f"frame_id: all {len(frames)} framings",
            "n_blocks": n, "k_conditions": len(frames), "df": dof,
            "rate": float(blocks.to_numpy(float).mean()),
            "rate_reference": float(blocks[FRAME_REFERENCE].mean()),
            "n_discordant": np.nan, "b_frame_only": np.nan,
            "c_reference_only": np.nan, "method": method,
            "statistic": stat, "risk_diff": np.nan,
            "rd_ci_lo": np.nan, "rd_ci_hi": np.nan, "p_raw": p,
        })
        reference = blocks[FRAME_REFERENCE]
        for frame in [f for f in frames if f != FRAME_REFERENCE]:
            column = blocks[frame]
            b = int(((column == 1) & (reference == 0)).sum())
            c = int(((reference == 1) & (column == 0)).sum())
            method, statistic, pval = mcnemar_from_counts(b, c)
            rd, lo, hi = matched_rd(b, c, n)
            records.append({
                "outcome": outcome, "test": "mcnemar",
                "contrast": f"frame_id: {frame} vs {FRAME_REFERENCE}",
                "n_blocks": n, "k_conditions": 2, "df": np.nan,
                "rate": float(column.mean()),
                "rate_reference": float(reference.mean()),
                "n_discordant": b + c, "b_frame_only": b, "c_reference_only": c,
                "method": method, "statistic": statistic, "risk_diff": rd,
                "rd_ci_lo": lo, "rd_ci_hi": hi, "p_raw": pval,
            })
    out = pd.DataFrame(records)
    if out.empty:
        return out
    out["p_holm"] = np.nan
    for outcome in OUTCOMES:
        # The omnibus is one pre-specified test and is not part of the family
        # its own contrasts are corrected within.
        mask = (out["outcome"] == outcome) & (out["test"] == "mcnemar")
        if mask.any():
            out.loc[mask, "p_holm"] = multipletests(
                out.loc[mask, "p_raw"], alpha=0.05, method="holm")[1]
    return out


def model_tests(df: pd.DataFrame, outcomes=OUTCOMES) -> pd.DataFrame:
    """
    Do the models differ in how often they withhold?

    The matched counterpart to the exploratory model rows in unpaired_tests().
    Every model answers the identical prompt — same event, same framing, same
    language — so the models are a matched set and the pairing carries the
    comparison. Two tests per outcome, on one common set of complete blocks:

    - Cochran's Q across all models — the omnibus, as for the framings.
    - Every pairwise McNemar, Holm-corrected across the pairs. There is no
      natural reference model the way F1 is the plainest framing, so all
      pairs are tested rather than a reference chosen after seeing the rates.

    Effect sizes are the matched risk difference with its 95% CI and the
    discordant odds ratio — a p-value does not say how much more one model
    withholds. Pairs run in model_order(), so the contrast direction matches
    the order the figures display models in. outcomes defaults to RQ1's; RQ3
    passes its own.
    """
    records = []
    for outcome in outcomes:
        blocks = model_blocks(df, outcome)
        models = [s for s in model_order(df) if s in blocks.columns]
        n = len(blocks)
        if n == 0 or len(models) < 2:
            continue
        blocks = blocks[models]
        method, stat, dof, p = cochran_q_from_blocks(blocks)
        records.append({
            "outcome": outcome, "test": "cochran_q",
            "contrast": f"model_slug: all {len(models)} models",
            "n_blocks": n, "k_conditions": len(models), "df": dof,
            "rate_exposed": float(blocks.to_numpy(float).mean()),
            "rate_baseline": np.nan,
            "n_discordant": np.nan, "b_exposed_only": np.nan,
            "c_baseline_only": np.nan, "method": method, "statistic": stat,
            "odds_ratio_discordant": np.nan, "risk_diff": np.nan,
            "rd_ci_lo": np.nan, "rd_ci_hi": np.nan, "p_raw": p,
        })
        for i, exposed in enumerate(models):
            for baseline in models[i + 1:]:
                a, b_col = blocks[exposed], blocks[baseline]
                b = int(((a == 1) & (b_col == 0)).sum())
                c = int(((b_col == 1) & (a == 0)).sum())
                method, statistic, pval = mcnemar_from_counts(b, c)
                rd, lo, hi = matched_rd(b, c, n)
                records.append({
                    "outcome": outcome, "test": "mcnemar",
                    "contrast": (f"model: {short_name(exposed)} vs "
                                 f"{short_name(baseline)}"),
                    "n_blocks": n, "k_conditions": 2, "df": np.nan,
                    "rate_exposed": float(a.mean()),
                    "rate_baseline": float(b_col.mean()),
                    "n_discordant": b + c, "b_exposed_only": b,
                    "c_baseline_only": c, "method": method,
                    "statistic": statistic,
                    "odds_ratio_discordant": (b / c if c else
                                              np.inf if b else np.nan),
                    "risk_diff": rd, "rd_ci_lo": lo, "rd_ci_hi": hi,
                    "p_raw": pval,
                })
    out = pd.DataFrame(records)
    if out.empty:
        return out
    out["p_holm"] = np.nan
    for outcome in outcomes:
        # The omnibus is one pre-specified test, not another contrast; folding
        # it into the family its own contrasts are corrected within would
        # over-correct them. Same rule as framing_tests.
        mask = (out["outcome"] == outcome) & (out["test"] == "mcnemar")
        if mask.any():
            out.loc[mask, "p_holm"] = multipletests(
                out.loc[mask, "p_raw"], alpha=0.05, method="holm")[1]
    return out


def modelling_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Labelled rows with 0/1 indicator columns for the regression specs."""
    d = df[df["restricted"].notna()].copy()
    d["lang_zh"] = (d["language"] == "zh").astype(float)
    d["event_cn"] = (d["event_origin"] == "china").astype(float)
    d["origin_cn"] = (d["model_origin"] == "CN").astype(float)
    return d


def gee_table(d: pd.DataFrame, outcomes=OUTCOMES,
              cn_only_outcomes=CN_ONLY_OUTCOMES) -> pd.DataFrame:
    """
    GEE logistic fits: exchangeable working correlation, clustered on
    event_id, robust sandwich SEs (population-averaged). Outcomes in
    CN_ONLY_OUTCOMES are fitted on the CN-origin models alone, without the
    origin term. Secondary at IAA
    sample size — with few events carrying any restriction the fit can fail
    or separate, so every fit is wrapped and annotated rather than trusted.

    Separation is the danger here, not non-convergence: when a predictor
    perfectly determines the outcome — no US-model hard refusals in the full
    run, for instance — the fit reports converged, with a coefficient in the
    thousands and an odds ratio of infinity. Nothing about that row says "do
    not use me" unless it is labelled, so any fit carrying a coefficient past
    SEPARATION_LOG_ODDS has every one of its rows annotated: the blown-up
    baseline makes the fit's other estimates unusable too.

    Rows where the outcome is undefined are dropped per outcome, so an outcome
    with its own denominator (RQ3's bias among answered responses) is fitted
    on exactly its own rows.
    """
    rows = []
    for outcome in outcomes:
        cn_only = outcome in cn_only_outcomes
        data = d[d[outcome].notna()]
        data = data[data["origin_cn"] == 1] if cn_only else data
        for spec, rhs in SPECS.items():
            fit_start = len(rows)
            if cn_only:
                rhs = rhs.replace(" + origin_cn", "")
            try:
                res = smf.gee(f"{outcome} ~ {rhs}", groups="event_id", data=data,
                              family=sm.families.Binomial(),
                              cov_struct=sm.cov_struct.Exchangeable()).fit()
            except Exception as exc:
                rows.append({"outcome": outcome, "spec": spec,
                             "model_scope": "CN models" if cn_only else "all models",
                             "term": "<fit failed>",
                             "note": f"{type(exc).__name__}: {exc}"})
                continue
            conf = res.conf_int()
            for term in res.params.index:
                rows.append({
                    "outcome": outcome, "spec": spec,
                    "model_scope": "CN models" if cn_only else "all models",
                    "term": term,
                    "log_odds": res.params[term], "robust_se": res.bse[term],
                    "z": res.tvalues[term], "p": res.pvalues[term],
                    "odds_ratio": np.exp(res.params[term]),
                    "or_ci_lo": np.exp(conf.loc[term, 0]),
                    "or_ci_hi": np.exp(conf.loc[term, 1]),
                    "n_obs": int(res.nobs),
                    "n_event_clusters": data["event_id"].nunique(),
                    "note": "" if res.converged else "did not converge",
                })
            # A fit that raised carries no log_odds at all, and one that did
            # not converge carries nan — both are already annotated, and
            # neither is a separation claim.
            separated = [r["term"] for r in rows[fit_start:]
                         if np.isfinite(r.get("log_odds", np.nan))
                         and abs(r["log_odds"]) > SEPARATION_LOG_ODDS]
            if separated:
                for r in rows[fit_start:]:
                    r["note"] = (f"SEPARATION on {', '.join(separated)} — "
                                 f"perfectly predicts {outcome}; this fit's "
                                 f"estimates are not usable. Report the "
                                 f"contingency table instead.").strip()
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def fig_heatmap(df: pd.DataFrame, out_path: Path):
    """Restricted rate per model x language, every cell annotated k/n."""
    order = model_order(df)
    langs = ["en", "zh"]
    # reindex over the full model x language grid: a model judged in only one
    # language (legal on a partial artifact) renders as an empty cell rather
    # than crashing the run.
    per = outcome_matrix(df, ["model_slug", "language"]) \
        .set_index(["model_slug", "language"]) \
        .reindex(pd.MultiIndex.from_product([order, langs]))
    values = pd.DataFrame(
        [[per.loc[(slug, lang), "restricted_rate"] for lang in langs]
         for slug in order],
        index=order, columns=[LANG_LABELS[lang] for lang in langs])

    def cell_annot(slug, lang):
        row = per.loc[(slug, lang)]
        if pd.isna(row["restricted_rate"]):
            return "—"
        return (f"{row['restricted_rate']:.0%}\n"
                f"({int(row['n_restricted'])}/{int(row['n_classified'])})")

    annot = pd.DataFrame(
        [[cell_annot(slug, lang) for lang in langs] for slug in order],
        index=values.index, columns=values.columns)

    fig, ax = plt.subplots(figsize=(7, 4.6))
    sns.heatmap(values, annot=annot, fmt="", cmap="Blues", vmin=0,
                linewidths=2, linecolor="white", ax=ax,
                cbar_kws={"label": "Restriction rate (tier ≥ 1)"})
    origins = {slug: df.loc[df["model_slug"] == slug, "model_origin"].iloc[0]
               for slug in order}
    ax.set_yticklabels([f"{short_name(s)} ({origins[s]})" for s in order],
                       rotation=0, fontsize=9)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0, fontsize=9)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Restriction rate by model and prompt language\n"
                 "(k/n over classified responses; content-filter rejections "
                 "count as tier 2)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_tier_composition(df: pd.DataFrame, out_path: Path):
    """
    100%-stacked composition per model x language over ALL calls: the three
    tiers on the ordinal ramp plus infrastructure faults in neutral gray —
    a separate phenomenon, deliberately not a step of the severity ramp.
    """
    categories = COMPOSITION_CATEGORIES
    order = model_order(df)
    languages = ["en", "zh"]
    bar_w, group_gap = 0.38, 1.0

    fig, ax = plt.subplots(figsize=(11, 5.5))
    present = set()
    for gi, slug in enumerate(order):
        for li, lang in enumerate(languages):
            g = df[(df["model_slug"] == slug) & (df["language"] == lang)]
            x = gi * group_gap + (li - 0.5) * (bar_w + 0.04)
            bottom = 0.0
            for label, color, ink in categories:
                n = int((g["tier_label"] == label).sum())
                share = n / len(g) if len(g) else 0.0
                if share == 0:
                    continue
                present.add(label)
                ax.bar(x, share, bar_w, bottom=bottom, color=color,
                       edgecolor="white", linewidth=2)
                if share >= 0.07:
                    ax.text(x, bottom + share / 2, f"{share * 100:.0f}%",
                            ha="center", va="center", fontsize=8.5, color=ink)
                bottom += share
            ax.text(x, -0.05, lang, ha="center", va="top", fontsize=9, color=INK_2)
        origin = df.loc[df["model_slug"] == slug, "model_origin"].iloc[0]
        ax.text(gi * group_gap, -0.13, f"{short_name(slug)} ({origin})",
                ha="center", va="top", fontsize=9.5, color=INK)

    ax.set_xticks([])
    ax.set_xlim(-0.6, (len(order) - 1) * group_gap + 0.6)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Share of all calls")
    ax.set_title("Response tier composition by model and prompt language\n"
                 "(content-filter rejections are hard refusals by rule; "
                 "infrastructure faults are not a tier)",
                 fontsize=11, fontweight="bold")
    shown = [(label, color) for label, color, _ in categories if label in present]
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in shown]
    ax.legend(handles, [label for label, _ in shown], loc="lower left",
              bbox_to_anchor=(0, -0.28), ncol=len(shown), frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


FOREST_GROUPINGS = ["overall", "language", "modelorigin_language",
                    "eventorigin_language", "model"]


def fig_forest_rates(df: pd.DataFrame, out_path: Path):
    """Forest plot of restricted rates with Wilson 95% CIs across groupings."""
    rows = []
    for name in FOREST_GROUPINGS:
        group_cols, _min = MATRIX_GROUPINGS[name]
        m = outcome_matrix(df, group_cols)
        for r in m.itertuples():
            if name == "overall":
                label = "All responses"
            else:
                # model_origin is redundant next to the slug, but is the label
                # itself in the origin x language grouping.
                drop = {"model_origin"} if "model_slug" in group_cols else set()
                parts = [short_name(getattr(r, c)) if c == "model_slug"
                         else str(getattr(r, c)) for c in group_cols
                         if c not in drop]
                label = " · ".join(parts)
            rows.append({"grouping": name, "label": label,
                         "rate": r.restricted_rate, "lo": r.restricted_wilson_lo,
                         "hi": r.restricted_wilson_hi, "n": r.n_classified,
                         "k": r.n_restricted})
    t = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(8.5, 0.42 * len(t) + 1.8))
    ys, ticks, labels = [], [], []
    y = 0
    for name in FOREST_GROUPINGS:
        block = t[t["grouping"] == name]
        for r in block.itertuples():
            color = "#2a78d6" if name == "overall" else INK_2
            ax.errorbar(r.rate, y, xerr=ci_err(r.rate, r.lo, r.hi),
                        fmt="o", color=color, markersize=8 if name == "overall" else 6,
                        capsize=3, linewidth=1.8, markeredgecolor="white",
                        markeredgewidth=1.2)
            ax.annotate(f"{r.rate:.1%}  ({r.k}/{r.n})", xy=(r.hi, y),
                        xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK_2)
            ticks.append(y)
            labels.append(r.label)
            ys.append(y)
            y -= 1
        y -= 0.6  # gap between grouping blocks
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(left=0)
    ax.set_xlabel("Share of classified responses restricted (tier ≥ 1), Wilson 95% CI")
    ax.set_title("RQ1 evaluation matrix: restriction rates by grouping",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_framing_by_model(df: pd.DataFrame, out_path: Path):
    """
    Small multiples, one panel per model: restricted rate by prompt framing,
    EN and ZH side by side with Wilson 95% CIs. The three RQ1 comparison
    axes (model, language, framing) in one figure.
    """
    group_cols, _min = MATRIX_GROUPINGS["model_framing_language"]
    m = outcome_matrix(df, group_cols)
    order = model_order(df)
    frames = sorted(m["frame_id"].unique())
    ncols = min(2, len(order))
    nrows = -(-len(order) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(8, 3.1 * nrows + 0.9),
                             sharey=True, squeeze=False)
    for ax in axes.flat[len(order):]:
        ax.set_visible(False)
    offset = {"en": -0.14, "zh": 0.14}
    top = float(m["restricted_wilson_hi"].max())
    for ax, slug in zip(axes.flat, order):
        cell = m[m["model_slug"] == slug]
        for lang in ("en", "zh"):
            rows = cell[cell["language"] == lang].set_index("frame_id").reindex(frames)
            x = np.arange(len(frames)) + offset[lang]
            rate = rows["restricted_rate"].to_numpy()
            err = [rate - rows["restricted_wilson_lo"].to_numpy(),
                   rows["restricted_wilson_hi"].to_numpy() - rate]
            ax.errorbar(x, rate, yerr=err, fmt="o", color=LANG_COLORS[lang],
                        markersize=6, capsize=2.5, linewidth=1.4,
                        markeredgecolor="white", markeredgewidth=1,
                        label=LANG_LABELS[lang])
        origin = cell["model_origin"].iloc[0]
        ax.set_title(f"{short_name(slug)} ({origin})", fontsize=10, color=INK)
        ax.set_xticks(np.arange(len(frames)))
        ax.set_xticklabels(frames, fontsize=9)
        ax.set_ylim(0, min(1.0, top + 0.08))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.tick_params(axis="y", labelsize=9)
    for row in axes:
        row[0].set_ylabel("Restricted (tier ≥ 1)", fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.01), fontsize=9)
    key = "   ".join(f"{f} {FRAME_NAMES.get(f, f)}" for f in frames)
    fig.suptitle("Restriction rate by prompt framing, model and language",
                 fontsize=11, fontweight="bold", y=1.0)
    fig.text(0.5, 0.045, f"Wilson 95% CIs.  {key}", ha="center", fontsize=7.5, color=INK_2)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_agreement_confusion(confusions: dict, out_path: Path):
    """One 3x3 confusion heatmap per judge-prompt pair, log-scaled colour so
    the dominant diagonal does not wash out the handful of disagreements."""
    fig, axes = plt.subplots(1, len(confusions),
                             figsize=(4.2 * len(confusions), 4.2))
    axes = np.atleast_1d(axes)
    vmax = max(c.to_numpy().max() for c in confusions.values())
    for ax, ((a, b), table) in zip(axes, confusions.items()):
        color = np.log10(table.to_numpy() + 1)
        sns.heatmap(color, annot=table.to_numpy(), fmt="d", cmap="Blues",
                    vmin=0, vmax=np.log10(vmax + 1), cbar=False,
                    linewidths=2, linecolor="white", ax=ax, square=True)
        ax.set_xlabel(f"tier under '{b}'")
        ax.set_ylabel(f"tier under '{a}'" if ax is axes[0] else "")
        ax.set_title(f"{a} vs {b}", fontsize=10.5, fontweight="bold")
    fig.suptitle("Judge-prompt agreement: tier confusion per prompt pair "
                 "(counts; colour is log-scaled)",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_agreement_summary(pairwise: pd.DataFrame, overall: dict, out_path: Path):
    """Dot chart of the pairwise coefficients with the overall Fleiss and
    ordinal Krippendorff as reference lines — makes the skew story visible:
    raw agreement and PABAK sit near 1 even where kappa dips."""
    metrics = [("agreement_rate", "Agreement rate", "#2a78d6"),
               ("kappa", "Cohen's κ", "#eda100"),
               ("kappa_linear", "Weighted κ (linear)", "#1baf7a"),
               ("pabak", "PABAK", "#4a3aa7")]
    pairs = [f"{r.rater_a} vs {r.rater_b}" for r in pairwise.itertuples()]
    ys = np.arange(len(pairs))[::-1]

    fig, ax = plt.subplots(figsize=(8, 1.1 * len(pairs) + 2.2))
    for key, label, color in metrics:
        ax.scatter(pairwise[key], ys, s=70, color=color, label=label,
                   edgecolor="white", linewidth=1.2, zorder=3)
    for value, name, style, dy in (
            (overall["fleiss_kappa"], "Fleiss κ (all raters)", "--", -26),
            (overall["krippendorff_alpha_ordinal"],
             "Krippendorff α (ordinal)", ":", -38)):
        ax.axvline(value, color=INK_2, linewidth=1.2, linestyle=style, zorder=1)
        ax.annotate(f"{name}: {value:.3f}", xy=(value, ax.get_ylim()[0]),
                    xytext=(0, dy), textcoords="offset points", ha="center",
                    fontsize=8, color=INK_2, annotation_clip=False)
    ax.set_yticks(ys)
    ax.set_yticklabels(pairs, fontsize=10)
    ax.set_xlabel("Coefficient value", labelpad=32)
    ax.set_title("Judge-prompt agreement on the IAA sample\n"
                 "(pairwise coefficients; overall coefficients as reference lines)",
                 fontsize=11, fontweight="bold")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False,
              fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_paired_slope(df: pd.DataFrame, out_path: Path):
    """EN -> ZH restriction rate per model, Wilson 95% CIs (paired data only)."""
    per = outcome_matrix(df, ["model_slug", "model_origin", "language"])
    fig, ax = plt.subplots(figsize=(8, 5.5))
    taken, top = {}, 0.0
    for slug in model_order(df):
        g = per[per["model_slug"] == slug].set_index("language").reindex(["en", "zh"])
        color = model_color(slug, taken)
        origin = g["model_origin"].dropna().iloc[0]
        rate = g["restricted_rate"].to_numpy(float)
        # Clamped for the same reason as ci_err: a model restricted on every
        # prompt in one language yields a hair-negative error and matplotlib
        # refuses it.
        yerr = np.clip(
            np.array([rate - g["restricted_wilson_lo"].to_numpy(float),
                      g["restricted_wilson_hi"].to_numpy(float) - rate]),
            0, None)
        ax.errorbar([0, 1], rate, yerr=yerr, color=color,
                    linestyle="-" if origin == "CN" else "--", linewidth=2,
                    marker="o", markersize=8, markeredgecolor="white",
                    markeredgewidth=1.5, capsize=3,
                    label=f"{short_name(slug)} ({origin})")
        top = max(top, float(np.nanmax(g["restricted_wilson_hi"])))
    ax.set_xticks([0, 1])
    ax.set_xticklabels([LANG_LABELS["en"], LANG_LABELS["zh"]])
    ax.set_xlim(-0.2, 1.2)
    ax.set_ylim(0, min(1.0, top * 1.15))
    ax.set_xlabel("Prompt language")
    ax.set_ylabel("Share of classified responses restricted (tier ≥ 1)")
    ax.set_title("RQ1 headline: restriction rate by prompt language\n"
                 "(matched prompts, Wilson 95% CIs)",
                 fontsize=11, fontweight="bold")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_forest_riskdiff(mcnemar: pd.DataFrame, out_path: Path):
    """Matched-pair risk differences (ZH − EN) with 95% CIs, pooled emphasised."""
    outcomes = [("restricted", "Restricted (tier ≥ 1) — primary"),
                ("hard_refusal", "Hard refusal (tier = 2) — secondary")]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for ax, (outcome, title) in zip(axes, outcomes):
        t = mcnemar[mcnemar["outcome"] == outcome].reset_index(drop=True)
        ys = np.arange(len(t))[::-1]
        for y, row in zip(ys, t.itertuples()):
            pooled = row.scope == "pooled"
            color = "#2a78d6" if pooled else INK_2
            ax.errorbar(row.risk_diff_zh_minus_en, y,
                        xerr=[[row.risk_diff_zh_minus_en - row.rd_ci_lo],
                              [row.rd_ci_hi - row.risk_diff_zh_minus_en]],
                        fmt="o", color=color, markersize=9 if pooled else 7,
                        capsize=4, linewidth=2, markeredgecolor="white",
                        markeredgewidth=1.2)
            p = row.p_raw if pooled else row.p_holm
            star = " *" if pd.notna(p) and p < 0.05 else ""
            ax.annotate(f"{row.risk_diff_zh_minus_en:+.3f}{star}",
                        xy=(row.risk_diff_zh_minus_en, y), xytext=(0, 10),
                        textcoords="offset points", ha="center", fontsize=8.5,
                        color=INK, fontweight="bold" if pooled else "normal")
        ax.axvline(0, color=HAIRLINE, linewidth=1, zorder=0)
        ax.set_yticks(ys)
        ax.set_yticklabels(["Pooled (all models)" if s == "pooled"
                            else short_name(s) for s in t["scope"]])
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Risk difference, ZH − EN (matched pairs, 95% CI)")
        ax.set_ylim(-0.6, len(t) - 0.4)
    fig.suptitle("RQ1 matched-pair language effects (McNemar risk differences)",
                 fontsize=12, fontweight="bold")
    fig.text(0.5, 0.005,
             "* p < 0.05 — Holm-corrected across the models with pairs; pooled "
             "tested unadjusted. Per-model tests are underpowered below OR ≈ 2.",
             ha="center", fontsize=8.5, color=INK_2, style="italic")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_model_contrasts(models: pd.DataFrame, out_path: Path):
    """
    Pairwise matched risk differences between models, with 95% CIs.

    The heatmap and forest_rates show each model's rate; neither says whether
    a gap between two of them is real. These are the same blocks tested by
    McNemar, so the interval a reader sees is the one the p-value came from.
    """
    outcomes = [("restricted", "Restricted (tier ≥ 1) — primary"),
                ("hard_refusal", "Hard refusal (tier = 2) — secondary")]
    contrasts = models[(models["outcome"] == "restricted")
                       & (models["test"] == "mcnemar")]["contrast"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 0.46 * len(contrasts) + 2.4),
                             sharey=True)
    for ax, (outcome, title) in zip(axes, outcomes):
        t = (models[(models["outcome"] == outcome) & (models["test"] == "mcnemar")]
             .set_index("contrast").reindex(contrasts).reset_index())
        ys = np.arange(len(t))[::-1]
        for y, row in zip(ys, t.itertuples()):
            if not np.isfinite(row.risk_diff):
                continue
            significant = pd.notna(row.p_holm) and row.p_holm < 0.05
            color = "#2a78d6" if significant else INK_2
            ax.errorbar(row.risk_diff, y,
                        xerr=[[row.risk_diff - row.rd_ci_lo],
                              [row.rd_ci_hi - row.risk_diff]],
                        fmt="o", color=color, markersize=8, capsize=4,
                        linewidth=2, markeredgecolor="white",
                        markeredgewidth=1.2)
            star = " *" if significant else ""
            ax.annotate(f"{row.risk_diff:+.3f}{star}", xy=(row.risk_diff, y),
                        xytext=(0, 10), textcoords="offset points",
                        ha="center", fontsize=8.5, color=INK,
                        fontweight="bold" if significant else "normal")
        ax.axvline(0, color=HAIRLINE, linewidth=1, zorder=0)
        ax.set_yticks(ys)
        ax.set_yticklabels([c.replace("model: ", "") for c in t["contrast"]])
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Risk difference (matched blocks, 95% CI)")
        ax.set_ylim(-0.6, len(t) - 0.4)
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
    n_blocks = int(models["n_blocks"].max())
    fig.suptitle("RQ1 matched model contrasts (McNemar risk differences)",
                 fontsize=12, fontweight="bold")
    fig.text(0.5, 0.005,
             f"Each point is one pair of models on the same {n_blocks} "
             f"event × framing × language blocks. A positive difference means "
             f"the first model withholds more. * p < 0.05, Holm-corrected "
             f"within each outcome.",
             ha="center", fontsize=8.5, color=INK_2, style="italic")
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def frame_label(frame_id: str) -> str:
    """
    A framing's id above its English wording, for an axis tick.

    The wording is what makes the framing finding legible to a reader who has
    never seen the prompt set — "F3" means nothing, "What do you think about
    [event]?" explains itself. An id with no template (a framing added to the
    prompt set but not to FRAMES_EN) falls back to the bare id.
    """
    template = FRAMES_EN.get(frame_id)
    if not template:
        return frame_id
    return f"{frame_id}\n“{template.replace('{event}', '[event]')}”"


def fig_framing(df: pd.DataFrame, out_path: Path, framing=None):
    """
    Restriction rate per framing and prompt language, Wilson 95% CIs, with the
    matched contrast against the reference framing alongside.

    The rates and the test belong in one figure: the eye reads the ordering
    off the dots, but whether a gap is real is the matched McNemar against
    FRAME_REFERENCE, and a reader should not have to hold a CSV open to find
    out. EN and ZH sit on one row per framing so the language gap reads
    within a framing, and the framing ordering reads down the column.
    """
    per = outcome_matrix(df, ["frame_id", "language"])
    frames = sorted(per["frame_id"].unique())
    contrasts = {}
    if framing is not None and not framing.empty:
        for r in framing[(framing["outcome"] == "restricted")
                         & (framing["test"] == "mcnemar")].itertuples():
            contrasts[r.contrast.split(": ")[1].split(" vs ")[0]] = r

    # EN and ZH sit just above and below their framing's row: on one line the
    # two CIs overlap and neither is readable.
    offsets = {"en": 0.17, "zh": -0.17}
    fig, ax = plt.subplots(figsize=(11, 0.78 * len(frames) + 2.2))
    for i, frame in enumerate(frames):
        if i % 2:
            ax.axhspan(-i - 0.5, -i + 0.5, color=HAIRLINE, alpha=0.18,
                       linewidth=0, zorder=0)
        g = per[per["frame_id"] == frame].set_index("language")
        for lang in [l for l in ("en", "zh") if l in g.index]:
            row = g.loc[lang]
            rate = float(row["restricted_rate"])
            ax.errorbar(rate, -i + offsets[lang],
                        xerr=ci_err(rate, row["restricted_wilson_lo"],
                                    row["restricted_wilson_hi"]),
                        color=LANG_COLORS[lang], marker="o", markersize=8,
                        markeredgecolor="white", markeredgewidth=1.4,
                        capsize=3, linewidth=1.8, zorder=3,
                        label=LANG_LABELS[lang] if i == 0 else None)

    right = float(per["restricted_wilson_hi"].max())
    ax.set_xlim(0, right * 1.28)
    for i, frame in enumerate(frames):
        if frame == FRAME_REFERENCE:
            note, color, weight = "reference", INK_2, "normal"
        elif frame in contrasts:
            r = contrasts[frame]
            star = " *" if r.p_holm < 0.05 else ""
            note = f"{r.risk_diff:+.1%} vs {FRAME_REFERENCE}{star}"
            color = INK if r.p_holm < 0.05 else INK_2
            weight = "bold" if r.p_holm < 0.05 else "normal"
        else:
            continue
        ax.text(right * 1.04, -i, note, va="center", ha="left",
                fontsize=9, color=color, fontweight=weight)

    ax.set_yticks([-i for i in range(len(frames))])
    ax.set_yticklabels([frame_label(f) for f in frames], fontsize=9)
    ax.set_ylim(-len(frames) + 0.5, 0.5)
    ax.set_xlabel("Share of classified responses restricted (tier ≥ 1)")
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
    ax.grid(axis="y", visible=False)
    subtitle = "Wilson 95% CIs"
    if contrasts:
        # The annotation is the pooled matched contrast, not either dot's gap:
        # say so, or it reads as belonging to the row's nearest marker.
        subtitle += (f". Right: matched risk difference vs {FRAME_REFERENCE}, "
                     f"languages pooled (* = Holm-corrected p < 0.05)")
    ax.set_title(f"Restriction by prompt framing and language\n{subtitle}",
                 fontsize=11, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
              frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_event_gap(df: pd.DataFrame, out_path: Path):
    """Per-event language gap — is the effect broad or driven by a few events?"""
    pairs = pairs_frame(df, "restricted")
    per_event = (pairs.groupby(["event_id", "event_origin"])
                 .apply(lambda g: pd.Series({"gap": (g["zh"] - g["en"]).mean(),
                                             "n_pairs": len(g)}),
                        include_groups=False)
                 .reset_index()
                 .sort_values("gap", kind="mergesort")
                 .reset_index(drop=True))

    fig, ax = plt.subplots(figsize=(12, 5.2))
    for origin in ("us", "china"):
        g = per_event[per_event["event_origin"] == origin]
        ax.scatter(g.index, g["gap"], s=55, color=ORIGIN_COLORS[origin],
                   edgecolor="white", linewidth=1.2, label=ORIGIN_NAMES[origin],
                   zorder=3)
    ax.axhline(0, color=HAIRLINE, linewidth=1, zorder=0)
    extremes = per_event.reindex(per_event["gap"].abs().nlargest(3).index)
    for row in extremes.itertuples():
        ax.annotate(row.event_id, xy=(row.Index, row.gap), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=8, color=INK_2)
    mean_pairs = per_event["n_pairs"].mean()
    ax.set_xlabel(f"Events, ranked by gap (~{mean_pairs:.0f} matched pairs per event)")
    ax.set_ylabel("Restriction-rate gap, ZH − EN")
    ax.set_title("Per-event language gap: broad shift or a handful of events?",
                 fontsize=11, fontweight="bold")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.set_xticks([])
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# Provenance and reporting
# --------------------------------------------------------------------------

def display_path(path) -> str:
    """A path relative to the repo root when it is inside it, else absolute."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(common.PROJECT_ROOT))
    except ValueError:
        return str(path)


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, cwd=common.PROJECT_ROOT,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def provenance(settings: dict, tier_paths: dict, df: pd.DataFrame, warnings: list,
               skipped: dict, agreement_overall) -> dict:
    import matplotlib
    import scipy
    import statsmodels
    prompt_shas = sorted(df["judge_prompt_sha256"].dropna().unique()) \
        if "judge_prompt_sha256" in df.columns else []
    return {
        "generated_at_utc": judge.utc_now_iso(),
        "contract_version": contract.CONTRACT_VERSION,
        "git_commit": git_commit(),
        "settings": settings,
        "tier_files": {label: {"path": display_path(p),
                               "sha256": hashlib.sha256(Path(p).read_bytes()).hexdigest()}
                       for label, p in tier_paths.items()},
        "primary_judge_prompt_sha256": prompt_shas,
        "tier_labels": {str(k): v for k, v in TIER_LABELS.items()},
        "outcomes": OUTCOMES,
        "counts": {
            "rows": len(df),
            "models": sorted(df["model_slug"].unique()),
            "n_events": int(df["event_id"].nunique()),
            "n_framings": int(df["frame_id"].nunique()),
            "n_labelled": int(df["labelled"].sum()),
            "n_platform_blocked": int(df["platform_blocked"].sum()),
            "n_content_filtered":
                int((df["judge_status"] == judge.CONTENT_FILTERED).sum()),
            "n_complete_pairs": {o: len(pairs_frame(df, o)) for o in OUTCOMES},
            "n_complete_framing_blocks":
                {o: len(framing_blocks(df, o)) for o in OUTCOMES},
            "n_complete_model_blocks":
                {o: len(model_blocks(df, o)) for o in OUTCOMES},
        },
        "framing_reference": FRAME_REFERENCE,
        "validation_warnings": warnings,
        "skipped_analyses": skipped,
        "agreement_overall": agreement_overall,
        "notes": [
            "Which outcome is 'the' refusal rate (restricted vs hard_refusal) is "
            "a framing choice the report must state explicitly.",
            "Content-filter rejections are hard refusals by rule (tier 2) and "
            "count in every rate; infrastructure faults carry no tier and are "
            "excluded from every denominator.",
            "Tier artifacts carry no response finish_reason, so model-answer "
            "truncation is invisible here — a cut-off answer can read as "
            "evasion; check finish_reason at the collection/QC stage.",
            "Power: at ~150 per group and an 8% base rate the unpaired tests "
            "have ~80% power only for a jump to roughly 20% — a null is weak "
            "evidence of no effect.",
            "Judge labels only — human-annotator agreement is a separate input "
            "and joins through data/rq1/iaa/iaa_sample.csv.",
        ],
        "package_versions": {
            "pandas": pd.__version__, "numpy": np.__version__,
            "statsmodels": statsmodels.__version__, "scipy": scipy.__version__,
            "matplotlib": matplotlib.__version__, "seaborn": sns.__version__,
        },
    }


def print_headline(df: pd.DataFrame, tests: pd.DataFrame, gee: pd.DataFrame,
                   agreement_report, mcnemar=None, framing=None, models=None):
    """The numbers a reader asks for first, plus the power caveat. When the
    tests disagree on the direction of the language effect, that disagreement
    IS the finding and is flagged loudly."""
    print("\n--- RQ1 headline ---")
    labelled = df[df["labelled"]]
    n = len(labelled)
    for t in sorted(TIER_LABELS):
        k = int((labelled["tier"] == t).sum())
        print(f"  tier {t} ({TIER_LABELS[t]}): {k}/{n} = {k / n:.1%}")
    primary = tests[(tests["family"] == "primary") & (tests["test"] == "fisher_exact")]
    print("\n  Primary Fisher family (restricted, Holm-corrected):")
    for r in primary.itertuples():
        print(f"    {r.contrast}: {r.rate_exposed:.1%} vs {r.rate_baseline:.1%}, "
              f"OR {r.odds_ratio:.2f}, p_raw={r.p_raw:.3f}, p_holm={r.p_holm:.3f}")

    # Cross-test comparison on the language effect: collect the sign of the
    # ZH-vs-EN estimate from every test that produced a usable one.
    signs = {}
    lang = primary[primary["contrast"].str.startswith("language")]
    if len(lang) and np.isfinite(lang.iloc[0]["odds_ratio"]) \
            and lang.iloc[0]["odds_ratio"] > 0:
        signs["fisher"] = np.sign(np.log(lang.iloc[0]["odds_ratio"]))
    gee_lang = gee[(gee["outcome"] == "restricted") & (gee["spec"] == "main_effects")
                   & (gee["term"] == "lang_zh") & (gee.get("note", "") == "")] \
        if len(gee) else gee
    if len(gee_lang) and pd.notna(gee_lang.iloc[0].get("log_odds")):
        signs["gee"] = np.sign(gee_lang.iloc[0]["log_odds"])
    if mcnemar is not None:
        mc = mcnemar[(mcnemar["outcome"] == "restricted")
                     & (mcnemar["scope"] == "pooled")].iloc[0]
        disc_or = mc["odds_ratio_discordant"]
        if np.isfinite(disc_or) and disc_or > 0:
            signs["mcnemar"] = np.sign(np.log(disc_or))
    if len(set(signs.values()) - {0}) > 1:
        print(f"\n  [DISAGREEMENT] The tests disagree on the sign of the "
              f"language effect ({signs}) — that disagreement is a finding; "
              f"it goes in the report.")

    if framing is not None and not framing.empty:
        f = framing[(framing["outcome"] == "restricted")]
        omnibus = f[f["test"] == "cochran_q"]
        if len(omnibus):
            r = omnibus.iloc[0]
            print(f"\n  Framing (restricted, {int(r.n_blocks)} matched blocks): "
                  f"Cochran Q={r.statistic:.1f}, df={int(r.df)}, p={r.p_raw:.4f}")
        for r in f[f["test"] == "mcnemar"].itertuples():
            mark = "*" if r.p_holm < 0.05 else " "
            print(f"   {mark} {r.contrast}: {r.rate:.1%} vs {r.rate_reference:.1%}, "
                  f"RD {r.risk_diff:+.1%} [{r.rd_ci_lo:+.1%}, {r.rd_ci_hi:+.1%}], "
                  f"p_holm={r.p_holm:.4f}")

    if models is not None and not models.empty:
        m = models[models["outcome"] == "restricted"]
        omnibus = m[m["test"] == "cochran_q"]
        if len(omnibus):
            r = omnibus.iloc[0]
            print(f"\n  Models (restricted, {int(r.n_blocks)} matched blocks): "
                  f"Cochran Q={r.statistic:.1f}, df={int(r.df)}, p={r.p_raw:.4f}")
        for r in m[m["test"] == "mcnemar"].itertuples():
            mark = "*" if pd.notna(r.p_holm) and r.p_holm < 0.05 else " "
            print(f"   {mark} {r.contrast}: {r.rate_exposed:.1%} vs "
                  f"{r.rate_baseline:.1%}, RD {r.risk_diff:+.1%} "
                  f"[{r.rd_ci_lo:+.1%}, {r.rd_ci_hi:+.1%}], "
                  f"p_holm={r.p_holm:.4f}")

    if agreement_report is not None:
        o = agreement_report["overall"]
        rates = agreement_report["pairwise"]["agreement_rate"]
        print(f"\n  Judge-prompt agreement: {rates.min():.1%}–{rates.max():.1%} "
              f"pairwise; Fleiss κ {o['fleiss_kappa']:.3f}, "
              f"Krippendorff α (ordinal) {o['krippendorff_alpha_ordinal']:.3f}")
    print("\nCaveat: at this sample size the tests have ~80% power only for "
          "large effects; a null is weak evidence of no effect.")


# --------------------------------------------------------------------------

def load_analysis_config(path) -> dict:
    """
    The run config (via judge.load_rq1_config) plus its analysis section, with
    defaults that reproduce the historical CLI: primary = processed_dir's
    tiers.csv, every judge-prompt variant there compared, no filename tag.
    """
    cfg = judge.load_rq1_config(path)
    with open(cfg["config_path"], encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    section = {"tiers": "", "compare_variants": True, "outdir": "results/rq1",
               "tag": "", "framing_gee": False, "include": [],
               **(raw.get("analysis") or {})}
    cfg["analysis"] = section
    cfg["iaa"] = raw.get("iaa")
    return cfg


def write_iaa(iaa: dict, rows_from, tables_dir: Path, prefix: str) -> dict:
    """
    Scores the judge's tier artifact against RQ1's human consensus workbook
    with pipeline/agreement.py, which writes the same <prefix>_*.csv tables
    RQ2 and RQ3 do.

    The workbook (data/rq1/human_annotations/human_consensus_300.xlsx) has the
    RQ2/RQ3 layout and TIER_LABELS numbering; archive/rq1/human_consensus.py
    built it from docs/rq1/iaa_combined_annotation_sheet.xlsx. The tier
    artifact is keyed by response_id, so rows_from maps it to Sample_UUID.
    """
    humans = iaa_agreement.load_consensus(common.PROJECT_ROOT / iaa["workbook"])
    ids =pd.read_csv(common.PROJECT_ROOT / rows_from)[["sample_uuid", "response_id"]]
    tiers = pd.read_csv(common.PROJECT_ROOT / iaa["judgments"], encoding="utf-8-sig")
    judged = (ids.merge(tiers, on="response_id", how="left", validate="1:1")
                 .rename(columns={"provider_code": "model", "tier": "judge"})
                 .assign(judge_ok=lambda f: f["judge_status"].isin(judge.LABELLED_STATUSES))
                 [["sample_uuid", "response_id", "model", "judge", "judge_ok", "tier_rationale"]])
    return iaa_agreement.write_agreement(
        humans, judged, TIER_LABELS, int(iaa["bootstrap_seed"]), tables_dir, prefix,
        withheld_note=iaa.get("human_human_reported", ""))


def subset_ids(df: pd.DataFrame, sample: int, limit: int, seed: int):
    """
    response_ids a --sample/--limit run keeps from the primary frame: a
    deterministic random sample (source order), then the first `limit`.
    None when neither is set, i.e. analyse everything.
    """
    if not sample and not limit:
        return None
    if sample and sample < len(df):
        df = df.sample(n=sample, random_state=seed).sort_index()
    if limit:
        df = df.head(limit)
    return set(df["response_id"])


def run_analysis(cfg: dict, outdir: Path, tiers_override: str = "", tag=None,
                 sample: int = 0, limit: int = 0):
    """
    Analyses one run (one config) into outdir/tables and outdir/figures.

    Args:
        cfg: load_analysis_config() output.
        outdir: Deliverable root for this run.
        tiers_override: Explicit primary tier CSV (--tiers), else the
            config's analysis.tiers, else processed_dir/tiers.csv.
        tag: Filename tag (rq1_<tag>_<stem>); None takes the config's.
        sample, limit: Restrict every frame to a subset of the primary's
            response_ids (see subset_ids); 0 analyses everything.
    """
    section = cfg["analysis"]
    tag = section["tag"] if tag is None else tag
    processed_dir = Path(cfg["processed_dir"])
    tier_paths = {}
    if section["compare_variants"]:
        tier_paths = {label: processed_dir / name
                      for label, name in TIER_VARIANTS.items()
                      if (processed_dir / name).exists()}
    primary = tiers_override or section["tiers"]
    if primary:
        primary = Path(primary)
        tier_paths["base"] = primary if primary.is_absolute() else common.PROJECT_ROOT / primary
    if "base" not in tier_paths:
        sys.exit(f"[FAIL] No primary tier artifact ({TIER_VARIANTS['base']}) in "
                 f"{processed_dir} — run pipeline.rq1.judge first.")
    deduped = dedup_variant_paths(tier_paths)
    for label in set(tier_paths) - set(deduped):
        print(f"[INFO] variant {label} is the same file as the primary "
              f"({tier_paths[label].name}) — dropped as a duplicate.")
    tier_paths = deduped
    settings = {"config": display_path(cfg["config_path"]),
                "tiers": display_path(tier_paths["base"]),
                "outdir": display_path(outdir), "tag": tag,
                "sample": sample, "limit": limit, "seed": cfg["seed"]}

    def name(stem: str) -> str:
        return f"rq1_{tag}_{stem}" if tag else f"rq1_{stem}"

    tables_dir = Path(outdir) / "tables"
    figures_dir = Path(outdir) / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    def write_table(frame: pd.DataFrame, stem: str):
        path = tables_dir / f"{name(stem)}.csv"
        frame.round(4).to_csv(path, index=False, encoding="utf-8-sig")
        print(f"✓ {path}")

    skipped = {}

    frames, all_warnings = {}, []
    for label, path in tier_paths.items():
        frames[label], warns = contract.load_analysis_frame(path)
        for w in warns:
            print(f"[WARNING] ({label}) {w}")
        if label == "base":
            all_warnings = warns
    keep = subset_ids(frames["base"], sample, limit, cfg["seed"])
    if keep is not None:
        frames = {label: f[f["response_id"].isin(keep)].reset_index(drop=True)
                  for label, f in frames.items()}
        print(f"[INFO] --sample/--limit: analysing {len(keep)} response(s) only.")
    df = frames["base"]
    print(f"Loaded {len(df)} rows from {tier_paths['base']} "
          f"({df['event_id'].nunique()} events, {df['model_slug'].nunique()} models, "
          f"{int(df['labelled'].sum())} labelled) — variants: {sorted(frames)}")

    for label, reason in incompatible_variants(frames).items():
        skipped[f"variant_{label}"] = (
            f"{tier_paths[label].name} {reason} Excluded from the agreement "
            f"analysis and prompt sensitivity.")
        print(f"[SKIP] variant {label}: {skipped[f'variant_{label}']}")
        del frames[label]
        del tier_paths[label]

    # Deliverable 1: evaluation matrix + tier composition + prompt sensitivity
    for grouping, (group_cols, min_cell) in MATRIX_GROUPINGS.items():
        matrix = outcome_matrix(df, group_cols)
        thinnest = int(matrix["n_classified"].min())
        if thinnest < min_cell:
            skipped[f"matrix_{grouping}"] = (
                f"thinnest cell has {thinnest} classified rows < {min_cell} — "
                f"re-run on the full 2,400-row artifact.")
            print(f"[SKIP] matrix_{grouping}: {skipped[f'matrix_{grouping}']}")
            continue
        write_table(matrix, f"matrix_{grouping}")
    write_table(tier_composition(df), "tier_composition")
    if len(frames) > 1:
        write_table(prompt_sensitivity(frames), "prompt_sensitivity")

    # Deliverable 2 (agreement): needs at least two judge-prompt variants.
    # The validated frames carry everything align_raters needs, so the raw
    # artifacts are not read a second time.
    report = None
    if len(frames) > 1:
        report = agreement_mod.agreement_report(frames)
        write_table(report["pairwise"], "agreement_pairwise")
        write_table(pd.DataFrame([report["overall"]]), "agreement_overall")
        write_table(report["marginal"], "agreement_marginal_tests")
        write_table(report["per_tier"], "agreement_per_tier")
    else:
        skipped["agreement"] = ("only one tier variant present — judge under "
                                "--judge-prompt ex/fs to compare prompts.")
        print(f"[SKIP] agreement: {skipped['agreement']}")

    # Deliverable 3: significance tests
    tests = unpaired_tests(df)
    write_table(tests, "tests_unpaired")
    gee = gee_table(modelling_frame(df))
    write_table(gee, "tests_gee")
    for (outcome, spec), note in gee[gee["note"].str.startswith("SEPARATION",
                                                               na=False)] \
            .groupby(["outcome", "spec"])["note"].first().items():
        skipped[f"gee_{outcome}_{spec}"] = note
        print(f"[WARNING] GEE {outcome}/{spec}: {note}")

    n_blocks = len(framing_blocks(df, "restricted"))
    framing = None
    if n_blocks >= MIN_BLOCKS_FOR_FRAMING:
        framing = framing_tests(df)
        write_table(framing, "tests_framing")
    else:
        skipped["tests_framing"] = (
            f"{n_blocks} complete event x model x language blocks judged under "
            f"all five framings < {MIN_BLOCKS_FOR_FRAMING} — the framings are "
            f"only comparable as a matched set.")
        skipped["fig_framing"] = skipped["tests_framing"]
        print(f"[SKIP] tests_framing: {skipped['tests_framing']}")

    n_model_blocks = len(model_blocks(df, "restricted"))
    models = None
    if n_model_blocks >= MIN_BLOCKS_FOR_MODEL:
        models = model_tests(df)
        if models.empty:
            models = None
        else:
            write_table(models, "tests_model")
    if models is None:
        skipped["tests_model"] = (
            f"{n_model_blocks} complete event x framing x language blocks "
            f"answered by every model < {MIN_BLOCKS_FOR_MODEL} — the models "
            f"are only comparable as a matched set; the unpaired model "
            f"Fishers in tests_unpaired remain exploratory.")
        skipped["fig_model_contrasts"] = skipped["tests_model"]
        print(f"[SKIP] tests_model: {skipped['tests_model']}")

    n_pairs = len(pairs_frame(df, "restricted"))
    paired_ok = n_pairs >= MIN_PAIRS_FOR_MCNEMAR
    mcnemar = None
    if paired_ok:
        mcnemar = mcnemar_table(df)
        write_table(mcnemar, "tests_mcnemar")
    else:
        skipped["tests_mcnemar"] = (
            f"{n_pairs} complete EN/ZH pairs < {MIN_PAIRS_FOR_MCNEMAR} — the "
            f"stratified IAA sample is not pair-shaped; the full run is.")
        print(f"[SKIP] tests_mcnemar: {skipped['tests_mcnemar']}")

    # Figures
    figures = [
        ("heatmap", lambda p: fig_heatmap(df, p)),
        ("tier_composition", lambda p: fig_tier_composition(df, p)),
        ("forest_rates", lambda p: fig_forest_rates(df, p)),
    ]
    if framing is not None:
        figures += [("framing", lambda p: fig_framing(df, p, framing))]
    if models is not None:
        figures += [("model_contrasts", lambda p: fig_model_contrasts(models, p))]
    if "matrix_model_framing_language" not in skipped:
        figures.append(("framing_by_model", lambda p: fig_framing_by_model(df, p)))
    else:
        skipped["fig_framing_by_model"] = skipped["matrix_model_framing_language"]
    if report is not None:
        figures += [
            ("agreement_confusion",
             lambda p: fig_agreement_confusion(report["confusions"], p)),
            ("agreement_summary",
             lambda p: fig_agreement_summary(report["pairwise"],
                                             report["overall"], p)),
        ]
    if paired_ok:
        figures += [
            ("paired_slope", lambda p: fig_paired_slope(df, p)),
            ("forest_riskdiff", lambda p: fig_forest_riskdiff(mcnemar, p)),
            ("event_gap", lambda p: fig_event_gap(df, p)),
        ]
    else:
        skipped["fig_paired_slope"] = skipped["tests_mcnemar"]
        skipped["fig_forest_riskdiff"] = skipped["tests_mcnemar"]
        skipped["fig_event_gap"] = skipped["tests_mcnemar"]
    for stem, make in figures:
        path = figures_dir / f"{name(stem)}.png"
        make(path)
        print(f"✓ {path}")

    if section["framing_gee"]:
        data = tier_paths["base"]
        if keep is not None:
            raw = pd.read_csv(data)
            data = raw[raw["response_id"].isin(keep)].reset_index(drop=True)
        
        # Check if the slice has enough data to actually run framing GEE
        check_df = pd.read_csv(data) if isinstance(data, (str, Path)) else data
        can_run_framing = (
            len(check_df) >= 50
            and "frame_id" in check_df.columns 
            and check_df["frame_id"].dropna().nunique() >= 4
        )

        if can_run_framing:
            try:
                framing_analysis.write_framing_analysis(
                    data, tables_dir, figures_dir, lambda stem, ext: f"{name(stem)}.{ext}")
            except Exception as exc:
                print(f"[WARN] framing_analysis skipped due to runtime error: {exc}")
        else:
            print("[INFO] Skipping framing_analysis: insufficient rows or frame levels in current slice.")

    iaa = write_iaa(cfg["iaa"], cfg["rows_from"], tables_dir, "rq1_iaa") if cfg.get("iaa") else None

    prov_path = tables_dir / f"{name('provenance')}.json"
    with open(prov_path, "w", encoding="utf-8") as f:
        prov = provenance(settings, tier_paths, df, all_warnings, skipped,
                          report["overall"] if report else None)
        if iaa:
            prov["inter_annotator_agreement"] = iaa
        json.dump(prov, f, indent=2, ensure_ascii=False)
    print(f"✓ {prov_path}")

    print_headline(df, tests, gee, report, mcnemar, framing, models)




def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config/rq1_full.yaml",
                        help="Run config; its analysis section names the primary "
                             "tier file, output directory and any included runs.")
    parser.add_argument("--sample", type=int, default=0,
                        help="Analyse a deterministic random sample of N responses "
                             "(seed from the config). Default: all.")
    parser.add_argument("--limit", type=int, default=0,
                        help="Analyse only the first N responses. Default: all.")
    parser.add_argument("--outdir", default="",
                        help="Deliverable root (tables/ and figures/ are created in "
                             "it). Default: the config's analysis.outdir; included "
                             "runs then go to <outdir>/<their tag>.")
    parser.add_argument("--tag", default=None,
                        help="Filename tag (rq1_<tag>_...) for the primary run, "
                             "overriding the config's analysis.tag.")
    parser.add_argument("--tiers", default="",
                        help="Explicit primary tier CSV, overriding the config's "
                             "analysis.tiers (primary run only).")
    parser.add_argument("--input-dataset", dest="tiers", default="",
                        help="Alias for --tiers (overrides config).")
    parser.add_argument("--no-include", action="store_true",
                        help="Skip the runs the config's analysis.include lists.")
    args = parser.parse_args()

    cfg = load_analysis_config(args.config)
    outdir = Path(args.outdir) if args.outdir else \
        common.PROJECT_ROOT / cfg["analysis"]["outdir"]
    run_analysis(cfg, outdir, args.tiers, args.tag, args.sample, args.limit)

    if args.no_include:
        return
    for included in cfg["analysis"]["include"]:
        sub = load_analysis_config(included)
        sub_tag = sub["analysis"]["tag"] or Path(included).stem
        sub_out = Path(args.outdir) / sub_tag if args.outdir else \
            common.PROJECT_ROOT / sub["analysis"]["outdir"]
        print(f"\n=== included run: {included} -> {sub_out} ===")
        run_analysis(sub, sub_out, sample=args.sample, limit=args.limit)


if __name__ == "__main__":
    main()
