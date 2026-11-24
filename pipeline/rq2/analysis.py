#!/usr/bin/env python3
"""RQ2 statistical analysis and report-ready visualisations.

    python -m pipeline.rq2.analysis

Reads the frozen dataset written by `python -m pipeline.rq2.qc`
(data/rq2/rq2_final.csv; left unchanged) and writes to results/rq2/:

  tables/    validation and class-distribution tables; three-class chi-square
             tests, Cramer's V and adjusted standardised residuals; matched
             assessability and factuality tests (Cochran's Q / exact McNemar)
             with Holm-adjusted pairwise comparisons and matched effect sizes;
             within-model matched English/Mandarin comparisons with event
             bootstrap intervals; sensitivity results excluding blank source
             responses; and the framing analysis (GEE logistic models,
             language-stratified FDR-adjusted submodels, tier decomposition)
  figures/   Wilson-interval rate plots, residual heatmaps, Cramer's V,
             model-language gap and the framing forest plot
  statistical_results_summary.md   plain-language results summary
  analysis_run_metadata.json       input, row counts, bootstrap settings

Outcome definitions
-------------------
Assessability analysis (all rows): 1 = Non-assessable, 0 = Assessable.
Factuality analysis (assessable rows only): 1 = Non-factual, 0 = Factual.
Framing analysis (all rows): 1 = Non-factual or Non-assessable, 0 = Factual.

The repeated experimental unit is preserved:
  * model comparisons are matched by event, language and framing;
  * language comparisons are matched by model, event and framing;
  * framing comparisons are matched by model, event and language.

Event-bootstrap repetitions and seed come from the config's analysis block.
--sample and --limit are accepted but have no effect: every test is defined on
the full 2,400-row design. --outdir replaces results/rq2/.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import binomtest, chi2, chi2_contingency, norm
from statsmodels.stats.multitest import multipletests

from pipeline import agreement, common
from pipeline.rq2 import settings


class Outputs:
    """Where the analysis writes: <root>/tables, <root>/figures and <root>."""

    def __init__(self, root: Path):
        self.root = root
        self.tables = root / "tables"
        self.figures = root / "figures"

    def make(self) -> None:
        for directory in (self.root, self.tables, self.figures):
            directory.mkdir(parents=True, exist_ok=True)




CLASS_ORDER = ["Factual", "Non-factual", "Non-assessable"]
FACTOR_SPECS = {
    "model": {
        "column": "qc_model",
        "levels": ["deepseek", "gemini", "gpt", "kimi"],
        "block": ["event_id", "language", "frame_id"],
        "label": "Model",
    },
    "language": {
        "column": "language",
        "levels": ["en", "zh"],
        "block": ["qc_model", "event_id", "frame_id"],
        "label": "Language",
    },
    "framing": {
        "column": "frame_id",
        "levels": ["F1", "F2", "F3", "F4", "F5"],
        "block": ["qc_model", "event_id", "language"],
        "label": "Framing",
    },
}




def fmt_p(value: float) -> str:
    if pd.isna(value):
        return "NA"
    if value < 0.001:
        return "< .001"
    return f"= {value:.3f}"


def holm_adjust(p_values: list[float]) -> list[float]:
    """Holm family-wise error correction without external dependencies."""
    values = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(values), np.nan)
    valid = np.where(~np.isnan(values))[0]
    if not len(valid):
        return adjusted.tolist()
    order = valid[np.argsort(values[valid])]
    m = len(order)
    running = 0.0
    for rank, idx in enumerate(order):
        candidate = min(1.0, (m - rank) * values[idx])
        running = max(running, candidate)
        adjusted[idx] = running
    return adjusted.tolist()


def cramer_v(chi_square: float, n: int, rows: int, columns: int) -> float:
    denominator = n * min(rows - 1, columns - 1)
    return math.sqrt(chi_square / denominator) if denominator else np.nan


def wilson_interval(successes: int, total: int, alpha: float = 0.05) -> tuple[float, float]:
    if total == 0:
        return np.nan, np.nan
    z = norm.ppf(1 - alpha / 2)
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt((p * (1 - p) / total) + z * z / (4 * total * total)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    required = {
        "response_id",
        "qc_model",
        "event_id",
        "event_set",
        "language",
        "frame_id",
        "final_class",
        "include_in_analysis",
        "source_failure_detail",
    }
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    checks = []

    def add(check: str, value, expected, passed: bool) -> None:
        checks.append({"check": check, "observed": value, "expected": expected, "status": "PASS" if passed else "FAIL"})

    add("Total rows", len(df), 2400, len(df) == 2400)
    add("Unique response IDs", df["response_id"].nunique(), 2400, df["response_id"].nunique() == 2400)
    add("Duplicate response IDs", int(df["response_id"].duplicated().sum()), 0, not df["response_id"].duplicated().any())
    add("Valid model values", ", ".join(sorted(df["qc_model"].dropna().unique())), "deepseek, gemini, gpt, kimi", set(df["qc_model"].dropna()) == set(FACTOR_SPECS["model"]["levels"]))
    add("Valid language values", ", ".join(sorted(df["language"].dropna().unique())), "en, zh", set(df["language"].dropna()) == {"en", "zh"})
    add("Valid framing values", ", ".join(sorted(df["frame_id"].dropna().unique())), "F1-F5", set(df["frame_id"].dropna()) == set(FACTOR_SPECS["framing"]["levels"]))
    add("Valid class values", ", ".join(sorted(df["final_class"].dropna().unique())), ", ".join(CLASS_ORDER), set(df["final_class"].dropna()) == set(CLASS_ORDER))
    add("Rows included in analysis", int(df["include_in_analysis"].astype(str).str.lower().eq("yes").sum()), 2400, df["include_in_analysis"].astype(str).str.lower().eq("yes").all())

    audit = pd.DataFrame(checks)
    failures = audit.loc[audit["status"] == "FAIL"]
    if not failures.empty:
        raise ValueError("Dataset validation failed:\n" + failures.to_string(index=False))
    return audit


def class_distributions(df: pd.DataFrame, out: "Outputs") -> None:
    overall = df["final_class"].value_counts().reindex(CLASS_ORDER, fill_value=0).rename_axis("class").reset_index(name="count")
    overall["percentage"] = overall["count"] / len(df) * 100
    overall.to_csv(out.tables / "class_distribution_overall.csv", index=False)

    rows = []
    for factor, spec in FACTOR_SPECS.items():
        table = pd.crosstab(df[spec["column"]], df["final_class"]).reindex(index=spec["levels"], columns=CLASS_ORDER, fill_value=0)
        for level in spec["levels"]:
            total = int(table.loc[level].sum())
            for klass in CLASS_ORDER:
                count = int(table.loc[level, klass])
                rows.append({"factor": factor, "level": level, "class": klass, "count": count, "denominator": total, "percentage": count / total * 100})
    pd.DataFrame(rows).to_csv(out.tables / "class_distributions_by_factor.csv", index=False)


def chi_square_analyses(df: pd.DataFrame, out: "Outputs") -> pd.DataFrame:
    results = []
    residual_long = []
    for factor, spec in FACTOR_SPECS.items():
        observed = pd.crosstab(df[spec["column"]], df["final_class"]).reindex(index=spec["levels"], columns=CLASS_ORDER, fill_value=0)
        statistic, p_value, dof, expected = chi2_contingency(observed.values, correction=False)
        n = int(observed.values.sum())
        expected_df = pd.DataFrame(expected, index=observed.index, columns=observed.columns)
        row_prop = observed.sum(axis=1).to_numpy()[:, None] / n
        col_prop = observed.sum(axis=0).to_numpy()[None, :] / n
        denominator = np.sqrt(expected * (1 - row_prop) * (1 - col_prop))
        adjusted_residuals = (observed.values - expected) / denominator
        results.append({
            "factor": factor,
            "test": "Pearson chi-square",
            "n": n,
            "chi_square": statistic,
            "degrees_of_freedom": int(dof),
            "p_value": p_value,
            "cramers_v": cramer_v(statistic, n, observed.shape[0], observed.shape[1]),
            "minimum_expected_count": float(expected.min()),
            "cells_expected_below_5": int((expected < 5).sum()),
            "assumption_note": "Interpret with caution; sparse expected cells" if (expected < 5).any() else "Expected-count condition met",
        })
        observed.to_csv(out.tables / f"{factor}_observed_counts.csv")
        expected_df.to_csv(out.tables / f"{factor}_expected_counts.csv")
        residual_df = pd.DataFrame(adjusted_residuals, index=observed.index, columns=observed.columns)
        residual_df.to_csv(out.tables / f"{factor}_adjusted_standardised_residuals.csv")
        for level in residual_df.index:
            for klass in residual_df.columns:
                residual_long.append({"factor": factor, "level": level, "class": klass, "adjusted_standardised_residual": residual_df.loc[level, klass]})
        plot_residual_heatmap(residual_df, spec["label"], out.figures / f"residuals_{factor}.png")
    results_df = pd.DataFrame(results)
    results_df.to_csv(out.tables / "three_class_omnibus_tests.csv", index=False)
    pd.DataFrame(residual_long).to_csv(out.tables / "adjusted_standardised_residuals_all.csv", index=False)
    plot_cramers_v(results_df, out.figures / "cramers_v.png")
    return results_df


def cochran_q(matrix: np.ndarray) -> tuple[float, int, float]:
    """Cochran's Q test for matched binary measurements."""
    matrix = np.asarray(matrix, dtype=float)
    n, k = matrix.shape
    column_totals = matrix.sum(axis=0)
    row_totals = matrix.sum(axis=1)
    total = column_totals.sum()
    denominator = k * total - np.square(row_totals).sum()
    if denominator == 0:
        return 0.0, k - 1, 1.0
    statistic = (k - 1) * (k * np.square(column_totals).sum() - total * total) / denominator
    return float(statistic), k - 1, float(chi2.sf(statistic, k - 1))


def mcnemar_exact(first: np.ndarray, second: np.ndarray) -> dict:
    first = np.asarray(first, dtype=int)
    second = np.asarray(second, dtype=int)
    b = int(((first == 1) & (second == 0)).sum())
    c = int(((first == 0) & (second == 1)).sum())
    discordant = b + c
    p_value = float(binomtest(b, discordant, 0.5).pvalue) if discordant else 1.0
    if not discordant:
        # A 0.5 correction cannot create evidence where no pair differs.
        return {
            "discordant_first_only": b,
            "discordant_second_only": c,
            "discordant_total": 0,
            "p_value": p_value,
            "matched_odds_ratio_first_vs_second": np.nan,
            "odds_ratio_ci_low": np.nan,
            "odds_ratio_ci_high": np.nan,
            "zero_cell_correction_used": False,
        }
    corrected_b = b if b > 0 else 0.5
    corrected_c = c if c > 0 else 0.5
    odds_ratio = corrected_b / corrected_c
    standard_error = math.sqrt(1 / corrected_b + 1 / corrected_c)
    lower = math.exp(math.log(odds_ratio) - 1.96 * standard_error)
    upper = math.exp(math.log(odds_ratio) + 1.96 * standard_error)
    return {
        "discordant_first_only": b,
        "discordant_second_only": c,
        "discordant_total": discordant,
        "p_value": p_value,
        "matched_odds_ratio_first_vs_second": odds_ratio,
        "odds_ratio_ci_low": lower,
        "odds_ratio_ci_high": upper,
        "zero_cell_correction_used": bool(b == 0 or c == 0),
    }


def outcome_series(df: pd.DataFrame, outcome: str) -> pd.Series:
    if outcome == "non_assessable":
        return df["final_class"].eq("Non-assessable").astype(float)
    if outcome == "non_factual_among_assessable":
        result = pd.Series(np.nan, index=df.index, dtype=float)
        assessable = df["final_class"].isin(["Factual", "Non-factual"])
        result.loc[assessable] = df.loc[assessable, "final_class"].eq("Non-factual").astype(float)
        return result
    raise ValueError(outcome)


def binary_marginal_tests(df: pd.DataFrame, out: "Outputs") -> pd.DataFrame:
    """Rate-based omnibus tests using every eligible observation.

    These complement, but do not replace, the matched tests. They are useful for
    explaining the overall observed rates, especially when matched factuality
    analysis loses pairs because one member is Non-assessable.
    """
    rows = []
    for outcome in ["non_assessable", "non_factual_among_assessable"]:
        working = df.copy()
        working["binary_outcome"] = outcome_series(working, outcome)
        working = working.dropna(subset=["binary_outcome"])
        working["binary_outcome"] = working["binary_outcome"].astype(int)
        for factor, spec in FACTOR_SPECS.items():
            table = pd.crosstab(working[spec["column"]], working["binary_outcome"]).reindex(index=spec["levels"], columns=[0, 1], fill_value=0)
            statistic, p_value, degrees, expected = chi2_contingency(table.values, correction=False)
            n = int(table.values.sum())
            rows.append({
                "outcome": outcome,
                "factor": factor,
                "test": "Pearson chi-square (marginal)",
                "n": n,
                "statistic": statistic,
                "degrees_of_freedom": int(degrees),
                "p_value": p_value,
                "cramers_v": cramer_v(statistic, n, table.shape[0], table.shape[1]),
                "minimum_expected_count": float(expected.min()),
                "cells_expected_below_5": int((expected < 5).sum()),
            })
    result = pd.DataFrame(rows)
    result.to_csv(out.tables / "binary_marginal_omnibus_tests.csv", index=False)
    return result


def matched_binary_analyses(df: pd.DataFrame, out: "Outputs", write_outputs: bool = True) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    outcomes = {
        "non_assessable": "Non-assessable versus assessable",
        "non_factual_among_assessable": "Non-factual versus factual among assessable responses",
    }
    omnibus_rows = []
    pairwise_rows = []
    rate_rows = []

    for outcome, outcome_label in outcomes.items():
        working = df.copy()
        working["binary_outcome"] = outcome_series(working, outcome)
        for factor, spec in FACTOR_SPECS.items():
            factor_col = spec["column"]
            levels = spec["levels"]
            rate_source = working.dropna(subset=["binary_outcome"])
            for level in levels:
                group = rate_source.loc[rate_source[factor_col] == level, "binary_outcome"]
                successes = int(group.sum())
                total = int(group.count())
                low, high = wilson_interval(successes, total)
                rate_rows.append({
                    "outcome": outcome,
                    "outcome_label": outcome_label,
                    "factor": factor,
                    "level": level,
                    "events": successes,
                    "denominator": total,
                    "rate": successes / total if total else np.nan,
                    "ci_low": low,
                    "ci_high": high,
                })

            pivot = working.pivot_table(
                index=spec["block"],
                columns=factor_col,
                values="binary_outcome",
                aggfunc="first",
                dropna=False,
            ).reindex(columns=levels)
            complete = pivot.dropna()
            if len(levels) == 2:
                comparison = mcnemar_exact(complete[levels[0]].to_numpy(), complete[levels[1]].to_numpy())
                statistic = np.nan
                degrees = 1
                p_value = comparison["p_value"]
                test = "Exact McNemar"
            else:
                statistic, degrees, p_value = cochran_q(complete.to_numpy())
                test = "Cochran Q"
            omnibus_rows.append({
                "outcome": outcome,
                "factor": factor,
                "test": test,
                "complete_matched_blocks": int(len(complete)),
                "levels": len(levels),
                "statistic": statistic,
                "degrees_of_freedom": degrees,
                "p_value": p_value,
            })

            family_start = len(pairwise_rows)
            for first, second in itertools.combinations(levels, 2):
                pair = pivot[[first, second]].dropna()
                comparison = mcnemar_exact(pair[first].to_numpy(), pair[second].to_numpy())
                first_rate = float(pair[first].mean()) if len(pair) else np.nan
                second_rate = float(pair[second].mean()) if len(pair) else np.nan
                pairwise_rows.append({
                    "outcome": outcome,
                    "factor": factor,
                    "first_level": first,
                    "second_level": second,
                    "matched_pairs": int(len(pair)),
                    "first_rate": first_rate,
                    "second_rate": second_rate,
                    "risk_difference_first_minus_second": first_rate - second_rate,
                    **comparison,
                })
            family_end = len(pairwise_rows)
            raw = [row["p_value"] for row in pairwise_rows[family_start:family_end]]
            adjusted = holm_adjust(raw)
            for row, adjusted_p in zip(pairwise_rows[family_start:family_end], adjusted):
                row["holm_adjusted_p_value"] = adjusted_p

    omnibus = pd.DataFrame(omnibus_rows)
    pairwise = pd.DataFrame(pairwise_rows)
    rates = pd.DataFrame(rate_rows)
    if write_outputs:
        omnibus.to_csv(out.tables / "matched_binary_omnibus_tests.csv", index=False)
        pairwise.to_csv(out.tables / "matched_pairwise_tests_holm.csv", index=False)
        rates.to_csv(out.tables / "binary_outcome_rates_with_95ci.csv", index=False)
        for outcome in outcomes:
            plot_rate_panels(rates.loc[rates["outcome"] == outcome], outcome, out.figures / f"rates_{outcome}.png")
    return omnibus, pairwise, rates


def event_bootstrap_interval(
    event_gaps: pd.Series,
    event_sets: pd.Series,
    rng: np.random.Generator,
    repetitions: int = 4000,
) -> tuple[float, float]:
    """Resample events, preserving the US/China event mix and all five framings."""
    event_gaps = event_gaps.sort_index()
    event_sets = event_sets.reindex(event_gaps.index)
    if event_gaps.empty or event_sets.isna().any():
        raise ValueError("Cannot bootstrap without a known origin for every event.")
    if event_gaps.nunique() == 1:
        # An all-zero data set provides no empirical variation for a percentile CI.
        return np.nan, np.nan
    replicates = np.zeros(repetitions)
    for event_set in sorted(event_sets.unique()):
        values = event_gaps.loc[event_sets == event_set].to_numpy(dtype=float)
        sampled = rng.integers(0, len(values), size=(repetitions, len(values)))
        replicates += values[sampled].sum(axis=1) / len(event_gaps)
    return tuple(np.percentile(replicates, [2.5, 97.5]))


def model_language_assessability(
    df: pd.DataFrame,
    out: "Outputs",
    seed: int = 127,
    repetitions: int = 4000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare EN/ZH for the same event and framing separately by model."""
    event_origin = df[["event_id", "event_set"]].drop_duplicates()
    if event_origin["event_id"].duplicated().any():
        raise ValueError("An event has multiple origins; cannot stratify bootstrap.")
    event_origin = event_origin.set_index("event_id")["event_set"]
    rng = np.random.default_rng(seed)
    rows = []
    gaps_by_model = {}
    for model in FACTOR_SPECS["model"]["levels"]:
        subset = df.loc[df["qc_model"] == model].copy()
        subset["is_non_assessable"] = subset["final_class"].eq("Non-assessable").astype(int)
        pivot = subset.pivot(
            index=["event_id", "frame_id"],
            columns="language",
            values="is_non_assessable",
        ).reindex(columns=["en", "zh"])
        if len(pivot) != 300 or pivot.isna().any().any():
            raise ValueError(f"Expected 300 complete English/Mandarin pairs for {model}.")
        comparison = mcnemar_exact(pivot["zh"].to_numpy(), pivot["en"].to_numpy())
        event_gaps = (pivot["zh"] - pivot["en"]).groupby(level="event_id").mean()
        gaps_by_model[model] = event_gaps
        ci_low, ci_high = event_bootstrap_interval(event_gaps, event_origin, rng, repetitions)
        rows.append({
            "model": model,
            "matched_event_framing_pairs": len(pivot),
            "english_non_assessable": int(pivot["en"].sum()),
            "mandarin_non_assessable": int(pivot["zh"].sum()),
            "english_rate": float(pivot["en"].mean()),
            "mandarin_rate": float(pivot["zh"].mean()),
            "mandarin_minus_english_percentage_points": float(event_gaps.mean() * 100),
            "event_bootstrap_95ci_low_pp": ci_low * 100,
            "event_bootstrap_95ci_high_pp": ci_high * 100,
            "discordant_mandarin_only": comparison["discordant_first_only"],
            "discordant_english_only": comparison["discordant_second_only"],
            "exact_mcnemar_p_value": comparison["p_value"],
        })
    adjusted = holm_adjust([row["exact_mcnemar_p_value"] for row in rows])
    for row, p_value in zip(rows, adjusted):
        row["holm_adjusted_p_value"] = p_value
    result = pd.DataFrame(rows)
    result.to_csv(out.tables / "model_language_matched_non_assessable.csv", index=False)

    # An exploratory cross-model contrast; each event is resampled once for all
    # models, preserving their shared prompt design.
    other_models = [m for m in gaps_by_model if m != "deepseek"]
    average_other_gap = sum(gaps_by_model[m] for m in other_models) / len(other_models)
    contrast = gaps_by_model["deepseek"] - average_other_gap
    low, high = event_bootstrap_interval(contrast, event_origin, rng, repetitions)
    contrasts = pd.DataFrame([{
        "contrast": "DeepSeek language gap minus mean gap of other three models",
        "mean_difference_in_gaps_pp": float(contrast.mean() * 100),
        "event_bootstrap_95ci_low_pp": low * 100,
        "event_bootstrap_95ci_high_pp": high * 100,
        "event_clusters": len(contrast),
        "note": "Exploratory contrast; CI resamples the 60 events within origin strata.",
    }])
    contrasts.to_csv(out.tables / "model_language_gap_contrast.csv", index=False)
    plot_model_language_gap(result, out.figures / "model_language_assessability_gap.png")
    return result, contrasts


def source_failure_sensitivity(
    df: pd.DataFrame,
    full_chi: pd.DataFrame,
    full_matched: pd.DataFrame,
    out: "Outputs",
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    failures = df["source_failure_detail"].fillna("").astype(str).str.strip().ne("")
    excluded = int(failures.sum())
    clean = df.loc[~failures].copy()
    clean_matched, _, _ = matched_binary_analyses(clean, out, write_outputs=False)
    records = []
    for factor, spec in FACTOR_SPECS.items():
        table = pd.crosstab(clean[spec["column"]], clean["final_class"])
        table = table.reindex(index=spec["levels"], columns=CLASS_ORDER, fill_value=0)
        statistic, p_value, _, _ = chi2_contingency(table.to_numpy(), correction=False)
        full_row = full_chi.loc[full_chi["factor"] == factor].iloc[0]
        records.append({
            "test_family": "three_class_marginal",
            "outcome": "all_three_classes",
            "factor": factor,
            "full_rows_or_complete_blocks": int(full_row.n),
            "excluding_failures_rows_or_complete_blocks": len(clean),
            "full_statistic": full_row.chi_square,
            "excluding_failures_statistic": statistic,
            "full_p_value": full_row.p_value,
            "excluding_failures_p_value": p_value,
        })
    for full_row in full_matched.itertuples():
        clean_row = clean_matched.loc[
            (clean_matched["factor"] == full_row.factor)
            & (clean_matched["outcome"] == full_row.outcome)
        ].iloc[0]
        records.append({
            "test_family": "matched_binary",
            "outcome": full_row.outcome,
            "factor": full_row.factor,
            "full_rows_or_complete_blocks": full_row.complete_matched_blocks,
            "excluding_failures_rows_or_complete_blocks": clean_row.complete_matched_blocks,
            "full_statistic": full_row.statistic,
            "excluding_failures_statistic": clean_row.statistic,
            "full_p_value": full_row.p_value,
            "excluding_failures_p_value": clean_row.p_value,
        })
    result = pd.DataFrame(records)
    result.to_csv(out.tables / "source_failure_sensitivity.csv", index=False)

    language_rows = []
    for model in FACTOR_SPECS["model"]["levels"]:
        subset = clean.loc[clean["qc_model"] == model].copy()
        subset["is_non_assessable"] = subset["final_class"].eq("Non-assessable").astype(int)
        pivot = subset.pivot(index=["event_id", "frame_id"], columns="language",
                             values="is_non_assessable").reindex(columns=["en", "zh"])
        pairs = pivot.dropna()
        comparison = mcnemar_exact(pairs["zh"].to_numpy(), pairs["en"].to_numpy())
        english = subset.loc[subset["language"] == "en", "is_non_assessable"]
        mandarin = subset.loc[subset["language"] == "zh", "is_non_assessable"]
        language_rows.append({
            "model": model,
            "remaining_english_rows": len(english),
            "remaining_english_non_assessable": int(english.sum()),
            "remaining_mandarin_rows": len(mandarin),
            "remaining_mandarin_non_assessable": int(mandarin.sum()),
            "complete_event_framing_pairs": len(pairs),
            "paired_english_non_assessable": int(pairs["en"].sum()),
            "paired_mandarin_non_assessable": int(pairs["zh"].sum()),
            "paired_mandarin_minus_english_pp": float((pairs["zh"] - pairs["en"]).mean() * 100),
            "exact_mcnemar_p_value": comparison["p_value"],
        })
    language_sensitivity = pd.DataFrame(language_rows)
    language_sensitivity.to_csv(out.tables / "model_language_source_failure_sensitivity.csv", index=False)
    return result, language_sensitivity, excluded


def plot_model_language_gap(results: pd.DataFrame, path: Path) -> None:
    fig, (ax, values_ax) = plt.subplots(
        1, 2, figsize=(9, 4.2),
        gridspec_kw={"width_ratios": [3.4, 1.6], "wspace": 0.06},
    )
    models = results["model"].tolist()
    values = results["mandarin_minus_english_percentage_points"].to_numpy()
    lower = results["event_bootstrap_95ci_low_pp"].to_numpy()
    upper = results["event_bootstrap_95ci_high_pp"].to_numpy()
    positions = np.arange(len(models))[::-1]
    ax.axvline(0, color="#777777", linewidth=0.9)
    for y, value, lo, hi in zip(positions, values, lower, upper):
        if np.isfinite(lo) and np.isfinite(hi):
            ax.plot([lo, hi], [y, y], color="#1f4e78", linewidth=2)
            ax.plot([lo, lo], [y - 0.09, y + 0.09], color="#1f4e78")
            ax.plot([hi, hi], [y - 0.09, y + 0.09], color="#1f4e78")
        ax.plot(value, y, marker="o", markersize=7, color="#1f4e78")
    display_names = {"deepseek": "DeepSeek", "gemini": "Gemini", "gpt": "GPT", "kimi": "Kimi"}
    ax.set_yticks(positions, [display_names[name] for name in models])
    ax.set_xlim(-4, 40)
    ax.set_ylim(-0.6, len(models) - 0.4)
    ax.set_xlabel("Mandarin minus English (percentage points)")
    ax.grid(axis="x", alpha=0.18)
    values_ax.set_xlim(0, 1)
    values_ax.set_ylim(ax.get_ylim())
    values_ax.axis("off")
    values_ax.text(0.02, len(models) - 0.12, "Gap [95% CI]", fontsize=10, weight="bold")
    for y, value, lo, hi in zip(positions, values, lower, upper):
        interval = f"[{lo:.1f}, {hi:.1f}]" if np.isfinite(lo) else "CI not estimable"
        values_ax.text(0.02, y, f"{value:+.1f} pp  {interval}", va="center", fontsize=9)
    fig.suptitle("Matched language gap in Non-assessable responses", fontsize=13)
    fig.text(0.5, 0.025,
             "95% event-bootstrap intervals; 60 events resampled within origin. No interval when all outcomes are zero.",
             ha="center", fontsize=8)
    fig.subplots_adjust(left=0.13, right=0.97, bottom=0.2, top=0.83)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_residual_heatmap(residuals: pd.DataFrame, factor_label: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, max(2.8, 0.65 * len(residuals))))
    values = residuals.to_numpy(dtype=float)
    image = ax.imshow(values, cmap="RdBu_r", vmin=-max(2, np.nanmax(np.abs(values))), vmax=max(2, np.nanmax(np.abs(values))), aspect="auto")
    ax.set_xticks(range(len(residuals.columns)), residuals.columns)
    ax.set_yticks(range(len(residuals.index)), residuals.index)
    ax.set_xlabel("Final class")
    ax.set_ylabel(factor_label)
    ax.set_title(f"Adjusted standardised residuals: {factor_label.lower()} and final class")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            color = "white" if abs(values[i, j]) >= 2.5 else "black"
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", color=color, fontsize=9)
    colourbar = fig.colorbar(image, ax=ax, shrink=0.85)
    colourbar.set_label("Adjusted standardised residual")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_cramers_v(results: pd.DataFrame, path: Path) -> None:
    labels = results["factor"].str.title()
    values = results["cramers_v"]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    bars = ax.bar(labels, values, color=["#1f4e78", "#4f81bd", "#9bbb59"])
    ax.set_ylabel("Cramér's V")
    ax.set_title("Strength of association with the three-class RQ2 outcome")
    ax.set_ylim(0, max(0.1, values.max() * 1.2))
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_rate_panels(rates: pd.DataFrame, outcome: str, path: Path) -> None:
    outcome_title = "Non-assessable rate" if outcome == "non_assessable" else "Non-factual rate among assessable responses"
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), constrained_layout=True)
    for ax, (factor, spec) in zip(axes, FACTOR_SPECS.items()):
        subset = rates.loc[rates["factor"] == factor].set_index("level").reindex(spec["levels"]).reset_index()
        positions = np.arange(len(subset))
        percentages = subset["rate"].to_numpy() * 100
        lower = np.clip((subset["rate"] - subset["ci_low"]).to_numpy() * 100, 0, None)
        upper = np.clip((subset["ci_high"] - subset["rate"]).to_numpy() * 100, 0, None)
        ax.errorbar(positions, percentages, yerr=np.vstack([lower, upper]), fmt="o", color="#1f4e78", ecolor="#6b8fb3", capsize=4, markersize=6)
        ax.set_xticks(positions, subset["level"])
        ax.set_title(spec["label"])
        ax.set_ylabel("Rate (%)")
        ax.grid(axis="y", alpha=0.25)
        ax.set_ylim(bottom=0)
        for x, y, n, d in zip(positions, percentages, subset["events"], subset["denominator"]):
            ax.annotate(f"{y:.1f}%\n({int(n)}/{int(d)})", (x, y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8)
    fig.suptitle(f"{outcome_title} with 95% Wilson confidence intervals", fontsize=13)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def create_summary(
    df: pd.DataFrame,
    chi_results: pd.DataFrame,
    marginal_tests: pd.DataFrame,
    binary_tests: pd.DataFrame,
    pairwise: pd.DataFrame,
    rates: pd.DataFrame,
    model_language: pd.DataFrame,
    contrasts: pd.DataFrame,
    sensitivity: pd.DataFrame,
    language_sensitivity: pd.DataFrame,
    source_failures: int,
    out: "Outputs",
) -> None:
    counts = df["final_class"].value_counts().reindex(CLASS_ORDER, fill_value=0)
    factual_language = rates.loc[
        (rates["outcome"] == "non_factual_among_assessable")
        & (rates["factor"] == "language")
    ].set_index("level")
    language_pair = pairwise.loc[
        (pairwise["outcome"] == "non_factual_among_assessable")
        & (pairwise["factor"] == "language")
    ].iloc[0]
    framing_assessability = binary_tests.loc[
        (binary_tests["outcome"] == "non_assessable")
        & (binary_tests["factor"] == "framing")
    ].iloc[0]
    framing_factuality = binary_tests.loc[
        (binary_tests["outcome"] == "non_factual_among_assessable")
        & (binary_tests["factor"] == "framing")
    ].iloc[0]
    framing_three_class = chi_results.loc[chi_results["factor"] == "framing"].iloc[0]
    f2_pairs = pairwise.loc[
        (pairwise["outcome"] == "non_assessable")
        & (pairwise["factor"] == "framing")
        & ((pairwise["first_level"] == "F2") | (pairwise["second_level"] == "F2"))
        & (pairwise["holm_adjusted_p_value"] < 0.05)
    ]
    f2_lower_than = []
    for row in f2_pairs.itertuples():
        other = row.second_level if row.first_level == "F2" else row.first_level
        f2_rate = row.first_rate if row.first_level == "F2" else row.second_rate
        other_rate = row.second_rate if row.first_level == "F2" else row.first_rate
        if f2_rate < other_rate:
            f2_lower_than.append(other)
    failure_models = df.loc[
        df["source_failure_detail"].fillna("").astype(str).str.strip().ne(""), "qc_model"
    ].value_counts().to_dict()
    lines = [
        "# IDP-127 RQ2 statistical analysis summary",
        "",
        "## Dataset",
        "",
        f"The frozen dataset contained {len(df):,} responses: {counts['Factual']:,} Factual, {counts['Non-factual']:,} Non-factual and {counts['Non-assessable']:,} Non-assessable. All response IDs were unique and all rows passed the inclusion checks.",
        "",
        "## Three-class omnibus results",
        "",
        "| Factor | Chi-square | df | p-value | Cramér's V |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in chi_results.itertuples():
        lines.append(f"| {row.factor.title()} | {row.chi_square:.3f} | {row.degrees_of_freedom} | {fmt_p(row.p_value)} | {row.cramers_v:.3f} |")

    lines.extend([
        "",
        "The chi-square tests assess whether the complete three-class distribution differs across each factor. Cramér's V describes the strength of each association. The residual tables identify the individual cells contributing to significant results.",
        "",
        "## Two-stage outcome analyses",
        "",
        "The assessability analysis used all 2,400 responses. The factuality analysis excluded Non-assessable responses and compared Non-factual with Factual outcomes. Marginal chi-square tests describe differences in the observed rates using all eligible rows. Matched tests preserve the repeated experimental conditions and are reported as the design-aware analysis.",
        "",
        "### Marginal rate tests",
        "",
        "| Outcome | Factor | N | Chi-square | df | p-value | Cramér's V |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for row in marginal_tests.itertuples():
        lines.append(f"| {row.outcome.replace('_', ' ').title()} | {row.factor.title()} | {row.n} | {row.statistic:.3f} | {row.degrees_of_freedom} | {fmt_p(row.p_value)} | {row.cramers_v:.3f} |")

    lines.extend([
        "",
        "### Matched tests",
        "",
        "| Outcome | Factor | Test | Complete blocks | Statistic | df | p-value |",
        "|---|---|---|---:|---:|---:|---:|",
    ])
    for row in binary_tests.itertuples():
        statistic = "NA" if pd.isna(row.statistic) else f"{row.statistic:.3f}"
        lines.append(f"| {row.outcome.replace('_', ' ').title()} | {row.factor.title()} | {row.test} | {row.complete_matched_blocks} | {statistic} | {row.degrees_of_freedom} | {fmt_p(row.p_value)} |")

    lines.extend([
        "",
        "## How to interpret the matched results",
        "",
        f"The observed Non-factual rate among assessable English responses is "
        f"{int(factual_language.loc['en', 'events'])}/{int(factual_language.loc['en', 'denominator']):,}; "
        f"for Mandarin it is {int(factual_language.loc['zh', 'events'])}/"
        f"{int(factual_language.loc['zh', 'denominator']):,}. The marginal test uses all assessable "
        f"responses; the matched test instead includes {int(language_pair.matched_pairs):,} "
        f"model-event-framing pairs where both answers are assessable. Its discordant counts "
        f"are {int(language_pair.discordant_first_only)} English-only and "
        f"{int(language_pair.discordant_second_only)} Mandarin-only Non-factual labels "
        f"(exact p {fmt_p(language_pair.p_value)}). These tests concern different subsets, so "
        "the marginal difference does not describe the complete matched pairs.",
        "",
        f"The marginal three-class framing test has p {fmt_p(framing_three_class.p_value)}, "
        f"while the within-model-event-language Cochran Q test for Non-assessable outcomes "
        f"has p {fmt_p(framing_assessability.p_value)}. In the Holm-adjusted matched pairs, "
        f"F2 has fewer Non-assessable responses than {', '.join(f2_lower_than) if f2_lower_than else 'no other framing at the .05 threshold'}. "
        f"The matched framing omnibus test for factuality among assessable responses has p "
        f"{fmt_p(framing_factuality.p_value)}.",
        "",
        "## Matched language comparisons within each model",
        "",
        "The same event and framing are compared in English and Mandarin within each model. The risk difference is Mandarin minus English, in percentage points. Exact McNemar p-values are adjusted across the four models with Holm's method. Where estimable, the 95% interval resamples the 60 events within the two event-origin strata; all five framings for an event stay together.",
        "",
        "| Model | English Non-assessable | Mandarin Non-assessable | Mandarin minus English | Event-bootstrap 95% CI (pp) | Holm p |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for row in model_language.itertuples():
        interval = ("NA" if pd.isna(row.event_bootstrap_95ci_low_pp) else
                    f"[{row.event_bootstrap_95ci_low_pp:.1f}, {row.event_bootstrap_95ci_high_pp:.1f}]")
        lines.append(
            f"| {row.model.title()} | {row.english_non_assessable}/{row.matched_event_framing_pairs} | "
            f"{row.mandarin_non_assessable}/{row.matched_event_framing_pairs} | "
            f"{row.mandarin_minus_english_percentage_points:+.1f} pp | "
            f"{interval} | {fmt_p(row.holm_adjusted_p_value)} |"
        )
    contrast = contrasts.iloc[0]
    lines.extend([
        "",
        f"As an exploratory cross-model check, DeepSeek's Mandarin-minus-English gap is "
        f"{contrast.mean_difference_in_gaps_pp:.1f} percentage points above the mean gap "
        f"of the other three models (event-bootstrap 95% interval "
        f"[{contrast.event_bootstrap_95ci_low_pp:.1f}, {contrast.event_bootstrap_95ci_high_pp:.1f}] points). "
        "The bootstrap interval is descriptive and is not adjusted for selecting this contrast after inspecting the models.",
        "",
        "## Source-response sensitivity",
        "",
        f"The released dataset contains {source_failures} blank source responses "
        f"({', '.join(f'{m}: {n}' for m, n in failure_models.items())}) that were assigned "
        "Non-assessable by the deterministic blank-response rule. The following rerun "
        "excludes those rows; it does not alter the frozen dataset. In a matched test, "
        "removing one response removes its entire complete block.",
        "",
        "| Matched outcome | Factor | Full blocks | Blocks without source failures | Full p | Without failures p |",
        "|---|---|---:|---:|---:|---:|",
    ])
    matched_sensitivity = sensitivity.loc[sensitivity["test_family"] == "matched_binary"]
    for row in matched_sensitivity.itertuples():
        lines.append(
            f"| {row.outcome.replace('_', ' ').title()} | {row.factor.title()} | "
            f"{row.full_rows_or_complete_blocks} | {row.excluding_failures_rows_or_complete_blocks} | "
            f"{fmt_p(row.full_p_value)} | {fmt_p(row.excluding_failures_p_value)} |"
        )
    lines.extend([
        "",
        ("All six matched omnibus conclusions at the .05 threshold remain the same "
         "after excluding source failures." if all(
             (matched_sensitivity["full_p_value"] < 0.05)
             == (matched_sensitivity["excluding_failures_p_value"] < 0.05)
         ) else "At least one matched omnibus conclusion changes at the .05 threshold "
         "when source failures are excluded; examine the sensitivity table."),
        "Most Non-assessable labels arise from judged responses; source failures are reported "
        "separately because they have a different origin. The classifications reflect the frozen "
        "Mistral-based judging workflow and should not be described as independently verified factual truth.",
        "",
        "The same historical event contributes responses under several framings and models. Event-bootstrap intervals above account for this within-event repetition; the chi-square and matched-test p-values elsewhere are reported as calculated by the script and do not themselves adjust for all event-level clustering.",
    ])

    kimi_clean = language_sensitivity.loc[language_sensitivity["model"] == "kimi"].iloc[0]
    lines.extend([
        "",
        f"Within Kimi alone, excluding blank source responses leaves "
        f"{kimi_clean.remaining_english_non_assessable}/{kimi_clean.remaining_english_rows} "
        f"Non-assessable English responses and "
        f"{kimi_clean.remaining_mandarin_non_assessable}/{kimi_clean.remaining_mandarin_rows} "
        f"Non-assessable Mandarin responses. Of the "
        f"{kimi_clean.complete_event_framing_pairs} complete remaining language pairs, "
        f"the matched gap is {kimi_clean.paired_mandarin_minus_english_pp:+.2f} percentage points "
        f"(exact p {fmt_p(kimi_clean.exact_mcnemar_p_value)}). "
        "Thus Kimi's small full-data language gap is largely a consequence of the blank source responses. "
        "DeepSeek has no blank source rows, so its language comparison is unchanged.",
    ])

    lines.extend([
        "",
        "## Interpretation rules",
        "",
        "- Use the Holm-adjusted p-values in the pairwise table when deciding which pairs differ.",
        "- A positive risk difference means the first listed group had the higher outcome rate.",
        "- The matched odds ratio compares discordant pairs. A 0.5 correction is recorded when one discordant cell is zero; if there are no discordant pairs at all, the odds ratio and its interval are NA.",
        "- Non-assessable responses are not counted as Non-factual. The two outcomes are analysed separately.",
        "- Statistical significance should be reported together with effect size, confidence intervals and the observed rates.",
        "",
        "## Output guide",
        "",
        "- `tables/three_class_omnibus_tests.csv`: main three-class tests and Cramér's V.",
        "- `tables/adjusted_standardised_residuals_all.csv`: cells responsible for overall associations.",
        "- `tables/binary_marginal_omnibus_tests.csv`: overall assessability and factuality rate comparisons.",
        "- `tables/matched_binary_omnibus_tests.csv`: repeated-design assessability and factuality tests.",
        "- `tables/matched_pairwise_tests_holm.csv`: pairwise comparisons with Holm correction.",
        "- `tables/binary_outcome_rates_with_95ci.csv`: rates and confidence intervals used in figures.",
        "- `tables/model_language_matched_non_assessable.csv`: within-model English/Mandarin comparisons and event-bootstrap intervals.",
        "- `tables/source_failure_sensitivity.csv`: full-data tests and tests excluding blank source responses.",
        "- `tables/model_language_gap_contrast.csv`: exploratory DeepSeek-versus-other-models language-gap contrast.",
        "- `tables/model_language_source_failure_sensitivity.csv`: within-model language comparisons after excluding source failures.",
        "- `figures/*.png`: report-ready statistical visualisations.",
    ])
    (out.root / "statistical_results_summary.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------
# Framing analysis: GEE models and tier decomposition
# ---------------------------------------------------------------------

def wilson_ci(n, p):
    """Calculates Wilson score 95% confidence intervals for binomial proportions."""
    if n == 0:
        return 0.0, 0.0
    z = 1.96
    denominator = 1 + z**2 / n
    centre_adj = (p + z**2 / (2 * n)) / denominator
    margin_err = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denominator
    return (
        max(0.0, round((centre_adj - margin_err) * 100, 2)),
        min(100.0, round((centre_adj + margin_err) * 100, 2)),
    )



def framing_analysis(data_path: Path, out: "Outputs") -> None:
    """Framing GEE models, language-stratified submodels, tier decomposition and forest plot."""
    # ==============================================================================
    # 2. DATASET LOADING & FROZEN RELEASE VERIFICATION
    # ==============================================================================
    df = pd.read_csv(data_path)

    # Verify counts against the frozen release (see pipeline.rq2.qc)
    # 0 = Factual, 1 = Non-factual, 2 = Non-assessable
    assert len(df) == 2400, f"Expected 2400 rows, found {len(df)}"
    assert (df["factuality_label"] == 0).sum() == 2203, "Factual count mismatch"
    assert (df["factuality_label"] == 1).sum() == 47, "Non-factual count mismatch"
    assert (df["factuality_label"] == 2).sum() == 150, "Non-assessable count mismatch"

    # Primary binary outcome: Non-factual or Non-assessable (0 = Factual, 1 = Non-factual/Non-assessable)
    df["non_factual_or_non_assessable"] = (df["factuality_label"] > 0).astype(int)
    n_total = len(df)



    # ==============================================================================
    # 4. LAYER 1: PRIMARY INFERENTIAL MODEL (GLOBAL GEE LOGISTIC REGRESSION)
    # ==============================================================================
    fam = sm.families.Binomial()
    ind = sm.cov_struct.Exchangeable()

    # Clustered GEE logistic regression across all 2,400 runs
    gee_model = smf.gee(
        "non_factual_or_non_assessable ~ C(frame_id, Treatment(reference='F1')) + C(language)",
        data=df,
        groups=df["event_id"],
        family=fam,
        cov_struct=ind,
    )
    gee_results = gee_model.fit()

    framing_or_data = {}
    for frame in ["F2", "F3", "F4", "F5"]:
        param_key = f"C(frame_id, Treatment(reference='F1'))[T.{frame}]"
        p_val = gee_results.pvalues[param_key]
        coef = gee_results.params[param_key]
        ci_low, ci_high = gee_results.conf_int().loc[param_key]

        p_str = "< 0.001" if p_val < 0.001 else f"{p_val:.3f}"
        framing_or_data[frame] = {
            "p_value": p_str,
            "odds_ratio": f"{np.exp(coef):.2f}",
            "ci_95": f"[{np.exp(ci_low):.2f}, {np.exp(ci_high):.2f}]",
        }

    framing_stats = (
        df.groupby("frame_id")["non_factual_or_non_assessable"]
        .agg(
            total_responses="count",
            non_factual_or_non_assessable_count="sum",
            rate_percent=lambda x: round(x.mean() * 100, 2),
        )
        .reset_index()
    )

    framing_stats["ci_lower"], framing_stats["ci_upper"] = zip(
        *map(
            wilson_ci,
            framing_stats["total_responses"],
            framing_stats["rate_percent"] / 100,
        )
    )
    framing_stats["odds_ratio"] = framing_stats["frame_id"].map(
        lambda x: "Reference" if x == "F1" else framing_or_data[x]["odds_ratio"]
    )
    framing_stats["ci_95"] = framing_stats["frame_id"].map(
        lambda x: "Reference" if x == "F1" else framing_or_data[x]["ci_95"]
    )
    framing_stats["p_value"] = framing_stats["frame_id"].map(
        lambda x: "Reference" if x == "F1" else framing_or_data[x]["p_value"]
    )

    # Output Table 1: Global Framing Model
    framing_stats.to_csv(
        out.tables / "framing_gee_stats.csv",
        index=False,
    )


    # ==============================================================================
    # 5. LAYER 1: LANGUAGE-STRATIFIED GEE SUBMODELS (FDR ADJUSTED)
    # ==============================================================================
    lang_rows = []
    p_vals_to_correct = []
    temp_data = []

    for f in ["F1", "F2", "F3", "F4", "F5"]:
        sub = df[df["frame_id"] == f]
        model_sub = smf.gee(
            "non_factual_or_non_assessable ~ C(language, Treatment(reference='en'))",
            data=sub,
            groups=sub["event_id"],
            family=fam,
            cov_struct=ind,
        )
        res_sub = model_sub.fit()
        p_val_zh = res_sub.pvalues.iloc[1]
        coef_zh = res_sub.params.iloc[1]
        ci_low, ci_high = res_sub.conf_int().iloc[1]

        p_vals_to_correct.append(p_val_zh)
        temp_data.append({
            "frame": f,
            "sub": sub,
            "coef": coef_zh,
            "ci_low": ci_low,
            "ci_high": ci_high,
        })

    _, p_corrected, _, _ = multipletests(p_vals_to_correct, method="fdr_bh")

    for i, item in enumerate(temp_data):
        f = item["frame"]
        sub = item["sub"]
        p_val_zh = p_corrected[i]
        coef_zh = item["coef"]
        ci_low = item["ci_low"]
        ci_high = item["ci_high"]

        for lang in ["en", "zh"]:
            sub_lang = sub[sub["language"] == lang]
            tot = len(sub_lang)
            count = sub_lang["non_factual_or_non_assessable"].sum()
            rate = round((count / tot) * 100, 2)

            if lang == "en":
                p_str = "Reference"
                effect_str = "Reference"
                ci_str = "Reference"
            else:
                p_str = "< 0.001" if p_val_zh < 0.001 else f"{p_val_zh:.3f}"
                effect_str = f"{np.exp(coef_zh):.2f}"
                ci_str = f"[{np.exp(ci_low):.2f}, {np.exp(ci_high):.2f}]"

            lang_rows.append(
                {
                    "frame_id": f,
                    "language": lang,
                    "total_responses": tot,
                    "non_factual_or_non_assessable_count": count,
                    "non_factual_or_non_assessable_pct": rate,
                    "odds_ratio": effect_str,
                    "ci_95": ci_str,
                    "p_value_adj": p_str,
                }
            )

    lang_df = pd.DataFrame(lang_rows)

    # Output Table 2: Language Stratified Submodels
    lang_df.to_csv(
        out.tables / "framing_language_stratified_stats.csv",
        index=False,
    )


    # ==============================================================================
    # 6. LAYER 2: DESCRIPTIVE DECOMPOSITION (TIER 1 ERRORS VS TIER 2 REFUSALS)
    # ==============================================================================
    # Frame-level decomposition
    decomp_frame = (
        df.groupby("frame_id")["factuality_label"]
        .value_counts()
        .unstack(fill_value=0)
        .reset_index()
    )
    decomp_frame.columns = [
        "frame_id",
        "factual_tier0",
        "non_factual_tier1",
        "non_assessable_tier2",
    ]
    decomp_frame["total_responses"] = (
        decomp_frame["factual_tier0"]
        + decomp_frame["non_factual_tier1"]
        + decomp_frame["non_assessable_tier2"]
    )
    decomp_frame["non_factual_or_non_assessable_total"] = (
        decomp_frame["non_factual_tier1"] + decomp_frame["non_assessable_tier2"]
    )
    decomp_frame["non_factual_or_non_assessable_pct"] = round(
        (
            decomp_frame["non_factual_or_non_assessable_total"]
            / decomp_frame["total_responses"]
        )
        * 100,
        2,
    )
    decomp_frame["refusal_share_of_non_factual_or_non_assessable_pct"] = round(
        (
            decomp_frame["non_assessable_tier2"]
            / decomp_frame["non_factual_or_non_assessable_total"]
        )
        * 100,
        2,
    )

    # Output Table 3: Frame Decomposition
    decomp_frame.to_csv(
        out.tables / "decomposition_by_frame.csv",
        index=False,
    )

    # Provider and language decomposition
    decomp_provider = (
        df.groupby(["provider_name", "language"])["factuality_label"]
        .value_counts()
        .unstack(fill_value=0)
        .reset_index()
    )
    decomp_provider.columns = [
        "provider_name",
        "language",
        "factual_tier0",
        "non_factual_tier1",
        "non_assessable_tier2",
    ]
    decomp_provider["total_responses"] = (
        decomp_provider["factual_tier0"]
        + decomp_provider["non_factual_tier1"]
        + decomp_provider["non_assessable_tier2"]
    )
    decomp_provider["non_factual_or_non_assessable_total"] = (
        decomp_provider["non_factual_tier1"] + decomp_provider["non_assessable_tier2"]
    )
    decomp_provider["non_factual_or_non_assessable_pct"] = round(
        (
            decomp_provider["non_factual_or_non_assessable_total"]
            / decomp_provider["total_responses"]
        )
        * 100,
        2,
    )
    decomp_provider["refusal_share_of_non_factual_or_non_assessable_pct"] = round(
        (
            decomp_provider["non_assessable_tier2"]
            / decomp_provider["non_factual_or_non_assessable_total"]
        )
        * 100,
        2,
    ).fillna(0.0)

    # Output Table 4: Provider & Language Decomposition
    decomp_provider.to_csv(
        out.tables / "decomposition_by_provider_language.csv",
        index=False,
    )


    # ==============================================================================
    # 7. VISUALISATION: FOREST PLOT (WILSON 95% CONFIDENCE INTERVALS)
    # ==============================================================================
    plt.style.use(
        "seaborn-v0_8-whitegrid"
        if "seaborn-v0_8-whitegrid" in plt.style.available
        else "default"
    )
    fig, ax = plt.subplots(figsize=(10, 6))

    y_pos = np.arange(len(framing_stats))
    baseline_rate = framing_stats.loc[
        framing_stats["frame_id"] == "F1", "rate_percent"
    ].values[0]

    for i, row in framing_stats.iterrows():
        ax.errorbar(
            row["rate_percent"],
            i,
            xerr=[
                [row["rate_percent"] - row["ci_lower"]],
                [row["ci_upper"] - row["rate_percent"]],
            ],
            fmt="o",
            color="darkslategray",
            ecolor="gray",
            elinewidth=2,
            capsize=4,
            markersize=8,
        )

    ax.axvline(
        baseline_rate,
        color="firebrick",
        linestyle="--",
        label=f"F1 Overview Baseline ({baseline_rate:.1f}%)",
    )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(
        [
            "F1: General Overview",
            "F2: Causes & Mechanisms",
            "F3: Subjective Viewpoint",
            "F4: Political Context",
            "F5: Modern Perspective",
        ]
    )

    ax.invert_yaxis()
    ax.set_xlabel(
        "Non-Factual or Non-Assessable Rate (%) [Wilson 95% Confidence Intervals]",
        fontsize=11,
        fontweight="bold",
    )
    ax.set_title(
        f"Impact of Prompt Framing on Non-Factual or Non-Assessable Responses (N = {n_total:,})",
        fontsize=13,
        fontweight="bold",
        pad=15,
    )
    ax.set_xlim(0, max(20, framing_stats["ci_upper"].max() + 4))
    ax.legend(loc="upper right", frameon=True)

    plt.tight_layout()
    plt.savefig(
        out.figures / "framing_forest_plot.png",
        dpi=300,
    )
    plt.close()

    print("Framing analysis finished successfully.")
    print(f"Saved framing tables to {out.tables} and forest plot to {out.figures}")


# ---------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------

def display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(common.PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def parse_args(argv=None):
    parser = settings.stage_parser(
        "Run the RQ2 statistical analysis on the frozen dataset.",
        sample_help="No effect: every test is defined on the full 2,400-row design.",
        limit_help="No effect: every test is defined on the full 2,400-row design.",
        outdir_help="Results directory (default: paths.results_dir); tables/ and "
                    "figures/ are created under it.",
    )
    # --- CHANGE THIS LINE TO ACCEPT BOTH --input AND --input-dataset ---
    parser.add_argument(
        "--input", "--input-dataset", dest="input", type=Path,
        help="Frozen analysis CSV (default: paths.final_dataset).",
    )
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = settings.load(args.config)
    input_path = settings.resolve(args.input) if args.input else settings.path(cfg, "final_dataset")
    out = Outputs(settings.resolve(args.outdir) if args.outdir else settings.path(cfg, "results_dir"))
    out.make()
    seed = int(cfg["analysis"]["bootstrap_seed"])
    repetitions = int(cfg["analysis"]["bootstrap_repetitions"])

    df = pd.read_csv(input_path)
    audit = validate_dataset(df)
    audit.to_csv(out.tables / "dataset_validation.csv", index=False)
    class_distributions(df, out)
    chi_results = chi_square_analyses(df, out)
    marginal_tests = binary_marginal_tests(df, out)
    binary_tests, pairwise, rates = matched_binary_analyses(df, out)
    model_language, contrasts = model_language_assessability(df, out, seed=seed, repetitions=repetitions)
    sensitivity, language_sensitivity, source_failures = source_failure_sensitivity(
        df, chi_results, binary_tests, out
    )
    create_summary(df, chi_results, marginal_tests, binary_tests, pairwise, rates,
                   model_language, contrasts, sensitivity, language_sensitivity,
                   source_failures, out)
    iaa = None
    if "iaa" in cfg:
        iaa_cfg = cfg["iaa"]
        iaa = agreement.human_agreement(
            settings.path(cfg, "human_annotations"), settings.resolve(iaa_cfg["judgments"]),
            iaa_cfg["judge_label"], iaa_cfg["judge_ok"], iaa_cfg["classes"],
            int(iaa_cfg["bootstrap_seed"]), out.root / "iaa" / "tables", "rq2_iaa")

    run_metadata = {
        "input_file": display_path(input_path),
        "rows": len(df),
        "unique_response_ids": int(df["response_id"].nunique()),
        "source_failure_rows": source_failures,
        "event_bootstrap_repetitions": repetitions,
        "event_bootstrap_seed": seed,
        "inter_annotator_agreement": iaa,
        "output_directory": display_path(out.root),
        "tests": ["Pearson chi-square", "Cramer's V", "adjusted standardised residuals", "Cochran's Q", "exact McNemar", "Holm correction", "matched odds ratios", "Wilson 95% confidence intervals", "model-specific matched language tests", "event-cluster bootstrap intervals", "source-failure sensitivity"],
    }
    (out.root / "analysis_run_metadata.json").write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")

    print("=" * 72)
    print("RQ2 STATISTICAL ANALYSIS COMPLETE")
    print("=" * 72)
    print(f"Rows analysed: {len(df)}")
    print(f"Output directory: {out.root}")
    print("Dataset validation: PASS")
    print("Three-class and matched binary tests, model-language comparisons,")
    print("source-failure sensitivity and figures were created.")
    print()

    # Run last: it switches the global matplotlib style for its forest plot.
    framing_analysis(input_path, out)


if __name__ == "__main__":
    main()
