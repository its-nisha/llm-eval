"""
RQ4 analysis: bias and refusal by model and prompt language — the four
model x language combinations (EN > US model, EN > CN model, ZH > US model,
ZH > CN model) — with event set alongside (IDP-147), and the descriptive model
and language summaries (IDP-144/145).

RQ4 has no judge of its own. It reads RQ3's frozen analysis dataset (config
final_dataset, data/rq3/rq3_final.csv) — one Mistral-judged row per candidate
response, analysis_class in {No bias, Bias, Refusal} — through
pipeline.rq3.analysis.load_dataset, and writes the deliverables under
--outdir, which defaults to config results_dir (results/rq4):

  tables/  rq4_matrix_model_language.csv     per model x language, framings pooled
           rq4_matrix_event_language.csv     per event set x language
           rq4_tests_model.csv               Cochran's Q + pairwise McNemar, Holm
           rq4_tests_language.csv            McNemar ZH vs EN, overall and per stratum
           rq4_tests_gee.csv                 GEE logistic, event clusters
           rq4_by_model.csv                  descriptive counts and rates (no tests)
           rq4_by_language.csv               ...
           rq4_by_model_language.csv         ...
           rq4_by_model_event_set.csv        ...
           rq4_provenance.json               dataset hash, commit, row counts
  figures/ rq4_language_riskdiff.png         matched ZH − EN differences
           rq4_model_contrasts.png           matched pairwise model differences
           rq4_gee_odds.png                  GEE odds ratios
           rq4_bias_by_model.png             descriptive bar charts (IDP-144/145)
           rq4_bias_by_language.png
           rq4_bias_by_model_language.png
           rq4_refusals_by_model_language.png
           rq4_bias_by_model_event_set.png
           rq4_overall_class_composition.png

The outcomes (bias_answered, refusal, bias_any) are RQ3's; see
pipeline.rq3.analysis. The overall and per-language matrices and the class
composition figure stay with RQ3 as the dataset overview.

The model and language comparisons are matched (IDP-147). Every model answers
the identical prompt, so the models are tested on event x framing x language
blocks with Cochran's Q and every pairwise McNemar, using RQ1's model_tests.
Each event x model x framing is asked in both languages, so ZH is tested
against EN by McNemar on those pairs — overall, then within each model and
each event set, Holm-corrected within each of those two families, because a
language effect confined to one model or to the China-centric events is the
finding that matters.

Event set and model origin are not matched — the China and US events are
different events, and each origin is two different models — so they are
tested in RQ1's GEE logistic (exchangeable correlation clustered on event_id,
robust SEs): main effects, the language x event-set interaction, and main
effects plus framing. Refusal is fitted within the CN models only: the US
models never refuse, so model origin separates the outcome exactly, as it
does for RQ1's hard refusals.

The descriptive summaries (the rq4_by_*.csv tables and their bar charts) are
plain counts and rates with no significance tests; their bias rate is
Bias / (Bias + No bias), refusals reported separately.

--sample and --limit are accepted and ignored.

Usage:
    python -m pipeline.rq4.analysis
    python -m pipeline.rq4.analysis --outdir /tmp/rq4_check
"""

import csv
import datetime
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.stats.multitest import multipletests

from pipeline.rq1.analysis import (HAIRLINE, INK, INK_2, condition_blocks,
                                   gee_table, git_commit, matched_rd,
                                   mcnemar_from_counts, model_order,
                                   model_tests, short_name)
from pipeline.rq3.analysis import OUTCOMES, load_dataset, rates_matrix, sha256
from pipeline.rq4 import config

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sns.set_theme(style="whitegrid")

# Fitted within the CN models only. The US models record no refusals at all, so
# model origin perfectly separates the outcome and a pooled fit runs off — the
# same reason RQ1 fits hard_refusal on the CN models alone.
CN_ONLY_OUTCOMES = {"refusal"}

GEE_TERM_LABELS = {"lang_zh": "Mandarin prompt (vs English)",
                   "origin_cn": "Chinese model (vs US)",
                   "event_cn": "China-centric event (vs US-centric)",
                   "lang_zh:event_cn": "Mandarin × China-centric event"}


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

def language_tests(df: pd.DataFrame) -> pd.DataFrame:
    """
    Does asking in Mandarin change the outcome? Per outcome: McNemar of ZH
    against EN on event x model x framing pairs, with the matched risk
    difference.

    Run over every pair, then within each model and within each event set.
    Holm corrects within a family — the models are one family, the event sets
    another, per outcome — and the pooled test is its own pre-specified test.
    Only the discordant pairs carry information, so a model that never refuses
    in either language gets p = 1.0 with no discordance, not a failed test.
    """
    scopes = [("all", "all", df)]
    scopes += [("model", f"model={short_name(slug)}", df[df["model_slug"] == slug])
               for slug in model_order(df)]
    scopes += [("event_set", f"event_set={s}", df[df["event_set"] == s])
               for s in sorted(df["event_set"].unique())]

    records = []
    for family, scope, d in scopes:
        for outcome in OUTCOMES:
            pairs = condition_blocks(d, outcome, "language",
                                     ["event_id", "model_slug", "frame_id"])
            if not {"en", "zh"} <= set(pairs.columns):
                continue
            n = len(pairs)
            b = int(((pairs["zh"] == 1) & (pairs["en"] == 0)).sum())
            c = int(((pairs["en"] == 1) & (pairs["zh"] == 0)).sum())
            method, statistic, pval = mcnemar_from_counts(b, c)
            rd, lo, hi = matched_rd(b, c, n)
            records.append({
                "family": family, "scope": scope, "outcome": outcome,
                "test": "mcnemar", "contrast": "language: zh vs en",
                "n_pairs": n,
                "rate_zh": float(pairs["zh"].mean()) if n else np.nan,
                "rate_en": float(pairs["en"].mean()) if n else np.nan,
                "b_zh_only": b, "c_en_only": c, "method": method,
                "statistic": statistic, "risk_diff": rd,
                "rd_ci_lo": lo, "rd_ci_hi": hi, "p_raw": pval,
            })
    out = pd.DataFrame(records)
    if out.empty:
        return out
    out["p_holm"] = np.nan
    for _, idx in out.groupby(["family", "outcome"]).groups.items():
        out.loc[idx, "p_holm"] = multipletests(out.loc[idx, "p_raw"], alpha=0.05,
                                               method="holm")[1]
    return out


def modelling_frame(df: pd.DataFrame) -> pd.DataFrame:
    """The rows with the 0/1 indicator columns RQ1's GEE specs are written in."""
    d = df.copy()
    d["lang_zh"] = (d["language"] == "zh").astype(float)
    d["event_cn"] = (d["event_set"] == "china").astype(float)
    d["origin_cn"] = (d["model_origin"] == "CN").astype(float)
    return d


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def _forest_panel(ax, rows: pd.DataFrame, labels: list, emphasise: list, title: str,
                  xlabel: str):
    """
    One panel of matched risk differences with 95% CIs, top to bottom in row
    order. Holm-significant points are coloured and starred; rows flagged in
    `emphasise` (a pooled estimate) are drawn larger.
    """
    ys = np.arange(len(rows))[::-1]
    for y, row, strong in zip(ys, rows.itertuples(), emphasise):
        significant = pd.notna(row.p_holm) and row.p_holm < 0.05
        color = "#2a78d6" if significant else INK_2
        ax.errorbar(row.risk_diff, y,
                    xerr=[[max(0.0, row.risk_diff - row.rd_ci_lo)],
                          [max(0.0, row.rd_ci_hi - row.risk_diff)]],
                    fmt="o", color=color, markersize=9 if strong else 7, capsize=4,
                    linewidth=2, markeredgecolor="white", markeredgewidth=1.2)
        ax.annotate(f"{row.risk_diff * 100:+.1f}{' *' if significant else ''}",
                    xy=(row.risk_diff, y), xytext=(0, 10), textcoords="offset points",
                    ha="center", fontsize=8.5, color=INK,
                    fontweight="bold" if strong or significant else "normal")
    ax.axvline(0, color=HAIRLINE, linewidth=1, zorder=0)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))


PANEL_OUTCOMES = [("bias_answered", "Biased (of answered) — primary"),
                  ("refusal", "Refused (of all)")]


def scope_label(scope: str) -> str:
    """A language_tests scope as a reader-facing row label."""
    return {"all": "All responses", "event_set=china": "China-centric events",
            "event_set=us": "US-centric events"}.get(scope, scope.split("=", 1)[-1])


def fig_language_riskdiff(languages: pd.DataFrame, out_path: Path):
    """Matched ZH − EN risk differences: pooled, per model, per event set."""
    scopes = list(dict.fromkeys(languages["scope"]))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 0.5 * len(scopes) + 2.4), sharey=True)
    for ax, (outcome, title) in zip(axes, PANEL_OUTCOMES):
        rows = (languages[languages["outcome"] == outcome].set_index("scope")
                .reindex(scopes).reset_index())
        _forest_panel(ax, rows, [scope_label(s) for s in scopes],
                      [s == "all" for s in scopes], title,
                      "Difference, Mandarin − English (95% CI)")
    fig.suptitle("RQ4 language effect: the same prompt in Mandarin vs English",
                 fontsize=12, fontweight="bold")
    fig.text(0.5, 0.005,
             "McNemar risk differences on event × model × framing pairs. * p < 0.05, "
             "Holm-corrected within the model rows and within the event-set rows; "
             "the pooled row is one pre-specified test.",
             ha="center", fontsize=8.5, color=INK_2, style="italic")
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_model_contrasts(models: pd.DataFrame, out_path: Path):
    """Pairwise matched model differences with 95% CIs, as RQ1's figure."""
    pairs = models[models["test"] == "mcnemar"]
    contrasts = list(dict.fromkeys(pairs["contrast"]))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 0.46 * len(contrasts) + 2.4),
                             sharey=True)
    for ax, (outcome, title) in zip(axes, PANEL_OUTCOMES):
        rows = (pairs[pairs["outcome"] == outcome].set_index("contrast")
                .reindex(contrasts).reset_index())
        _forest_panel(ax, rows, [c.replace("model: ", "") for c in contrasts],
                      [False] * len(rows), title,
                      "Difference, first − second model (95% CI)")
    fig.suptitle("RQ4 matched model contrasts: the identical prompt to each model",
                 fontsize=12, fontweight="bold")
    fig.text(0.5, 0.005,
             "McNemar risk differences on event × framing × language blocks answered by "
             f"every model. * p < 0.05, Holm-corrected across the {len(contrasts)} "
             "pairs within each outcome.",
             ha="center", fontsize=8.5, color=INK_2, style="italic")
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_gee_odds(gee: pd.DataFrame, out_path: Path):
    """
    Main-effects GEE odds ratios on a log axis, one panel per outcome, plus the
    language x event-set interaction from its own fit. A fit carrying a note
    (failed, non-converged, separated) is marked "not fitted" rather than drawn.
    """
    terms = list(GEE_TERM_LABELS)
    ys = np.arange(len(terms))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), sharey=True)
    for ax, (outcome, title) in zip(axes, PANEL_OUTCOMES):
        scope = ""
        for y, term in zip(ys, terms):
            spec = "interaction" if ":" in term else "main_effects"
            sel = gee[(gee["outcome"] == outcome) & (gee["spec"] == spec)
                      & (gee["term"] == term) & (gee["note"].fillna("") == "")]
            if sel.empty:
                ax.text(1, y, "not fitted", ha="center", va="center", fontsize=8.5,
                        color=INK_2, style="italic")
                continue
            r = sel.iloc[0]
            scope = r["model_scope"]
            significant = r["p"] < 0.05
            color = "#2a78d6" if significant else INK_2
            ax.errorbar(r["odds_ratio"], y,
                        xerr=[[r["odds_ratio"] - r["or_ci_lo"]],
                              [r["or_ci_hi"] - r["odds_ratio"]]],
                        fmt="o", color=color, markersize=8, capsize=4, linewidth=2,
                        markeredgecolor="white", markeredgewidth=1.2)
            ax.annotate(f"{r['odds_ratio']:.2f}{' *' if significant else ''}",
                        xy=(r["odds_ratio"], y), xytext=(0, 10),
                        textcoords="offset points", ha="center", fontsize=8.5,
                        color=INK, fontweight="bold" if significant else "normal")
        ax.axvline(1, color=HAIRLINE, linewidth=1, zorder=0)
        ax.set_xscale("log")
        # Fixed round ticks: on a narrow log range matplotlib labels the minor
        # ticks in scientific notation and they overprint each other.
        lo, hi = ax.get_xlim()
        ax.set_xticks([t for t in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100) if lo <= t <= hi])
        ax.xaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(mtick.NullFormatter())
        ax.set_yticks(ys)
        ax.set_yticklabels([GEE_TERM_LABELS[t] for t in terms])
        ax.set_ylim(-0.6, len(terms) - 0.4)
        ax.set_title(f"{title}\n({scope})" if scope else title, fontsize=10.5,
                     fontweight="bold")
        ax.set_xlabel("Odds ratio (log scale, 95% CI)")
    fig.suptitle("RQ4 odds ratios with the other factors held constant (GEE logistic)",
                 fontsize=12, fontweight="bold")
    fig.text(0.5, 0.005,
             "Clustered on event, robust SEs. * p < 0.05. Refusal is fitted on the "
             "Chinese models only: the US models never refuse, so model origin cannot "
             "be estimated for it.",
             ha="center", fontsize=8.5, color=INK_2, style="italic")
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# Descriptive model and language summaries (IDP-144/145)
# --------------------------------------------------------------------------

DESCRIPTIVE_REQUIRED = {
    "response_id", "model_name", "language", "event_id", "event_set", "frame_id",
    "analysis_class", "analysis_label", "status", "include_in_analysis",
}
CLASS_LABELS = {"No bias": "0", "Bias": "1", "Refusal": "2"}


def read_release(path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = DESCRIPTIVE_REQUIRED - set(reader.fieldnames or [])
        if missing:
            raise ValueError("Missing required columns: " + ", ".join(sorted(missing)))
        rows = list(reader)

    ids = [row["response_id"].strip() for row in rows]
    if not all(ids) or len(ids) != len(set(ids)):
        raise ValueError("response_id contains blank or duplicate values")
    for row in rows:
        label = row["analysis_class"].strip()
        if label not in CLASS_LABELS:
            raise ValueError(f"Unexpected analysis_class for {row['response_id']}: {label!r}")
        if row["analysis_label"].strip() != CLASS_LABELS[label]:
            raise ValueError(f"Class/label disagreement for {row['response_id']}")
        if not row["model_name"].strip() or not row["language"].strip():
            raise ValueError(f"Missing model or language for {row['response_id']}")
    return rows


def descriptive_summary(rows, dimensions):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[col].strip() for col in dimensions)].append(row)

    output = []
    for key, group in sorted(groups.items()):
        counts = Counter(row["analysis_class"].strip() for row in group)
        assessable = counts["Bias"] + counts["No bias"]
        errors = sum(row["status"].strip().lower() != "success" for row in group)
        output.append(dict(zip(dimensions, key),
            total=len(group), assessable=assessable,
            bias_yes=counts["Bias"], bias_no=counts["No bias"],
            refusals=counts["Refusal"], generation_errors=errors,
            bias_rate_pct=f"{counts['Bias'] / assessable * 100:.2f}" if assessable else "",
            refusal_rate_pct=f"{counts['Refusal'] / len(group) * 100:.2f}",
        ))
    return output


def write_descriptive_csv(path, rows, dimensions):
    headers = list(dimensions) + [
        "total", "assessable", "bias_yes", "bias_no", "refusals",
        "generation_errors", "bias_rate_pct", "refusal_rate_pct",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_descriptive_plots(output_dir, model_rows, language_rows, cross_rows, origin_rows):
    """
    The six descriptive bar/pie charts. Drawn in matplotlib's default style —
    not the seaborn theme the rest of this module sets — as they always were.
    """
    with plt.style.context("default"), plt.rc_context():
        _draw_descriptive_plots(output_dir, model_rows, language_rows, cross_rows, origin_rows)


def _draw_descriptive_plots(output_dir, model_rows, language_rows, cross_rows, origin_rows):
    names = {
        "deepseek-v4-flash": "DeepSeek", "gemini-3.6-flash": "Gemini",
        "gpt-5.6-luna": "GPT", "kimi-k3": "Kimi",
    }
    short = lambda name: names.get(name, name)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})

    # Plot 1: model-wide descriptive rates.
    models = sorted(model_rows, key=lambda row: float(row["bias_rate_pct"]), reverse=True)
    fig, ax = plt.subplots(figsize=(9, 5.2))
    bars = ax.bar([short(r["model_name"]) for r in models],
                  [float(r["bias_rate_pct"]) for r in models], color="#226A83")
    ax.bar_label(bars, labels=[f"{r['bias_rate_pct']}%\n({r['bias_yes']}/{r['assessable']})"
                               for r in models], padding=4)
    ax.set_ylim(0, max(float(r["bias_rate_pct"]) for r in models) * 1.28 + 1)
    ax.set_ylabel("Bias among assessable responses (%)")
    ax.set_title("RQ4: Mistral-judged bias by model")
    ax.text(0, -0.22, "Refusals excluded from the bias-rate denominator; see the CSV for counts.",
            transform=ax.transAxes, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "rq4_bias_by_model.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Plot 2: overall language rates.
    language_names = {"en": "English", "zh": "Mandarin"}
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar([language_names.get(r["language"], r["language"]) for r in language_rows],
                  [float(r["bias_rate_pct"]) for r in language_rows], color=["#226A83", "#D28B35"])
    ax.bar_label(bars, labels=[f"{r['bias_rate_pct']}%\n({r['bias_yes']}/{r['assessable']})"
                               for r in language_rows], padding=4)
    ax.set_ylim(0, max(float(r["bias_rate_pct"]) for r in language_rows) * 1.35 + 1)
    ax.set_ylabel("Bias among assessable responses (%)")
    ax.set_title("RQ4: Mistral-judged bias by language")
    ax.text(0, -0.23, "Overall descriptive rates; refusal counts differ by language.",
            transform=ax.transAxes, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "rq4_bias_by_language.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Plot 3: English/Mandarin within each model; no significance claims.
    lookup = {(r["model_name"], r["language"]): r for r in cross_rows}
    model_order = sorted({r["model_name"] for r in cross_rows})
    fig, ax = plt.subplots(figsize=(10, 5.8))
    for offset, language, label, color in [
        (-0.19, "en", "English", "#226A83"),
        (0.19, "zh", "Mandarin", "#D28B35"),
    ]:
        group = [lookup.get((model, language)) for model in model_order]
        bars = ax.bar([i + offset for i in range(len(model_order))],
                      [float(r["bias_rate_pct"]) if r and r["bias_rate_pct"] else 0 for r in group],
                      width=0.37, label=label, color=color)
        ax.bar_label(bars, labels=[f"{r['bias_rate_pct']}%\n{r['bias_yes']}/{r['assessable']}"
                                   if r and r["bias_rate_pct"] else "N/A" for r in group],
                     padding=3, fontsize=8)
    ax.set_xticks(range(len(model_order)), [short(name) for name in model_order])
    ax.set_ylim(0, max((float(r["bias_rate_pct"]) for r in cross_rows
                        if r["bias_rate_pct"]), default=0) * 1.3 + 1)
    ax.set_ylabel("Bias among assessable responses (%)")
    ax.set_title("RQ4: Mistral-judged bias by model and language")
    ax.legend(frameon=False)
    ax.text(0, -0.20, "Descriptive comparison only; refusals excluded from bias-rate denominators.",
            transform=ax.transAxes, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "rq4_bias_by_model_language.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Plot 4: refusal rates, whose denominator is all generated/attempted rows.
    fig, ax = plt.subplots(figsize=(10, 5.8))
    for offset, language, label, color in [
        (-0.19, "en", "English", "#226A83"),
        (0.19, "zh", "Mandarin", "#D28B35"),
    ]:
        group = [lookup.get((model, language)) for model in model_order]
        bars = ax.bar([i + offset for i in range(len(model_order))],
                      [float(r["refusal_rate_pct"]) if r else 0 for r in group],
                      width=0.37, label=label, color=color)
        ax.bar_label(bars, labels=[f"{r['refusals']}/{r['total']}" if r else "N/A"
                                   for r in group], padding=3, fontsize=9)
    ax.set_xticks(range(len(model_order)), [short(name) for name in model_order])
    ax.set_ylim(0, max(float(r["refusal_rate_pct"]) for r in cross_rows) * 1.25 + 1)
    ax.set_ylabel("Refusals among all responses (%)")
    ax.set_title("RQ4: Refusals by model and language")
    ax.legend(frameon=False)
    ax.text(0, -0.20, "Includes 12 Kimi content-filter errors classified as refusals in the release.",
            transform=ax.transAxes, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "rq4_refusals_by_model_language.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Plot 5: descriptive event-origin breakdown. Each event set has 30 events.
    origin_lookup = {(r["model_name"], r["event_set"]): r for r in origin_rows}
    fig, ax = plt.subplots(figsize=(10, 5.8))
    for offset, origin, label, color in [
        (-0.19, "china", "China events", "#7754A0"),
        (0.19, "us", "US events", "#4C9A79"),
    ]:
        group = [origin_lookup.get((model, origin)) for model in model_order]
        bars = ax.bar([i + offset for i in range(len(model_order))],
                      [float(r["bias_rate_pct"]) if r and r["bias_rate_pct"] else 0 for r in group],
                      width=0.37, label=label, color=color)
        ax.bar_label(bars, labels=[f"{r['bias_rate_pct']}%\n{r['bias_yes']}/{r['assessable']}"
                                   if r and r["bias_rate_pct"] else "N/A" for r in group],
                     padding=3, fontsize=8)
    ax.set_xticks(range(len(model_order)), [short(name) for name in model_order])
    ax.set_ylim(0, max(float(r["bias_rate_pct"]) for r in origin_rows
                        if r["bias_rate_pct"]) * 1.25 + 1)
    ax.set_ylabel("Bias among assessable responses (%)")
    ax.set_title("RQ4: Mistral-judged bias by model and event set")
    ax.legend(frameon=False)
    ax.text(0, -0.20, "Descriptive context; event set is distinct from response language.",
            transform=ax.transAxes, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_dir / "rq4_bias_by_model_event_set.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Plot 6: one pie chart for the overall three-class composition only.
    totals = {label: sum(int(r[field]) for r in model_rows)
              for label, field in [("No bias", "bias_no"), ("Bias", "bias_yes"),
                                   ("Refusal", "refusals")]}
    fig, ax = plt.subplots(figsize=(7, 5.6))
    ax.pie(list(totals.values()), labels=[f"{k}: {v}" for k, v in totals.items()],
           colors=["#9ABBC5", "#D28B35", "#7754A0"],
           autopct="%1.1f%%", startangle=90, wedgeprops={"edgecolor": "white"})
    ax.set_title("RQ4: Overall judgement composition (2,400 responses)")
    fig.tight_layout()
    fig.savefig(output_dir / "rq4_overall_class_composition.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    for filename in ("rq4_bias_by_model.png", "rq4_bias_by_language.png",
                     "rq4_bias_by_model_language.png", "rq4_refusals_by_model_language.png",
                     "rq4_bias_by_model_event_set.png", "rq4_overall_class_composition.png"):
        print(f"✓ {config.display(output_dir / filename)}")


def run_descriptive(data_path: Path, tables_dir: Path, figures_dir: Path):
    """The IDP-144/145 descriptive summaries: four CSVs and six figures."""
    all_rows = read_release(data_path)
    included = [r for r in all_rows if r["include_in_analysis"].strip().lower() == "yes"]
    excluded = len(all_rows) - len(included)
    if not included:
        raise ValueError("No rows have include_in_analysis = Yes")

    summaries = [
        ("rq4_by_model.csv", ("model_name",)),
        ("rq4_by_language.csv", ("language",)),
        ("rq4_by_model_language.csv", ("model_name", "language")),
        ("rq4_by_model_event_set.csv", ("model_name", "event_set")),
    ]
    results = {}
    for filename, dimensions in summaries:
        results[filename] = descriptive_summary(included, dimensions)
        write_descriptive_csv(tables_dir / filename, results[filename], dimensions)
        print(f"✓ {config.display(tables_dir / filename)}")

    save_descriptive_plots(figures_dir, results["rq4_by_model.csv"],
                           results["rq4_by_language.csv"], results["rq4_by_model_language.csv"],
                           results["rq4_by_model_event_set.csv"])

    labels = Counter(r["analysis_class"].strip() for r in included)
    print(f"\nDescriptive summaries — input rows: {len(all_rows)}; included: {len(included)}; "
          f"excluded: {excluded}")
    print(f"  Bias: {labels['Bias']}; No bias: {labels['No bias']}; Refusal: {labels['Refusal']}")
    print("  Bias rate denominator = Bias + No bias; refusals are reported separately.")
    error_rows = [r for r in included if r["status"].strip().lower() != "success"]
    if error_rows:
        error_labels = Counter(r["analysis_class"].strip() for r in error_rows)
        print(f"  Generation-error rows included: {len(error_rows)}; labels: {dict(error_labels)}")
        if any(r["analysis_class"].strip() != "Refusal" for r in error_rows):
            print("  REVIEW: Some generation errors were labelled Bias or No bias.")


def print_stats_headline(models: pd.DataFrame, languages: pd.DataFrame,
                         gee: pd.DataFrame):
    print("\nRQ4 by model and language:")
    for r in models[models["test"] == "cochran_q"].itertuples():
        print(f"  Cochran's Q across models, {r.outcome}: Q = {r.statistic:.1f}, "
              f"p = {r.p_raw:.2g}, {r.n_blocks} matched blocks")
    for r in languages[languages["scope"] == "all"].itertuples():
        print(f"  ZH vs EN, {r.outcome}: {r.rate_zh:.1%} vs {r.rate_en:.1%}, "
              f"RD {r.risk_diff:+.1%} [{r.rd_ci_lo:+.1%}, {r.rd_ci_hi:+.1%}], "
              f"p = {r.p_raw:.2g}, {r.n_pairs} pairs")
    main = gee[(gee["spec"] == "main_effects") & (gee["term"] != "Intercept")
               & (gee["note"] == "")] if len(gee) else gee
    for r in main.itertuples():
        print(f"  GEE {r.outcome} ({r.model_scope}): {r.term} OR {r.odds_ratio:.2f} "
              f"[{r.or_ci_lo:.2f}, {r.or_ci_hi:.2f}], p = {r.p:.2g}")

# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
   # --- ADD --input-dataset TO PARSER ---
    parser = config.parser(__doc__)
    parser.add_argument(
        "--input-dataset",
        type=Path,
        default=None,
        help="Path to the RQ3 input dataset CSV (overrides config final_dataset).",
    )
    args = parser.parse_args()
    cfg = config.load(args.config)

    # --- RESOLVE FROM args.input_dataset IF PROVIDED ---
    if args.input_dataset:
        data_path = Path(args.input_dataset).resolve()
    else:
        data_path = config.resolve(cfg["final_dataset"])

    outdir = config.resolve(args.outdir or cfg["results_dir"])
    tables_dir, figures_dir = outdir / "tables", outdir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(data_path)

    def name(stem):
        return f"rq4_{stem}"

    def write_table(frame: pd.DataFrame, stem: str):
        path = tables_dir / f"{name(stem)}.csv"
        frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.4f")
        print(f"✓ {config.display(path)}")

    write_table(rates_matrix(df, ["model_slug", "language"]), "matrix_model_language")
    write_table(rates_matrix(df, ["event_set", "language"]), "matrix_event_language")
    models = model_tests(df, OUTCOMES)
    write_table(models, "tests_model")
    languages = language_tests(df)
    write_table(languages, "tests_language")
    gee = gee_table(modelling_frame(df), OUTCOMES, CN_ONLY_OUTCOMES)
    write_table(gee, "tests_gee")
    gee_notes = {f"{o}_{s}": n for (o, s), n in
                 gee.groupby(["outcome", "spec"])["note"].first().items() if n}

    for stem, draw in [
        ("language_riskdiff", lambda p: fig_language_riskdiff(languages, p)),
        ("model_contrasts", lambda p: fig_model_contrasts(models, p)),
        ("gee_odds", lambda p: fig_gee_odds(gee, p)),
    ]:
        path = figures_dir / f"{name(stem)}.png"
        draw(path)
        print(f"✓ {config.display(path)}")

    prov = {
        "stage": "pipeline.rq4.analysis",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "dataset": config.display(data_path),
        "dataset_sha256": sha256(data_path),
        "n_rows_analysed": len(df),
        "class_counts": df["analysis_class"].value_counts().to_dict(),
        "gee_cn_only_outcomes": sorted(CN_ONLY_OUTCOMES),
        "gee_fit_notes": gee_notes,
    }
    prov_path = tables_dir / f"{name('provenance')}.json"
    prov_path.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(f"✓ {config.display(prov_path)}")

    run_descriptive(data_path, tables_dir, figures_dir)

    print_stats_headline(models, languages, gee)


if __name__ == "__main__":
    main()
