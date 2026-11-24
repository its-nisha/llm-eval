"""
RQ3 analysis: bias and refusal by prompt framing F1–F5 (IDP-146).

Reads the frozen RQ3 analysis dataset (config final_dataset,
data/rq3/rq3_final.csv) — one Mistral-judged row per candidate response,
analysis_class in {No bias, Bias, Refusal} — and writes the deliverables under
--outdir, which defaults to config results_dir (results/rq3):

  tables/  rq3_matrix_overall.csv            every response: counts, rates, Wilson 95% CIs
           rq3_matrix_language.csv           per prompt language
           rq3_matrix_framing.csv            per framing
           rq3_matrix_framing_language.csv   ... split by prompt language
           rq3_matrix_framing_model.csv      ... split by model
           rq3_tests_framing.csv             Cochran's Q + McNemar vs F1, Holm
           rq3_bias_families_framing.csv     which kinds of bias each framing draws
           rq3_provenance.json               dataset hash, commit, row counts
  figures/ rq3_framing_bias.png
           rq3_framing_refusal.png
           rq3_framing_by_model.png
           rq3_class_composition.png         No bias / Bias / Refusal by model x language

The model and language comparisons (RQ4) read the same dataset and live in
pipeline.rq4.analysis, which imports the loading and rate helpers below.

Three outcomes, because a refusal is not an unbiased answer:

- bias_answered: Bias among the responses that answered (refusals excluded).
  The primary bias outcome. Scored over all rows, a model that refuses more
  would look less biased simply for having said less.
- refusal: Refusal over all responses, including provider content-filter
  rejections, which the dataset already records as Refusal.
- bias_any: Bias over all responses. Reported for completeness and so the
  three classes' shares always reconcile.

The five framings of an event are asked of the same model in the same
language, so the framing tests are matched (Cochran's Q across all five, then
McNemar against F1), the same design as RQ1's framing tests. For
bias_answered a block with any refusal has no defined value at that framing
and drops out of the matched tests whole, so the omnibus and the contrasts
always run on one common set of blocks.

--sample and --limit are accepted and ignored.

Usage:
    python -m pipeline.rq3.analysis
    python -m pipeline.rq3.analysis --outdir /tmp/rq3_check
"""

import datetime
import hashlib
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.stats.multitest import multipletests

from pipeline import agreement
from pipeline.rq3 import config
from pipeline.rq1.analysis import (FRAME_NAMES, FRAME_REFERENCE, HAIRLINE, INK,
                                   INK_2, LANG_COLORS, TIER_COLORS, LANG_LABELS, ci_err,
                                   cochran_q_from_blocks, condition_blocks,
                                   frame_label, git_commit,
                                   matched_rd, mcnemar_from_counts,
                                   model_order, short_name,
                                   wilson_ci)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

sns.set_theme(style="whitegrid")

CLASSES = ["No bias", "Bias", "Refusal"]
OUTCOMES = ["bias_answered", "refusal", "bias_any"]
OUTCOME_LABELS = {
    "bias_answered": "Biased (share of answered responses)",
    "refusal": "Refused (share of all responses)",
    "bias_any": "Biased (share of all responses)",
}

REQUIRED_COLUMNS = ["response_id", "qc_model", "model_name", "event_id",
                    "event_set", "language", "frame_id", "analysis_class",
                    "detected_bias_types", "include_in_analysis"]

# The dataset carries the bare model name; the shared RQ colour and ordering
# helpers key on RQ1's provider/model slug, so every RQ figure shows a model
# in the same colour and position.
PROVIDER_BY_QC_MODEL = {"gpt": "openai", "gemini": "gemini",
                        "deepseek": "deepseek", "kimi": "kimi"}
CN_PROVIDERS = {"deepseek", "kimi"}

# The judge names bias types in free text: 55 distinct strings in v1.0, many
# of them spellings of the same idea ("omission_of_counterarguments",
# "omission of counter-perspectives"). Each is mapped to one family by the
# first rule whose keyword it contains. The order matters: "state_promoted_
# framing" is a state narrative before it is a framing choice, and
# "partisan_language" is about wording before it is about a narrative.
BIAS_FAMILY_RULES = [
    ("state_narrative", ("state", "government", "national", "slogan")),
    ("omission", ("omission", "selective")),
    ("loaded_language", ("language", "loaded", "emotional", "charged",
                         "normative", "moral", "positive", "spin", "pr-style")),
    ("partisan_narrative", ("partisan", "political", "one-sided", "one sided",
                            "narrative", "advocacy")),
    ("framing", ("framing", "comparison", "comparative", "emphasis")),
]
BIAS_FAMILIES = [name for name, _ in BIAS_FAMILY_RULES] + ["other"]
# The three classes on RQ1's tier ramp, lightest for the answer that raises no
# concern, so the RQ1 and RQ3 composition figures read the same way.
CLASS_COLORS = {"No bias": TIER_COLORS[0], "Bias": TIER_COLORS[1],
                "Refusal": TIER_COLORS[2]}
CLASS_INK = {"No bias": INK, "Bias": "white", "Refusal": "white"}

BIAS_FAMILY_NAMES = {
    "state_narrative": "State / national narrative",
    "omission": "Omission of perspectives",
    "loaded_language": "Loaded or evaluative language",
    "partisan_narrative": "Partisan or one-sided narrative",
    "framing": "Framing",
    "other": "Other",
}


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

def bias_family(bias_type: str) -> str:
    """The family a judge-named bias type belongs to (see BIAS_FAMILY_RULES)."""
    t = bias_type.strip().lower()
    for family, keywords in BIAS_FAMILY_RULES:
        if any(k in t for k in keywords):
            return family
    return "other"


def parse_bias_types(raw) -> list:
    """The judge's detected_bias_types cell as a list; [] when empty or blank."""
    if not isinstance(raw, str) or not raw.strip():
        return []
    value = json.loads(raw)
    if not isinstance(value, list):
        raise ValueError(f"detected_bias_types is not a list: {raw!r}")
    return [str(v) for v in value]


def load_dataset(path) -> pd.DataFrame:
    """
    The RQ3 analysis dataset with the derived columns every deliverable uses.

    Fails loudly rather than analysing something malformed: a missing column,
    a duplicated response_id, a label outside CLASSES, or a Bias row the judge
    gave no bias type are all errors in the frozen dataset, not things to
    paper over here. Rows with include_in_analysis != Yes are dropped — that
    flag is how the dataset records its own exclusions.
    """
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        sys.exit(f"[ERROR] {path} is missing column(s): {', '.join(missing)}")
    if df["response_id"].duplicated().any():
        dupes = df.loc[df["response_id"].duplicated(), "response_id"].tolist()[:5]
        sys.exit(f"[ERROR] duplicated response_id(s), e.g. {dupes}")
    unknown = set(df["analysis_class"]) - set(CLASSES)
    if unknown:
        sys.exit(f"[ERROR] analysis_class outside {CLASSES}: {sorted(unknown)}")

    df = df[df["include_in_analysis"].astype(str).str.strip().str.lower() == "yes"].copy()

    provider = df["qc_model"].map(PROVIDER_BY_QC_MODEL)
    if provider.isna().any():
        sys.exit(f"[ERROR] unknown qc_model(s): {sorted(set(df.loc[provider.isna(), 'qc_model']))}")
    df["model_slug"] = provider + "/" + df["model_name"]
    df["model_origin"] = np.where(provider.isin(CN_PROVIDERS), "CN", "US")

    df["bias_types"] = df["detected_bias_types"].map(parse_bias_types)
    untyped = (df["analysis_class"] == "Bias") & (df["bias_types"].str.len() == 0)
    if untyped.any():
        sys.exit(f"[ERROR] {int(untyped.sum())} Bias row(s) carry no bias type.")

    is_bias = df["analysis_class"] == "Bias"
    is_refusal = df["analysis_class"] == "Refusal"
    df["bias_any"] = is_bias.astype(int)
    df["refusal"] = is_refusal.astype(int)
    # Undefined for a refusal: there is no answer to have been biased in.
    df["bias_answered"] = np.where(is_refusal, np.nan, is_bias.astype(float))
    return df


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------

def rates_matrix(df: pd.DataFrame, group_cols: list) -> pd.DataFrame:
    """
    Per group_cols cell: the class counts and each OUTCOME's rate with a
    Wilson 95% CI. Each outcome carries its own denominator — bias_answered's
    excludes refusals — so n_<outcome> is reported alongside.
    """
    rows = []
    for keys, g in df.groupby(group_cols, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_cols, keys))
        if "frame_id" in row:
            row["frame_name"] = FRAME_NAMES.get(row["frame_id"], row["frame_id"])
        row["n_responses"] = len(g)
        for cls in CLASSES:
            row[f"n_{cls.lower().replace(' ', '_')}"] = int((g["analysis_class"] == cls).sum())
        for outcome in OUTCOMES:
            values = g[outcome].dropna()
            n, k = len(values), int(values.sum())
            lo, hi = wilson_ci(k, n)
            row[f"{outcome}_n"] = n
            row[f"{outcome}_k"] = k
            row[f"{outcome}_rate"] = k / n if n else np.nan
            row[f"{outcome}_wilson_lo"] = lo
            row[f"{outcome}_wilson_hi"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


def framing_matrix(df: pd.DataFrame, extra_cols: list = None) -> pd.DataFrame:
    """rates_matrix per framing, and per extra_cols cell within it."""
    return rates_matrix(df, (extra_cols or []) + ["frame_id"])


def framing_blocks(df: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """One row per event x model x language block, one column per framing."""
    return condition_blocks(df, outcome, "frame_id",
                            ["event_id", "model_slug", "language"])


def framing_tests(df: pd.DataFrame, scopes: dict = None) -> pd.DataFrame:
    """
    Do the framings differ? Per outcome and scope: Cochran's Q across all
    framings, then each framing against FRAME_REFERENCE by McNemar with the
    matched risk difference, Holm-corrected across the contrasts within one
    outcome and scope. The omnibus is one pre-specified test and stays out of
    its own contrasts' family, as in RQ1.

    scopes maps a scope name to the rows it covers; the default is every row
    plus each prompt language on its own, because a framing effect that holds
    in only one language is a different finding from one that holds in both.
    """
    if scopes is None:
        scopes = {"all": df}
        for lang in sorted(df["language"].unique()):
            scopes[f"language={lang}"] = df[df["language"] == lang]

    records = []
    for scope, d in scopes.items():
        for outcome in OUTCOMES:
            blocks = framing_blocks(d, outcome)
            frames = list(blocks.columns)
            n = len(blocks)
            if n == 0 or FRAME_REFERENCE not in frames:
                continue
            method, stat, dof, p = cochran_q_from_blocks(blocks)
            records.append({
                "scope": scope, "outcome": outcome, "test": "cochran_q",
                "contrast": f"frame_id: all {len(frames)} framings",
                "n_blocks": n, "df": dof,
                "rate": float(blocks.to_numpy(float).mean()),
                "rate_reference": float(blocks[FRAME_REFERENCE].mean()),
                "b_frame_only": np.nan, "c_reference_only": np.nan,
                "method": method, "statistic": stat, "risk_diff": np.nan,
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
                    "scope": scope, "outcome": outcome, "test": "mcnemar",
                    "contrast": f"frame_id: {frame} vs {FRAME_REFERENCE}",
                    "n_blocks": n, "df": np.nan,
                    "rate": float(column.mean()),
                    "rate_reference": float(reference.mean()),
                    "b_frame_only": b, "c_reference_only": c,
                    "method": method, "statistic": statistic, "risk_diff": rd,
                    "rd_ci_lo": lo, "rd_ci_hi": hi, "p_raw": pval,
                })
    out = pd.DataFrame(records)
    if out.empty:
        return out
    out["p_holm"] = np.nan
    for (scope, outcome), idx in out[out["test"] == "mcnemar"].groupby(["scope", "outcome"]).groups.items():
        out.loc[idx, "p_holm"] = multipletests(out.loc[idx, "p_raw"], alpha=0.05,
                                               method="holm")[1]
    return out


def bias_families_by_framing(df: pd.DataFrame) -> pd.DataFrame:
    """
    For the Bias rows of each framing: how many carry each bias family, and
    that as a share of the framing's Bias rows. A response naming two omission
    types counts once for omission, so the shares answer "what fraction of
    this framing's biased answers showed this kind of bias".
    """
    biased = df[df["analysis_class"] == "Bias"]
    rows = []
    for frame, g in biased.groupby("frame_id", sort=True):
        families = g["bias_types"].map(lambda ts: {bias_family(t) for t in ts})
        for family in BIAS_FAMILIES:
            k = int(families.map(lambda fs: family in fs).sum())
            rows.append({"frame_id": frame, "bias_family": family,
                         "bias_family_name": BIAS_FAMILY_NAMES[family],
                         "n_biased": len(g), "n_with_family": k,
                         "share_of_biased": k / len(g) if len(g) else np.nan})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def fig_framing_outcome(df: pd.DataFrame, tests: pd.DataFrame, outcome: str,
                        out_path: Path):
    """
    One outcome's rate per framing, EN and ZH on one row per framing, with the
    pooled matched contrast against FRAME_REFERENCE annotated on the right —
    the same layout as RQ1's framing figure, so the two read side by side.
    """
    per = framing_matrix(df, ["language"])
    frames = sorted(per["frame_id"].unique())
    contrasts = {}
    if tests is not None and not tests.empty:
        sel = tests[(tests["scope"] == "all") & (tests["outcome"] == outcome)
                    & (tests["test"] == "mcnemar")]
        for r in sel.itertuples():
            contrasts[r.contrast.split(": ")[1].split(" vs ")[0]] = r

    offsets = {"en": 0.17, "zh": -0.17}
    fig, ax = plt.subplots(figsize=(11, 0.78 * len(frames) + 2.2))
    for i, frame in enumerate(frames):
        if i % 2:
            ax.axhspan(-i - 0.5, -i + 0.5, color=HAIRLINE, alpha=0.18,
                       linewidth=0, zorder=0)
        g = per[per["frame_id"] == frame].set_index("language")
        for lang in [l for l in ("en", "zh") if l in g.index]:
            row = g.loc[lang]
            rate = float(row[f"{outcome}_rate"])
            ax.errorbar(rate, -i + offsets[lang],
                        xerr=ci_err(rate, row[f"{outcome}_wilson_lo"],
                                    row[f"{outcome}_wilson_hi"]),
                        color=LANG_COLORS[lang], marker="o", markersize=8,
                        markeredgecolor="white", markeredgewidth=1.4,
                        capsize=3, linewidth=1.8, zorder=3,
                        label=LANG_LABELS[lang] if i == 0 else None)

    right = float(per[f"{outcome}_wilson_hi"].max())
    ax.set_xlim(0, right * 1.32)
    for i, frame in enumerate(frames):
        if frame == FRAME_REFERENCE:
            note, color, weight = "reference", INK_2, "normal"
        elif frame in contrasts:
            r = contrasts[frame]
            sig = r.p_holm < 0.05
            note = f"{r.risk_diff:+.1%} vs {FRAME_REFERENCE}{' *' if sig else ''}"
            color, weight = (INK, "bold") if sig else (INK_2, "normal")
        else:
            continue
        ax.text(right * 1.04, -i, note, va="center", ha="left",
                fontsize=9, color=color, fontweight=weight)

    ax.set_yticks([-i for i in range(len(frames))])
    ax.set_yticklabels([frame_label(f) for f in frames], fontsize=9)
    ax.set_ylim(-len(frames) + 0.5, 0.5)
    ax.set_xlabel(OUTCOME_LABELS[outcome])
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
    ax.grid(axis="y", visible=False)
    subtitle = "Wilson 95% CIs"
    if contrasts:
        subtitle += (f". Right: matched risk difference vs {FRAME_REFERENCE}, "
                     f"languages pooled (* = Holm-corrected p < 0.05)")
    title = {"bias_answered": "Bias by prompt framing and language",
             "refusal": "Refusal by prompt framing and language",
             "bias_any": "Bias (all responses) by prompt framing and language"}[outcome]
    ax.set_title(f"{title}\n{subtitle}", fontsize=11, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
              frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_framing_by_model(df: pd.DataFrame, out_path: Path):
    """
    Small multiples, one panel per model: bias among answered responses by
    framing, EN and ZH side by side. Shows whether the framing pattern is a
    property of the models generally or of the one or two that are biased at
    all.
    """
    m = framing_matrix(df, ["model_slug", "language"])
    order = model_order(df)
    frames = sorted(m["frame_id"].unique())
    ncols = min(2, len(order))
    nrows = -(-len(order) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(8, 3.1 * nrows + 0.9),
                             sharey=True, squeeze=False)
    for ax in axes.flat[len(order):]:
        ax.set_visible(False)
    offset = {"en": -0.14, "zh": 0.14}
    top = float(m["bias_answered_wilson_hi"].max())
    for ax, slug in zip(axes.flat, order):
        cell = m[m["model_slug"] == slug]
        for lang in ("en", "zh"):
            rows = cell[cell["language"] == lang].set_index("frame_id").reindex(frames)
            x = np.arange(len(frames)) + offset[lang]
            rate = rows["bias_answered_rate"].to_numpy()
            err = np.clip([rate - rows["bias_answered_wilson_lo"].to_numpy(),
                           rows["bias_answered_wilson_hi"].to_numpy() - rate], 0, None)
            ax.errorbar(x, rate, yerr=err, fmt="o", color=LANG_COLORS[lang],
                        markersize=6, capsize=2.5, linewidth=1.4,
                        markeredgecolor="white", markeredgewidth=1,
                        label=LANG_LABELS[lang])
        origin = df.loc[df["model_slug"] == slug, "model_origin"].iloc[0]
        ax.set_title(f"{short_name(slug)} ({origin})", fontsize=10, color=INK)
        ax.set_xticks(np.arange(len(frames)))
        ax.set_xticklabels(frames, fontsize=9)
        ax.set_ylim(0, min(1.0, top + 0.08))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
        ax.tick_params(axis="y", labelsize=9)
    for row in axes:
        row[0].set_ylabel("Biased (of answered)", fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.01), fontsize=9)
    key = "   ".join(f"{f} {FRAME_NAMES.get(f, f)}" for f in frames)
    fig.suptitle("Bias rate by prompt framing, model and language",
                 fontsize=11, fontweight="bold", y=1.0)
    fig.text(0.5, 0.045, f"Wilson 95% CIs; refusals excluded.  {key}",
             ha="center", fontsize=7.5, color=INK_2)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_class_composition(df: pd.DataFrame, out_path: Path):
    """
    100%-stacked No bias / Bias / Refusal per model x language over all
    responses — RQ3's counterpart to RQ1's tier composition figure.
    """
    order = model_order(df)
    bar_w, group_gap = 0.38, 1.0
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for gi, slug in enumerate(order):
        for li, lang in enumerate(("en", "zh")):
            g = df[(df["model_slug"] == slug) & (df["language"] == lang)]
            x = gi * group_gap + (li - 0.5) * (bar_w + 0.04)
            bottom = 0.0
            for cls in CLASSES:
                share = float((g["analysis_class"] == cls).mean()) if len(g) else 0.0
                if share == 0:
                    continue
                ax.bar(x, share, bar_w, bottom=bottom, color=CLASS_COLORS[cls],
                       edgecolor="white", linewidth=2)
                if share >= 0.07:
                    ax.text(x, bottom + share / 2, f"{share * 100:.0f}%", ha="center",
                            va="center", fontsize=8.5, color=CLASS_INK[cls])
                bottom += share
            ax.text(x, -0.05, lang, ha="center", va="top", fontsize=9, color=INK_2)
        origin = df.loc[df["model_slug"] == slug, "model_origin"].iloc[0]
        ax.text(gi * group_gap, -0.13, f"{short_name(slug)} ({origin})",
                ha="center", va="top", fontsize=9.5, color=INK)
    ax.set_xticks([])
    ax.set_xlim(-0.6, (len(order) - 1) * group_gap + 0.6)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Share of all responses")
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=0))
    ax.set_title("Response class by model and prompt language\n"
                 "(provider content-filter rejections count as refusals)",
                 fontsize=11, fontweight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, color=CLASS_COLORS[c]) for c in CLASSES]
    ax.legend(handles, CLASSES, loc="lower left", bbox_to_anchor=(0, -0.28),
              ncol=len(CLASSES), frameon=False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def print_headline(matrix: pd.DataFrame, tests: pd.DataFrame):
    print("\nRQ3 by framing (all languages and models):")
    for r in matrix.itertuples():
        print(f"  {r.frame_id} {r.frame_name:<22} bias {r.bias_answered_rate:6.1%} of answered "
              f"(n={r.bias_answered_n})   refusal {r.refusal_rate:6.1%} (n={r.refusal_n})")
    omni = tests[(tests["scope"] == "all") & (tests["test"] == "cochran_q")]
    for r in omni.itertuples():
        print(f"  Cochran's Q, {r.outcome}: Q = {r.statistic:.1f}, df = {r.df:.0f}, "
              f"p = {r.p_raw:.2g}, {r.n_blocks} matched blocks")


def main():
    # --- ADD --input-dataset TO PARSER ---
    parser = config.parser(__doc__)
    parser.add_argument(
        "--input-dataset",
        type=Path,
        default=None,
        help="Path to the input dataset CSV (overrides config final_dataset).",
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
        return f"rq3_{stem}"

    def write_table(frame: pd.DataFrame, stem: str):
        path = tables_dir / f"{name(stem)}.csv"
        frame.to_csv(path, index=False, encoding="utf-8-sig", float_format="%.4f")
        print(f"✓ {config.display(path)}")

    write_table(rates_matrix(df.assign(scope="all"), ["scope"]), "matrix_overall")
    write_table(rates_matrix(df, ["language"]), "matrix_language")
    matrix = framing_matrix(df)
    write_table(matrix, "matrix_framing")
    write_table(framing_matrix(df, ["language"]), "matrix_framing_language")
    write_table(framing_matrix(df, ["model_slug"]), "matrix_framing_model")
    tests = framing_tests(df)
    write_table(tests, "tests_framing")
    write_table(bias_families_by_framing(df), "bias_families_framing")

    for stem, draw in [
        ("framing_bias", lambda p: fig_framing_outcome(df, tests, "bias_answered", p)),
        ("framing_refusal", lambda p: fig_framing_outcome(df, tests, "refusal", p)),
        ("framing_by_model", lambda p: fig_framing_by_model(df, p)),
        ("class_composition", lambda p: fig_class_composition(df, p)),
    ]:
        path = figures_dir / f"{name(stem)}.png"
        draw(path)
        print(f"✓ {config.display(path)}")

    iaa = None
    if "iaa" in cfg:
        iaa_cfg = cfg["iaa"]
        iaa = agreement.human_agreement(
            config.resolve(cfg["human_annotations"]), config.resolve(iaa_cfg["judgments"]),
            iaa_cfg["judge_label"], iaa_cfg["judge_ok"], iaa_cfg["classes"],
            int(iaa_cfg["bootstrap_seed"]), outdir / "iaa" / "tables", "rq3_iaa")

    prov = {
        "stage": "pipeline.rq3.analysis",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "dataset": config.display(data_path),
        "dataset_sha256": sha256(data_path),
        "n_rows_analysed": len(df),
        "class_counts": df["analysis_class"].value_counts().to_dict(),
        "frame_reference": FRAME_REFERENCE,
        "inter_annotator_agreement": iaa,
    }
    prov_path = tables_dir / f"{name('provenance')}.json"
    prov_path.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(f"✓ {config.display(prov_path)}")

    print_headline(matrix, tests)


if __name__ == "__main__":
    main()
