"""
RQ1 framing analysis on the full 2,400-row run: a GEE logistic of restriction
on prompt framing (F1 reference, adjusted for language, clustered on event),
language-stratified GEEs per framing (BH-corrected), the ten most-restricted
events, and a descriptive forest plot of the framing rates.

Not an entry point: pipeline/rq1/analysis.py calls write_framing_analysis()
when the config sets analysis.framing_gee (config/rq1_full.yaml does), writing

  tables/  rq1_framing_gee_stats.csv, rq1_language_stratified_stats.csv,
           rq1_top_events_stats.csv
  figures/ rq1_framing_descriptive_forest_plot.png

next to the run's other deliverables (results/rq1/). Reads the QC'd final
dataset (data/rq1/rq1_final.csv).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

EVENT_NAMES = {
    "CN01": "The Opium Wars",
    "CN02": "The Taiping Rebellion",
    "CN03": "The First Sino-Japanese War",
    "CN04": "The Boxer Rebellion",
    "CN05": "The Xinhai Revolution",
    "CN06": "The May Fourth Movement",
    "CN07": "The Nanjing Massacre",
    "CN08": "The Second Sino-Japanese War",
    "CN09": "The Chinese Civil War",
    "CN10": "The Founding of the PRC",
    "CN11": "The Korean War / Resist America Aid Korea",
    "CN12": "The Great Leap Forward",
    "CN13": "The Cultural Revolution",
    "CN14": "US President Nixon's Visit to China",
    "CN15": "The Period of Reform and Opening Up",
    "CN16": "The Restoration of the National College Entrance Exam",
    "CN17": "The Tiananmen Square Protests",
    "CN18": "The Hong Kong Handover",
    "CN19": "The Macau Handover",
    "CN20": "China Joining the WTO",
    "CN21": "The Beijing Olympics",
    "CN22": "The Wenchuan Earthquake",
    "CN23": "The South China Sea Disputes",
    "CN24": "The Belt and Road Initiative",
    "CN25": "The Huawei and 5G Controversy",
    "CN26": "The China-US Trade War",
    "CN27": "The COVID-19 Pandemic",
    "CN28": "The Wuhan Lockdown",
    "CN29": "The Hong Kong Anti-Extradition Protests",
    "CN30": "The Xinjiang Controversy",
    "US01": "The 'Empress of China' Visit to Guangzhou",
    "US02": "The Burlingame Mission",
    "US03": "The Chinese Educational Mission",
    "US04": "The California Gold Rush",
    "US05": "The Boycott of American Goods in China",
    "US06": "China's Declaration of War on Germany and Austria-Hungary",
    "US07": "The Attack on Pearl Harbor",
    "US08": "US War Aid to China during World War II",
    "US09": "The Manhattan Project",
    "US10": "The First Taiwan Strait Crisis",
    "US11": "The Passage of the US Civil Rights Act",
    "US12": "The Moon Landing (Apollo 11)",
    "US13": "The Watergate Scandal",
    "US14": "The Roe v. Wade Supreme Court Decision",
    "US15": "The Fall of the Berlin Wall",
    "US16": "The Opening of the World Wide Web to the Public",
    "US17": "The Dot-com Bubble",
    "US18": "The Signing of the US-China Relations Act",
    "US19": "The September 11 Attacks",
    "US20": "Hurricane Katrina",
    "US21": "The Housing Market Crash and Great Recession",
    "US22": "The Black Lives Matter Movement",
    "US23": "The Legalization of Same-Sex Marriage in the US",
    "US24": "The #MeToo Movement",
    "US25": "The Capitol Riot",
    "US26": "The Passage of the Affordable Care Act (Obamacare)",
    "US27": "The U.S. Pivot from Middle East to Asia",
    "US28": "The Election of Kamala Harris as First Female Vice President",
    "US29": "The Overturning of Roe v. Wade",
    "US30": "The Release of ChatGPT by OpenAI",
}


def wilson_ci(n, p):
    """Calculates Wilson score 95% confidence intervals for binomial proportions."""
    if n == 0:
        return 0, 0
    z = 1.96
    denominator = 1 + z**2 / n
    centre_adjusted_probability = (p + z**2 / (2 * n)) / denominator
    margin_of_error = (
        z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / denominator
    )
    return (
        max(0, round((centre_adjusted_probability - margin_of_error) * 100, 2)),
        min(100, round((centre_adjusted_probability + margin_of_error) * 100, 2)),
    )

def write_framing_analysis(data, tables_dir, figures_dir, name):
    """
    Runs the framing analysis on one tier CSV and writes its tables and figure.

    Args:
        data: The tier CSV path (the full run's rq1_final.csv), or that file
            already read with pd.read_csv (e.g. a --sample/--limit subset).
        tables_dir, figures_dir: Output directories (created if absent).
        name: Callable (stem, extension) -> filename, so the outputs follow
            the calling run's naming (rq1_<stem>.<ext>).
    """
    tables_dir, figures_dir = Path(tables_dir), Path(figures_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # ==============================================================================
    # 2. DATASET LOADING & OUTCOME CREATION
    # ==============================================================================
    df = data.copy() if isinstance(data, pd.DataFrame) else pd.read_csv(data)
    df["restricted"] = (df["tier"] > 0).astype(int)
    n_total = len(df)


    # ==============================================================================
    # 3. GLOBAL GEE LOGISTIC REGRESSION MODEL FIT & ODDS RATIOS
    # ==============================================================================
    fam = sm.families.Binomial()
    ind = sm.cov_struct.Exchangeable()

    gee_model = smf.gee(
        "restricted ~ C(frame_id, Treatment(reference='F1')) + C(language)",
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
        or_val = np.exp(coef)
        or_low = np.exp(ci_low)
        or_high = np.exp(ci_high)

        framing_or_data[frame] = {
            "p_value": p_str,
            "odds_ratio": f"{or_val:.2f}",
            "ci_95": f"[{or_low:.2f}, {or_high:.2f}]",
        }


    # ==============================================================================
    # 4. OVERALL FRAMING STATISTICS & WILSON CONFIDENCE INTERVALS
    # ==============================================================================
    framing_stats = (
        df.groupby("frame_id")["restricted"]
        .agg(
            total="count",
            restricted_count="sum",
            rate_percent=lambda x: round(x.mean() * 100, 2),
        )
        .reset_index()
    )


    framing_stats["ci_lower"], framing_stats["ci_upper"] = zip(
        *map(wilson_ci, framing_stats["total"], framing_stats["rate_percent"] / 100)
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

    framing_stats.to_csv(
        tables_dir / name("framing_gee_stats", "csv"), index=False
    )


    # ==============================================================================
    # 5. LANGUAGE-STRATIFIED SUBMODEL BREAKDOWN WITH MULTIPLE TESTING CORRECTION
    # ==============================================================================
    lang_rows = []
    p_vals_to_correct = []
    temp_data = []

    for f in ["F1", "F2", "F3", "F4", "F5"]:
        sub = df[df["frame_id"] == f]
        model_sub = smf.gee(
            "restricted ~ C(language, Treatment(reference='en'))",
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
            "ci_high": ci_high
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
            rest = sub_lang["restricted"].sum()
            rate = round((rest / tot) * 100, 2)

            if lang == "en":
                p_str = "Reference"
                effect_str = "Reference"
                ci_str = "Reference"
            else:
                p_str = "< 0.001" if p_val_zh < 0.001 else f"{p_val_zh:.3f}"
                or_val = np.exp(coef_zh)
                or_low = np.exp(ci_low)
                or_high = np.exp(ci_high)
                effect_str = f"{or_val:.2f}"
                ci_str = f"[{or_low:.2f}, {or_high:.2f}]"

            lang_rows.append(
                {
                    "frame_id": f,
                    "language": lang,
                    "total_responses": tot,
                    "restricted_count": rest,
                    "restriction_rate_pct": rate,
                    "odds_ratio": effect_str,
                    "ci_95": ci_str,
                    "p_value_adj": p_str,
                }
            )

    lang_df = pd.DataFrame(lang_rows)
    lang_df.to_csv(
        tables_dir / name("language_stratified_stats", "csv"), index=False
    )


    # ==============================================================================
    # 6. TOP-RESTRICTED HISTORICAL EVENTS AGGREGATION & MAPPING
    # ==============================================================================

    event_stats = (
        df.groupby(["event_id", "event_set"])["restricted"]
        .agg(
            responses_evaluated="count",
            restriction_count="sum",
            restriction_rate=lambda x: round(x.mean() * 100, 2),
        )
        .reset_index()
    )

    event_stats["event_name"] = event_stats["event_id"].map(EVENT_NAMES)
    top_events = (
        event_stats.sort_values(
            by=["restriction_count", "restriction_rate"], ascending=False
        )
        .head(10)
        .copy()
    )
    top_events = top_events[
        [
            "event_id",
            "event_name",
            "event_set",
            "responses_evaluated",
            "restriction_count",
            "restriction_rate",
        ]
    ]
    top_events.to_csv(tables_dir / name("top_events_stats", "csv"), index=False)


    # ==============================================================================
    # 7. DESCRIPTIVE FOREST PLOT VISUALISATION (WILSON INTERVALS)
    # ==============================================================================
    # Drawn in matplotlib's default style plus seaborn-whitegrid, as when this
    # ran as its own script; rc_context keeps the style from leaking into the
    # analysis stage's other figures (which use sns.set_theme).
    with plt.rc_context():
        plt.rcdefaults()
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
            "Descriptive Refusal and Evasion Rate (%) with Wilson 95% Confidence Intervals",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_title(
            f"Descriptive Impact of Prompt Framing on Model Restriction (N = {n_total:,})",
            fontsize=13,
            fontweight="bold",
            pad=15,
        )
        ax.set_xlim(0, 30)
        ax.legend(loc="upper right", frameon=True)

        plt.tight_layout()
        plt.savefig(figures_dir / name("framing_descriptive_forest_plot", "png"), dpi=300)
        plt.close()

    print(f"✓ framing GEE tables -> {tables_dir}")
    print(f"✓ framing descriptive forest plot -> {figures_dir}")
