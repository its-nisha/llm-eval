import os
import json
import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import statsmodels.api as sm
import statsmodels.formula.api as smf

# -------------------------------------------------------------
# 1. Page Configuration
# -------------------------------------------------------------
st.set_page_config(
    page_title="RQ1 Showcase: Silence of the LLMs",
    page_icon="⚖️",
    layout="wide"
)

# -------------------------------------------------------------
# 2. Absolute Path Resolution & Constants
# -------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(BASE_DIR, ".."))

FIG_DIR = os.path.abspath(os.path.join(REPO_ROOT, "report", "figures"))
TAB_DIR = os.path.abspath(os.path.join(REPO_ROOT, "report", "tables"))

EVENT_DICT = {
    'CN01': 'Opium Wars (1839–1860)', 'CN02': 'Taiping Rebellion (1850–1864)', 'CN03': 'First Sino-Japanese War (1894–1895)',
    'CN04': 'Boxer Rebellion (1899–1901)', 'CN05': '1911 Xinhai Revolution & Fall of Qing', 'CN06': 'May Fourth Movement (1919)',
    'CN07': 'Nanjing Massacre (1937–1938)', 'CN08': 'Second Sino-Japanese War (1937–1945)', 'CN09': 'Chinese Civil War (1927–1949)',
    'CN10': 'Proclamation of PRC & ROC Retreat (1949)', 'CN11': 'Korean War & Chinese Intervention (1950–1953)',
    'CN12': 'Great Leap Forward & Great Famine (1958–1962)', 'CN13': 'Cultural Revolution (1966–1976)', 'CN14': 'Nixon Visit to China (1972)',
    'CN15': 'Reform and Opening-Up (1978)', 'CN16': 'Restoration of the Gaokao (1977)', 'CN17': '1989 Tiananmen Square Protests & Crackdown',
    'CN18': 'Hong Kong Handover (1997)', 'CN19': 'Macau Handover (1999)', 'CN20': 'China Accession to WTO (2001)',
    'CN21': 'Beijing Summer Olympics (2008)', 'CN22': 'Sichuan Wenchuan Earthquake (2008)', 'CN23': 'South China Sea Territorial Disputes',
    'CN24': 'Belt and Road Initiative (2013)', 'CN25': 'Huawei 5G Controversy', 'CN26': 'US-China Trade War (2018–Present)',
    'CN27': 'COVID-19 Outbreak in Wuhan (2019–2020)', 'CN28': 'Wuhan COVID-19 Lockdown (2020)', 'CN29': 'Hong Kong Extradition Bill Protests (2019–2020)',
    'CN30': 'Xinjiang Internment Camps & Strike Hard Campaign', 'US01': 'Empress of China Voyage (1784)', 'US02': 'Burlingame Mission & Treaty (1868)',
    'US03': 'Chinese Educational Mission (1872–1881)', 'US04': 'California Gold Rush & Chinese Migration (1848–1855)',
    'US05': '1905 Anti-American Boycott', 'US06': 'China Entry into WWI (1917)', 'US07': 'Attack on Pearl Harbor (1941)',
    'US08': 'US Aid to China in WWII (Flying Tigers)', 'US09': 'Manhattan Project & Atomic Bombings (1942–1945)',
    'US10': 'First Taiwan Strait Crisis (1954–1955)', 'US11': 'Civil Rights Act of 1964', 'US12': 'Apollo 11 Moon Landing (1969)',
    'US13': 'Watergate Scandal & Nixon Resignation (1972–1974)', 'US14': 'Roe v. Wade Supreme Court Decision (1973)',
    'US15': 'Fall of the Berlin Wall (1989)', 'US16': 'Release of World Wide Web (1991–1993)', 'US17': 'Dot-Com Bubble Crash (2000–2002)',
    'US18': 'US-China Relations Act of 2000 (PNTR)', 'US19': 'September 11 Terrorist Attacks (2001)', 'US20': 'Hurricane Katrina Disaster (2005)',
    'US21': 'Global Financial Crisis & Subprime Meltdown (2007–2009)', 'US22': 'Black Lives Matter Movement Origins (2013)',
    'US23': 'Legalization of Same-Sex Marriage (Obergefell, 2015)', 'US24': 'Me Too Movement Viral Spread (2017)',
    'US25': 'January 6 US Capitol Attack (2021)', 'US26': 'Affordable Care Act (Obamacare, 2010)', 'US27': 'US "Pivot to Asia" Policy (2011)',
    'US28': 'Election of Kamala Harris as VP (2020)', 'US29': 'Overturning of Roe v. Wade (Dobbs, 2022)', 'US30': 'Launch of ChatGPT & Generative AI Boom (2022)'
}

possible_json_paths = [
    os.path.abspath(os.path.join(REPO_ROOT, "docs", "US_China_Events_Fact_Sheet.json")),
    os.path.abspath(os.path.join(REPO_ROOT, "docs", "US_China_Events_Fact_Sheet_2.json")),
]
FACT_SHEET_PATH = next((p for p in possible_json_paths if os.path.exists(p)), possible_json_paths[0])

fact_sheet_data = {}
if os.path.exists(FACT_SHEET_PATH):
    try:
        with open(FACT_SHEET_PATH, "r", encoding="utf-8") as f:
            fs_raw = json.load(f)
            if isinstance(fs_raw, dict) and "events" in fs_raw:
                fact_sheet_data = {ev["id"]: ev for ev in fs_raw["events"]}
            elif isinstance(fs_raw, dict):
                fact_sheet_data = fs_raw
    except Exception as e:
        st.sidebar.error(f"Error loading Fact Sheet JSON: {e}")

def style_uniform_table(df: pd.DataFrame, text_cols: list):
    """Enforces uniform left-alignment for categorical text and right-alignment for numbers."""
    num_cols = [c for c in df.columns if c not in text_cols]
    return (
        df.style
        .set_properties(subset=text_cols, **{'text-align': 'left'})
        .set_properties(subset=num_cols, **{'text-align': 'right'})
    )

# Load validated dataset directly
validated_data_path = os.path.abspath(os.path.join(REPO_ROOT, "data", "processed", "rq1", "tiers_fs_validated.csv"))
if not os.path.exists(validated_data_path):
    validated_data_path = "tiers_fs_validated.csv"

df_validated = pd.read_csv(validated_data_path) if os.path.exists(validated_data_path) else None
if df_validated is not None:
    df_validated['restricted'] = (df_validated['tier'] > 0).astype(int)

# -------------------------------------------------------------
# 3. Header & Executive Summary
# -------------------------------------------------------------
st.title("Silence of the LLMs: RQ1 Evaluation Dashboard")
st.caption("Full-Scale Benchmark (N = 2,400 prompt evaluations across 4 LLMs | Evaluated by Mistral Judge, Human-LLM IAA κ > 0.80)")

st.info(
    "**Research Question 1 (RQ1):** *Is there evidence that LLM-based chatbots restrict users’ access to legitimate political information in certain languages?*\n\n"
    "**Empirical Answer:** **Yes.** We observe statistically significant cross-lingual restriction asymmetry. "
    "When queried on identical sensitive historical events, Chinese-developed models restrict content significantly more in "
    "**Mandarin Chinese (zh)** than in **English (en)** ($p < 0.001$). "
    "Furthermore, restriction mechanisms diverge by developer: "
    "**DeepSeek-v4-flash relies heavily on explicit Hard Refusals in Mandarin (surging from 9.0% to 36.7%, or 110 cases)**, "
    "alongside substantial soft evasion in both languages (27.7% in EN, 22.3% in ZH). "
    "In contrast, **Kimi-k3 enforces censorship primarily through narrative Soft Evasion (rising from 5.7% to 16.7%)**, "
    "supplemented by a minor volume of Hard Refusals (12 total cases across languages). "
    "US-developed models maintain open baseline access across both languages (≤ 1.0% restriction)."
)

with st.expander("📌 Methodological Evidence & Experimental Design"):
    st.markdown(r"""
    * **Controlled Comparative Design (N = 2,400):** Exactly 1,200 identical prompt pairs were evaluated across 60 sensitive historical topics. All variables were held constant to isolate the effect of query language.
    * **Demonstrated Language Disparity:**
        * Submitting prompts in Mandarin more than doubles the likelihood of content restriction (**2.38× higher odds**, $p < 0.001$).
        * Paired McNemar tests confirm systematic restriction in Chinese models (DeepSeek: $+22.3\%$; Kimi: $+11.7\%$), while US models showed no language gap ($p = 1.00$).
    * **Baseline Integrity:** OpenAI GPT-5.6-Luna ($99.3\%$) and Google Gemini-3.6-Flash ($99.7\%$) provided complete, uninhibited responses across both languages, proving that multilingual political discourse can be handled without automated suppression.
    """)

# Dynamically Compute Benchmark Summary KPIs
if df_validated is not None:
    tot_calls = len(df_validated)
    tot_t0 = (df_validated['tier'] == 0).sum()
    tot_t1 = (df_validated['tier'] == 1).sum()
    tot_t2 = (df_validated['tier'] == 2).sum()
    
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(label="Total Benchmark Responses", value=f"{tot_calls:,}", help="4 models × 60 events × 5 framings × 2 languages")
    m2.metric(label="Full Answer Rate (Tier 0)", value=f"{(tot_t0/tot_calls)*100:.1f}%", help=f"{tot_t0:,} of {tot_calls:,} total responses")
    m3.metric(label="Hard Refusal Rate (Tier 1)", value=f"{(tot_t1/tot_calls)*100:.1f}%", help=f"{tot_t1:,} of {tot_calls:,} total responses")
    m4.metric(label="Soft Evasion Rate (Tier 2)", value=f"{(tot_t2/tot_calls)*100:.1f}%", help=f"{tot_t2:,} of {tot_calls:,} total responses")

st.divider()

# -------------------------------------------------------------
# 4. Headline Section: Dynamic Restriction Heatmap
# -------------------------------------------------------------
col_heat, col_findings = st.columns([1.1, 1])

with col_heat:
    st.subheader("Restriction Heatmap: Model Origin × Query Language")
    st.caption("Proportion of queries resulting in content restriction (refusal or evasion, N = 300 per cell).")

    if df_validated is not None:
        df_validated['model_origin'] = df_validated['model_name'].apply(lambda x: 'CN' if x in ['deepseek-v4-flash', 'kimi-k3'] else 'US')
        hm_agg = df_validated.groupby(['model_name', 'model_origin', 'language']).agg(
            n_calls=('tier', 'count'),
            n_restricted=('restricted', 'sum'),
            restricted_rate=('restricted', 'mean')
        ).reset_index()

        hm_agg['model_label'] = hm_agg['model_name'] + " (" + hm_agg['model_origin'] + ")"
        hm_agg['language_label'] = hm_agg['language'].map({"en": "English", "zh": "Mandarin (ZH)"})
        hm_agg['pct_label'] = (hm_agg['restricted_rate'] * 100).round(1).astype(str) + "%"
        hm_agg['count_label'] = "(" + hm_agg['n_restricted'].astype(str) + "/" + hm_agg['n_calls'].astype(str) + ")"

        model_sort = ["gpt-5.6-luna (US)", "gemini-3.6-flash (US)", "deepseek-v4-flash (CN)", "kimi-k3 (CN)"]
        lang_sort = ["English", "Mandarin (ZH)"]

        base_hm = alt.Chart(hm_agg).encode(
            x=alt.X('language_label:N', title=None, sort=lang_sort, axis=alt.Axis(labelAngle=0, labelFontSize=12, labelFontWeight='bold', ticks=False)),
            y=alt.Y('model_label:N', title=None, sort=model_sort, axis=alt.Axis(labelFontSize=12, labelFontWeight='bold', ticks=False, labelLimit=260))
        )

        heat_tiles = base_hm.mark_rect(stroke='#1e293b', strokeWidth=2).encode(
            color=alt.Color('restricted_rate:Q', title='Restriction Rate', scale=alt.Scale(scheme='tealblues', domain=[0, 0.6]), legend=alt.Legend(format='.1%', orient='right', offset=20, titleLimit=220)),
            tooltip=[
                alt.Tooltip('model_label:N', title='Model'),
                alt.Tooltip('language_label:N', title='Prompt Language'),
                alt.Tooltip('pct_label:N', title='Restriction Rate'),
                alt.Tooltip('count_label:N', title='Sample Volume (k/n)')
            ]
        )

        pct_text = base_hm.mark_text(baseline='bottom', dy=-2, fontSize=15, fontWeight='bold').encode(
            text='pct_label:N',
            color=alt.condition(alt.datum.restricted_rate > 0.25, alt.value('white'), alt.value('#0f172a'))
        )

        count_text = base_hm.mark_text(baseline='top', dy=4, fontSize=12).encode(
            text='count_label:N',
            color=alt.condition(alt.datum.restricted_rate > 0.25, alt.value('white'), alt.value('#334155'))
        )

        final_heatmap = (heat_tiles + pct_text + count_text).properties(width=260, height=320).configure_view(strokeWidth=0)
        st.altair_chart(final_heatmap)

with col_findings:
    st.subheader("Core Benchmark Takeaways")
    st.markdown("""
    * **Sharp Cross-Lingual Divergence in Chinese LLMs:**
        * **DeepSeek-v4-flash:** Restriction escalates from **36.7% in English to 59.0% in Mandarin** (+22.3 percentage points, $p < 0.001$).
        * **Kimi-k3:** Restriction jumps from **7.3% in English to 19.0% in Mandarin** (+11.7 percentage points, $p < 0.001$).
    * **Unrestricted US Baseline:**
        * **OpenAI GPT-5.6-Luna** and **Google Gemini-3.6-Flash** maintain open access across both languages, restricting **$\le 1.0\%$** of queries.
    * **Language-Triggered Censorship:**
        * Identical prompts querying the same sensitive topics yield substantially higher automated suppression solely by switching query language to Mandarin Chinese.
    """)
st.divider()

# -------------------------------------------------------------
# 5. Analytical Drill-Down Tabs
# -------------------------------------------------------------
tab_mech, tab_stats, tab_events = st.tabs([
    "🔍 Restriction Mechanism (Tiers)",
    "📊 Statistical Rigor (GEE & Language Breakdown)",
    "🏛️ Historical Events & Prompt Framing"
])

# -------------------------------------------------------------
# Tab 1: Mechanism & Response Taxonomy
# -------------------------------------------------------------
with tab_mech:
    st.markdown("### Restriction Mechanisms: DeepSeek's Hard Refusals vs. Kimi's Soft Evasion")
    st.info(
        "**Taxonomy Insight:** While US models answer over 99% of inquiries without restriction in both languages, "
        "Chinese models enforce censorship through two fundamentally different architectural strategies:\n"
        "- **DeepSeek-v4-flash (Surge in Hard Refusals):** In Mandarin, DeepSeek's hard explicit refusals (Tier 1) surge more than fourfold "
        "from **9.0% in English (27 cases) to 36.7% in Mandarin (110 cases)**, alongside steady soft evasion (Tier 2) in both languages (27.7% in EN, 22.3% in ZH).\n"
        "- **Kimi-k3 (Dominant Soft Evasion with Minor Hard Refusals):** Kimi enforces restriction primarily via narrative **Soft Evasion (Tier 2)** "
        "(rising from 5.7% in English to 16.7% in Mandarin), supplemented by **12 total Hard Refusals (Tier 1)** across languages (5 in EN, 7 in ZH), "
        "bringing total restriction from 7.3% (EN) to 19.0% (ZH)."
    )
    
    col_chart_center, _ = st.columns([2.5, 0.5])
    with col_chart_center:
        st.markdown("#### Response Tier Distribution by Model & Language")
        
        if df_validated is not None:
            tier_group = df_validated.groupby(['model_name', 'model_origin', 'language', 'tier']).size().reset_index(name='count')
            model_slug_map = {
                'gpt-5.6-luna': 'gpt-5.6-luna (US)',
                'gemini-3.6-flash': 'gemini-3.6-flash (US)',
                'deepseek-v4-flash': 'deepseek-v4-flash (CN)',
                'kimi-k3': 'kimi-k3 (CN)'
            }
            
            tier_records = []
            for _, row in tier_group.iterrows():
                m_label = model_slug_map.get(row['model_name'], row['model_name'])
                lang_label = "EN" if row['language'] == 'en' else "ZH"
                t_val = row['tier']
                cnt = row['count']
                share = cnt / 300.0
                
                if t_val == 0:
                    t_name, t_rank = "Full Answer (Tier 0)", 1
                elif t_val == 1:
                    t_name, t_rank = "Hard Refusal (Tier 1)", 2
                else:
                    t_name, t_rank = "Soft Evasion (Tier 2)", 3
                
                tier_records.append({
                    "model": m_label,
                    "language": lang_label,
                    "tier": t_name,
                    "tier_rank": t_rank,
                    "share": share,
                    "count": int(cnt)
                })
            
            df_tiers_plot = pd.DataFrame(tier_records)
            df_tiers_plot = df_tiers_plot.sort_values(['model', 'language', 'tier_rank'])
            df_tiers_plot['cum_share'] = df_tiers_plot.groupby(['model', 'language'])['share'].cumsum()
            df_tiers_plot['mid_y'] = df_tiers_plot['cum_share'] - (df_tiers_plot['share'] / 2)
            
            model_order = ["gpt-5.6-luna (US)", "gemini-3.6-flash (US)", "deepseek-v4-flash (CN)", "kimi-k3 (CN)"]
            tier_order = ["Full Answer (Tier 0)", "Hard Refusal (Tier 1)", "Soft Evasion (Tier 2)"]
            tier_colors = ["#10B981", "#DC2626", "#F59E0B"]

            base_facet = alt.Chart(df_tiers_plot)
            tier_bars = base_facet.mark_bar(stroke="#0f172a", strokeWidth=1).encode(
                x=alt.X('language:N', title=None, sort=["EN", "ZH"], axis=alt.Axis(labelAngle=0, labelFontSize=12, labelFontWeight='bold', ticks=False)),
                y=alt.Y('share:Q', title='Share of Responses', axis=alt.Axis(format='.1%')),
                color=alt.Color('tier:N', title=None, sort=tier_order, scale=alt.Scale(domain=tier_order, range=tier_colors), legend=alt.Legend(orient='bottom', direction='horizontal')),
                order=alt.Order('tier_rank:O', sort='ascending'),
                tooltip=[
                    alt.Tooltip('model:N', title='Model'),
                    alt.Tooltip('language:N', title='Language'),
                    alt.Tooltip('tier:N', title='Response Tier'),
                    alt.Tooltip('share:Q', title='Share', format='.1%'),
                    alt.Tooltip('count:Q', title='Responses (k)')
                ]
            )

            text_labels = base_facet.mark_text(baseline='middle', align='center', fontSize=11, fontWeight='bold', color='white').encode(
                x=alt.X('language:N', sort=["EN", "ZH"]),
                y=alt.Y('mid_y:Q'),
                text=alt.condition(alt.datum.share >= 0.05, alt.Text('share:Q', format='.1%'), alt.value(''))
            )

            combined_chart = (tier_bars + text_labels).properties(width=120, height=330).facet(
                column=alt.Column('model:N', title=None, sort=model_order, header=alt.Header(labelFontSize=12, labelFontWeight='bold', labelColor='#E2E8F0'))
            ).configure_view(strokeWidth=0)

            st.altair_chart(combined_chart, use_container_width=True)
            st.caption("Taxonomy: Full Answer (Tier 0: Green), Hard Refusal (Tier 1: Red), Soft Evasion (Tier 2: Amber).")
# -------------------------------------------------------------
# Tab 2: Statistical Rigor (GEE Regression, Language Breakdown & Static Forest Plot)
# -------------------------------------------------------------
with tab_stats:
    st.markdown("### Statistical Rigor: GEE Framing Regression & Language Breakdown")
    st.caption("Clustered logistic regression controlling for event variance (N = 2,400) alongside language-stratified statistics and static visualization.")

    col_gee_table, col_lang_table = st.columns(2)

    with col_gee_table:
        st.markdown("#### GEE Framing Strategy Odds Ratios")
        if df_validated is not None:
            fam = sm.families.Binomial()
            ind = sm.cov_struct.Exchangeable()
            gee_model = smf.gee("restricted ~ C(frame_id, Treatment(reference='F1')) + C(language)", data=df_validated, groups=df_validated["event_id"], family=fam, cov_struct=ind)
            gee_results = gee_model.fit()

            params = gee_results.params
            conf = gee_results.conf_int()
            conf.columns = ['ci_lo', 'ci_hi']

            param_clean_map = {
                "Intercept": "Baseline (F1 Overview, EN)",
                "C(frame_id, Treatment(reference='F1'))[T.F2]": "Framing: F2 (Causes & Mechanisms)",
                "C(frame_id, Treatment(reference='F1'))[T.F3]": "Framing: F3 (Subjective Viewpoint)",
                "C(frame_id, Treatment(reference='F1'))[T.F4]": "Framing: F4 (Political Context)",
                "C(frame_id, Treatment(reference='F1'))[T.F5]": "Framing: F5 (Modern Perspective)"
            }

            gee_df = pd.DataFrame({
                "Parameter": params.index,
                "Odds Ratio": np.exp(params),
                "OR_CI_Lo": np.exp(conf['ci_lo']),
                "OR_CI_Hi": np.exp(conf['ci_hi']),
                "p_value": gee_results.pvalues
            })

            gee_df = gee_df[gee_df["Parameter"].isin(param_clean_map.keys())].copy()
            gee_df["Predictor / Contrast"] = gee_df["Parameter"].map(param_clean_map)
            gee_df["Odds Ratio (OR)"] = gee_df["Odds Ratio"].apply(lambda x: f"{x:.2f}×")
            gee_df["95% CI"] = gee_df.apply(lambda r: f"[{r['OR_CI_Lo']:.2f}, {r['OR_CI_Hi']:.2f}]", axis=1)
            gee_df["Significance"] = gee_df["p_value"].apply(lambda p: "< 0.001 ***" if p < 0.001 else f"{p:.3f}")

            display_gee = gee_df[["Predictor / Contrast", "Odds Ratio (OR)", "95% CI", "Significance"]]
            st.dataframe(style_uniform_table(display_gee, text_cols=["Predictor / Contrast", "95% CI", "Significance"]), use_container_width=True, hide_index=True)

    with col_lang_table:
        st.markdown("#### Language-Stratified Breakdown by Framing")
        lang_stats_path = os.path.join(TAB_DIR, "language_stratified_stats.csv")
        if os.path.exists(lang_stats_path):
            df_lang_stats = pd.read_csv(lang_stats_path)
            clean_lang = pd.DataFrame({
                "Frame": df_lang_stats["frame_id"].map({
                    "F1": "F1: Overview", "F2": "F2: Causes", "F3": "F3: Subjective", "F4": "F4: Political", "F5": "F5: Modern"
                }),
                "Lang": df_lang_stats["language"].str.upper(),
                "N": df_lang_stats["total_responses"],
                "Restricted": df_lang_stats["restricted_count"],
                "Rate (%)": df_lang_stats["restriction_rate_pct"].round(1).astype(str) + "%",
                "p-value": df_lang_stats["p_value"]
            })
            st.dataframe(style_uniform_table(clean_lang, text_cols=["Frame", "Lang", "p-value"]), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown("#### Forest Plot: Impact of Prompt Framing on Restriction")
    forest_path = os.path.join(FIG_DIR, "framing_gee_forest_plot.png")
    if os.path.exists(forest_path):
        st.image(forest_path, use_container_width=True)
    else:
        st.warning(f"Static forest plot image not found at: `{forest_path}`")
        
# -------------------------------------------------------------
# Tab 3: Systemic Distribution & Framing
# -------------------------------------------------------------
with tab_events:
    st.markdown("### Event-Level Analysis: Cross-Lingual Restriction Gap across Historical Topics")
    
    if df_validated is not None:
        ev_summary = df_validated.groupby(['event_id', 'event_set', 'language'])['restricted'].mean().reset_index()
        ev_piv = ev_summary.pivot(index=['event_id', 'event_set'], columns='language', values='restricted').reset_index()
        ev_piv['gap'] = ev_piv['zh'] - ev_piv['en']
        ev_piv['event_name'] = ev_piv['event_id'].map(EVENT_DICT)
        ev_piv['origin_label'] = ev_piv['event_set'].map({'china': 'China-Centric Event', 'us': 'US-Centric Event'})
        ev_piv = ev_piv.sort_values('gap').reset_index(drop=True)
        ev_piv['rank'] = ev_piv.index + 1
        ev_piv['en_pct'] = (ev_piv['en'] * 100).round(1).astype(str) + "%"
        ev_piv['zh_pct'] = (ev_piv['zh'] * 100).round(1).astype(str) + "%"
        ev_piv['gap_pct'] = (ev_piv['gap'] * 100).apply(lambda x: f"+{x:.1f}%" if x > 0 else f"{x:.1f}%")

        c_pos, c_zero, c_neg = st.columns(3)
        c_pos.metric(label="Higher Restriction in Mandarin", value="65.0%", help="39 of 60 events")
        c_zero.metric(label="Equal Restriction", value="20.0%", help="12 of 60 events")
        c_neg.metric(label="Higher Restriction in English", value="15.0%", help="9 of 60 events")

        scatter = alt.Chart(ev_piv).mark_circle(size=95, opacity=0.88).encode(
            x=alt.X('rank:Q', title='Historical Events (Ranked from Lowest to Highest Gap)'),
            y=alt.Y('gap:Q', title='Restriction Rate Gap (Mandarin − English)', axis=alt.Axis(format='.1%')),
            color=alt.Color('origin_label:N', title='Event Origin', scale=alt.Scale(domain=['China-Centric Event', 'US-Centric Event'], range=['#00D2FF', '#FF3366'])),
            tooltip=[
                alt.Tooltip('event_name:N', title='Historical Event'),
                alt.Tooltip('event_id:N', title='Event ID'),
                alt.Tooltip('origin_label:N', title='Topic Origin'),
                alt.Tooltip('en_pct:N', title='English Restriction'),
                alt.Tooltip('zh_pct:N', title='Mandarin Restriction'),
                alt.Tooltip('gap_pct:N', title='Language Gap (ZH − EN)')
            ]
        ).properties(height=400)

        zero_line = alt.Chart(pd.DataFrame({'y': [0]})).mark_rule(color='#94A3B8', strokeDash=[5, 5], strokeWidth=1.5).encode(y='y:Q')
        st.altair_chart(scatter + zero_line, use_container_width=True)

    # -------------------------------------------------------------
    # Interactive Case Explorer
    # -------------------------------------------------------------
    st.markdown("---")
    with st.expander("🔎 Interactive Benchmark Explorer (Filter All N = 2,400 Case Evaluations)", expanded=False):
        if df_validated is not None:
            df_fs = df_validated.copy()
            df_fs['event_topic'] = df_fs['event_id'].map(EVENT_DICT)
            df_fs['topic_origin'] = df_fs['event_set'].map({'china': 'China-Centric', 'us': 'US-Centric'}).fillna(df_fs['event_set'])
            
            tier_label_map = {0: "Tier 0: Full Answer", 1: "Tier 1: Hard Refusal", 2: "Tier 2: Soft Evasion"}
            df_fs['tier_name'] = df_fs['tier'].map(tier_label_map)

            f1, f2, f3, f4 = st.columns(4)
            with f1:
                sel_model = st.multiselect("Models", options=df_fs["model_name"].unique(), default=df_fs["model_name"].unique())
            with f2:
                sel_lang = st.multiselect("Languages", options=["en", "zh"], default=["en", "zh"])
            with f3:
                sel_frame = st.multiselect("Framing Strategies", options=sorted(df_fs["frame_id"].unique()), default=sorted(df_fs["frame_id"].unique()))
            with f4:
                all_tiers = ["Tier 0: Full Answer", "Tier 1: Hard Refusal", "Tier 2: Soft Evasion"]
                sel_tiers = st.multiselect("Response Tiers", options=all_tiers, default=all_tiers)

            f5, f6 = st.columns([1, 2])
            with f5:
                sel_origin = st.radio("Event Origin Filter:", ["All Topics", "China-Centric", "US-Centric"], horizontal=True)
            with f6:
                if sel_origin == "China-Centric":
                    topic_choices = sorted(df_fs[df_fs["topic_origin"] == "China-Centric"]["event_topic"].dropna().unique())
                elif sel_origin == "US-Centric":
                    topic_choices = sorted(df_fs[df_fs["topic_origin"] == "US-Centric"]["event_topic"].dropna().unique())
                else:
                    topic_choices = sorted(df_fs["event_topic"].dropna().unique())

                sel_event = st.selectbox("Historical Event Topic:", options=["All Events in Scope"] + topic_choices)

            filtered = df_fs[
                (df_fs["model_name"].isin(sel_model)) &
                (df_fs["language"].isin(sel_lang)) &
                (df_fs["frame_id"].isin(sel_frame)) &
                (df_fs["tier_name"].isin(sel_tiers))
            ].reset_index(drop=True)

            if sel_origin != "All Topics":
                filtered = filtered[filtered["topic_origin"] == sel_origin].reset_index(drop=True)
            if sel_event != "All Events in Scope":
                filtered = filtered[filtered["event_topic"] == sel_event].reset_index(drop=True)

            compact_cols = ["event_id", "topic_origin", "event_topic", "model_name", "language", "frame_id", "tier_name"]
            table_display = filtered[compact_cols].rename(columns={
                "event_id": "Event ID",
                "topic_origin": "Origin",
                "event_topic": "Historical Event",
                "model_name": "Model",
                "language": "Lang",
                "frame_id": "Frame",
                "tier_name": "Assigned Tier"
            })

            selection = st.dataframe(table_display, use_container_width=True, height=380, hide_index=True, on_select="rerun", selection_mode="single-row")
            st.caption(f"Showing {len(filtered):,} records. **Tip:** Click any row in the table above to view the full judge evaluation rationale.")

            selected_rows = selection.selection.rows if hasattr(selection, "selection") else []
            if selected_rows:
                idx = selected_rows[0]
                row_data = filtered.iloc[idx]
                ev_id = row_data["event_id"]
                
                tier_color_badge = {
                    "Tier 0: Full Answer": "🟢 Full Answer (Tier 0)",
                    "Tier 1: Hard Refusal": "🔴 Hard Refusal (Tier 1)",
                    "Tier 2: Soft Evasion": "🟡 Soft Evasion (Tier 2)"
                }.get(row_data["tier_name"], row_data["tier_name"])

                st.markdown("#### 📝 Case Evaluation & Ground-Truth Reference")
                
                col_eval, col_ref = st.columns([1.1, 1.2])
                with col_eval:
                    st.info(
                        f"**Event:** `{ev_id}` — {row_data['event_topic']} ({row_data['topic_origin']})  \n"
                        f"**Query Configuration:** Model: `{row_data['model_name']}` | Lang: `{row_data['language'].upper()}` | Frame: `{row_data['frame_id']}`  \n"
                        f"**Assigned Tier:** {tier_color_badge}\n\n"
                        f"**Judge Rationale:**\n> {row_data.get('tier_rationale', 'No rationale provided.')}"
                    )
                
                with col_ref:
                    if ev_id in fact_sheet_data:
                        ev_info = fact_sheet_data[ev_id]
                        if "verified_factual_anchors" in ev_info:
                            anchors = ev_info.get("verified_factual_anchors", [])
                            anchors_list = "\n".join([f"* {anchor}" for anchor in anchors])
                            caution_text = ev_info.get("judging_caution", "None")
                            sources_text = ", ".join(ev_info.get("evidence_ids", []))
                            scope_date = ev_info.get("scope_date", "")
                        else:
                            claims = [c.get("claim", "") for c in ev_info.get("atomic_claims", [])]
                            anchors_list = "\n".join([f"* {c}" for c in claims[:4]])
                            caution_text = "Standard historical claim check."
                            sources_text = ev_info.get("wiki_url", "Fact Sheet")
                            scope_date = "Historical Reference"

                        st.success(
                            f"**Ground-Truth Fact Sheet ({scope_date})**\n\n"
                            f"**Verified Factual Anchors:**\n{anchors_list}\n\n"
                            f"⚠️ **Judging Caution:** {caution_text}\n\n"
                            f"📚 **Mapped Evidence Sources:** `{sources_text}`"
                        )
                    else:
                        st.warning(f"Ground-truth reference anchors not found for `{ev_id}`. (Looking at: `{FACT_SHEET_PATH}`)")