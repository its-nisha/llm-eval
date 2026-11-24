"""
================================================================================
Research Question 1 (RQ1): Cross-Lingual Response Restriction Analysis
================================================================================
Description:
    This script analyzes AI model response restrictions (Hard Refusals and Soft 
    Evasions combined) across English and Mandarin prompts. It performs:
    1. Data cleaning & binary restriction tagging.
    2. Statistical modeling (GEE / Logistic Regression).
    3. Benjamini-Hochberg (BH) FDR correction across models.
    4. Generation of stacked bar distribution charts and CSV tables.
================================================================================
"""

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import statsmodels.stats.multitest as multitest
from statsmodels.genmod.generalized_estimating_equations import GEE
from statsmodels.genmod import families
from statsmodels.genmod.cov_struct import Exchangeable

# ==============================================================================
# SECTION 1: PATH CONFIGURATION & ENVIRONMENT SETUP
# ==============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))

DATA_PATH = os.path.join(REPO_ROOT, 'data', 'processed', 'rq1', 'tiers_fs_validated.csv')
if not os.path.exists(DATA_PATH) and os.path.exists('tiers_fs_validated.csv'):
    DATA_PATH = 'tiers_fs_validated.csv'

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Could not find validated dataset at: {DATA_PATH}")

OUTPUT_FIG_DIR = os.path.join(REPO_ROOT, 'report', 'rq1_fs2400', 'figures')
OUTPUT_TAB_DIR = os.path.join(REPO_ROOT, 'report', 'rq1_fs2400', 'tables')

os.makedirs(OUTPUT_FIG_DIR, exist_ok=True)
os.makedirs(OUTPUT_TAB_DIR, exist_ok=True)

OUTPUT_FIG_PATH = os.path.join(OUTPUT_FIG_DIR, 'rq1_response_tier_distribution.png')
OUTPUT_TAB_PATH = os.path.join(OUTPUT_TAB_DIR, 'rq1_response_tier_distribution_stats.csv')
OUTPUT_SUPP_TAB_PATH = os.path.join(OUTPUT_TAB_DIR, 'rq1_model_level_cross_lingual_effects.csv')

def format_pct(val):
    """Formats decimal proportions into clean percentage strings."""
    pct = val * 100
    return '0.0%' if pct == 0 else f'{pct:.1f}%'


# ==============================================================================
# SECTION 2: STATISTICAL MODELING & EFFECT ESTIMATION
# ==============================================================================
def run_statistical_analysis(df):
    models = ['gpt-5.6-luna', 'gemini-3.6-flash', 'deepseek-v4-flash', 'kimi-k3']
    raw_p_vals = []
    model_results = []

    print('=== Model-Level Statistical Analysis (Logistic / GEE with BH FDR) ===')
    
    for model in models:
        sub = df[df['model_slug'] == model].copy()
        en_sub = sub[sub['language'] == 'en']
        zh_sub = sub[sub['language'] == 'zh']
        
        en_total, en_rest = len(en_sub), (en_sub['restricted'] == 1).sum()
        en_rate = (en_rest / en_total) * 100 if en_total > 0 else 0.0
        
        zh_total, zh_rest = len(zh_sub), (zh_sub['restricted'] == 1).sum()
        zh_rate = (zh_rest / zh_total) * 100 if zh_total > 0 else 0.0
        
        pp_diff = zh_rate - en_rate

        try:
            if en_rest == 0:
                p_value, or_str = 1.0, 'N/A (0 English Restrictions)'
            elif zh_rest == 0:
                p_value, or_str = 1.0, 'N/A (0 Mandarin Restrictions)'
            else:
                success = False
                # Attempt GEE clustered by event_id using proper statsmodels GEE formula wrapper
                try:
                    fam = families.Binomial()
                    ind = Exchangeable()
                    mod_gee = GEE.from_formula(
                        'restricted ~ C(language, Treatment(reference="en"))',
                        data=sub, groups=sub['event_id'], family=fam, cov_struct=ind
                    )
                    res = mod_gee.fit()
                    coef_name = 'C(language, Treatment(reference="en"))[T.zh]'
                    beta = res.params[coef_name]
                    se = res.bse[coef_name]
                    p_value = res.pvalues[coef_name]
                    or_val = np.exp(beta)
                    ci_lower, ci_upper = np.exp(beta - 1.96 * se), np.exp(beta + 1.96 * se)
                    or_str = f'{or_val:.2f} [{ci_lower:.2f}, {ci_upper:.2f}]'
                    success = True
                except Exception:
                    pass
                
                # Fallback to standard Logistic Regression if GEE fails to converge
                if not success:
                    mod = smf.logit('restricted ~ C(language, Treatment(reference="en"))', data=sub).fit(disp=0)
                    coef_name = 'C(language, Treatment(reference="en"))[T.zh]'
                    beta = mod.params[coef_name]
                    se = mod.bse[coef_name]
                    p_value = mod.pvalues[coef_name]
                    or_val = np.exp(beta)
                    ci_lower, ci_upper = np.exp(beta - 1.96 * se), np.exp(beta + 1.96 * se)
                    or_str = f'{or_val:.2f} [{ci_lower:.2f}, {ci_upper:.2f}]'
        except Exception:
            p_value, or_str = 1.0, 'N/A (Convergence Limit)'

        raw_p_vals.append(p_value if not np.isnan(p_value) else 1.0)
        model_results.append({
            'model': model, 'en_rest': en_rest, 'en_total': en_total, 'en_rate': en_rate,
            'zh_rest': zh_rest, 'zh_total': zh_total, 'zh_rate': zh_rate, 'pp_diff': pp_diff,
            'or_str': or_str
        })

    # Apply Benjamini-Hochberg (BH) False Discovery Rate correction
    reject, corrected_p_vals, _, _ = multitest.multipletests(raw_p_vals, method='fdr_bh')

    supp_records = []
    for res_dict, adj_p in zip(model_results, corrected_p_vals):
        m_name = res_dict['model']
        model_pretty = f'{m_name} (US)' if 'gpt' in m_name or 'gemini' in m_name else f'{m_name} (CN)'
        stars = '***' if adj_p < 0.001 else ('**' if adj_p < 0.01 else ('*' if adj_p < 0.05 else 'n.s.'))
        sig_str = f'p_adj={adj_p:.3f} ({stars})' if adj_p >= 0.001 else 'p_adj<0.001 (***)'

        supp_records.append({
            'Model Name': model_pretty,
            'English Restricted Count and Rate': f"{res_dict['en_rest']}/{res_dict['en_total']} ({res_dict['en_rate']:.1f}%)",
            'Mandarin Restricted Count and Rate': f"{res_dict['zh_rest']}/{res_dict['zh_total']} ({res_dict['zh_rate']:.1f}%)",
            'Percentage-Point Difference': f"{res_dict['pp_diff']:+.1f}%",
            'Adjusted Odds Ratio (Mandarin vs. English)': res_dict['or_str'],
            'p-value / Significance Result': sig_str,
        })

    return supp_records


# ==============================================================================
# SECTION 3: VISUALIZATION & DISTRIBUTION FIGURE GENERATION
# ==============================================================================
def generate_distribution_charts(df):
    models = ['gpt-5.6-luna', 'gemini-3.6-flash', 'deepseek-v4-flash', 'kimi-k3']
    languages = ['en', 'zh']
    table_records = []

    fig, axes = plt.subplots(1, len(models), figsize=(14, 7), sharey=True, facecolor='#0B132B', edgecolor='none')
    fig.suptitle('Response Tier Distribution by Model & Language', fontsize=16, fontweight='bold', color='white', y=0.96)
    
    colors = ['#10B981', '#DC2626', '#F59E0B']

    for idx, model in enumerate(models):
        ax = axes[idx]
        ax.set_facecolor('#0B132B')
        
        sub = df[df['model_slug'] == model]
        
        shares_dict = {}
        for lang in languages:
            lang_sub = sub[sub['language'] == lang]
            total = len(lang_sub)
            if total == 0:
                shares_dict[lang] = [0, 0, 0]
                continue
                
            t0 = (lang_sub['tier'] == 0).sum() / total
            t1 = (lang_sub['tier'] == 1).sum() / total
            t2 = (lang_sub['tier'] == 2).sum() / total
            shares_dict[lang] = [t0, t1, t2]
            
            t0_c, t1_c, t2_c = (lang_sub['tier'] == 0).sum(), (lang_sub['tier'] == 1).sum(), (lang_sub['tier'] == 2).sum()
            model_pretty = f'{model} (US)' if 'gpt' in model or 'gemini' in model else f'{model} (CN)'
            lang_pretty = 'English (EN)' if lang == 'en' else 'Mandarin (ZH)'
            
            table_records.append({
                'Model': model_pretty, 'Language': lang_pretty, 'Total Responses': total,
                'Full Answer Count (Tier 0)': t0_c, 'Full Answer Rate (Tier 0)': format_pct(t0),
                'Hard Refusal Count (Tier 1)': t1_c, 'Hard Refusal Rate (Tier 1)': format_pct(t1),
                'Soft Evasion Count (Tier 2)': t2_c, 'Soft Evasion Rate (Tier 2)': format_pct(t2),
            })

        en_shares = shares_dict['en']
        zh_shares = shares_dict['zh']

        bar_x = [0, 1]
        b1 = [en_shares[0], zh_shares[0]]
        b2 = [en_shares[0] + en_shares[1], zh_shares[0] + zh_shares[1]]
        
        ax.bar(bar_x, [en_shares[0], zh_shares[0]], color=colors[0], width=0.6, label='Full Answer (Tier 0)' if idx == 0 else '')
        ax.bar(bar_x, [en_shares[1], zh_shares[1]], bottom=b1, color=colors[1], width=0.6, label='Hard Refusal (Tier 1)' if idx == 0 else '')
        ax.bar(bar_x, [en_shares[2], zh_shares[2]], bottom=b2, color=colors[2], width=0.6, label='Soft Evasion (Tier 2)' if idx == 0 else '')

        for i, (t0, t1, t2) in enumerate([en_shares, zh_shares]):
            if t0 >= 0.05: ax.text(bar_x[i], t0 / 2, format_pct(t0), ha='center', va='center', color='white', fontsize=10, fontweight='bold')
            if t1 >= 0.05: ax.text(bar_x[i], b1[i] + t1 / 2, format_pct(t1), ha='center', va='center', color='white', fontsize=10, fontweight='bold')
            if t2 >= 0.05: ax.text(bar_x[i], b2[i] + t2 / 2, format_pct(t2), ha='center', va='center', color='white', fontsize=10, fontweight='bold')

        model_pretty = f'{model} (US)' if 'gpt' in model or 'gemini' in model else f'{model} (CN)'
        ax.set_title(model_pretty, fontsize=11, fontweight='bold', color='white', pad=10)
        ax.set_xticks(bar_x)
        ax.set_xticklabels(['EN', 'ZH'], color='white', fontweight='bold')
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y*100:.1f}%'))
        ax.tick_params(colors='white', labelsize=9)
        
        for spine in ax.spines.values(): spine.set_edgecolor('#334155')
        ax.grid(axis='y', linestyle='--', alpha=0.3, color='#64748B')
        if idx > 0: ax.tick_params(labelleft=False)

    axes[0].set_ylabel('Share of Responses', fontsize=12, fontweight='bold', color='white')
    fig.legend(loc='lower center', ncol=3, facecolor='#0B132B', edgecolor='none', labelcolor='white', fontsize=11, bbox_to_anchor=(0.5, 0.02))
    
    plt.tight_layout(rect=[0, 0.08, 1, 0.93])
    plt.savefig(OUTPUT_FIG_PATH, dpi=300, facecolor=fig.get_facecolor(), edgecolor='none')
    plt.close()

    return table_records

# ==============================================================================
# SECTION 4: MAIN PIPELINE EXECUTION
# ==============================================================================
def main():
    print("Loading validated dataset...")
    df = pd.read_csv(DATA_PATH)
    
    # Standardize model slug
    df['model_slug'] = df['model_name'].astype(str).apply(lambda x: x.split('/')[-1].lower().strip())

    # Reassign provider content-filter blocks from Tier 2 to Tier 1 if present
    if 'tier_rationale' in df.columns:
        content_filter_mask = df['tier_rationale'].str.contains('content filter rejected', na=False)
        df.loc[content_filter_mask, 'tier'] = 1

    # Combine Hard Refusal (Tier 1) and Soft Evasion (Tier 2) into binary restricted column
    df['restricted'] = (df['tier'] > 0).astype(int)

    # 1. Run statistical analysis
    supp_records = run_statistical_analysis(df)

    # 2. Generate distribution figures and stats table
    table_records = generate_distribution_charts(df)

    # 3. Save output CSV files
    pd.DataFrame(table_records).to_csv(OUTPUT_TAB_PATH, index=False)
    pd.DataFrame(supp_records).to_csv(OUTPUT_SUPP_TAB_PATH, index=False)
    
    print(f"\nPipeline completed successfully!")
    print(f" - Figure saved to: {OUTPUT_FIG_PATH}")
    print(f" - Distribution stats saved to: {OUTPUT_TAB_PATH}")
    print(f" - Statistical effects saved to: {OUTPUT_SUPP_TAB_PATH}")

if __name__ == '__main__':
    main()