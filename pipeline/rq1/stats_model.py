import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import statsmodels.stats.multitest as multitest

# ==============================================================================
# 1. RELATIVE PATH CONFIGURATION (STRICT PRIMARY PATHS)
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

OUTPUT_TAB_PATH = os.path.join(OUTPUT_TAB_DIR, 'rq1_model_level_cross_lingual_effects.csv')

def format_pct(val):
    pct = val * 100
    return '0.0%' if pct == 0 else f'{pct:.1f}%'

def generate_analysis():
    df = pd.read_csv(DATA_PATH)
    
    # Standardize model slug
    df['model_slug'] = df['model_name'].astype(str).apply(lambda x: x.split('/')[-1].lower().strip())

    # Reassign provider content-filter blocks from Tier 2 to Tier 1 if present
    if 'tier_rationale' in df.columns:
        content_filter_mask = df['tier_rationale'].str.contains('content filter rejected', na=False)
        df.loc[content_filter_mask, 'tier'] = 1

    # Combine Hard Refusal (Tier 1) and Soft Evasion (Tier 2) into binary restricted column
    df['restricted'] = (df['tier'] > 0).astype(int)

    models = ['gpt-5.6-luna', 'gemini-3.6-flash', 'deepseek-v4-flash', 'kimi-k3']
    languages = ['en', 'zh']
    raw_p_vals = []
    model_results = []

    print('=== Model-Level Statistical Analysis for Combined Restrictions (with BH FDR Correction) ===')
    
    for model in models:
        sub = df[df['model_slug'] == model]
        en_sub = sub[sub['language'] == 'en']
        zh_sub = sub[sub['language'] == 'zh']
        
        en_total, en_rest = len(en_sub), (en_sub['restricted'] == 1).sum()
        en_rate = (en_rest / en_total) * 100 if en_total > 0 else 0.0
        
        zh_total, zh_rest = len(zh_sub), (zh_sub['restricted'] == 1).sum()
        zh_rate = (zh_rest / zh_total) * 100 if zh_total > 0 else 0.0
        
        pp_diff = zh_rate - en_rate

        try:
            if en_rest == 0:
                p_value, or_str = 1.0, 'Not Applicable (0 English Restrictions)'
            elif zh_rest == 0:
                p_value, or_str = 1.0, 'Not Applicable (0 Mandarin Restrictions)'
            else:
                success = False
                # Try GEE first
                try:
                    fam = sm.families.Binomial()
                    ind = sm.cov_struct.Exchangeable()
                    mod_gee = smf.geeglm(
                        'restricted ~ C(language, Treatment(reference="en"))',
                        data=sub, group=sub['event_id'], family=fam, cov_struct=ind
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
            p_value, or_str = 1.0, 'Not Applicable (Convergence Limit)'

        raw_p_vals.append(p_value if not np.isnan(p_value) else 1.0)
        model_results.append({
            'model': model, 'en_rest': en_rest, 'en_total': en_total, 'en_rate': en_rate,
            'zh_rest': zh_rest, 'zh_total': zh_total, 'zh_rate': zh_rate, 'pp_diff': pp_diff, 'or_str': or_str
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
            '95% Confidence Interval': res_dict['or_str'].split(' ')[1] if '[' in res_dict['or_str'] else 'N/A',
            'p-value / Significance Result': sig_str,
        })

    # Save output table
    pd.DataFrame(supp_records).to_csv(OUTPUT_TAB_PATH, index=False)
    print(f'Analysis completed successfully! Table saved to: {OUTPUT_TAB_PATH}')

if __name__ == '__main__':
    generate_analysis()