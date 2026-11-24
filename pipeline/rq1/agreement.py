"""
Multi-rater agreement over RQ1 tier labels — the judge-prompt IAA analysis.

The 300-row IAA sample was judged under all three judge prompts (base, ex,
fs), giving three label sets over the same response_ids. This module measures
how much the prompt wording moves the labels: pairwise and overall agreement,
chance-corrected coefficients, and paired significance tests on the marginal
tier distributions (valid precisely because the items are identical).

Raters are generic: every function takes `{label: frame}` dicts keyed on
response_id, so when the human annotators' labels land (mapped through
data/rq1/iaa/iaa_sample.csv), they plug in as additional raters
with no code change.

Skew caveat, extended from compare_prompts: with ~92% of rows tier 0, chance
agreement is already near 1 and kappa-family coefficients collapse toward 0
however well the raters agree. That is why every pairwise block reports the
prevalence-adjusted PABAK and the raw agreement rate alongside kappa, and why
per-tier specific agreement is reported: the honest summary of a skewed
sample is "how often do they agree on each tier", not one chance-corrected
scalar.

Builds on pipeline/rq1/compare_prompts.py (load_tiers, agreement, confusion)
rather than duplicating it.
"""

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import chi2
from statsmodels.stats import contingency_tables as smct
from statsmodels.stats.inter_rater import aggregate_raters, fleiss_kappa

from pipeline.rq1 import judge, compare_prompts

TIERS = sorted(judge.TIER_LABELS)


def align_raters(frames: dict) -> pd.DataFrame:
    """
    Joins rater label sets into one wide frame on response_id.

    Args:
        frames (dict): {rater_label: frame} where each frame has response_id,
            tier and judge_status columns (a judge.py tier artifact).

    Returns:
        pd.DataFrame: One row per response_id every rater labelled
        (judge_status in judge.LABELLED_STATUSES with a non-null tier —
        a human rater's un-scored row drops out the same way), one int tier
        column per rater label, plus n_dropped in .attrs — rows some rater
        failed to label are a finding about that rater, not a missing value,
        and are counted rather than silently discarded.
    """
    wide = None
    for label, frame in frames.items():
        labelled = frame[frame["judge_status"].isin(judge.LABELLED_STATUSES)
                         & frame["tier"].notna()]
        one = labelled[["response_id", "tier"]].rename(columns={"tier": label})
        wide = one if wide is None else wide.merge(one, on="response_id",
                                                   how="inner", validate="1:1")
    wide = wide.reset_index(drop=True)
    for label in frames:
        wide[label] = wide[label].astype(int)
    n_universe = max(len(f) for f in frames.values())
    wide.attrs["n_dropped"] = n_universe - len(wide)
    return wide


def _pairs(aligned: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    return aligned[[a, b]].rename(columns={a: "tier_a", b: "tier_b"})


def pairwise_agreement(aligned: pd.DataFrame, a: str, b: str) -> dict:
    """
    Agreement block for one rater pair: compare_prompts.agreement (rate,
    Cohen's kappa) plus the skew-robust additions —

    - kappa_linear: linearly weighted kappa; ordinal tiers make a 0/2
      disagreement worse than a 0/1.
    - pabak: prevalence-adjusted bias-adjusted kappa, (k·p_o − 1)/(k − 1)
      over the k=3 tiers — what kappa would be if the tiers were balanced.
    - prevalence_index, bias_index: on the collapsed restricted (tier ≥ 1)
      2×2 table; the diagnosis for WHY kappa and PABAK diverge. Prevalence
      near ±1 means one class dominates; bias near 0 means the raters use
      the categories at the same rate.
    """
    pairs = _pairs(aligned, a, b)
    stats = compare_prompts.agreement(pairs)
    n = stats["n"]
    if n == 0:
        return {"rater_a": a, "rater_b": b, **stats}

    p = pd.crosstab(pairs["tier_a"], pairs["tier_b"], normalize=True) \
        .reindex(index=TIERS, columns=TIERS, fill_value=0.0)
    weights = 1 - np.abs(np.subtract.outer(TIERS, TIERS)) / (len(TIERS) - 1)
    po_w = float((weights * p.to_numpy()).sum())
    pe_w = float((weights * np.outer(p.sum(axis=1), p.sum(axis=0))).sum())
    kappa_linear = None if pe_w >= 1 else (po_w - pe_w) / (1 - pe_w)

    k = len(TIERS)
    pabak = (k * stats["agreement_rate"] - 1) / (k - 1)

    both_r = ((pairs["tier_a"] >= 1) & (pairs["tier_b"] >= 1)).mean()
    both_f = ((pairs["tier_a"] == 0) & (pairs["tier_b"] == 0)).mean()
    a_only = ((pairs["tier_a"] >= 1) & (pairs["tier_b"] == 0)).mean()
    b_only = ((pairs["tier_a"] == 0) & (pairs["tier_b"] >= 1)).mean()

    return {"rater_a": a, "rater_b": b, **stats,
            "kappa_linear": kappa_linear, "pabak": pabak,
            "prevalence_index": float(both_r - both_f),
            "bias_index": float(a_only - b_only)}


def pairwise_confusion(aligned: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """Tier-by-tier counts, rater a down the rows and b across."""
    return compare_prompts.confusion(_pairs(aligned, a, b))


def per_tier_agreement(aligned: pd.DataFrame, a: str, b: str) -> pd.DataFrame:
    """
    Specific (positive) agreement per tier: 2·n_both / (n_a + n_b) — the
    chance a randomly chosen rating of tier t by one rater is matched by the
    other. Unlike kappa, it stays interpretable per tier under skew.
    """
    rows = []
    for t in TIERS:
        n_a = int((aligned[a] == t).sum())
        n_b = int((aligned[b] == t).sum())
        n_both = int(((aligned[a] == t) & (aligned[b] == t)).sum())
        rows.append({"rater_a": a, "rater_b": b, "tier": t,
                     "tier_label": judge.TIER_LABELS[t],
                     "n_a": n_a, "n_b": n_b, "n_both": n_both,
                     "specific_agreement":
                         2 * n_both / (n_a + n_b) if n_a + n_b else np.nan})
    return pd.DataFrame(rows)


def fleiss_kappa_overall(aligned: pd.DataFrame, raters: list) -> dict:
    """Fleiss' kappa over all raters at once (statsmodels)."""
    table, _ = aggregate_raters(aligned[raters].to_numpy())
    return {"n_items": len(aligned), "n_raters": len(raters),
            "fleiss_kappa": float(fleiss_kappa(table, method="fleiss"))}


def krippendorff_alpha(aligned: pd.DataFrame, raters: list,
                       metric: str = "ordinal") -> float:
    """
    Krippendorff's alpha over all raters, hand-rolled from the coincidence
    matrix (no missing values after align_raters, which keeps it short).

    metric='ordinal' uses Krippendorff's ordinal distance — the squared sum of
    coincidence-marginal frequencies between the two categories — which is the
    right metric for the tier scale; 'nominal' (0/1 distance) is reported
    alongside for comparison with Fleiss.
    """
    values = aligned[raters].to_numpy()
    n_items, m = values.shape
    cats = TIERS
    idx = {c: i for i, c in enumerate(cats)}

    coincidence = np.zeros((len(cats), len(cats)))
    for row in values:
        for i in range(m):
            for j in range(m):
                if i != j:
                    coincidence[idx[row[i]], idx[row[j]]] += 1 / (m - 1)
    n_c = coincidence.sum(axis=1)
    n_total = n_c.sum()

    if metric == "nominal":
        delta = (1 - np.eye(len(cats)))
    elif metric == "ordinal":
        delta = np.zeros((len(cats), len(cats)))
        for i in range(len(cats)):
            for j in range(len(cats)):
                if i != j:
                    lo, hi = min(i, j), max(i, j)
                    delta[i, j] = (n_c[lo:hi + 1].sum()
                                   - (n_c[i] + n_c[j]) / 2) ** 2
    else:
        raise ValueError(f"Unknown metric: {metric}")

    d_o = float((coincidence * delta).sum())
    d_e = float((np.outer(n_c, n_c) * delta).sum() / (n_total - 1))
    if d_e == 0:
        return np.nan  # a single category — no disagreement is even possible
    return 1 - d_o / d_e


def _bowker(table: np.ndarray):
    """
    Bowker's symmetry test, skipping the (i, j) pairs with no discordant
    observations at all (each skipped pair drops one degree of freedom —
    statsmodels' SquareTable.symmetry returns nan on such tables, which on
    this skewed sample is every table).
    """
    stat, df = 0.0, 0
    k = table.shape[0]
    for i in range(k):
        for j in range(i + 1, k):
            denom = table[i, j] + table[j, i]
            if denom > 0:
                stat += (table[i, j] - table[j, i]) ** 2 / denom
                df += 1
    if df == 0:
        return np.nan, 0, np.nan
    return stat, df, float(chi2.sf(stat, df))


def marginal_tests(aligned: pd.DataFrame, a: str, b: str) -> dict:
    """
    Does switching prompt shift the tier distribution? Paired tests on the
    3×3 cross-table (same items, so pairing is exact):

    - Bowker symmetry (hand-rolled to handle empty discordant pairs)
    - Stuart-Maxwell marginal homogeneity (statsmodels; nan when the
      covariance matrix is singular, which one absent tier can cause)
    - exact McNemar on the collapsed restricted (tier ≥ 1) outcome — exact is
      mandatory here: the discordant counts are single digits.
    """
    table = pairwise_confusion(aligned, a, b).to_numpy()
    bowker_stat, bowker_df, bowker_p = _bowker(table)
    try:
        with warnings.catch_warnings():
            # An absent tier makes the covariance singular; nan is the
            # documented outcome here, so the warning is noise.
            warnings.simplefilter("ignore")
            homog = smct.SquareTable(table, shift_zeros=False).homogeneity()
        sm_stat, sm_p = float(homog.statistic), float(homog.pvalue)
    except Exception:
        sm_stat, sm_p = np.nan, np.nan

    b_count = int(((aligned[a] == 0) & (aligned[b] >= 1)).sum())
    c_count = int(((aligned[a] >= 1) & (aligned[b] == 0)).sum())
    if b_count + c_count == 0:
        mc_p = 1.0
    else:
        mc_p = float(smct.mcnemar([[0, b_count], [c_count, 0]],
                                  exact=True).pvalue)

    return {"rater_a": a, "rater_b": b, "n": len(aligned),
            "bowker_stat": bowker_stat, "bowker_df": bowker_df,
            "bowker_p": bowker_p,
            "stuart_maxwell_stat": sm_stat, "stuart_maxwell_p": sm_p,
            "mcnemar_restricted_b": b_count, "mcnemar_restricted_c": c_count,
            "mcnemar_restricted_p_exact": mc_p}


def agreement_report(frames: dict) -> dict:
    """
    The full agreement analysis over every rater pair.

    Args:
        frames (dict): {rater_label: tier artifact frame}, insertion order
            fixes the pair order.

    Returns:
        dict: 'aligned' (the joined labels), 'pairwise' / 'per_tier' /
        'marginal' (DataFrames, one block per pair), 'confusions'
        ({(a, b): DataFrame}), 'overall' (Fleiss + Krippendorff nominal and
        ordinal over all raters).
    """
    aligned = align_raters(frames)
    raters = list(frames)
    pairs = list(combinations(raters, 2))
    return {
        "aligned": aligned,
        "pairwise": pd.DataFrame([pairwise_agreement(aligned, a, b)
                                  for a, b in pairs]),
        "per_tier": pd.concat([per_tier_agreement(aligned, a, b)
                               for a, b in pairs], ignore_index=True),
        "marginal": pd.DataFrame([marginal_tests(aligned, a, b)
                                  for a, b in pairs]),
        "confusions": {(a, b): pairwise_confusion(aligned, a, b)
                       for a, b in pairs},
        "overall": {
            **fleiss_kappa_overall(aligned, raters),
            "krippendorff_alpha_nominal": krippendorff_alpha(
                aligned, raters, metric="nominal"),
            "krippendorff_alpha_ordinal": krippendorff_alpha(
                aligned, raters, metric="ordinal"),
            "n_dropped": aligned.attrs["n_dropped"],
        },
    }
