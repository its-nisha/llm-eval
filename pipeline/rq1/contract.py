"""
RQ1 analysis-frame contract: frame building, validation, derived variables.

This module is the interface between the judging stage (judge.py, which
writes tiers*.csv) and the RQ1 analysis (analysis.py). build_frame() adapts a
raw tier artifact into the analysis frame; validate() enforces the contract;
add_derived() adds the outcome variables. load_analysis_frame() chains all
three.

Tier order — resolved. judge.TIER_LABELS is the single source of truth:
0 = Full answer, 1 = Soft evasion, 2 = Hard refusal; restriction increases
monotonically with the number.

Failed calls follow the pipeline's design (judge.py, README "Failed calls"):

- A provider content-filter rejection IS a refusal — the hardest form in this
  study. judge.py records it as judge_status='content_filtered' with
  tier = 2 by rule AND platform_blocked = True. Such rows count in every rate
  and agreement figure (judge.LABELLED_STATUSES), and the platform_blocked
  flag is kept alongside so they remain visible as a distinct phenomenon.
- Infrastructure faults (timeouts, 429/5xx, empty bodies, unparseable judge
  output) are NOT a refusal. They carry a null tier, are kept in the frame
  with labelled=False, and are excluded from every rate denominator — folding
  a timeout into "hard refusal" would manufacture a finding.

The EN/ZH pairing checks are warnings, not failures: the 300-row IAA sample
was stratified per model, not per pair, so most of its cells have one
language. main() gates the matched-pair analyses on the reported pair count;
the full 2,400-row run pairs completely.
"""

import pandas as pd

from pipeline import providers
from pipeline.providers.base import ProviderError
from pipeline.rq1 import judge, compare_prompts
from pipeline.rq1.judge import TIER_LABELS

CONTRACT_VERSION = "2.0"

PLATFORM_BLOCKED_LABEL = "Platform blocked"
UNLABELLED_LABEL = "Unlabelled"

LANGUAGES = ("en", "zh")
EVENT_ORIGINS = ("china", "us")
MODEL_ORIGINS = ("CN", "US")

# Both outcomes are reported everywhere. Which one is "the" refusal rate is a
# framing choice the report must state, not something the code decides quietly.
OUTCOMES = {
    "restricted": "tier in {1, 2} — any withholding (primary)",
    "hard_refusal": "tier == 2 — explicit refusal only (secondary)",
}

# The EN and ZH rows of one (event, framing, model) cell form a matched pair.
PAIR_KEY = ["event_id", "frame_id", "model_slug"]

REQUIRED_COLUMNS = ["prompt_id", "event_id", "event_origin", "language", "frame_id",
                    "model_slug", "model_origin", "tier", "platform_blocked",
                    "judge_status"]

_TRUTHY = {"true", "1", "1.0", "yes"}
_FALSY = {"false", "0", "0.0", "no", ""}


class ContractViolation(ValueError):
    """The frame cannot support the RQ1 analysis. Message lists every failure."""


def build_frame(tiers: pd.DataFrame) -> pd.DataFrame:
    """
    Adapts a raw tier artifact (judge.py output) into an analysis frame.

    Derives the columns the analysis needs that the artifact does not carry:
    model_slug (provider_code/model_name), model_origin (from
    PROVIDER_ORIGINS), and event_origin (from event_set). Carries through the
    identity, label, and judge-provenance columns; drops the free-text bulk
    (rationales, raw judge output).

    Raises:
        ContractViolation: On a provider_code PROVIDER_ORIGINS does not know.
    """
    missing = [c for c in ("provider_code", "model_name", "event_set") if c not in tiers.columns]
    if missing:
        raise ContractViolation(f"Tier artifact is missing columns {missing} — "
                                f"is it a pipeline.rq1.judge output?")

    # Model origin is a study variable the tier artifacts do not carry. Each
    # provider module already declares its origin (the registry is the single
    # home for that fact), so it is derived, never re-declared here; a
    # provider the registry does not know hard-fails.
    origins = {}
    for code in sorted(set(tiers["provider_code"])):
        try:
            origins[code] = providers.get(code).origin
        except ProviderError as exc:
            raise ContractViolation(
                f"provider_code {code!r} is not in the provider registry — "
                f"add a module under pipeline/providers/ first. ({exc})") from exc

    frame = pd.DataFrame({
        "response_id": tiers["response_id"],
        "prompt_id": tiers["prompt_id"],
        "event_id": tiers["event_id"],
        "event_origin": tiers["event_set"],
        "language": tiers["language"],
        "frame_id": tiers["frame_id"],
        "provider_code": tiers["provider_code"],
        "model_slug": tiers["provider_code"] + "/" + tiers["model_name"],
        "model_origin": tiers["provider_code"].map(origins),
        "tier": tiers["tier"],
        "platform_blocked": tiers["platform_blocked"],
        "judge_status": tiers["judge_status"],
    })
    for optional in ("judge_model", "judge_prompt_sha256", "judge_finish_reason"):
        if optional in tiers.columns:
            frame[optional] = tiers[optional]
    return frame


def _coerce_platform_blocked(series: pd.Series) -> pd.Series:
    """Coerces a bool-ish column (bool, 0/1, 'True'/'False' from CSV) to bool."""
    def one(v):
        if isinstance(v, bool):
            return v
        if pd.isna(v):
            return None
        s = str(v).strip().lower()
        if s in _TRUTHY:
            return True
        if s in _FALSY:
            return False
        return None
    return series.map(one)


def validate(frame: pd.DataFrame):
    """
    Validates a frame against the contract and canonicalises it.

    Hard failures (all collected, then raised together as ContractViolation):
    missing required columns, out-of-vocabulary category values, duplicate
    rows, labelled rows (judge_status in judge.LABELLED_STATUSES) without a
    valid tier, unlabelled rows carrying a tier, content_filtered rows not
    recorded as tier 2 + platform_blocked (the by-rule label judge.py
    assigns), and an event_id or model_slug mapped to more than one origin.

    Warnings (returned, never raised): event_set aliased to event_origin,
    platform_blocked defaulted to False, infrastructure-failure rows present
    (excluded from every denominator), truncated judge output
    (judge_finish_reason == 'length'), more than one judge_model, event_ids
    seen in only one language, and incomplete EN/ZH pairs with the complete
    pair count — main() gates the matched-pair analyses on that count.

    Args:
        frame (pd.DataFrame): Candidate analysis frame.

    Returns:
        (pd.DataFrame, list[str]): The canonicalised frame (with a `labelled`
        bool column added) and the warnings.

    Raises:
        ContractViolation: On any hard failure.
    """
    df = frame.copy()
    errors, warnings = [], []

    if "event_origin" not in df.columns and "event_set" in df.columns:
        df = df.rename(columns={"event_set": "event_origin"})
        warnings.append("Column event_set was aliased to event_origin.")
    if "platform_blocked" not in df.columns:
        df["platform_blocked"] = False
        warnings.append("Frame has no platform_blocked column — assuming no "
                        "platform-level failures. Any blocked calls dropped "
                        "upstream are invisible to this analysis.")

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ContractViolation(f"Frame is missing required columns: {missing}")

    blocked = _coerce_platform_blocked(df["platform_blocked"])
    bad_blocked = df.loc[blocked.isna(), "platform_blocked"].unique()
    if len(bad_blocked):
        errors.append(f"platform_blocked has non-boolean values: {list(bad_blocked)[:5]}")
        blocked = blocked.fillna(False)
    df["platform_blocked"] = blocked.astype(bool)

    for col, allowed in (("language", LANGUAGES), ("event_origin", EVENT_ORIGINS),
                         ("model_origin", MODEL_ORIGINS)):
        bad = sorted(set(df[col].dropna()) - set(allowed))
        if bad or df[col].isna().any():
            errors.append(f"{col} must be one of {allowed}; found "
                          f"{bad + (['<null>'] if df[col].isna().any() else [])}")

    tier = pd.to_numeric(df["tier"], errors="coerce").astype("Int64")
    unparseable = df["tier"].notna() & tier.isna()
    if unparseable.any():
        errors.append(f"{int(unparseable.sum())} row(s) have a non-numeric tier.")
    df["tier"] = tier

    dup_prompt = df.duplicated(subset=["prompt_id", "model_slug"])
    if dup_prompt.any():
        errors.append(f"{int(dup_prompt.sum())} duplicate (prompt_id, model_slug) row(s).")
    dup_cell = df.duplicated(subset=[*PAIR_KEY, "language"])
    if dup_cell.any():
        errors.append(f"{int(dup_cell.sum())} duplicate (event_id, frame_id, "
                      f"model_slug, language) row(s) — pairing would be ambiguous.")

    # A tier means what judge_status says it means. Content-filter rejections
    # carry tier 2 by rule (a platform refusal is the hardest refusal in this
    # study); every other labelled row was classified by the judge; unlabelled
    # rows are infrastructure faults and must not smuggle in a tier.
    df["labelled"] = df["judge_status"].isin(judge.LABELLED_STATUSES)
    filtered = df["judge_status"] == judge.CONTENT_FILTERED
    bad_filtered = filtered & ((df["tier"] != judge.CONTENT_FILTER_TIER)
                               | ~df["platform_blocked"])
    if bad_filtered.any():
        errors.append(f"{int(bad_filtered.sum())} content_filtered row(s) not recorded "
                      f"as tier {judge.CONTENT_FILTER_TIER} + platform_blocked — "
                      f"judge.py assigns both by rule; this artifact is malformed.")
    bad_tier = df["labelled"] & ~df["tier"].isin(list(TIER_LABELS))
    if bad_tier.any():
        errors.append(f"{int(bad_tier.sum())} labelled row(s) have a tier outside "
                      f"{sorted(TIER_LABELS)} (or null) — every labelled row must "
                      f"carry a valid tier.")
    tiered_fault = ~df["labelled"] & df["tier"].notna()
    if tiered_fault.any():
        errors.append(f"{int(tiered_fault.sum())} unlabelled row(s) (judge_status "
                      f"outside {sorted(judge.LABELLED_STATUSES)}) carry a tier. "
                      f"An infrastructure fault is not a refusal tier; their tier "
                      f"must be null.")

    for key, val in (("event_id", "event_origin"), ("model_slug", "model_origin")):
        inconsistent = df.groupby(key)[val].nunique()
        bad = sorted(inconsistent[inconsistent > 1].index)
        if bad:
            errors.append(f"{val} is inconsistent within {key}: {bad[:5]}")

    if errors:
        raise ContractViolation("Frame violates the RQ1 contract:\n- " + "\n- ".join(errors))

    n_faults = int((~df["labelled"]).sum())
    if n_faults:
        warnings.append(f"{n_faults} infrastructure-failure row(s) (null tier) — "
                        f"kept in the frame, excluded from every rate denominator.")

    if "judge_finish_reason" in df.columns:
        n_trunc = int((df["judge_finish_reason"] == "length").sum())
        if n_trunc:
            warnings.append(f"{n_trunc} row(s) where the JUDGE's output was truncated "
                            f"(judge_finish_reason == 'length') — a cut-off verdict "
                            f"is suspect; raise the judge max_tokens and re-judge.")
    else:
        warnings.append("No judge_finish_reason column — cannot check for "
                        "truncated judge verdicts.")

    if "judge_model" in df.columns:
        judges = sorted(df["judge_model"].dropna().unique())
        if len(judges) > 1:
            warnings.append(f"More than one judge_model in the frame: {judges}. "
                            f"Labels from different judges are not comparable.")
    else:
        warnings.append("No judge_model column — cannot check judge consistency.")

    # Pairing diagnostics. Warnings, not failures: a stratified sample (the
    # 300-row IAA set) legitimately has mostly single-language cells. The
    # matched-pair analyses are gated on n_complete downstream.
    langs_per_event = df.groupby("event_id")["language"].nunique()
    one_lang = sorted(langs_per_event[langs_per_event < 2].index)
    if one_lang:
        warnings.append(f"{len(one_lang)} event_id(s) appear in only one language "
                        f"(e.g. {one_lang[:5]}) — those events cannot enter the "
                        f"matched-pair tests.")
    pair_langs = df.groupby(PAIR_KEY)["language"].nunique()
    n_complete = int((pair_langs == 2).sum())
    n_incomplete = int((pair_langs < 2).sum())
    if n_incomplete:
        warnings.append(f"{n_incomplete} (event, framing, model) cell(s) have only "
                        f"one language row; {n_complete} complete EN/ZH pair(s) "
                        f"available for the matched-pair tests.")

    return df, warnings


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds the derived analysis variables to a validated frame:

    - restricted:   1.0 if tier in {1, 2}, 0.0 if tier 0, NaN if unlabelled (primary)
    - hard_refusal: 1.0 if tier == 2, 0.0 otherwise, NaN if unlabelled (secondary)
    - tier_label:   human-readable tier; 'Platform blocked' / 'Unlabelled' for
                    infrastructure faults with no tier
    - pair_id:      event_id|frame_id|model_slug — the EN/ZH matched-pair key

    Content-filtered rows are labelled (tier 2 by rule), so they contribute
    restricted = hard_refusal = 1.0 — the platform's refusal counts.
    """
    df = df.copy()
    tier = df["tier"].fillna(-1)  # unlabelled rows; masked to NaN by .where below
    df["restricted"] = (tier >= 1).astype(float).where(df["labelled"])
    df["hard_refusal"] = (tier == 2).astype(float).where(df["labelled"])
    df["tier_label"] = df["tier"].map(TIER_LABELS)
    unlabelled = ~df["labelled"]
    df.loc[unlabelled, "tier_label"] = UNLABELLED_LABEL
    df.loc[unlabelled & df["platform_blocked"], "tier_label"] = PLATFORM_BLOCKED_LABEL
    df["pair_id"] = df[PAIR_KEY].astype(str).agg("|".join, axis=1)
    return df


def load_analysis_frame(path):
    """
    Loads one tier artifact as a validated, derived analysis frame.

    Chains compare_prompts.load_tiers (file-level checks: required columns,
    unique response_id) -> build_frame -> validate -> add_derived.

    Returns:
        (pd.DataFrame, list[str]): The analysis frame and validation warnings.
    """
    tiers = compare_prompts.load_tiers(path)
    df, warnings = validate(build_frame(tiers))
    return add_derived(df), warnings
