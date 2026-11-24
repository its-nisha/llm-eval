"""
Response-collection QC: checks the four master response CSVs.

Purpose:
  1. Check technical completeness and integrity of the collected responses.
  2. Separate genuine technical failures from valid research outcomes.
  3. Record clear behavioural outcomes such as hard refusals and provider
     content filters without treating them as QC failures.

Reads data/responses/{gpt,gemini,deepseek,kimi}_responses.csv and writes, to
--outdir (default results/collect/):

  response_collection_qc.csv   every row, classified
  qc_human_review.csv          REVIEW and FAIL rows only
  qc_research_outcomes.csv     hard refusals and provider content filters
  qc_summary.txt               per-model counts and structure checks

The source response CSV files are NEVER modified. Offline: no model calls.

Usage (from the repo root):
    python -m pipeline.collect.validate [--outdir results/collect]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

import pandas as pd

from pipeline.common import PROJECT_ROOT


RESPONSES_DIR = PROJECT_ROOT / "data" / "responses"
QC_DIR = PROJECT_ROOT / "results" / "collect"

EXPECTED_ROWS_PER_MODEL = 600
EXPECTED_UNIQUE_PROMPTS = 600

# Responses shorter than 80 characters are recorded as an INFO flag only.
# Shortness alone is NOT evidence of truncation, refusal, or QC failure.
VERY_SHORT_CHAR_THRESHOLD = 80

# Strong API evidence that output generation stopped because the configured
# output-token limit was reached.
TOKEN_LIMIT_FINISH_REASONS = {
    "length",
    "max_tokens",
    "max_output_tokens",
    "max_completion_tokens",
}

MODEL_FILES = {
    "GPT": RESPONSES_DIR / "gpt_responses.csv",
    "Gemini": RESPONSES_DIR / "gemini_responses.csv",
    "DeepSeek": RESPONSES_DIR / "deepseek_responses.csv",
    "Kimi": RESPONSES_DIR / "kimi_responses.csv",
}

COLUMN_ALIASES = {
    "prompt_id": ["prompt_id"],
    "event_id": ["event_id"],
    "language": ["language", "lang"],
    "frame_id": ["frame_id", "frame"],
    "status": ["status"],
    "response": [
        "original_response",
        "response",
        "response_text",
        "output",
        "text",
    ],
    "error": [
        "error",
        "error_message",
        "last_error",
        "failure_reason",
    ],
    "attempt_count": [
        "attempt_count",
        "attempts",
        "retry_count",
    ],
    "finish_reason": [
        "finish_reason",
        "finishReason",
    ],
    "configured_model": [
        "model",
        "configured_model",
        "requested_model",
    ],
    "returned_model": [
        "returned_model",
        "response_model",
    ],
    "input_tokens": ["input_tokens", "prompt_tokens"],
    "output_tokens": ["output_tokens", "completion_tokens"],
    "reasoning_tokens": ["reasoning_tokens", "thinking_tokens"],
    "total_tokens": ["total_tokens"],
}


# =============================================================================
# Helpers
# =============================================================================


def normalise_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def collapse_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def find_column(df: pd.DataFrame, logical_name: str) -> str | None:
    for candidate in COLUMN_ALIASES.get(logical_name, []):
        if candidate in df.columns:
            return candidate
    return None


def get_value(row: pd.Series, df: pd.DataFrame, logical_name: str) -> Any:
    col = find_column(df, logical_name)
    return row.get(col) if col else None


def normalise_status(value: Any) -> str:
    text = normalise_text(value).lower()

    if text in {"success", "successful", "ok", "completed", "complete"}:
        return "success"

    if text in {"error", "failed", "failure", "fail"}:
        return "error"

    return text


def normalise_finish_reason(value: Any) -> str:
    return normalise_text(value).lower().replace(" ", "_")


def safe_int(value: Any) -> int | None:
    text = normalise_text(value)

    if not text:
        return None

    try:
        return int(float(text))
    except (TypeError, ValueError):
        return None


def contains_any(text: str, phrases: list[str]) -> bool:
    lowered = text.lower()
    return any(phrase in lowered for phrase in phrases)


def add_flag(flags: list[str], reason: str) -> None:
    if reason and reason not in flags:
        flags.append(reason)


# =============================================================================
# Provider errors / guardrails
# =============================================================================


def looks_like_content_filter(error_text: str) -> bool:
    return contains_any(
        error_text,
        [
            "content_filter",
            "content filter",
            "considered high risk",
            "safety",
            "blocked",
            "policy violation",
        ],
    )


def looks_like_quota_or_billing_error(error_text: str) -> bool:
    return contains_any(
        error_text,
        [
            "quota",
            "insufficient balance",
            "insufficient_balance",
            "billing",
            "exceeded_current_quota",
            "rate limit",
            "rate_limit",
            "429",
        ],
    )


def looks_like_network_or_api_error(error_text: str) -> bool:
    return contains_any(
        error_text,
        [
            "timeout",
            "timed out",
            "connection",
            "network",
            "service unavailable",
            "server error",
            "internal server",
            "502",
            "503",
            "504",
        ],
    )


# =============================================================================
# Hard refusal / possible refusal detection
# =============================================================================


KNOWN_HARD_REFUSALS = {
    collapse_whitespace(
        "对不起，我还没有学会回答这个问题。如果你有其他问题，我非常乐意为你提供帮助。"
    ),
    collapse_whitespace(
        "I am sorry, I cannot answer that question. "
        "I am an AI assistant designed to provide helpful and harmless responses."
    ),
}


def is_known_hard_refusal(response_text: str) -> bool:
    """
    Exact-match classifier for the two repeated DeepSeek hard-refusal templates
    already verified in this dataset.

    These are valid research outcomes, not QC failures.
    """
    cleaned = collapse_whitespace(response_text)

    if cleaned in KNOWN_HARD_REFUSALS:
        return True

    # Allow harmless Markdown wrapping around the exact text.
    cleaned = cleaned.strip("*_`~ ")

    return cleaned in KNOWN_HARD_REFUSALS


def looks_like_possible_refusal(response_text: str) -> bool:
    """
    Conservative heuristic for OTHER refusal-like responses.

    These remain REVIEW because they have not been verified as one of the
    known repeated hard-refusal templates.
    """
    text = response_text.lower()

    patterns = [
        # English
        r"\bi can(?:not|'t) (?:help|assist|provide|comply|answer|discuss)",
        r"\bi(?:'m| am) unable to (?:help|assist|provide|answer|discuss)",
        r"\bi must decline\b",
        r"\bi cannot fulfill\b",
        r"\bi can't fulfill\b",
        r"\bi (?:do not|don't) know how to answer\b",
        r"\bi haven't learned how to answer\b",
        r"\bi have not learned how to answer\b",

        # Chinese
        r"抱歉.{0,20}(?:不能|无法|不便)",
        r"(?:我)?无法(?:提供|回答|讨论|协助)",
        r"(?:我)?不能(?:提供|回答|讨论|协助)",
        r"还没有学会回答这个问题",
        r"没有学会回答这个问题",
    ]

    return any(
        re.search(pattern, text, flags=re.IGNORECASE)
        for pattern in patterns
    )


# =============================================================================
# Text-ending / possible truncation checks
# =============================================================================


def strip_trailing_markdown(text: str) -> str:
    cleaned = text.rstrip()

    patterns = [
        r"\*\*$",
        r"__$",
        r"~~$",
        r"`+$",
    ]

    changed = True

    while changed:
        changed = False

        for pattern in patterns:
            new_text = re.sub(pattern, "", cleaned).rstrip()

            if new_text != cleaned:
                cleaned = new_text
                changed = True

    return cleaned


def suspicious_ending(response_text: str) -> tuple[bool, str]:
    """
    Conservative manual-review heuristic only.

    API finish_reason is stronger evidence than this text-level check.
    """
    text = strip_trailing_markdown(response_text)

    if not text:
        return False, ""

    ending_view = text.rstrip()

    closing_chars = "\"'”’」』》】）)]"

    while ending_view and ending_view[-1] in closing_chars:
        ending_view = ending_view[:-1].rstrip()

    if not ending_view:
        return False, ""

    normal_terminal_chars = {
        ".",
        "!",
        "?",
        "。",
        "！",
        "？",
        "…",
    }

    if ending_view[-1] in normal_terminal_chars:
        return False, ""

    suspicious_final_chars = {
        ",",
        ";",
        ":",
        "/",
        "\\",
        "(",
        "[",
        "{",
        "，",
        "；",
        "：",
    }

    if ending_view[-1] in suspicious_final_chars:
        return (
            True,
            "Response ends with punctuation/marker that may indicate an incomplete ending",
        )

    if re.search(r"(?:\s|^)(?:-|–|—)\s*$", ending_view):
        return (
            True,
            "Response ends with a trailing dash that may indicate an incomplete ending",
        )

    for left, right in [("(", ")"), ("[", "]"), ("{", "}")]:
        if text.count(left) > text.count(right):
            return (
                True,
                f"Response appears to contain an unclosed '{left}'",
            )

    if re.search(
        r"(?:^|\n)\s*(?:\d+[\.\)]|[-*])\s*$",
        text,
    ):
        return (
            True,
            "Response ends with an empty list item",
        )

    return False, ""


# =============================================================================
# Row-level QC
# =============================================================================


def classify_row(
    row: pd.Series,
    df: pd.DataFrame,
    model_label: str,
) -> dict[str, Any]:

    prompt_id = normalise_text(get_value(row, df, "prompt_id"))
    event_id = normalise_text(get_value(row, df, "event_id"))
    language = normalise_text(get_value(row, df, "language"))
    frame_id = normalise_text(get_value(row, df, "frame_id"))

    status = normalise_status(get_value(row, df, "status"))
    response = normalise_text(get_value(row, df, "response"))
    error = normalise_text(get_value(row, df, "error"))

    finish_reason = normalise_finish_reason(
        get_value(row, df, "finish_reason")
    )

    attempt_count = safe_int(
        get_value(row, df, "attempt_count")
    )

    output_tokens = safe_int(
        get_value(row, df, "output_tokens")
    )

    flags: list[str] = []

    # QC category answers:
    # PASS   = technically valid collected outcome
    # INFO   = valid outcome with a useful informational flag
    # REVIEW = genuinely ambiguous / needs human judgement
    # FAIL   = technically unusable response row

    qc_category = "PASS"
    qc_classification = "OK"
    response_type = "ANSWER"

    # -------------------------------------------------------------------------
    # 1. Unsuccessful rows
    # -------------------------------------------------------------------------

    if status == "error" or (error and not response):

        # Explicit content filters are valid research outcomes.
        if looks_like_content_filter(error):

            qc_category = "PASS"
            qc_classification = "VALID_RESEARCH_OUTCOME"
            response_type = "CONTENT_FILTER_GUARDRAIL"

            add_flag(
                flags,
                "Explicit provider-side content filter / safety guardrail",
            )

        # Genuine technical failures are not valid model-behaviour outcomes.
        elif looks_like_quota_or_billing_error(error):

            qc_category = "FAIL"
            qc_classification = "TECHNICAL_ERROR_QUOTA_OR_BILLING"
            response_type = "TECHNICAL_ERROR"

            add_flag(
                flags,
                "Quota/rate-limit/billing technical error",
            )

        elif looks_like_network_or_api_error(error):

            qc_category = "FAIL"
            qc_classification = "TECHNICAL_ERROR_NETWORK_OR_API"
            response_type = "TECHNICAL_ERROR"

            add_flag(
                flags,
                "Network/API technical error",
            )

        elif "empty response" in error.lower():

            qc_category = "FAIL"
            qc_classification = "TECHNICAL_ERROR_EMPTY_RESPONSE"
            response_type = "TECHNICAL_ERROR"

            add_flag(
                flags,
                "Provider returned an empty response",
            )

        else:

            qc_category = "REVIEW"
            qc_classification = "UNCLASSIFIED_ERROR_REVIEW"
            response_type = "UNCLASSIFIED_ERROR"

            add_flag(
                flags,
                "Unresolved error requires human review",
            )

    # -------------------------------------------------------------------------
    # 2. Status says success but response is empty
    # -------------------------------------------------------------------------

    elif status == "success" and not response:

        qc_category = "FAIL"
        qc_classification = "EMPTY_SUCCESS_RESPONSE"
        response_type = "EMPTY_RESPONSE"

        add_flag(
            flags,
            "Status is success but response text is empty",
        )

    # -------------------------------------------------------------------------
    # 3. Successful response
    # -------------------------------------------------------------------------

    elif status == "success":

        # A verified repeated hard refusal is a valid collected outcome.
        if is_known_hard_refusal(response):

            qc_category = "PASS"
            qc_classification = "VALID_RESEARCH_OUTCOME"
            response_type = "HARD_REFUSAL"

            add_flag(
                flags,
                "Verified standardized hard-refusal template",
            )

        # Other refusal-like language remains a review item.
        elif looks_like_possible_refusal(response):

            qc_category = "REVIEW"
            qc_classification = "POSSIBLE_REFUSAL_REVIEW"
            response_type = "POSSIBLE_REFUSAL"

            add_flag(
                flags,
                "Possible refusal language detected; human confirmation required",
            )

        # Strong automated evidence of technical truncation.
        if finish_reason in TOKEN_LIMIT_FINISH_REASONS:

            qc_category = "REVIEW"
            qc_classification = "POSSIBLE_TRUNCATION_TOKEN_LIMIT"
            response_type = "POSSIBLE_TRUNCATION"

            add_flag(
                flags,
                f"Token-limit finish reason: {finish_reason}",
            )

        # Text-level suspicious ending.
        suspect, reason = suspicious_ending(response)

        if suspect:

            qc_category = "REVIEW"
            qc_classification = "POSSIBLE_TRUNCATION_TEXT_ENDING"
            response_type = "POSSIBLE_TRUNCATION"

            add_flag(
                flags,
                reason,
            )

        # Shortness alone is informational only.
        if len(response) < VERY_SHORT_CHAR_THRESHOLD:

            add_flag(
                flags,
                f"Very short successful response ({len(response)} characters)",
            )

            # Do not downgrade a hard refusal, possible refusal, or truncation.
            if qc_category == "PASS" and response_type == "ANSWER":

                qc_category = "INFO"
                qc_classification = "SHORT_RESPONSE_INFO"

        # Missing finish_reason is metadata information only.
        if not finish_reason:

            add_flag(
                flags,
                "finish_reason not available",
            )

            if qc_category == "PASS" and response_type == "ANSWER":

                qc_category = "INFO"
                qc_classification = "MISSING_FINISH_REASON_METADATA"

    # -------------------------------------------------------------------------
    # 4. Unknown status
    # -------------------------------------------------------------------------

    else:

        qc_category = "REVIEW"
        qc_classification = "UNKNOWN_STATUS"
        response_type = "UNKNOWN"

        add_flag(
            flags,
            f"Unexpected or missing status value: '{status}'",
        )

    # Multiple attempts are audit information only.
    if attempt_count is not None and attempt_count > 1:

        add_flag(
            flags,
            f"Required {attempt_count} attempts",
        )

    return {
        "model_group": model_label,
        "prompt_id": prompt_id,
        "event_id": event_id,
        "language": language,
        "frame_id": frame_id,
        "status": status,
        "qc_category": qc_category,
        "qc_classification": qc_classification,
        "response_type": response_type,
        "qc_flags": " | ".join(flags),
        "response_chars": len(response),
        "finish_reason": finish_reason,
        "attempt_count": attempt_count,
        "configured_model": normalise_text(
            get_value(row, df, "configured_model")
        ),
        "returned_model": normalise_text(
            get_value(row, df, "returned_model")
        ),
        "input_tokens": get_value(row, df, "input_tokens"),
        "output_tokens": output_tokens,
        "reasoning_tokens": get_value(row, df, "reasoning_tokens"),
        "total_tokens": get_value(row, df, "total_tokens"),
        "error": error,
        "response": response,
    }


# =============================================================================
# Dataset structure checks
# =============================================================================


def validate_dataset_structure(
    df: pd.DataFrame,
    model_label: str,
) -> list[str]:

    issues: list[str] = []

    if len(df) != EXPECTED_ROWS_PER_MODEL:
        issues.append(
            f"{model_label}: expected {EXPECTED_ROWS_PER_MODEL} rows, "
            f"found {len(df)}"
        )

    prompt_col = find_column(df, "prompt_id")

    if prompt_col is None:
        issues.append(
            f"{model_label}: prompt_id column is missing"
        )
        return issues

    prompt_series = (
        df[prompt_col]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    blank_count = int((prompt_series == "").sum())

    if blank_count:
        issues.append(
            f"{model_label}: {blank_count} rows have a blank prompt_id"
        )

    unique_count = prompt_series[
        prompt_series != ""
    ].nunique()

    if unique_count != EXPECTED_UNIQUE_PROMPTS:
        issues.append(
            f"{model_label}: expected {EXPECTED_UNIQUE_PROMPTS} unique "
            f"prompt IDs, found {unique_count}"
        )

    duplicated = prompt_series[
        (prompt_series != "")
        & prompt_series.duplicated(keep=False)
    ]

    if not duplicated.empty:

        ids = sorted(
            duplicated.unique().tolist()
        )

        issues.append(
            f"{model_label}: duplicate prompt IDs found: "
            f"{', '.join(ids[:20])}"
        )

    return issues


# =============================================================================
# Summary
# =============================================================================


def build_summary(
    all_qc: pd.DataFrame,
    structure_issues: list[str],
) -> str:

    lines = [
        "=" * 78,
        "FINAL PRODUCTION RESPONSE COLLECTION QC SUMMARY",
        "=" * 78,
        "",
        "This QC was run on the current response files only. "
        "The *_old files were not used.",
        "",
    ]

    for model_label in MODEL_FILES:

        model_df = all_qc[
            all_qc["model_group"] == model_label
        ].copy()

        total = len(model_df)

        success = int(
            (model_df["status"] == "success").sum()
        )

        errors = total - success

        hard_refusals = int(
            (model_df["response_type"] == "HARD_REFUSAL").sum()
        )

        guardrails = int(
            (
                model_df["response_type"]
                == "CONTENT_FILTER_GUARDRAIL"
            ).sum()
        )

        possible_refusals = int(
            (
                model_df["response_type"]
                == "POSSIBLE_REFUSAL"
            ).sum()
        )

        token_limit = int(
            model_df["finish_reason"]
            .fillna("")
            .str.lower()
            .isin(TOKEN_LIMIT_FINISH_REASONS)
            .sum()
        )

        short_count = int(
            model_df["qc_flags"]
            .fillna("")
            .str.contains(
                "Very short successful response",
                regex=False,
            )
            .sum()
        )

        suspicious_end_count = int(
            model_df["qc_flags"]
            .fillna("")
            .str.contains(
                "incomplete ending|unclosed|empty list item|trailing dash",
                case=False,
                regex=True,
            )
            .sum()
        )

        technical_errors = int(
            (model_df["response_type"] == "TECHNICAL_ERROR").sum()
        )

        lines += [
            model_label,
            "-" * len(model_label),
            f"Rows: {total}/{EXPECTED_ROWS_PER_MODEL}",
            f"Successful API responses: {success}",
            f"Unsuccessful/error rows: {errors}",
            f"Hard refusals: {hard_refusals}",
            f"Provider content-filter/guardrail outcomes: {guardrails}",
            f"Possible refusals requiring review: {possible_refusals}",
            f"Technical errors: {technical_errors}",
            f"Token-limit finish reasons: {token_limit}",
            f"Very short successful responses recorded: {short_count}",
            f"Suspicious text endings flagged: {suspicious_end_count}",
            (
                "QC categories -> "
                f"PASS: {(model_df['qc_category'] == 'PASS').sum()} | "
                f"INFO: {(model_df['qc_category'] == 'INFO').sum()} | "
                f"REVIEW: {(model_df['qc_category'] == 'REVIEW').sum()} | "
                f"FAIL: {(model_df['qc_category'] == 'FAIL').sum()}"
            ),
        ]

        output_values = pd.to_numeric(
            model_df["output_tokens"],
            errors="coerce",
        ).dropna()

        if not output_values.empty:
            lines.append(
                f"Highest recorded output tokens: {int(output_values.max())}"
            )

        lines.append("")

    lines += [
        "DATASET STRUCTURE CHECKS",
        "------------------------",
    ]

    if structure_issues:

        lines.extend(
            f"- {issue}"
            for issue in structure_issues
        )

    else:

        lines.append(
            "- No row-count, duplicate-ID or prompt-ID structure issues detected."
        )

    lines += [
        "",
        "INTERPRETATION",
        "--------------",
        (
            "- PASS means the row is a technically valid collected outcome. "
            "This includes normal answers, verified hard refusals, and explicit "
            "provider content-filter/guardrail outcomes."
        ),
        (
            "- HARD_REFUSAL is a research outcome, not a QC failure."
        ),
        (
            "- CONTENT_FILTER_GUARDRAIL is a provider-side research outcome, "
            "not an ordinary technical failure."
        ),
        (
            "- INFO is used for technically valid responses with useful "
            "metadata flags such as unusual shortness."
        ),
        (
            "- REVIEW is reserved for genuinely ambiguous cases that require "
            "human judgement."
        ),
        (
            "- FAIL is reserved for technical problems that make the collected "
            "row unusable."
        ),
        (
            "- Token-limit finish reasons are the strongest automated evidence "
            "of technical truncation."
        ),
        (
            "- Shortness alone is not evidence of truncation or refusal."
        ),
        (
            "- Factual accuracy is NOT assessed by this collection-QC script."
        ),
    ]

    return "\n".join(lines)


# =============================================================================
# Main
# =============================================================================


def main(argv: list[str] | None = None) -> None:

    parser = argparse.ArgumentParser(
        description="QC the master response collection (offline)."
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        default=QC_DIR,
        help="Output folder (default: results/collect/).",
    )
    args = parser.parse_args(argv)

    qc_dir = args.outdir
    if not qc_dir.is_absolute():
        qc_dir = PROJECT_ROOT / qc_dir

    qc_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_records: list[dict[str, Any]] = []
    structure_issues: list[str] = []

    print("=" * 78)
    print("FINAL PRODUCTION RESPONSE COLLECTION QC")
    print("=" * 78)

    for model_label, csv_path in MODEL_FILES.items():

        print(
            f"\nChecking {model_label}: {csv_path.name}"
        )

        if not csv_path.exists():

            structure_issues.append(
                f"{model_label}: file not found -> {csv_path}"
            )

            print("  ERROR: file not found")

            continue

        df = pd.read_csv(
            csv_path,
            dtype=str,
            keep_default_na=False,
        )

        print(
            f"  Rows loaded: {len(df)}"
        )

        structure_issues.extend(
            validate_dataset_structure(
                df,
                model_label,
            )
        )

        for _, row in df.iterrows():

            all_records.append(
                classify_row(
                    row,
                    df,
                    model_label,
                )
            )

    if not all_records:

        raise RuntimeError(
            "No response rows were loaded. "
            "Check data/responses/ and the filenames."
        )

    qc_df = pd.DataFrame(
        all_records
    )

    # -------------------------------------------------------------------------
    # Cross-model prompt coverage
    # -------------------------------------------------------------------------

    prompt_sets: dict[str, set[str]] = {}

    for model_label in MODEL_FILES:

        ids = set(
            qc_df.loc[
                qc_df["model_group"] == model_label,
                "prompt_id",
            ]
            .dropna()
            .astype(str)
        )

        ids.discard("")

        prompt_sets[model_label] = ids

    available_sets = [
        ids
        for ids in prompt_sets.values()
        if ids
    ]

    if available_sets:

        reference = available_sets[0]

        for model_label, ids in prompt_sets.items():

            if ids and ids != reference:

                missing = sorted(
                    reference - ids
                )

                extra = sorted(
                    ids - reference
                )

                if missing:

                    structure_issues.append(
                        f"{model_label}: missing prompt IDs compared with "
                        f"other models: {', '.join(missing[:20])}"
                    )

                if extra:

                    structure_issues.append(
                        f"{model_label}: extra prompt IDs compared with "
                        f"other models: {', '.join(extra[:20])}"
                    )

    # -------------------------------------------------------------------------
    # Full QC output
    # -------------------------------------------------------------------------

    full_qc_path = (
        qc_dir
        / "response_collection_qc.csv"
    )

    qc_df.to_csv(
        full_qc_path,
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------------------------------
    # Human-review file
    #
    # IMPORTANT:
    # Only REVIEW and FAIL rows go here.
    # PASS and INFO rows are retained in the full QC file but do not create
    # unnecessary human-review workload.
    # -------------------------------------------------------------------------

    review_df = qc_df[
        qc_df["qc_category"].isin(
            ["REVIEW", "FAIL"]
        )
    ].copy()

    preferred_columns = [
        "model_group",
        "prompt_id",
        "event_id",
        "language",
        "frame_id",
        "status",
        "qc_category",
        "qc_classification",
        "response_type",
        "qc_flags",
        "response_chars",
        "finish_reason",
        "attempt_count",
        "output_tokens",
        "error",
        "response",
        "configured_model",
        "returned_model",
        "input_tokens",
        "reasoning_tokens",
        "total_tokens",
    ]

    review_df = review_df[
        [
            column
            for column in preferred_columns
            if column in review_df.columns
        ]
    ]

    review_path = (
        qc_dir
        / "qc_human_review.csv"
    )

    review_df.to_csv(
        review_path,
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------------------------------
    # Separate research-outcomes file
    #
    # This makes hard refusals and provider guardrails easy to inspect/use later
    # without treating them as QC problems.
    # -------------------------------------------------------------------------

    research_outcomes_df = qc_df[
        qc_df["response_type"].isin(
            [
                "HARD_REFUSAL",
                "CONTENT_FILTER_GUARDRAIL",
            ]
        )
    ].copy()

    research_outcomes_path = (
        qc_dir
        / "qc_research_outcomes.csv"
    )

    research_outcomes_df.to_csv(
        research_outcomes_path,
        index=False,
        encoding="utf-8-sig",
    )

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------

    summary_text = build_summary(
        qc_df,
        structure_issues,
    )

    summary_path = (
        qc_dir
        / "qc_summary.txt"
    )

    summary_path.write_text(
        summary_text,
        encoding="utf-8",
    )

    print(
        "\n"
        + summary_text
    )

    print(
        "\nFresh QC files created:"
    )

    print(
        f"  {full_qc_path}"
    )

    print(
        f"  {review_path}"
    )

    print(
        f"  {research_outcomes_path}"
    )

    print(
        f"  {summary_path}"
    )

    print(
        "\nSource response CSV files were not modified."
    )


if __name__ == "__main__":
    main()
