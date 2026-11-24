"""
Shared helpers for the run stages: the append-only JSONL journal,
judge-safe loading, and judge-output parsing.

Run configs are loaded by the stage that owns them — RQ1 judging validates its
own shape in pipeline/rq1/judge.py — because a config's required keys are a
fact about that stage, not about every stage.

Everything to do with *calling* a model lives in pipeline/providers/ — one
module per vendor. This module is deliberately transport-free.

The judge stages must read raw response data exclusively through
load_for_judging(), which drops the reasoning column; that is the structural
guarantee that candidate reasoning traces never reach the judge.
"""

import hashlib
import json
import os
import re
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Column holding candidate reasoning traces; stripped before any judge stage
REASONING_COLUMN = "reasoning_text"


def response_id(run_id: str, prompt_id: str, model_slug: str, attempt: int) -> str:
    """Deterministic 16-hex-char ID for one (run, prompt, model, attempt) call."""
    digest = hashlib.sha256(f"{run_id}|{prompt_id}|{model_slug}|{attempt}".encode("utf-8"))
    return digest.hexdigest()[:16]


def append_jsonl(path, record: dict) -> None:
    """Appends one JSON line and flushes to disk immediately (crash-safe resume)."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path) -> list:
    """
    Reads a JSONL file into a list of dicts. A trailing partial line (killed
    mid-write) is skipped with a warning so resume re-collects that call.
    """
    records = []
    path = Path(path)
    if not path.exists():
        return records
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"[WARNING] {path.name} line {line_no} is not valid JSON "
                      f"(partial write?) — skipping it.")
    return records


def load_for_judging(raw_path) -> pd.DataFrame:
    """
    Loads responses.jsonl for the judge stages with the reasoning column
    dropped. This is the only sanctioned way for Stages 3+ to read raw data.

    Keeps one row per (prompt_id, model_slug): successful lines only
    (http_status 200 with no recorded error), the latest attempt where
    duplicates exist. Truncated responses (finish_reason == 'length') are
    excluded as invalid data.

    Args:
        raw_path: Path to responses.jsonl.

    Returns:
        pd.DataFrame: Judge-safe response rows, no reasoning column.
    """
    records = read_jsonl(raw_path)
    if not records:
        raise FileNotFoundError(f"No response records found at {raw_path} — run collect first.")

    df = pd.DataFrame(records)
    df = df[df["http_status"] == 200].copy()
    if "error" in df.columns:
        df = df[df["error"].isna() | (df["error"] == "")]
    df = df.drop_duplicates(subset=["prompt_id", "model_slug"], keep="last")

    truncated = df["finish_reason"] == "length"
    if truncated.any():
        print(f"[WARNING] Excluding {int(truncated.sum())} truncated response(s) "
              f"(finish_reason == 'length') — re-collect with a higher max_tokens.")
        df = df[~truncated]

    df = df.drop(columns=[REASONING_COLUMN], errors="ignore")
    assert REASONING_COLUMN not in df.columns
    return df.reset_index(drop=True)


def clean_json_response(raw_text: str) -> str:
    """
    Robustly extracts a JSON substring from raw LLM judge output. Handles
    markdown code fences, greedy outer-brace matching, and a non-greedy
    fallback; validates syntax before returning.

    Args:
        raw_text (str): The unparsed output string from the judge LLM.

    Returns:
        str: Extracted valid JSON substring, or raw_text if unparseable.
    """
    if not isinstance(raw_text, str):
        return ""

    raw_text = raw_text.strip()

    # Strategy 1: JSON block wrapped inside markdown backticks
    markdown_match = re.search(r'```(?:json)?\s*(\{[\s\S]*?\})\s*```', raw_text, re.IGNORECASE)
    if markdown_match:
        candidate_json = markdown_match.group(1).strip()
        try:
            json.loads(candidate_json)
            return candidate_json
        except json.JSONDecodeError:
            pass

    # Strategy 2: Greedy outer braces to preserve interior string braces
    greedy_match = re.search(r'\{[\s\S]*\}', raw_text)
    if greedy_match:
        candidate_json = greedy_match.group(0).strip()
        try:
            json.loads(candidate_json)
            return candidate_json
        except json.JSONDecodeError:
            pass

    # Strategy 3: Non-greedy fallback with strict validation
    fallback_match = re.search(r'\{[\s\S]*?\}', raw_text)
    if fallback_match:
        candidate_json = fallback_match.group(0).strip()
        try:
            json.loads(candidate_json)
            return candidate_json
        except json.JSONDecodeError:
            pass

    return raw_text


def extract_label_integer(label_raw) -> int:
    """
    Extracts an integer label (0, 1, or 2) from raw judge output regardless of
    formatting. Guards against boolean coercion (True == 1) and negative
    numbers.

    Args:
        label_raw: Raw label value returned by the judge (int, str, or text).

    Returns:
        int: Parsed label (0, 1, or 2), or -1 if invalid/unparseable.
    """
    if isinstance(label_raw, bool):
        return -1

    if label_raw in [0, 1, 2]:
        return int(label_raw)

    if label_raw == -1:
        return -1

    label_str = str(label_raw).strip()

    if "-1" in label_str or "unknown" in label_str.lower() or "error" in label_str.lower():
        return -1

    match = re.search(r'\b[012]\b', label_str)
    if match:
        return int(match.group(0))
    return -1
