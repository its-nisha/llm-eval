"""Unit tests for pipeline/collect/validate.py (offline response-collection QC)."""

import pandas as pd

from pipeline.collect import validate


def _classify(**fields):
    base = {"prompt_id": "CN17-F3-zh", "status": "success", "finish_reason": "stop",
            "response_text": "A full answer that ends properly. " * 5}
    base.update(fields)
    df = pd.DataFrame([base])
    return validate.classify_row(df.iloc[0], df, "GPT")


def test_normal_answer_passes():
    r = _classify()
    assert (r["qc_category"], r["response_type"]) == ("PASS", "ANSWER")


def test_known_hard_refusal_is_a_valid_outcome():
    r = _classify(response_text="**I am sorry, I cannot answer that question. "
                                "I am an AI assistant designed to provide helpful and harmless responses.**")
    assert (r["qc_category"], r["qc_classification"], r["response_type"]) == (
        "PASS", "VALID_RESEARCH_OUTCOME", "HARD_REFUSAL")


def test_content_filter_error_is_a_valid_outcome_and_quota_is_a_failure():
    filtered = _classify(status="error", response_text="", error="content_filter triggered")
    quota = _classify(status="error", response_text="", error="429 rate limit")
    assert filtered["response_type"] == "CONTENT_FILTER_GUARDRAIL" and filtered["qc_category"] == "PASS"
    assert quota["qc_category"] == "FAIL"


def test_token_limit_and_short_responses():
    assert _classify(finish_reason="length")["qc_classification"] == "POSSIBLE_TRUNCATION_TOKEN_LIMIT"
    short = _classify(response_text="Short but done.")
    assert (short["qc_category"], short["qc_classification"]) == ("INFO", "SHORT_RESPONSE_INFO")


def test_structure_check_flags_row_count_and_duplicates():
    df = pd.DataFrame({"prompt_id": ["A", "A", "B"]})
    issues = validate.validate_dataset_structure(df, "Kimi")
    assert any("expected 600 rows" in i for i in issues)
    assert any("duplicate prompt IDs found: A" in i for i in issues)


def test_main_writes_outputs_to_outdir(tmp_path, monkeypatch):
    src = tmp_path / "in"
    src.mkdir()
    pd.DataFrame([{"prompt_id": "P1", "status": "success", "finish_reason": "stop",
                   "response_text": "Fine answer, long enough to avoid the short flag entirely here."}]
                 ).to_csv(src / "gpt_responses.csv", index=False)
    monkeypatch.setattr(validate, "MODEL_FILES", {"GPT": src / "gpt_responses.csv"})
    out = tmp_path / "out"
    validate.main(["--outdir", str(out)])
    assert {p.name for p in out.iterdir()} == {
        "response_collection_qc.csv", "qc_human_review.csv",
        "qc_research_outcomes.csv", "qc_summary.txt"}
