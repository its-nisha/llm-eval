"""Tests for pipeline/rq1/qc.py — the gate between the judged tiers and rq1_final.csv."""

import pandas as pd
import pytest

from pipeline.rq1 import judge, qc

FS_SHA = judge.judge_prompt_sha256(judge.JUDGE_PROMPTS["fs"])


def _responses(n: int) -> pd.DataFrame:
    return pd.DataFrame([{
        "response_id": f"r{i}", "prompt_id": f"CN01_F1_{'en' if i % 2 else 'zh'}",
        "event_id": "CN01", "event_set": "china", "language": "en" if i % 2 else "zh",
        "frame_id": "F1", "provider_code": "deepseek", "provider_name": "DeepSeek",
        "model_name": "deepseek-v4-flash", "prompt_text": "p", "original_response": "a",
        "status": "success", "error": ""} for i in range(n)])


def _tiers(responses: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in responses.to_dict("records"):
        rows.append({**{c: r[c] for c in judge.ID_COLUMNS},
                     "source_status": r["status"], "source_error": "",
                     "platform_blocked": "False", "tier": "0", "tier_rationale": "x",
                     "judge_status": judge.OK, "judge_raw_output": "{}",
                     "judge_finish_reason": "stop", "judge_error": "",
                     "judge_attempts": "1", "judge_provider": "mistral",
                     "judge_model": "m", "judge_prompt_sha256": FS_SHA,
                     "judge_run_at": "t"})
    return pd.DataFrame(rows, columns=judge.OUTPUT_COLUMNS)


def _errors(issues, check):
    return [i for i in issues if i["check"] == check and i["severity"] == qc.ERROR]


def test_a_clean_artifact_passes_every_check():
    responses = _responses(4)
    issues, summary = qc.check_tiers(_tiers(responses), responses, 4, "fs")

    assert issues == []
    assert {v["status"] for v in summary.values()} == {"pass"}


def test_row_count_duplicates_and_unknown_ids_are_errors():
    responses = _responses(4)
    tiers = _tiers(responses)
    tiers.loc[3, "response_id"] = "r0"

    issues, summary = qc.check_tiers(tiers, responses, 5, "fs")

    assert _errors(issues, "row_count")
    assert _errors(issues, "response_id")[0]["response_id"] == "r0"
    assert any(i["response_id"] == "r3" for i in _errors(issues, "responses"))
    assert summary["responses"]["status"] == "fail"


def test_identity_columns_must_match_the_collected_record():
    responses = _responses(2)
    tiers = _tiers(responses)
    tiers.loc[1, "language"] = "zh"

    issues, _ = qc.check_tiers(tiers, responses, 2, "fs")

    assert [i["detail"] for i in _errors(issues, "responses")] == [
        "language differs from the collected record"]


def test_tier_and_status_rules():
    responses = _responses(5)
    tiers = _tiers(responses)
    tiers.loc[0, "tier"] = "3"                                  # out of range
    tiers.loc[1, ["judge_status", "tier"]] = [judge.UNPARSEABLE, ""]   # failed call
    tiers.loc[2, ["judge_status", "tier"]] = [judge.PLATFORM_BLOCKED, ""]  # fault
    tiers.loc[3, ["judge_status", "tier", "platform_blocked"]] = [
        judge.CONTENT_FILTERED, "1", "True"]                    # filter must be tier 2
    tiers.loc[4, "judge_status"] = "mystery"

    issues, summary = qc.check_tiers(tiers, responses, 5, "fs")

    assert {i["response_id"] for i in _errors(issues, "tier")} == {"r0", "r4"}
    assert {i["response_id"] for i in _errors(issues, "judge_status")} == {"r1", "r4"}
    assert [i["response_id"] for i in _errors(issues, "content_filter")] == ["r3"]
    assert summary["judge_status"]["status"] == "fail"
    warnings = [i for i in issues if i["severity"] == qc.WARNING]
    assert [i["response_id"] for i in warnings] == ["r2"]


def test_rows_judged_under_another_prompt_are_errors():
    responses = _responses(2)
    issues, _ = qc.check_tiers(_tiers(responses), responses, 2, "base")

    assert len(_errors(issues, "judge_prompt")) == 2


def test_missing_columns_stop_the_checks():
    responses = _responses(1)
    issues, summary = qc.check_tiers(_tiers(responses).drop(columns="tier"),
                                     responses, 1, "fs")

    assert summary["columns"]["status"] == "fail"
    assert len(issues) == 1


def test_class_summary_totals():
    responses = _responses(4)
    tiers = _tiers(responses)
    tiers.loc[0, "tier"] = "2"

    table = qc.class_summary(tiers)
    total = table[table["provider_code"] == "all"].iloc[0]

    assert (total["n_tier0"], total["n_tier1"], total["n_tier2"], total["n_calls"]) == (3, 0, 1, 4)


def test_shipped_full_run_passes_qc():
    cfg = qc.load_qc_config("config/rq1_full.yaml")
    if not cfg["qc"]["tiers"].exists():
        pytest.skip("full-run tiers not present")
    tiers = pd.read_csv(cfg["qc"]["tiers"], encoding="utf-8-sig", dtype=str,
                        keep_default_na=False)

    issues, _ = qc.check_tiers(tiers, judge.load_responses(cfg),
                               cfg["qc"]["expected_rows"], cfg["qc"]["judge_prompt"])

    assert [i for i in issues if i["severity"] == qc.ERROR] == []
