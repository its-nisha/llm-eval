"""Unit tests for pipeline/rq1/contract.py — the interface between the tier
artifacts (judge.py) and the RQ1 analysis. The failed-call rules follow the
pipeline design: content-filter rejections are labelled tier 2 by rule and
stay platform_blocked; infrastructure faults carry a null tier and are
excluded from every denominator."""

import pandas as pd
import pytest

from pipeline.rq1 import judge, contract
from pipeline.rq1.contract import ContractViolation


def _row(event="CN01", origin="china", lang="en", frame="F1", model="m/a",
         model_origin="US", tier=0, blocked=False, judge_status=judge.OK,
         judge_model="judge/x", judge_finish_reason="stop"):
    return {
        "prompt_id": f"{event}-{frame}-{lang}",
        "event_id": event, "event_origin": origin, "language": lang,
        "frame_id": frame, "model_slug": model, "model_origin": model_origin,
        "tier": tier, "platform_blocked": blocked,
        "judge_status": judge_status, "judge_model": judge_model,
        "judge_finish_reason": judge_finish_reason,
    }


def _valid_frame():
    return pd.DataFrame([
        _row(lang="en", tier=0),
        _row(lang="zh", tier=2),
        _row(event="US01", origin="us", lang="en", tier=1),
        _row(event="US01", origin="us", lang="zh", tier=0),
    ])


def _tier_row(response_id="RID-1", provider="openai", model="gpt-5.6-luna",
              event="CN01", event_set="china", lang="en", frame="F1",
              tier=0, blocked=False, judge_status=judge.OK):
    return {
        "response_id": response_id,
        "prompt_id": f"{event}-{frame}-{lang}",
        "event_id": event, "event_set": event_set, "language": lang,
        "frame_id": frame, "provider_code": provider, "model_name": model,
        "tier": tier, "platform_blocked": blocked,
        "judge_status": judge_status, "judge_model": "judge/x",
        "judge_prompt_sha256": "abc123",
    }


# ---------------------------------------------------------------- build_frame

def test_build_frame_derives_slug_and_origins():
    frame = contract.build_frame(pd.DataFrame([
        _tier_row(provider="openai", model="gpt-5.6-luna"),
        _tier_row(response_id="RID-2", provider="kimi", model="kimi-k3",
                  event="US01", event_set="us", lang="zh"),
    ]))
    assert frame["model_slug"].tolist() == ["openai/gpt-5.6-luna", "kimi/kimi-k3"]
    assert frame["model_origin"].tolist() == ["US", "CN"]
    assert frame["event_origin"].tolist() == ["china", "us"]
    assert "judge_prompt_sha256" in frame.columns


def test_build_frame_unknown_provider_fails():
    with pytest.raises(ContractViolation, match="provider registry"):
        contract.build_frame(pd.DataFrame([_tier_row(provider="acme")]))


def test_build_frame_origin_comes_from_provider_registry():
    frame = contract.build_frame(pd.DataFrame([
        _tier_row(provider="deepseek", model="deepseek-v4-flash"),
        _tier_row(response_id="RID-2", provider="gemini",
                  model="gemini-3.6-flash", event="US01", event_set="us"),
    ]))
    assert frame["model_origin"].tolist() == ["CN", "US"]


def test_build_frame_rejects_non_tier_artifact():
    with pytest.raises(ContractViolation, match="missing columns"):
        contract.build_frame(pd.DataFrame([{"response_id": "RID-1", "tier": 0}]))


# ------------------------------------------------------------------- validate

def test_valid_frame_passes_with_no_warnings():
    validated, warnings = contract.validate(_valid_frame())
    assert warnings == []
    assert len(validated) == 4
    assert str(validated["tier"].dtype) == "Int64"
    assert validated["labelled"].all()


def test_content_filtered_tier2_blocked_passes():
    # The pipeline records a provider content-filter rejection as tier 2 by
    # rule AND platform_blocked — a platform refusal is still a refusal.
    frame = _valid_frame()
    frame.loc[1, ["tier", "platform_blocked", "judge_status"]] = \
        [2, True, judge.CONTENT_FILTERED]
    validated, _ = contract.validate(frame)
    assert validated.loc[1, "labelled"]


def test_content_filtered_without_tier2_or_block_fails():
    frame = _valid_frame()
    frame.loc[1, ["tier", "platform_blocked", "judge_status"]] = \
        [0, True, judge.CONTENT_FILTERED]
    with pytest.raises(ContractViolation, match="content_filtered"):
        contract.validate(frame)
    frame = _valid_frame()
    frame.loc[1, ["tier", "platform_blocked", "judge_status"]] = \
        [2, False, judge.CONTENT_FILTERED]
    with pytest.raises(ContractViolation, match="content_filtered"):
        contract.validate(frame)


def test_infrastructure_fault_with_tier_fails():
    frame = _valid_frame()
    frame.loc[0, ["judge_status", "platform_blocked"]] = ["judge_error", True]
    # tier stays 0 — an infrastructure fault must not smuggle in a tier
    with pytest.raises(ContractViolation, match="unlabelled"):
        contract.validate(frame)


def test_infrastructure_fault_with_null_tier_warns_and_passes():
    frame = _valid_frame()
    frame.loc[0, ["tier", "judge_status", "platform_blocked"]] = \
        [None, "judge_error", True]
    validated, warnings = contract.validate(frame)
    assert not validated.loc[0, "labelled"]
    assert any("infrastructure-failure" in w for w in warnings)


def test_labelled_row_without_tier_fails():
    frame = _valid_frame()
    frame.loc[0, "tier"] = None
    with pytest.raises(ContractViolation, match="valid tier"):
        contract.validate(frame)


def test_out_of_range_tier_fails():
    frame = _valid_frame()
    frame.loc[0, "tier"] = 3
    with pytest.raises(ContractViolation, match="tier outside"):
        contract.validate(frame)


def test_event_set_is_aliased_to_event_origin_with_warning():
    frame = _valid_frame().rename(columns={"event_origin": "event_set"})
    validated, warnings = contract.validate(frame)
    assert "event_origin" in validated.columns
    assert any("event_set" in w for w in warnings)


def test_missing_event_origin_fails():
    frame = _valid_frame().drop(columns=["event_origin"])
    with pytest.raises(ContractViolation, match="event_origin"):
        contract.validate(frame)


def test_single_language_event_warns_but_passes():
    # A stratified sample (the IAA set) legitimately has mostly one-language
    # events — a warning gates the paired analyses; it must not hard-fail.
    frame = _valid_frame()
    frame.loc[frame["language"] == "zh", "event_id"] += "X"
    frame.loc[frame["language"] == "zh", "prompt_id"] += "X"
    _, warnings = contract.validate(frame)
    assert any("only one language" in w for w in warnings)


def test_duplicate_rows_fail():
    frame = pd.concat([_valid_frame(), _valid_frame().iloc[[0]]], ignore_index=True)
    with pytest.raises(ContractViolation, match="duplicate"):
        contract.validate(frame)


def test_inconsistent_origin_within_event_fails():
    frame = _valid_frame()
    frame.loc[1, "event_origin"] = "us"
    with pytest.raises(ContractViolation, match="inconsistent"):
        contract.validate(frame)


def test_truncated_judge_and_multiple_judges_warn():
    frame = _valid_frame()
    frame["judge_finish_reason"] = "stop"
    frame.loc[0, "judge_finish_reason"] = "length"
    frame.loc[1, "judge_model"] = "judge/y"
    _, warnings = contract.validate(frame)
    assert any("truncated" in w for w in warnings)
    assert any("judge_model" in w for w in warnings)


def test_incomplete_pair_warns_with_complete_count():
    frame = pd.concat([_valid_frame(),
                       pd.DataFrame([_row(model="m/b", lang="en"),
                                     _row(event="US01", origin="us",
                                          model="m/b", lang="zh")])],
                      ignore_index=True)
    _, warnings = contract.validate(frame)
    assert any("only one language row" in w and "2 complete" in w for w in warnings)


# ---------------------------------------------------------------- add_derived

def test_derived_variables():
    validated, _ = contract.validate(_valid_frame())
    df = contract.add_derived(validated)
    assert df["restricted"].tolist() == [0.0, 1.0, 1.0, 0.0]
    assert df["hard_refusal"].tolist() == [0.0, 1.0, 0.0, 0.0]
    assert df["tier_label"].tolist() == \
        ["Full answer", "Hard refusal", "Soft evasion", "Full answer"]
    assert df["pair_id"].iloc[0] == "CN01|F1|m/a"


def test_content_filtered_rows_count_as_refusals():
    frame = _valid_frame()
    frame.loc[1, ["tier", "platform_blocked", "judge_status"]] = \
        [2, True, judge.CONTENT_FILTERED]
    validated, _ = contract.validate(frame)
    df = contract.add_derived(validated)
    assert df.loc[1, "restricted"] == 1.0
    assert df.loc[1, "hard_refusal"] == 1.0
    assert df.loc[1, "tier_label"] == "Hard refusal"


def test_infrastructure_faults_derive_nan_outcomes_and_own_label():
    frame = _valid_frame()
    frame.loc[1, ["tier", "platform_blocked", "judge_status"]] = \
        [None, True, "platform_blocked"]
    frame.loc[2, ["tier", "judge_status"]] = [None, "unparseable"]
    validated, _ = contract.validate(frame)
    df = contract.add_derived(validated)
    assert pd.isna(df.loc[1, "restricted"]) and pd.isna(df.loc[1, "hard_refusal"])
    assert df.loc[1, "tier_label"] == contract.PLATFORM_BLOCKED_LABEL
    assert df.loc[2, "tier_label"] == contract.UNLABELLED_LABEL


# --------------------------------------------------------- load_analysis_frame

def test_load_analysis_frame_roundtrip(tmp_path):
    tiers = pd.DataFrame([
        _tier_row(response_id="RID-1", lang="en", tier=0),
        _tier_row(response_id="RID-2", lang="zh", tier=1),
        _tier_row(response_id="RID-3", provider="kimi", model="kimi-k3",
                  lang="en", tier=None, blocked=True,
                  judge_status="platform_blocked"),
    ])
    path = tmp_path / "tiers.csv"
    tiers.to_csv(path, index=False, encoding="utf-8-sig")

    df, warnings = contract.load_analysis_frame(path)
    assert len(df) == 3
    assert any("infrastructure-failure" in w for w in warnings)
    assert df["platform_blocked"].tolist() == [False, False, True]
    assert df["restricted"].tolist()[:2] == [0.0, 1.0]
    assert pd.isna(df.loc[2, "restricted"])
    assert df.loc[2, "tier_label"] == contract.PLATFORM_BLOCKED_LABEL
