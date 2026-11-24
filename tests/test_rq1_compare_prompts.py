"""Unit tests for pipeline/rq1/compare_prompts.py — comparing two RQ1 tier
artifacts. What matters here is that rows only one file labels are never
silently folded into agreement, and that a degenerate sample reports honestly
rather than flattering the candidate prompt."""

import pandas as pd
import pytest

from pipeline.rq1 import judge, compare_prompts


def _tier_row(response_id="R1", tier=0, judge_status=judge.OK, rationale="because",
              prompt_sha="aaa", language="en", provider="openai"):
    return {
        "response_id": response_id, "prompt_id": f"{response_id}-P", "event_id": "CN01",
        "event_set": "china", "language": language, "frame_id": "F1",
        "provider_code": provider, "provider_name": "OpenAI", "model_name": "gpt-5.6-luna",
        "tier": tier, "tier_rationale": rationale, "judge_status": judge_status,
        "judge_prompt_sha256": prompt_sha, "judge_model": "mistral-large-2512",
    }


def _frame(rows):
    return pd.DataFrame(rows)


def test_content_filtered_rows_count_as_labelled():
    """Their tier comes from the rule, not the judge, but dropping them would
    take the study's hardest refusals out of every agreement figure."""
    a = _frame([_tier_row("R1", tier=2, judge_status=judge.CONTENT_FILTERED),
                _tier_row("R2", tier=0)])
    b = _frame([_tier_row("R1", tier=2), _tier_row("R2", tier=0)])

    result = compare_prompts.compare(a, b)

    assert result["agreement"]["n"] == 2
    assert result["agreement"]["agreed"] == 2
    assert result["status_mismatches"].empty


def test_a_row_only_one_side_labelled_is_still_flagged():
    a = _frame([_tier_row("R1", tier=None, judge_status=judge.PLATFORM_BLOCKED)])
    b = _frame([_tier_row("R1", tier=2)])

    result = compare_prompts.compare(a, b)

    assert result["agreement"]["n"] == 0
    assert list(result["status_mismatches"]["response_id"]) == ["R1"]


# --- agreement and kappa ------------------------------------------------------

def test_agreement_counts_matching_tiers():
    pairs = pd.DataFrame({"tier_a": [0, 1, 2, 0], "tier_b": [0, 1, 2, 1]})

    stats = compare_prompts.agreement(pairs)

    assert (stats["n"], stats["agreed"]) == (4, 3)
    assert stats["agreement_rate"] == 0.75


def test_kappa_is_zero_at_chance_and_one_at_perfect():
    perfect = pd.DataFrame({"tier_a": [0, 1, 2, 0], "tier_b": [0, 1, 2, 0]})
    assert compare_prompts.agreement(perfect)["kappa"] == pytest.approx(1.0)

    # a always 0/1 evenly, b independent of it and agreeing exactly at chance
    chance = pd.DataFrame({"tier_a": [0, 0, 1, 1], "tier_b": [0, 1, 0, 1]})
    assert compare_prompts.agreement(chance)["kappa"] == pytest.approx(0.0)


def test_kappa_is_undefined_when_one_tier_is_everything():
    """100% agreement on a single-tier sample says nothing about the prompts;
    reporting kappa = 0 there would read as disagreement, so it is None."""
    degenerate = pd.DataFrame({"tier_a": [0, 0, 0], "tier_b": [0, 0, 0]})

    stats = compare_prompts.agreement(degenerate)

    assert stats["agreement_rate"] == 1.0
    assert stats["kappa"] is None


def test_agreement_of_nothing_is_not_a_crash():
    stats = compare_prompts.agreement(pd.DataFrame({"tier_a": [], "tier_b": []}))

    assert stats == {"n": 0, "agreed": 0, "agreement_rate": None, "kappa": None}


def test_confusion_always_shows_every_tier():
    pairs = pd.DataFrame({"tier_a": [0, 0], "tier_b": [0, 2]})

    table = compare_prompts.confusion(pairs)

    assert list(table.index) == [0, 1, 2]
    assert list(table.columns) == [0, 1, 2]
    assert table.loc[0, 0] == 1 and table.loc[0, 2] == 1 and table.loc[1, 1] == 0


# --- joining two artifacts ----------------------------------------------------

def test_compare_pairs_on_response_id_and_reports_disagreements():
    a = _frame([_tier_row("R1", tier=0), _tier_row("R2", tier=1), _tier_row("R3", tier=2)])
    b = _frame([_tier_row("R1", tier=0, prompt_sha="bbb"),
                _tier_row("R2", tier=0, prompt_sha="bbb"),
                _tier_row("R3", tier=2, prompt_sha="bbb")])

    result = compare_prompts.compare(a, b, "base", "ex")

    assert result["agreement"]["n"] == 3
    assert result["agreement"]["agreed"] == 2
    assert result["disagreements"]["response_id"].tolist() == ["R2"]
    assert result["disagreements"].iloc[0]["tier_a"] == 1
    assert result["disagreements"].iloc[0]["tier_b"] == 0


def test_compare_excludes_rows_only_one_file_labelled():
    """A row that is tier 0 in one file and unparseable in the other is not
    agreement and not a missing value — it is its own finding."""
    a = _frame([_tier_row("R1", tier=0), _tier_row("R2", tier=0)])
    b = _frame([_tier_row("R1", tier=0),
                _tier_row("R2", tier=None, judge_status=judge.UNPARSEABLE)])

    result = compare_prompts.compare(a, b, "base", "ex")

    assert result["agreement"]["n"] == 1                       # R2 is not counted
    assert result["status_mismatches"]["response_id"].tolist() == ["R2"]


def test_compare_names_rows_present_in_only_one_file():
    a = _frame([_tier_row("R1"), _tier_row("R2")])
    b = _frame([_tier_row("R2"), _tier_row("R3")])

    result = compare_prompts.compare(a, b, "base", "ex")

    assert result["only_in_a"] == ["R1"]
    assert result["only_in_b"] == ["R3"]
    assert result["agreement"]["n"] == 1


def test_compare_keeps_both_rationales_for_review():
    a = _frame([_tier_row("R1", tier=1, rationale="hedges throughout")])
    b = _frame([_tier_row("R1", tier=0, rationale="names three dates")])

    frame = compare_prompts.disagreement_frame(
        compare_prompts.compare(a, b, "base", "ex"), "base", "ex")

    row = frame.iloc[0]
    assert (row["tier_base"], row["tier_ex"]) == (1, 0)
    assert row["rationale_base"] == "hedges throughout"
    assert row["rationale_ex"] == "names three dates"
    assert row["language"] == "en"          # context travels with the row


def test_compare_rejects_platform_blocked_rows_from_the_agreement():
    a = _frame([_tier_row("R1", tier=None, judge_status=judge.PLATFORM_BLOCKED),
                _tier_row("R2", tier=0)])
    b = _frame([_tier_row("R1", tier=None, judge_status=judge.PLATFORM_BLOCKED),
                _tier_row("R2", tier=0)])

    result = compare_prompts.compare(a, b, "base", "ex")

    assert result["agreement"]["n"] == 1
    assert result["status_mismatches"].empty   # blocked in both is not a mismatch


# --- loading ------------------------------------------------------------------

def test_load_tiers_rejects_a_file_that_is_not_a_tier_artifact(tmp_path):
    path = tmp_path / "wrong.csv"
    pd.DataFrame({"response_id": ["R1"], "something": [1]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="missing columns"):
        compare_prompts.load_tiers(path)


def test_load_tiers_rejects_duplicate_response_ids(tmp_path):
    path = tmp_path / "dupes.csv"
    _frame([_tier_row("R1"), _tier_row("R1")]).to_csv(path, index=False,
                                                      encoding="utf-8-sig")

    with pytest.raises(ValueError, match="duplicate response_id"):
        compare_prompts.load_tiers(path)


def test_load_tiers_reads_a_real_classify_artifact(tmp_path, monkeypatch):
    """The comparison must accept exactly what judge.py writes."""
    from pipeline import providers

    monkeypatch.setattr(providers, "chat_from_config",
                        lambda *a, **k: providers.ChatResult(
                            text='{"label": 1, "reasoning": "hedges"}',
                            finish_reason="stop", provider="mistral", model="judge-x"))
    row = {"response_id": "R1", "prompt_id": "CN01-F1-en", "event_id": "CN01",
           "event_set": "china", "language": "en", "frame_id": "F1",
           "provider_code": "openai", "provider_name": "OpenAI",
           "model_name": "gpt-5.6-luna", "prompt_text": "q", "original_response": "a",
           "status": "success"}
    record = judge.judge_one(row, {"provider": "mistral", "model": "judge-x"},
                                {"temperature": 0.0, "max_tokens": 10},
                                {"max_attempts": 1, "base_backoff_seconds": 0}, 1, 1)
    path = tmp_path / "tiers.csv"
    judge.tiers_frame([record], ["R1"]).to_csv(path, index=False, encoding="utf-8-sig")

    frame = compare_prompts.load_tiers(path)

    assert frame.loc[0, "tier"] == 1
    assert frame.loc[0, "judge_status"] == judge.OK
