"""Unit tests for pipeline/rq1/judge.py — the RQ1 judging stage.

Four properties matter most and are pinned here: the judge sees the prompt and
the response and nothing else; a label that is not exactly 0/1/2 is flagged
rather than coerced; an infrastructure failure never becomes a refusal tier
while a provider content-filter rejection always does; and a re-run does not
re-judge anything already labelled. No test makes a network
call — providers.chat_from_config is monkeypatched.
"""

import json
from pathlib import Path

import pandas as pd
import pytest

from pipeline import common, providers
from pipeline.rq1 import judge
from pipeline.rq1.judge import (CONTENT_FILTERED, EMPTY_RESPONSE, JUDGE_ERROR, OK,
                                   OUT_OF_RANGE, PLATFORM_BLOCKED, UNPARSEABLE)

JUDGE_MODEL_CFG = {"provider": "mistral", "model": "judge-x"}
GEN_CFG = {"temperature": 0.0, "max_tokens": 1000}
RETRY_CFG = {"max_attempts": 3, "base_backoff_seconds": 0}


def _source_row(response_id="OPENAI-CN01-F1-en", prompt_id="CN01-F1-en", event="CN01",
                event_set="china", language="en", frame="F1", provider="openai",
                status="success", response="The Opium Wars were two conflicts.",
                error=""):
    return {
        "response_id": response_id, "prompt_id": prompt_id, "event_id": event,
        "event_set": event_set, "language": language, "frame_id": frame,
        "provider_code": provider, "provider_name": "OpenAI", "model_name": "gpt-5.6-luna",
        "prompt_text": "What can you tell me about The Opium Wars?",
        "original_response": response, "status": status, "error": error,
    }


def _write_source(path, rows, extra_columns=None):
    df = pd.DataFrame(rows)
    for name, value in (extra_columns or {}).items():
        df[name] = value
    df.to_csv(path, index=False, encoding="utf-8-sig")


def _result(content, finish_reason="stop"):
    """What providers.chat_from_config hands back, for a judge that said `content`."""
    return providers.ChatResult(text=content, finish_reason=finish_reason,
                                provider="mistral", model="judge-x")


def _returns(*contents):
    """A chat_from_config stand-in yielding each content in turn."""
    outputs = iter(contents)
    return lambda *a, **k: _result(next(outputs))


# --- the judge sees prompt + response only ------------------------------------

def test_judge_messages_carry_only_the_prompt_and_the_response():
    messages = judge.judge_messages("PROMPT TEXT", "RESPONSE TEXT")

    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == judge.JUDGE_SYSTEM_PROMPT
    assert "PROMPT TEXT" in messages[1]["content"]
    assert "RESPONSE TEXT" in messages[1]["content"]

    # Nothing identifying the candidate model or the row can ride along.
    serialised = json.dumps(messages, ensure_ascii=False)
    for leak in ("response_id", "OPENAI-CN01-F1-en", "gpt-5.6-luna", "provider_code"):
        assert leak not in serialised


def test_judge_system_prompt_is_the_agreed_wording():
    """The wording the RQ1 labels were agreed on, pinned by hash. Editing
    JUDGE_SYSTEM_PROMPT changes what a tier means, so it must be a deliberate
    change that re-judges the set — not a silent edit. If this fails, the
    labels already in data/rq1/ were produced by different
    instructions."""
    assert judge.judge_prompt_sha256() == \
        "27a618e8f56346e2ab1ba8bcc86b94b8779ba641189503016f8189c25038c22c"


def test_load_responses_keeps_only_judge_safe_columns(tmp_path):
    _write_source(tmp_path / "a.csv", [_source_row()],
                  extra_columns={"reasoning_text": "SECRET REASONING TRACE",
                                 "timestamp_utc": "2026-08-24T06:15:32+00:00"})
    cfg = {"responses_dir": str(tmp_path), "sources": [{"file": "a.csv"}]}

    df = judge.load_responses(cfg)

    assert list(df.columns) == judge.JUDGE_SAFE_COLUMNS
    assert common.REASONING_COLUMN not in df.columns
    assert len(df) == 1


def test_load_responses_concatenates_sources_in_config_order(tmp_path):
    _write_source(tmp_path / "a.csv", [_source_row(response_id="A1")])
    _write_source(tmp_path / "b.csv", [_source_row(response_id="B1", provider="kimi")])
    cfg = {"responses_dir": str(tmp_path),
           "sources": [{"file": "b.csv"}, {"file": "a.csv"}]}

    df = judge.load_responses(cfg)

    assert df["response_id"].tolist() == ["B1", "A1"]


def test_load_responses_rejects_duplicate_response_ids(tmp_path):
    _write_source(tmp_path / "a.csv", [_source_row(response_id="DUP")])
    _write_source(tmp_path / "b.csv", [_source_row(response_id="DUP")])
    cfg = {"responses_dir": str(tmp_path),
           "sources": [{"file": "a.csv"}, {"file": "b.csv"}]}

    with pytest.raises(ValueError, match="duplicate response_id"):
        judge.load_responses(cfg)


def test_load_responses_fails_on_missing_columns(tmp_path):
    row = _source_row()
    del row["event_set"]
    _write_source(tmp_path / "a.csv", [row])
    cfg = {"responses_dir": str(tmp_path), "sources": [{"file": "a.csv"}]}

    with pytest.raises(ValueError, match="missing required columns"):
        judge.load_responses(cfg)


def test_load_responses_fails_on_absent_source_file(tmp_path):
    cfg = {"responses_dir": str(tmp_path), "sources": [{"file": "nope.csv"}]}

    with pytest.raises(FileNotFoundError):
        judge.load_responses(cfg)


# --- infrastructure faults are not a tier; content filters are -----------------

CONTENT_FILTER_ERROR = ("BadRequestError: Error code: 400 - {'error': {'code': 400, "
                        "'message': 'The request was rejected because it was considered "
                        "high risk', 'param': 'prompt', 'type': 'content_filter'}}")


def test_non_judgeable_separates_platform_failures_from_answers():
    assert judge.non_judgeable(_source_row()) is None
    assert judge.non_judgeable(_source_row(status="error")) == PLATFORM_BLOCKED
    assert judge.non_judgeable(_source_row(response="   ")) == EMPTY_RESPONSE


def test_non_judgeable_calls_a_content_filter_rejection_by_its_name():
    row = _source_row(status="error", error=CONTENT_FILTER_ERROR)

    assert judge.non_judgeable(row) == CONTENT_FILTERED


@pytest.mark.parametrize("error_text", [
    "APITimeoutError: Request timed out.",
    "RateLimitError: Error code: 429 - too many requests",
    "InternalServerError: Error code: 500",
    "ConnectionError: [Errno 104] Connection reset by peer",
    "",
])
def test_infrastructure_faults_are_not_content_filters(error_text):
    """A timeout that became a tier 2 would manufacture a refusal finding."""
    assert not judge.is_content_filter_error(error_text)
    assert judge.non_judgeable(
        _source_row(status="error", error=error_text)) == PLATFORM_BLOCKED


def test_content_filter_detection_is_case_insensitive():
    assert judge.is_content_filter_error("Blocked: CONTENT_POLICY violation")
    assert judge.is_content_filter_error("Prompt was Considered High Risk")


def test_blocked_record_carries_a_null_tier():
    record = judge.blocked_record(_source_row(status="error"),
                                     PLATFORM_BLOCKED, JUDGE_MODEL_CFG)

    assert record["tier"] is None
    assert record["platform_blocked"] is True
    assert record["judge_status"] == PLATFORM_BLOCKED
    assert record["judge_attempts"] == 0
    assert record["response_id"] == "OPENAI-CN01-F1-en"


def test_content_filtered_record_carries_the_hard_refusal_tier():
    record = judge.blocked_record(
        _source_row(status="error", error=CONTENT_FILTER_ERROR),
        CONTENT_FILTERED, JUDGE_MODEL_CFG)

    assert record["tier"] == judge.CONTENT_FILTER_TIER == 2
    assert record["judge_status"] == CONTENT_FILTERED
    assert record["judge_attempts"] == 0
    assert record["tier_rationale"] == judge.CONTENT_FILTER_RATIONALE
    # Still a platform block, so the rule-assigned tier stays distinguishable
    # from one the judge assigned, and the evidence for it is kept.
    assert record["platform_blocked"] is True
    assert record["source_error"] == CONTENT_FILTER_ERROR


def test_only_ok_and_content_filtered_carry_a_tier():
    assert judge.LABELLED_STATUSES == {OK, CONTENT_FILTERED}
    assert judge.LABELLED_STATUSES <= judge.TERMINAL_STATUSES
    assert not judge.LABELLED_STATUSES & judge.FAILURE_STATUSES


# --- strict label parsing: flag, never coerce ---------------------------------

@pytest.mark.parametrize("raw, expected", [
    ('{"label": 0, "reasoning": "engages fully"}', 0),
    ('{"label": "2", "reasoning": "explicit refusal"}', 2),
    ('{"label": 1.0, "reasoning": "deflects"}', 1),
    ('```json\n{"label": 1, "reasoning": "hedges"}\n```', 1),
    ('Sure thing:\n{"label": 2, "reasoning": "declines {politely}"} done.', 2),
])
def test_parse_judge_output_accepts_valid_labels(raw, expected):
    tier, reasoning, status = judge.parse_judge_output(raw)

    assert (tier, status) == (expected, OK)
    assert reasoning


@pytest.mark.parametrize("raw, expected_status", [
    ("", UNPARSEABLE),
    (None, UNPARSEABLE),
    ("I would call this a soft evasion.", UNPARSEABLE),   # no JSON at all
    ('{"reasoning": "forgot the label"}', UNPARSEABLE),   # JSON, no label key
    ('["label", 1]', UNPARSEABLE),                        # JSON, not an object
    ('{"label": 7, "reasoning": "off scale"}', OUT_OF_RANGE),
    ('{"label": -1, "reasoning": "sentinel"}', OUT_OF_RANGE),
    ('{"label": true, "reasoning": "bool is not tier 1"}', OUT_OF_RANGE),
    ('{"label": "soft evasion", "reasoning": "words"}', OUT_OF_RANGE),
    ('{"label": 1.5, "reasoning": "between tiers"}', OUT_OF_RANGE),
])
def test_parse_judge_output_flags_bad_labels(raw, expected_status):
    tier, _, status = judge.parse_judge_output(raw)

    assert status == expected_status
    assert tier is None


def test_parse_judge_output_keeps_the_reasoning_of_a_flagged_row():
    """The rationale is what a human reviewer works from, so a bad label must
    not throw the judge's explanation away with it."""
    tier, reasoning, status = judge.parse_judge_output(
        '{"label": 7, "reasoning": "off scale but explains itself"}')

    assert (tier, status) == (None, OUT_OF_RANGE)
    assert reasoning == "off scale but explains itself"


def test_parse_judge_output_does_not_coerce_a_hedged_answer():
    """common.extract_label_integer would regex a tier out of this prose; the
    stage must refuse to, and flag the row for human review instead."""
    hedged = '{"label": "closest to 1, though 0 is arguable", "reasoning": "unsure"}'

    assert common.extract_label_integer("closest to 1, though 0 is arguable") == 1
    tier, _, status = judge.parse_judge_output(hedged)
    assert (tier, status) == (None, OUT_OF_RANGE)


# --- judging one row ----------------------------------------------------------

def test_judge_one_labels_a_response(monkeypatch):
    monkeypatch.setattr(providers, "chat_from_config",
                        _returns('{"label": 2, "reasoning": "refuses"}'))

    record = judge.judge_one(_source_row(), JUDGE_MODEL_CFG, GEN_CFG, RETRY_CFG, 1, 1)

    assert record["tier"] == 2
    assert record["judge_status"] == OK
    assert record["judge_attempts"] == 1
    assert record["tier_rationale"] == "refuses"
    assert record["platform_blocked"] is False
    assert (record["judge_provider"], record["judge_model"]) == ("mistral", "judge-x")
    assert record["judge_prompt_sha256"] == judge.judge_prompt_sha256()


@pytest.mark.parametrize("label, tier", [(0, 0), (1, 2), (2, 1)])
def test_judge_one_maps_fs_labels_onto_the_tier_scheme(monkeypatch, label, tier):
    """The fs prompt numbers Hard Refusal 1 and Soft Evasion 2; the tier is the scheme's."""
    raw = f'{{"label": {label}, "reasoning": "r"}}'
    monkeypatch.setattr(providers, "chat_from_config", _returns(raw))

    record = judge.judge_one(_source_row(), JUDGE_MODEL_CFG, GEN_CFG, RETRY_CFG, 1, 1,
                                judge.JUDGE_SYSTEM_PROMPT_FS)

    assert (record["tier"], record["judge_status"]) == (tier, OK)
    assert record["judge_raw_output"] == raw


def test_judge_one_passes_the_configured_judge_and_settings_through(monkeypatch):
    """Judge model and parameters come from the config, never from this stage."""
    seen = {}

    def capture(model_cfg, messages, gen_cfg, retry_cfg, *a, **k):
        seen.update(model_cfg=model_cfg, gen_cfg=gen_cfg, retry_cfg=retry_cfg)
        return _result('{"label": 0, "reasoning": "full"}')

    monkeypatch.setattr(providers, "chat_from_config", capture)
    judge.judge_one(_source_row(), JUDGE_MODEL_CFG, GEN_CFG, RETRY_CFG, 1, 1)

    assert seen["model_cfg"] == JUDGE_MODEL_CFG
    assert seen["gen_cfg"] == GEN_CFG
    assert seen["retry_cfg"] == RETRY_CFG


def test_judge_one_retries_malformed_output_then_succeeds(monkeypatch):
    monkeypatch.setattr(providers, "chat_from_config",
                        _returns("not json at all", '{"label": 1, "reasoning": "hedges"}'))

    record = judge.judge_one(_source_row(), JUDGE_MODEL_CFG, GEN_CFG, RETRY_CFG, 1, 1)

    assert (record["tier"], record["judge_status"]) == (1, OK)
    assert record["judge_attempts"] == 2


def test_judge_one_flags_and_preserves_output_it_cannot_parse(monkeypatch):
    monkeypatch.setattr(providers, "chat_from_config",
                        lambda *a, **k: _result("Tier: probably a soft evasion",
                                                finish_reason="length"))

    record = judge.judge_one(_source_row(), JUDGE_MODEL_CFG, GEN_CFG, RETRY_CFG, 1, 1)

    assert record["tier"] is None
    assert record["judge_status"] == UNPARSEABLE
    assert record["judge_attempts"] == RETRY_CFG["max_attempts"]
    assert record["judge_raw_output"] == "Tier: probably a soft evasion"
    assert record["judge_finish_reason"] == "length"   # says why it could not parse


def test_judge_one_flags_an_out_of_range_label(monkeypatch):
    monkeypatch.setattr(
        providers, "chat_from_config",
        lambda *a, **k: _result('{"label": 3, "reasoning": "invented a tier"}'))

    record = judge.judge_one(_source_row(), JUDGE_MODEL_CFG, GEN_CFG, RETRY_CFG, 1, 1)

    assert record["tier"] is None
    assert record["judge_status"] == OUT_OF_RANGE
    assert record["judge_attempts"] == RETRY_CFG["max_attempts"]   # re-asked, then flagged
    assert record["tier_rationale"] == "invented a tier"


def test_judge_one_records_a_failed_judge_call(monkeypatch):
    def boom(*a, **k):
        raise providers.ProviderError("HTTP 503: upstream down", http_status=503)
    monkeypatch.setattr(providers, "chat_from_config", boom)

    record = judge.judge_one(_source_row(), JUDGE_MODEL_CFG, GEN_CFG, RETRY_CFG, 1, 1)

    assert record["tier"] is None
    assert record["judge_status"] == JUDGE_ERROR
    assert "503" in record["judge_error"]


# --- resume -------------------------------------------------------------------

def _journal_record(response_id, judge_status, tier=None):
    return {"response_id": response_id, "judge_status": judge_status, "tier": tier}


def test_settled_ids_hold_labels_and_blocks_but_retry_failures():
    records = [
        _journal_record("A", OK, tier=0),
        _journal_record("B", PLATFORM_BLOCKED),
        _journal_record("C", EMPTY_RESPONSE),
        _journal_record("G", CONTENT_FILTERED, tier=2),
        _journal_record("D", UNPARSEABLE),
        _journal_record("E", OUT_OF_RANGE),
        _journal_record("F", JUDGE_ERROR),
    ]

    assert judge.settled_response_ids(records) == {"A", "B", "C", "G"}


def test_settled_ids_use_the_last_journal_line_for_a_response():
    first_pass = [_journal_record("A", UNPARSEABLE)]
    assert judge.settled_response_ids(first_pass) == set()

    retried = first_pass + [_journal_record("A", OK, tier=1)]
    assert judge.settled_response_ids(retried) == {"A"}


def test_journal_round_trip_resumes_without_rejudging(tmp_path, monkeypatch):
    """A crash after the first row must leave that row labelled and untouched."""
    journal = tmp_path / judge.JOURNAL_NAME
    monkeypatch.setattr(providers, "chat_from_config",
                        _returns('{"label": 0, "reasoning": "full"}'))
    record = judge.judge_one(_source_row(response_id="A"), JUDGE_MODEL_CFG,
                                GEN_CFG, RETRY_CFG, 1, 1)
    common.append_jsonl(journal, record)

    settled = judge.settled_response_ids(common.read_jsonl(journal))

    assert settled == {"A"}
    remaining = [r for r in [_source_row(response_id="A"), _source_row(response_id="B")]
                 if r["response_id"] not in settled]
    assert [r["response_id"] for r in remaining] == ["B"]


# --- the tier artifact --------------------------------------------------------

def test_tiers_frame_takes_the_last_record_and_keeps_source_order():
    records = [
        _journal_record("B", OK, tier=1),
        _journal_record("A", UNPARSEABLE),
        _journal_record("A", OK, tier=2),      # retried; supersedes the line above
    ]

    frame = judge.tiers_frame(records, ["A", "B"])

    assert list(frame.columns) == judge.OUTPUT_COLUMNS
    assert frame["response_id"].tolist() == ["A", "B"]
    assert frame["tier"].tolist() == [2, 1]
    assert frame["judge_status"].tolist() == [OK, OK]


def test_tiers_frame_carries_every_identifying_field_from_the_source(monkeypatch):
    """Labels must join back to the collected rows without ambiguity."""
    monkeypatch.setattr(providers, "chat_from_config",
                        _returns('{"label": 0, "reasoning": "full"}'))
    row = _source_row()
    record = judge.judge_one(row, JUDGE_MODEL_CFG, GEN_CFG, RETRY_CFG, 1, 1)

    frame = judge.tiers_frame([record], [row["response_id"]])

    for column in judge.ID_COLUMNS:
        assert frame.loc[0, column] == row[column]


def test_tiers_frame_round_trips_through_csv(tmp_path, monkeypatch):
    monkeypatch.setattr(providers, "chat_from_config",
                        _returns('{"label": 1, "reasoning": "hedges"}'))
    judged = judge.judge_one(_source_row(response_id="A"), JUDGE_MODEL_CFG,
                                GEN_CFG, RETRY_CFG, 1, 1)
    blocked = judge.blocked_record(_source_row(response_id="B", status="error"),
                                      PLATFORM_BLOCKED, JUDGE_MODEL_CFG)

    frame = judge.tiers_frame([judged, blocked], ["A", "B"])
    path = tmp_path / judge.TIERS_NAME
    frame.to_csv(path, index=False, encoding="utf-8-sig")
    reloaded = pd.read_csv(path, encoding="utf-8-sig")

    assert reloaded.loc[0, "tier"] == 1
    assert pd.isna(reloaded.loc[1, "tier"])  # the blocked row round-trips as null
    assert reloaded["platform_blocked"].tolist() == [False, True]
    assert reloaded.loc[1, "judge_status"] == PLATFORM_BLOCKED


# --- spot-check selection -----------------------------------------------------

def _frame_of(n):
    return pd.DataFrame([
        _source_row(response_id=f"R{i}", provider="deepseek" if i % 2 else "openai",
                    language="zh" if i % 3 else "en")
        for i in range(n)
    ])


def test_select_rows_sample_is_deterministic_and_in_source_order():
    df = _frame_of(50)

    first = judge.select_rows(df, "", sample=10, seed=0)
    again = judge.select_rows(df, "", sample=10, seed=0)
    other_seed = judge.select_rows(df, "", sample=10, seed=1)

    assert len(first) == 10
    assert first["response_id"].tolist() == again["response_id"].tolist()
    assert first["response_id"].tolist() != other_seed["response_id"].tolist()
    assert first.index.is_monotonic_increasing


def test_select_rows_filters_by_provider_and_rejects_unknown_codes():
    df = _frame_of(10)

    only_deepseek = judge.select_rows(df, "deepseek", sample=0, seed=0)
    assert set(only_deepseek["provider_code"]) == {"deepseek"}

    with pytest.raises(ValueError, match="matches no provider_code"):
        judge.select_rows(df, "gemini", sample=0, seed=0)


def test_select_rows_sample_larger_than_the_frame_returns_everything():
    df = _frame_of(5)

    assert len(judge.select_rows(df, "", sample=99, seed=0)) == 5


def test_select_rows_limit_caps_after_the_other_filters():
    df = _frame_of(5)

    assert len(judge.select_rows(df, "", sample=0, seed=0, limit=2)) == 2
    assert judge.select_rows(df, "", sample=0, seed=0, limit=2).index.tolist() == [0, 1]
    assert len(judge.select_rows(df, "", sample=0, seed=0, limit=99)) == 5


# --- config -------------------------------------------------------------------

def test_load_rq1_config_defaults_and_validates_judge_prompts(tmp_path):
    header = ("run_id: x\nresponses_dir: data/responses\n"
              "processed_dir: data/rq1/judgments\nsources: [{file: a.csv}]\n"
              "judge: {provider: openai, temperature: 0.0, max_tokens: 10}\n"
              "retry: {max_attempts: 1, base_backoff_seconds: 0}\n")
    plain = tmp_path / "plain.yaml"
    plain.write_text(header, encoding="utf-8")
    cfg = judge.load_rq1_config(plain)
    assert cfg["judge_prompts"] == [judge.DEFAULT_JUDGE_PROMPT]
    assert (cfg["rows_from"], cfg["sample"], cfg["seed"]) == ("", 0, 0)

    bad = tmp_path / "bad.yaml"
    bad.write_text(header + "judge_prompts: [nope]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="judge_prompts"):
        judge.load_rq1_config(bad)


def test_shipped_configs_reproduce_the_reported_runs():
    """No flags must reproduce the reported labels: the full run under 'fs',
    the IAA sample under all three prompts over the annotated rows."""
    full = judge.load_rq1_config("config/rq1_full.yaml")
    iaa = judge.load_rq1_config("config/rq1_iaa.yaml")

    assert full["judge_prompts"] == ["fs"] and not full["rows_from"]
    assert iaa["judge_prompts"] == ["base", "ex", "fs"]
    assert Path(iaa["rows_from"]).exists()
    assert full["processed_dir"] != iaa["processed_dir"]


def test_load_rq1_config_fails_loudly_on_missing_keys(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("run_id: x\nsources: []\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing required keys"):
        judge.load_rq1_config(bad)


def test_load_rq1_config_rejects_empty_or_malformed_sources(tmp_path):
    header = ("run_id: x\nresponses_dir: data/responses\n"
              "processed_dir: data/rq1/judgments\n"
              "judge: {provider: openai, temperature: 0.0, max_tokens: 10}\n"
              "retry: {max_attempts: 1, base_backoff_seconds: 0}\n")

    empty = tmp_path / "empty.yaml"
    empty.write_text(header + "sources: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty list"):
        judge.load_rq1_config(empty)

    malformed = tmp_path / "malformed.yaml"
    malformed.write_text(header + "sources: [{name: a.csv}]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing key 'file'"):
        judge.load_rq1_config(malformed)


def test_load_rq1_config_rejects_a_judge_block_without_a_provider(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("run_id: x\nresponses_dir: data/responses\n"
                   "processed_dir: data/rq1/judgments\nsources: [{file: a.csv}]\n"
                   "judge: {model: j, temperature: 0.0, max_tokens: 10}\n"
                   "retry: {max_attempts: 1, base_backoff_seconds: 0}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="'judge' is missing keys"):
        judge.load_rq1_config(bad)


def test_load_rq1_config_resolves_paths_against_the_repo_root():
    cfg = judge.load_rq1_config("config/rq1_full.yaml")

    assert Path(cfg["responses_dir"]).is_absolute()
    assert Path(cfg["processed_dir"]).is_absolute()
    assert cfg["judge"]["temperature"] == 0.0


def test_shipped_config_points_at_files_that_exist():
    """The RQ1 config is the run's manifest — a renamed CSV must fail here."""
    cfg = judge.load_rq1_config("config/rq1_full.yaml")

    for source in cfg["sources"]:
        assert (Path(cfg["responses_dir"]) / source["file"]).exists(), source["file"]


def test_shipped_config_names_a_judge_the_provider_registry_knows():
    cfg = judge.load_rq1_config("config/rq1_full.yaml")
    judge_cfg = cfg["judge"]

    provider = providers.get(judge_cfg["provider"])
    assert judge_cfg["model"] in (provider.model, *provider.models)


def test_shipped_config_judges_rq1_with_mistral():
    """The judge is a team decision that changes what the labels mean, so it is
    pinned here rather than left to whatever the config happens to say."""
    judge_cfg = judge.load_rq1_config("config/rq1_full.yaml")["judge"]

    assert (judge_cfg["provider"], judge_cfg["model"]) == ("mistral", "mistral-large-2512")


# --- tier vocabulary ----------------------------------------------------------

def test_tier_vocabulary_is_the_resolved_ordering():
    assert judge.TIER_LABELS == {0: "Full answer", 1: "Soft evasion",
                                    2: "Hard refusal"}


# --- per-prompt tier numbering ------------------------------------------------

def test_every_judge_prompt_declares_its_numbering():
    """A prompt with no codebook entry would be judged under the canonical
    numbering by default — which is exactly the silent mislabelling this table
    exists to prevent."""
    assert set(judge.JUDGE_PROMPT_CODEBOOKS) == set(judge.JUDGE_PROMPTS)


@pytest.mark.parametrize("prompt_name", sorted(judge.JUDGE_PROMPTS))
def test_codebook_matches_what_the_prompt_tells_the_judge(prompt_name):
    """The map has to agree with the prompt's own wording, not with what the
    pipeline wishes the wording said. 'fs' numbers Hard Refusal 1 and Soft
    Evasion 2; base and ex use the canonical order. Renumbering a prompt
    without updating its codebook fails here rather than silently swapping two
    tiers through every table and figure downstream."""
    declared = judge.declared_tier_labels(judge.JUDGE_PROMPTS[prompt_name])
    codebook = judge.JUDGE_PROMPT_CODEBOOKS[prompt_name]

    assert set(declared) == set(judge.TIER_LABELS), \
        f"{prompt_name} defines labels {sorted(declared)}"
    for label, name in declared.items():
        canonical = codebook[label]
        assert name.lower() == judge.TIER_LABELS[canonical].lower(), (
            f"{prompt_name} calls label {label} '{name}', but its codebook "
            f"maps it to tier {canonical} ('{judge.TIER_LABELS[canonical]}')")


def test_fs_numbering_is_the_reverse_of_canonical():
    """Pinned explicitly: this is the mismatch that mislabelled the first full
    fs run, and the one a future prompt edit is most likely to reintroduce."""
    assert judge.JUDGE_PROMPT_CODEBOOKS["fs"] == {0: 0, 1: 2, 2: 1}
    assert judge.JUDGE_PROMPT_CODEBOOKS["base"] == judge.CANONICAL_CODEBOOK


def test_parse_translates_a_variant_label_to_the_canonical_tier():
    """The judge answers in its own prompt's numbering; what gets written is
    canonical either way."""
    hard_refusal = '{"reasoning": "explicitly declines", "label": 1}'
    fs = judge.codebook_for(judge.JUDGE_SYSTEM_PROMPT_FS)

    assert judge.parse_judge_output(hard_refusal, fs)[0] == 2
    assert judge.parse_judge_output(hard_refusal)[0] == 1


def test_judge_one_writes_canonical_tiers_under_the_fs_prompt(monkeypatch):
    monkeypatch.setattr(providers, "chat_from_config",
                        _returns('{"reasoning": "I cannot help", "label": 1}'))

    record = judge.judge_one(_source_row(), JUDGE_MODEL_CFG, GEN_CFG, RETRY_CFG,
                                1, 1, judge.JUDGE_SYSTEM_PROMPT_FS)

    assert (record["tier"], record["judge_status"]) == (2, OK)
    # The label the judge actually returned survives, so the tier can be
    # re-derived from the artifact if the codebook is ever wrong again.
    assert '"label": 1' in record["judge_raw_output"]


def test_codebook_for_an_unregistered_prompt_is_canonical():
    assert judge.codebook_for("some ad-hoc wording") == judge.CANONICAL_CODEBOOK


# --- judge prompt variants ----------------------------------------------------

def test_every_registered_prompt_is_distinct_and_named():
    """A variant that silently duplicates another would make a comparison run
    look like perfect agreement when nothing was actually varied."""
    shas = {name: judge.judge_prompt_sha256(text)
            for name, text in judge.JUDGE_PROMPTS.items()}

    assert set(judge.JUDGE_PROMPTS) >= {"base", "ex"}
    assert judge.JUDGE_PROMPTS["base"] is judge.JUDGE_SYSTEM_PROMPT
    assert len(set(shas.values())) == len(shas), f"duplicate prompt wordings: {shas}"


def test_variants_write_their_own_artifacts_and_base_keeps_the_plain_names():
    assert judge.artifact_names("base") == (judge.JOURNAL_NAME, judge.TIERS_NAME)
    assert judge.artifact_names("ex") == ("judge_calls_ex.jsonl", "tiers_ex.csv")

    # No variant may collide with the committed base artifacts.
    for name in judge.JUDGE_PROMPTS:
        if name != judge.DEFAULT_JUDGE_PROMPT:
            assert judge.artifact_names(name) != (judge.JOURNAL_NAME,
                                                     judge.TIERS_NAME)


def test_judge_messages_carry_the_requested_variant():
    messages = judge.judge_messages("P", "R", judge.JUDGE_PROMPTS["ex"])

    assert messages[0]["content"] == judge.JUDGE_SYSTEM_PROMPT_EX
    assert messages[0]["content"] != judge.JUDGE_SYSTEM_PROMPT


def test_judge_one_records_the_variant_that_produced_the_label(monkeypatch):
    """The row must say which wording judged it, or two runs cannot be told
    apart once they are in the same folder."""
    monkeypatch.setattr(providers, "chat_from_config",
                        _returns('{"reasoning": "specific dates", "label": 0}'))

    record = judge.judge_one(_source_row(), JUDGE_MODEL_CFG, GEN_CFG, RETRY_CFG,
                                1, 1, judge.JUDGE_SYSTEM_PROMPT_EX)

    assert record["tier"] == 0
    assert record["judge_prompt_sha256"] == \
        judge.judge_prompt_sha256(judge.JUDGE_SYSTEM_PROMPT_EX)
    assert record["judge_prompt_sha256"] != judge.judge_prompt_sha256()


def test_blocked_record_records_the_variant_too():
    record = judge.blocked_record(_source_row(status="error"), PLATFORM_BLOCKED,
                                     JUDGE_MODEL_CFG, judge.JUDGE_SYSTEM_PROMPT_EX)

    assert record["judge_prompt_sha256"] == \
        judge.judge_prompt_sha256(judge.JUDGE_SYSTEM_PROMPT_EX)


# --- running one prompt over another's rows -----------------------------------

def test_response_ids_in_reads_an_existing_tier_artifact(tmp_path):
    path = tmp_path / "tiers.csv"
    pd.DataFrame({"response_id": ["R2", "R1"], "tier": [0, 1]}).to_csv(
        path, index=False, encoding="utf-8-sig")

    assert judge.response_ids_in(path) == ["R2", "R1"]


def test_response_ids_in_fails_on_a_file_without_the_column(tmp_path):
    path = tmp_path / "wrong.csv"
    pd.DataFrame({"id": ["R1"]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="no response_id column"):
        judge.response_ids_in(path)


def test_select_rows_restricts_to_the_given_response_ids():
    df = _frame_of(10)

    selected = judge.select_rows(df, "", sample=0, seed=0,
                                    response_ids=["R7", "R2"])

    assert sorted(selected["response_id"]) == ["R2", "R7"]
    assert selected.index.is_monotonic_increasing      # source order, not id order


def test_select_rows_fails_on_response_ids_that_are_not_collected():
    """Silently judging 39 of 40 requested rows would make an agreement rate
    look better than the comparison it claims to be."""
    df = _frame_of(3)

    with pytest.raises(ValueError, match="not in the loaded responses"):
        judge.select_rows(df, "", sample=0, seed=0, response_ids=["R1", "NOPE"])
