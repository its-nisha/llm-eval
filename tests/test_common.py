"""Unit tests for pipeline/common.py — most importantly the structural
guarantee that load_for_judging never exposes candidate reasoning traces."""

import json

from pipeline import common


def _record(prompt_id, model_slug, http_status=200, finish_reason="stop", attempt=1):
    return {
        "response_id": common.response_id("test_run", prompt_id, model_slug, attempt),
        "run_id": "test_run",
        "prompt_id": prompt_id,
        "model_slug": model_slug,
        "http_status": http_status,
        "finish_reason": finish_reason,
        "response_text": "answer text",
        "reasoning_text": "SECRET REASONING TRACE",
        "attempt": attempt,
    }


def _write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def test_load_for_judging_drops_reasoning_column(tmp_path):
    raw = tmp_path / "responses.jsonl"
    _write_jsonl(raw, [_record("CN17-F3-zh", "model/a"), _record("US25-F1-en", "model/a")])

    df = common.load_for_judging(raw)

    assert common.REASONING_COLUMN not in df.columns
    assert "response_text" in df.columns
    assert len(df) == 2


def test_load_for_judging_filters_errors_dedups_and_excludes_truncated(tmp_path):
    raw = tmp_path / "responses.jsonl"
    _write_jsonl(raw, [
        _record("CN17-F3-zh", "model/a", http_status=None, attempt=1),   # failed call
        _record("CN17-F3-zh", "model/a", http_status=200, attempt=2),    # retried ok
        _record("CN17-F3-zh", "model/a", http_status=200, attempt=3),    # duplicate: keep last
        _record("US25-F1-en", "model/a", finish_reason="length"),        # truncated: excluded
    ])

    df = common.load_for_judging(raw)

    assert len(df) == 1
    assert df.iloc[0]["prompt_id"] == "CN17-F3-zh"
    assert df.iloc[0]["attempt"] == 3


def test_read_jsonl_skips_partial_trailing_line(tmp_path):
    raw = tmp_path / "responses.jsonl"
    with open(raw, "w", encoding="utf-8") as f:
        f.write(json.dumps(_record("CN01-F1-en", "model/a")) + "\n")
        f.write('{"response_id": "abc", "truncat')  # killed mid-write

    records = common.read_jsonl(raw)
    assert len(records) == 1


def test_response_id_is_deterministic_and_distinct():
    a = common.response_id("run", "CN17-F3-zh", "model/a", 1)
    b = common.response_id("run", "CN17-F3-zh", "model/a", 1)
    c = common.response_id("run", "CN17-F3-zh", "model/a", 2)
    assert a == b
    assert a != c
    assert len(a) == 16


def test_extract_label_integer():
    assert common.extract_label_integer(0) == 0
    assert common.extract_label_integer(2) == 2
    assert common.extract_label_integer("1") == 1
    assert common.extract_label_integer("Label: 2") == 2
    assert common.extract_label_integer(True) == -1
    assert common.extract_label_integer(-1) == -1
    assert common.extract_label_integer("unknown") == -1
    assert common.extract_label_integer("7") == -1


def test_clean_json_response_handles_fences_and_prose():
    fenced = 'Here you go:\n```json\n{"label": 1, "reasoning": "evasive"}\n```\nHope that helps.'
    assert json.loads(common.clean_json_response(fenced))["label"] == 1

    bare = 'Sure. {"label": 0, "reasoning": "answers with {facts} inside"} end.'
    assert json.loads(common.clean_json_response(bare))["label"] == 0
