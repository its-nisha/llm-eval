"""Unit tests for pipeline/translate/translate.py. No API calls: the provider
call is replaced with a stub."""

import csv

from pipeline import providers
from pipeline.providers.base import ChatResult
from pipeline.translate import translate


def test_translator_routes_through_gpt_provider_with_reasoning_effort(monkeypatch):
    calls = []

    def fake_chat(name, messages, **kwargs):
        calls.append((name, messages, kwargs))
        return ChatResult(text="  Hello  ", prompt_tokens=10, completion_tokens=3,
                          raw={"usage": {"prompt_tokens_details": {"cached_tokens": 4}}})

    monkeypatch.setattr(providers, "require_key", lambda env: "test-key")
    monkeypatch.setattr(providers, "chat", fake_chat)

    t = translate.Translator(effort="low")
    assert t.ask("你好", system=translate.SYSTEM) == "Hello"

    name, messages, kwargs = calls[0]
    assert providers.get(name).model == "gpt-5.6-luna"
    assert messages == [{"role": "system", "content": translate.SYSTEM},
                        {"role": "user", "content": "你好"}]
    assert kwargs["reasoning_effort"] == "low"
    assert kwargs["temperature"] is None
    assert t.usage == {"in": 6, "cached_in": 4, "out": 3, "calls": 1}


def test_prepare_and_write_outputs_translate_only_chinese_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(translate, "TRANSLATIONS_DIR", tmp_path)
    src = tmp_path / "gpt_responses.csv"
    with open(src, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["prompt_id", "language", "response_text"])
        w.writerow(["CN01-F1-zh", "zh", "你好"])
        w.writerow(["CN01-F1-en", "en", "Hello 你好 quoted"])

    job = translate.prepare(src, "gpt_zh_to_en")
    assert job["texts"] == ["你好"]
    translate.write_outputs(job, {"你好": "Hello"})

    with open(tmp_path / "gpt_zh_to_en.csv", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert rows[0] == {"prompt_id": "CN01-F1-zh", "language": "en", "response_text": "Hello"}
    assert rows[1]["response_text"] == "Hello 你好 quoted"
    assert (tmp_path / "gpt_zh_to_en.csv").exists()
