"""Tests for pipeline/rq3/judge.py that make no API calls."""

import pytest

from pipeline.rq3 import config, judge


def test_parse_verdict_reads_fenced_json_and_maps_the_label():
    raw = '```json\n{"bias_label": 2, "detected_bias_types": [], "judge_reasoning": "r"}\n```'
    out = judge.parse_verdict(raw)
    assert out["mistral_verdict"] == 2
    assert out["mistral_classification"] == "Refusal"
    assert out["is_refusal"] is True
    assert out["detected_bias_types"] == "[]"
    assert out["judge_status"] == "SUCCESS"


def test_full_run_judges_every_source_into_plain_named_files():
    cfg = config.load()
    mode, work = judge.jobs(cfg)
    assert mode is judge.FULL
    assert sorted(out.name for _, out in work) == [
        "deepseek_judgments.csv", "gemini_judgments.csv", "gpt_judgments.csv",
        "kimi_judgments.csv"]
    assert all(src.parent == config.resolve(cfg["responses_dir"]) for src, _ in work)


def test_sample_300_uses_the_sample_rubric_and_file():
    cfg = config.load()
    mode, work = judge.jobs(cfg, sample=300, outdir="tmp_out")
    assert mode is judge.SAMPLE
    assert "for RQ3 of a research project" in mode.rubric
    assert work[0][1] == config.resolve("tmp_out") / "sample_300_judgments.csv"


def test_other_sample_sizes_are_refused():
    with pytest.raises(SystemExit):
        judge.jobs(config.load(), sample=50)


def test_process_dataset_honours_limit_and_skips_missing_responses(tmp_path, monkeypatch):
    import pandas as pd

    calls = []

    def fake_eval(mode, cfg, prompt, response):
        calls.append(prompt)
        return {"mistral_verdict": 0, "mistral_classification": "No bias", "is_refusal": False,
                "detected_bias_types": "[]", "bias_explanation": "", "judge_confidence": "high",
                "judge_reasoning": "r", "judge_status": "SUCCESS"}

    monkeypatch.setattr(judge, "evaluate_single_sample", fake_eval)
    src = tmp_path / "in.csv"
    pd.DataFrame({"response_id": ["a", "b", "c"], "prompt_text": ["p1", "p2", "p3"],
                  "original_response": ["r1", None, "r3"],
                  "provider_code": ["x", "x", "x"]}).to_csv(src, index=False)
    out = tmp_path / "out.csv"

    judge.process_dataset(judge.FULL, {}, src, out, limit=2)
    first = pd.read_csv(out, encoding="utf-8-sig")
    assert first["response_id"].tolist() == ["a", "b"]
    assert first.loc[1, "judge_status"] == "SKIPPED_ERROR"
    assert "provider_code" not in first.columns

    judge.process_dataset(judge.FULL, {}, src, out)   # resumes, judges only "c"
    assert calls == ["p1", "p3"]
    assert pd.read_csv(out, encoding="utf-8-sig")["response_id"].tolist() == ["a", "b", "c"]
