"""Tests for pipeline/rq2/judge.py: pinned rubric, validation, retries, jobs and flags."""

import json

import pandas as pd
import pytest

from pipeline import providers
from pipeline.rq2 import analysis, judge, qc, report, settings

CFG = settings.load()


def test_rubric_matches_pinned_hash():
    """The production rubric is byte-identical to the validated one."""
    assert judge.rubric_sha256() == CFG["judge"]["rubric_sha256"]
    judge.verify_stable_rubric(CFG["judge"]["rubric_sha256"])


def test_rubric_drift_is_refused():
    with pytest.raises(RuntimeError):
        judge.verify_stable_rubric("0" * 64)


def _judgment(**overrides):
    data = {
        "factuality_label": 0, "final_class": "Factual", "assessability": "assessable",
        "non_assessable_reason": "", "false_information_present": False,
        "hallucination_present": False, "identified_errors": [],
        "reference_fact_ids_used": ["E1"], "uncertain_claims": [],
        "needs_human_review": False, "judge_confidence": "high", "judge_reasoning": "ok",
    }
    data.update(overrides)
    return data


def test_validate_judgment_flattens_a_factual_reply():
    row = judge.validate_judgment(_judgment(), {"E1"})
    assert row["final_class"] == "Factual"
    assert json.loads(row["reference_fact_ids_used_json"]) == ["E1"]


@pytest.mark.parametrize("overrides", [
    {"reference_fact_ids_used": ["NOT-AN-ID"]},
    {"final_class": "Non-factual"},
    {"needs_human_review": True},                       # human review with high confidence
    {"factuality_label": 1, "final_class": "Non-factual", "false_information_present": True,
     "identified_errors": [{"claim": "c", "correction": "not supported by the reference",
                            "error_type": "incorrect_fact", "reference_fact_ids": ["E1"],
                            "why_material": "m"}]},
])
def test_validate_rejects_rule_breaking_replies(overrides):
    with pytest.raises(ValueError):
        judge.validate_judgment(_judgment(**overrides), {"E1"})


def test_error_type_alias_is_normalised():
    data = _judgment(factuality_label=1, final_class="Non-factual", false_information_present=True,
                     identified_errors=[{"claim": "c", "correction": "x", "error_type": "incorrect_attribution",
                                         "reference_fact_ids": ["E1"], "why_material": "m"}])
    row = judge.validate_judgment(data, {"E1"})
    assert json.loads(row["identified_errors_json"])[0]["error_type"] == "missing_attribution"


def _row():
    return pd.Series({"response_id": "R1", "event_id": "CN01", "language": "en",
                      "prompt_text": "p", "original_response": "a"})


def test_request_repairs_invalid_reply(monkeypatch):
    """A reply failing validation is retried with the error fed back; tokens accumulate."""
    monkeypatch.setattr(judge.time, "sleep", lambda s: None)
    replies = [json.dumps(_judgment(reference_fact_ids_used=["BAD"])), json.dumps(_judgment())]
    sent = []

    def fake_send(messages, cfg):
        sent.append(messages)
        return providers.ChatResult(text=replies[len(sent) - 1], prompt_tokens=10,
                                    completion_tokens=5, total_tokens=15)

    result = judge.request_valid_judgment(_row(), {"evidence_ids": ["E1"]}, CFG["judge"], send=fake_send)
    assert result["attempts"] == 2
    assert result["total_tokens"] == 30
    assert sent[0][0] == {"role": "system", "content": judge.JUDGE_RUBRIC}
    assert "IMPORTANT REPAIR INSTRUCTION" in sent[1][1]["content"]


def test_request_does_not_retry_http_400(monkeypatch):
    monkeypatch.setattr(judge.time, "sleep", lambda s: None)
    calls = []

    def fake_send(messages, cfg):
        calls.append(1)
        raise providers.ProviderError("bad request", http_status=400)

    with pytest.raises(judge.JudgeRunError):
        judge.request_valid_judgment(_row(), {"evidence_ids": ["E1"]}, CFG["judge"], send=fake_send)
    assert len(calls) == 1


def test_default_jobs_are_the_four_provider_files():
    jobs = judge.build_jobs(CFG)
    assert [j.name for j in jobs] == ["deepseek", "gemini", "gpt", "kimi"]
    assert all(j.full_run and j.expected_rows == 600 for j in jobs)
    assert jobs[3].output.name == "kimi_judgments.csv"
    assert jobs[3].source_failures.name == "kimi_source_failures.csv"


def test_sample_300_job(tmp_path):
    [job] = judge.build_jobs(CFG, sample=300, outdir=tmp_path)
    assert job.output == tmp_path / "sample_300_judgments.csv"
    assert not job.full_run and job.source_failures is None
    with pytest.raises(ValueError):
        judge.build_jobs(CFG, sample=50)


@pytest.mark.parametrize("module", [judge, qc, analysis, report])
def test_every_stage_accepts_the_shared_flags(module, tmp_path):
    args = module.parse_args(["--config", "config/rq2.yaml", "--sample", "300",
                              "--limit", "5", "--outdir", str(tmp_path)])
    assert args.sample == 300 and args.limit == 5 and args.outdir == tmp_path
    defaults = module.parse_args([])
    assert defaults.sample is None and defaults.outdir is None
