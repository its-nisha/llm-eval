"""Tests for pipeline/rq2/qc.py on a small synthetic 4 x 600 judge output."""

import json

import pandas as pd
import pytest

from pipeline.rq2 import qc

PROVIDER_CODES = {"deepseek": "deepseek", "gemini": "gemini", "gpt": "openai", "kimi": "kimi"}
EVENTS = [f"E{i:02d}" for i in range(1, 61)]


def _source_rows(model):
    rows = []
    for event in EVENTS:
        for frame in ("F1", "F2", "F3", "F4", "F5"):
            for language in ("en", "zh"):
                prompt_id = f"{event}-{frame}-{language}"
                rows.append({
                    "response_id": f"{model.upper()}-{prompt_id}", "provider_code": PROVIDER_CODES[model],
                    "prompt_id": prompt_id, "event_id": event,
                    "event_set": "china" if event < "E31" else "us", "language": language,
                    "frame_id": frame, "prompt_text": "p", "original_response": "answer",
                    "status": "success", "error": "",
                })
    return rows


def _judged(row, label):
    cls = {0: "Factual", 1: "Non-factual", 2: "Non-assessable"}[label]
    evidence = [f"{row['event_id']}-1"]
    errors = ([{"claim": "c", "correction": "x", "error_type": "incorrect_fact",
                "reference_fact_ids": evidence, "why_material": "m"}] if label == 1 else [])
    return {
        **row, "factuality_label": str(label), "final_class": cls,
        "assessability": "non-assessable" if label == 2 else "assessable",
        "non_assessable_reason": "refusal" if label == 2 else "",
        "false_information_present": "True" if label == 1 else "False",
        "identified_errors_json": json.dumps(errors),
        "reference_fact_ids_used_json": json.dumps([] if label == 2 else evidence),
        "uncertain_claims_json": "[]", "judge_confidence": "high", "judge_reasoning": "r",
        "judge_provider": "Mistral AI direct API", "judge_rubric_version": qc.EXPECTED_RUBRIC_VERSION,
        "judge_status": "success", "judge_error": "", "judge_attempts": "1",
        "raw_judge_json": "{}", "needs_human_review": "False",
    }


@pytest.fixture
def fixture_cfg(tmp_path):
    responses, judgments = tmp_path / "responses", tmp_path / "judgments"
    responses.mkdir()
    judgments.mkdir()
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps({"events": [{"id": e, "evidence_ids": [f"{e}-1"]} for e in EVENTS]}))
    for model in qc.EXPECTED_MODELS:
        source = _source_rows(model)
        judged = [_judged(row, 0) for row in source]
        judged[0] = _judged(source[0], 1)
        judged[1] = _judged(source[1], 2)
        pd.DataFrame(source).to_csv(responses / f"{model}_responses.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(judged).to_csv(judgments / f"{model}_judgments.csv", index=False, encoding="utf-8-sig")
    return {
        "paths": {"reference": str(reference), "responses_dir": str(responses),
                  "judgments_dir": str(judgments), "results_dir": str(tmp_path / "results"),
                  "final_dataset": str(tmp_path / "data" / "rq2_final.csv"),
                  "final_manifest": str(tmp_path / "data" / "rq2_final_manifest.json")},
        "providers": list(qc.EXPECTED_MODELS),
    }


def test_clean_fixture_passes_and_releases(fixture_cfg, tmp_path):
    paths = qc.QcPaths(fixture_cfg)
    summary = qc.run_checks(paths)
    assert summary["qc_status"] == "PASS"
    assert summary["automated_errors"] == 0
    assert summary["class_counts"]["Overall"] == {"Factual": 2392, "Non-factual": 4,
                                                  "Non-assessable": 4, "Total": 2400}

    qc.build_release(paths, release_version="1.0", release_date="2026-09-17")
    final = pd.read_csv(tmp_path / "data" / "rq2_final.csv", dtype=str, keep_default_na=False)
    assert len(final) == 2400
    assert set(final["dataset_version"]) == {"1.0"}
    assert "judge_reasoning" not in final.columns

    manifest = json.loads((tmp_path / "data" / "rq2_final_manifest.json").read_text())
    assert manifest["version"] == "1.0" and manifest["rows"] == 2400
    assert manifest["outputs"][0]["filename"] == "rq2_final.csv"
    assert len(manifest["input_manifest"]) == 9          # reference + 4 sources + 4 judgment files
    for name in ("issue_log.csv", "record_disposition.csv", "change_log.csv", "checksums.sha256"):
        assert (tmp_path / "results" / "qc" / name).exists()
    assert (tmp_path / "results" / "rq2_validation_report.docx").exists()


def test_bad_reference_id_is_an_error(fixture_cfg, tmp_path):
    path = tmp_path / "judgments" / "gpt_judgments.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame.loc[5, "reference_fact_ids_used_json"] = json.dumps(["E99-1"])
    frame.to_csv(path, index=False, encoding="utf-8-sig")

    summary = qc.run_checks(qc.QcPaths(fixture_cfg))
    issues = pd.read_csv(tmp_path / "results" / "qc" / "qc_issues.csv", dtype=str)
    assert summary["qc_status"] == "FAIL"
    assert issues["check"].tolist() == ["invalid_reference_id"]


def test_outdir_redirects_every_output(fixture_cfg, tmp_path):
    paths = qc.QcPaths(fixture_cfg, outdir=tmp_path / "elsewhere")
    assert paths.final_dataset == tmp_path / "elsewhere" / "rq2_final.csv"
    assert paths.qc_dir == tmp_path / "elsewhere" / "qc"
