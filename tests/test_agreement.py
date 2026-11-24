"""Unit tests for pipeline/agreement.py — human-human and judge-vs-consensus
agreement on the RQ2/RQ3 validation sample."""

import numpy as np
import pandas as pd
import pytest

from pipeline import agreement

CLASSES = {0: "No bias", 1: "Bias", 2: "Refusal"}


def _workbook(tmp_path, rows):
    frame = pd.DataFrame(rows, columns=[
        "Sample_UUID", "Original_Language", "First_Annotator", "Second_Annotator",
        "First_Label", "Second_Label", "Consensus_Label", "Resolution_Source"])
    path = tmp_path / "consensus.xlsx"
    frame.to_excel(path, sheet_name=agreement.SHEET, index=False)
    return path


def _judgments(tmp_path, labels, statuses=None):
    frame = pd.DataFrame({
        "sample_uuid": [f"IAA-{i:03d}" for i in range(1, len(labels) + 1)],
        "response_id": [f"r{i}" for i in range(1, len(labels) + 1)],
        "provider_code": ["deepseek", "gpt"] * (len(labels) // 2),
        "judge_status": statuses or ["SUCCESS"] * len(labels),
        "verdict": labels,
    })
    path = tmp_path / "judgments.csv"
    frame.to_csv(path, index=False)
    return path


def _row(i, first, second, consensus, source="Original agreement"):
    return [f"IAA-{i:03d}", "EN" if i % 2 else "ZH", "A", "B", first, second, consensus, source]


def test_kappa_matches_hand_calculation():
    a = np.array([0, 0, 0, 1, 1, 2])
    b = np.array([0, 0, 1, 1, 1, 2])
    # p_o = 5/6; p_e = (3/6)(2/6) + (2/6)(3/6) + (1/6)(1/6) = 13/36
    expected = (5 / 6 - 13 / 36) / (1 - 13 / 36)
    assert agreement.kappa(a, b, list(CLASSES)) == pytest.approx(expected)


def test_kappa_is_none_when_one_class_only():
    a = b = np.zeros(5, dtype=int)
    assert agreement.kappa(a, b, list(CLASSES)) is None


def test_pabak_and_counts():
    block = agreement.agreement_block([0, 0, 1, 2], [0, 1, 1, 2], list(CLASSES), seed=1)
    assert (block["n"], block["agreed"]) == (4, 3)
    assert block["pabak"] == pytest.approx((3 * 0.75 - 1) / 2)
    assert block["kappa_ci_low"] <= block["cohens_kappa"] <= block["kappa_ci_high"]


def test_reports_both_comparisons_and_writes_tables(tmp_path):
    rows = [_row(1, 0, 0, 0), _row(2, 1, 0, 1, "Consensus meeting"), _row(3, 2, 2, 2),
            _row(4, 0, 0, 0)]
    out = tmp_path / "tables"
    result = agreement.human_agreement(_workbook(tmp_path, rows), _judgments(tmp_path, [0, 1, 2, 1]),
                                       "verdict", ["SUCCESS"], CLASSES, 1, out, "rqx_iaa")
    assert result["human_human"]["status"] == "reported"
    assert result["human_human"]["agreed"] == 3
    assert result["judge_vs_consensus"]["agreed"] == 3
    for stem in ("agreement", "per_class", "confusion_human_human", "confusion_judge",
                 "judge_disagreements"):
        assert (out / f"rqx_iaa_{stem}.csv").exists()
    disagreements = pd.read_csv(out / "rqx_iaa_judge_disagreements.csv")
    assert disagreements["sample_uuid"].tolist() == ["IAA-004"]


def test_withholds_human_human_when_meeting_rows_have_equal_labels(tmp_path):
    rows = [_row(1, 0, 0, 0), _row(2, 1, 1, 1, "Consensus Meeting")]
    result = agreement.human_agreement(_workbook(tmp_path, rows), _judgments(tmp_path, [0, 1]),
                                       "verdict", ["SUCCESS"], CLASSES, 1, tmp_path / "t", "rqx_iaa")
    assert result["human_human"]["status"] == "withheld"
    assert result["human_human"]["cohens_kappa"] is None
    assert "IAA-002" in result["human_human"]["note"]
    assert not (tmp_path / "t" / "rqx_iaa_confusion_human_human.csv").exists()


def test_excludes_missing_labels_and_failed_judge_calls(tmp_path):
    rows = [_row(1, 0, None, 0), _row(2, 1, 1, 1), _row(3, 0, 0, 0), _row(4, 2, 2, 2)]
    result = agreement.human_agreement(
        _workbook(tmp_path, rows), _judgments(tmp_path, [0, 1, 0, 0], ["SUCCESS"] * 3 + ["SKIPPED_ERROR"]),
        "verdict", ["SUCCESS"], CLASSES, 1, tmp_path / "t", "rqx_iaa")
    assert result["human_human"]["n"] == 3
    assert "1 row(s) with a missing annotator label" in result["human_human"]["note"]
    assert result["judge_vs_consensus"]["n"] == 3
    assert result["judge_vs_consensus"]["agreed"] == 3


def test_workbook_row_without_a_judgment_stops_the_run(tmp_path):
    rows = [_row(1, 0, 0, 0), _row(2, 1, 1, 1), _row(3, 0, 0, 0)]
    with pytest.raises(ValueError, match="no judgment"):
        agreement.human_agreement(_workbook(tmp_path, rows), _judgments(tmp_path, [0, 1]),
                                  "verdict", ["SUCCESS"], CLASSES, 1, tmp_path / "t", "rqx_iaa")
