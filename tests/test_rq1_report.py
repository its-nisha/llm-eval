"""Smoke test for pipeline/rq1/report.py against the generated results/rq1 artifacts."""

import pytest
from docx import Document

from pipeline.rq1 import report


def test_report_builds_every_table_and_figure(tmp_path):
    run = report.run_for("config/rq1_full.yaml")
    iaa = report.run_for("config/rq1_iaa.yaml")
    if not (run.tables / f"{run.file('matrix_overall')}.csv").exists():
        pytest.skip("results/rq1 artifacts not generated")
    out = tmp_path / "rq1.docx"

    report.build(run, iaa, out)

    doc = Document(out)
    captions = [p.text for p in doc.paragraphs if p.style.name == "Caption"]
    assert sum(c.startswith("Table ") for c in captions) == 6
    assert sum(c.startswith("Figure ") for c in captions) == 5
    assert len(doc.inline_shapes) == 5


def test_run_names_files_by_tag():
    assert report.Run.at("x").file("matrix_overall") == "rq1_matrix_overall"
    assert report.Run.at("x", "iaa").file("matrix_overall") == "rq1_iaa_matrix_overall"
