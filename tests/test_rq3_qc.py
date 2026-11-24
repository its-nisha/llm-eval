"""Tests for pipeline/rq3/qc.py: a full offline rerun reproduces the frozen dataset."""

import json

import pandas as pd
import pytest

from pipeline.rq3 import config


def test_qc_rerun_reproduces_the_frozen_dataset(tmp_path, monkeypatch):
    from pipeline.rq3 import qc

    cfg = config.load()
    final = config.resolve(cfg["final_dataset"])
    judgments = config.resolve(cfg["judgments_dir"])
    if not final.exists() or not (judgments / "gpt_judgments.csv").exists():
        pytest.skip("RQ3 data not present")

    monkeypatch.setattr("sys.argv", ["qc", "--outdir", str(tmp_path)])
    qc.main()

    summary = json.loads((tmp_path / "qc" / "qc_summary.json").read_text(encoding="utf-8"))
    assert summary["qc_status"] == "PASS"
    rebuilt = pd.read_csv(tmp_path / "rq3_final.csv", dtype=str, keep_default_na=False)
    frozen = pd.read_csv(final, dtype=str, keep_default_na=False)
    pd.testing.assert_frame_equal(rebuilt, frozen)

    manifest = json.loads((tmp_path / "rq3_final_manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == str(cfg["release"]["version"])
    assert manifest["rows"] == 2400
    assert {o["filename"] for o in manifest["outputs"]} >= {"rq3_final.csv", "issue_log.csv"}
    assert len(manifest["input_manifest"]) == 8
