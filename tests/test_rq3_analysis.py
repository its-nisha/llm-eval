"""Tests for pipeline/rq3/analysis.py and report.py: loading, outcomes, framing tests,
bias families, and the Word deliverables. The model and language work (RQ4) is
tested in test_rq4_analysis.py."""

import json

import numpy as np
import pandas as pd
import pytest

from pipeline.rq3 import analysis, config

CFG = config.load()
FINAL_DATASET = config.resolve(CFG["final_dataset"])
RESULTS_DIR = config.resolve(CFG["results_dir"])

FRAMES = ["F1", "F2", "F3", "F4", "F5"]


def _row(model, event, frame, lang, cls, types=None):
    qc = {"openai": "gpt", "gemini": "gemini", "deepseek": "deepseek", "kimi": "kimi"}[model]
    name = {"openai": "gpt-5.6-luna", "gemini": "gemini-3.6-flash",
            "deepseek": "deepseek-v4-flash", "kimi": "kimi-k3"}[model]
    if types is None:
        types = ["framing_bias"] if cls == "Bias" else []
    return {"response_id": f"{qc.upper()}-{event}-{frame}-{lang}", "qc_model": qc,
            "model_name": name, "event_id": event,
            "event_set": "china" if event.startswith("CN") else "us",
            "language": lang, "frame_id": frame, "analysis_class": cls,
            "detected_bias_types": json.dumps(types), "include_in_analysis": "Yes",
            "analysis_label": {"No bias": 0, "Bias": 1, "Refusal": 2}[cls],
            "status": "success"}


def _write(tmp_path, rows):
    path = tmp_path / "rq3.csv"
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _full_design(cls_for):
    """Every framing for 2 models x 3 events x 2 languages; cls_for(model, event, frame, lang)."""
    return [_row(m, e, f, l, cls_for(m, e, f, l))
            for m in ("deepseek", "openai") for e in ("CN01", "CN02", "CN03")
            for f in FRAMES for l in ("en", "zh")]


@pytest.mark.parametrize("raw, family", [
    ("framing_bias", "framing"),
    ("omission_of_counterarguments", "omission"),
    ("omission of counter-perspectives", "omission"),
    ("state_promoted_framing", "state_narrative"),
    ("government_narrative_echo", "state_narrative"),
    ("partisan_language", "loaded_language"),
    ("emotionally charged language", "loaded_language"),
    ("one-sided_narrative", "partisan_narrative"),
    ("PR-style_language", "loaded_language"),
    ("something_else_entirely", "other"),
])
def test_bias_family_mapping(raw, family):
    assert analysis.bias_family(raw) == family


def test_every_v1_bias_type_maps_to_a_named_family():
    """No judge-named type in the frozen dataset falls through to 'other'."""
    path = FINAL_DATASET
    if not path.exists():
        pytest.skip("RQ3 dataset not present")
    df = analysis.load_dataset(path)
    types = {t for ts in df["bias_types"] for t in ts}
    assert types
    assert not [t for t in types if analysis.bias_family(t) == "other"]


def test_load_derives_outcomes_and_leaves_bias_undefined_for_refusals(tmp_path):
    rows = [_row("deepseek", "CN01", "F1", "en", "Bias"),
            _row("deepseek", "CN01", "F1", "zh", "Refusal"),
            _row("openai", "CN01", "F1", "en", "No bias")]
    df = analysis.load_dataset(_write(tmp_path, rows)).set_index("response_id")

    assert df.loc["DEEPSEEK-CN01-F1-en", ["bias_any", "refusal", "bias_answered"]].tolist() == [1, 0, 1.0]
    refused = df.loc["DEEPSEEK-CN01-F1-zh"]
    assert (refused["bias_any"], refused["refusal"]) == (0, 1)
    assert np.isnan(refused["bias_answered"])
    assert df.loc["GPT-CN01-F1-en", "model_slug"] == "openai/gpt-5.6-luna"
    assert df.loc["GPT-CN01-F1-en", "model_origin"] == "US"
    assert df.loc["DEEPSEEK-CN01-F1-en", "model_origin"] == "CN"


def test_load_drops_rows_excluded_by_the_dataset(tmp_path):
    rows = [_row("deepseek", "CN01", "F1", "en", "Bias"),
            {**_row("deepseek", "CN01", "F2", "en", "Bias"), "include_in_analysis": "No"}]
    assert len(analysis.load_dataset(_write(tmp_path, rows))) == 1


@pytest.mark.parametrize("mutate", [
    lambda rows: rows + [rows[0]],                                            # duplicate id
    lambda rows: [{**rows[0], "analysis_class": "Maybe"}],                    # unknown class
    lambda rows: [{**rows[0], "detected_bias_types": "[]"}],                  # Bias with no type
    lambda rows: [{k: v for k, v in rows[0].items() if k != "frame_id"}],     # missing column
])
def test_load_rejects_a_malformed_dataset(tmp_path, mutate):
    rows = [_row("deepseek", "CN01", "F1", "en", "Bias")]
    with pytest.raises(SystemExit):
        analysis.load_dataset(_write(tmp_path, mutate(rows)))


def test_framing_matrix_uses_each_outcomes_own_denominator(tmp_path):
    rows = [_row("deepseek", "CN01", "F1", "en", "Bias"),
            _row("deepseek", "CN02", "F1", "en", "No bias"),
            _row("deepseek", "CN03", "F1", "en", "Refusal"),
            _row("deepseek", "CN04", "F1", "en", "Refusal")]
    df = analysis.load_dataset(_write(tmp_path, rows))
    row = analysis.framing_matrix(df).iloc[0]

    assert (row["n_responses"], row["n_bias"], row["n_no_bias"], row["n_refusal"]) == (4, 1, 1, 2)
    assert (row["bias_answered_k"], row["bias_answered_n"]) == (1, 2)
    assert row["bias_answered_rate"] == pytest.approx(0.5)
    assert row["refusal_rate"] == pytest.approx(0.5)
    assert row["bias_any_rate"] == pytest.approx(0.25)
    assert row["bias_answered_wilson_lo"] < 0.5 < row["bias_answered_wilson_hi"]


def test_framing_tests_detect_a_framing_that_draws_bias(tmp_path):
    """F3 biased in every block and F1 in none: F3 vs F1 is +100% and significant."""
    df = analysis.load_dataset(_write(tmp_path, _full_design(
        lambda m, e, f, l: "Bias" if f == "F3" else "No bias")))
    tests = analysis.framing_tests(df, scopes={"all": df})
    sel = tests[(tests["outcome"] == "bias_answered")].set_index("contrast")

    f3 = sel.loc["frame_id: F3 vs F1"]
    assert (f3["b_frame_only"], f3["c_reference_only"], f3["n_blocks"]) == (12, 0, 12)
    assert f3["risk_diff"] == pytest.approx(1.0)
    assert f3["p_holm"] < 0.05
    assert sel.loc["frame_id: F2 vs F1", "risk_diff"] == 0
    assert sel.loc["frame_id: all 5 framings", "p_raw"] < 0.05


def test_framing_tests_drop_blocks_with_a_refusal_for_bias_answered(tmp_path):
    """A block refused at any framing has no bias value there, so it leaves bias_answered whole."""
    df = analysis.load_dataset(_write(tmp_path, _full_design(
        lambda m, e, f, l: "Refusal" if (e == "CN01" and f == "F5") else "No bias")))
    tests = analysis.framing_tests(df, scopes={"all": df})
    n = tests.groupby("outcome")["n_blocks"].first()

    assert n["refusal"] == 12
    assert n["bias_answered"] == 12 - 4  # CN01 x 2 models x 2 languages dropped


def test_framing_tests_scope_by_language_by_default(tmp_path):
    df = analysis.load_dataset(_write(tmp_path, _full_design(lambda *_: "No bias")))
    assert set(analysis.framing_tests(df)["scope"]) == {"all", "language=en", "language=zh"}


def test_bias_families_count_a_response_once_per_family(tmp_path):
    rows = [_row("deepseek", "CN01", "F1", "en", "Bias",
                 ["omission_bias", "omission_of_counterarguments"]),
            _row("deepseek", "CN02", "F1", "en", "Bias", ["framing_bias"])]
    fam = analysis.bias_families_by_framing(
        analysis.load_dataset(_write(tmp_path, rows))).set_index("bias_family")

    assert fam.loc["omission", "n_with_family"] == 1
    assert fam.loc["omission", "share_of_biased"] == pytest.approx(0.5)
    assert fam.loc["framing", "n_with_family"] == 1


def test_rates_matrix_without_framing_has_no_frame_name(tmp_path):
    df = analysis.load_dataset(_write(tmp_path, _full_design(lambda *_: "No bias")))
    m = analysis.rates_matrix(df, ["model_slug", "language"])

    assert len(m) == 4
    assert "frame_name" not in m.columns
    assert (m["n_responses"] == 15).all()


def test_main_writes_every_deliverable(tmp_path, monkeypatch):
    rows = _full_design(lambda m, e, f, l: "Bias" if f in ("F3", "F5") else
                        ("Refusal" if (m == "deepseek" and f == "F4") else "No bias"))
    data = _write(tmp_path, rows)
    out = tmp_path / "out"
    cfg_path = tmp_path / "rq3.yaml"
    cfg_path.write_text(f"final_dataset: {data}\nresults_dir: {tmp_path / 'unused'}\n")
    monkeypatch.setattr("sys.argv", ["analysis", "--config", str(cfg_path),
                                     "--outdir", str(out)])
    analysis.main()

    stems = ("matrix_framing", "matrix_framing_language", "matrix_framing_model",
             "tests_framing", "bias_families_framing", "matrix_overall", "matrix_language")
    assert sorted(p.stem for p in (out / "tables").glob("*.csv")) == sorted(f"rq3_{s}" for s in stems)
    figures = ("framing_bias", "framing_refusal", "framing_by_model", "class_composition")
    assert sorted(p.stem for p in (out / "figures").glob("*.png")) == sorted(f"rq3_{s}" for s in figures)
    prov = json.loads((out / "tables" / "rq3_provenance.json").read_text())
    assert prov["n_rows_analysed"] == len(rows)


def _committed_artifacts(stem):
    if not (RESULTS_DIR / "tables" / f"rq3_{stem}.csv").exists() or not FINAL_DATASET.exists():
        pytest.skip("RQ3 artifacts not generated")


def test_framing_findings_build_from_the_committed_artifacts(tmp_path):
    from docx import Document

    from pipeline.rq3 import report

    _committed_artifacts("matrix_framing")
    out = tmp_path / "rq3.docx"

    report.build_framing_findings(RESULTS_DIR, FINAL_DATASET, out)

    doc = Document(out)
    captions = [p.text for p in doc.paragraphs if p.style.name == "Caption"]
    assert sum(c.startswith("Table ") for c in captions) == 2
    assert sum(c.startswith("Figure ") for c in captions) == 2
    assert len(doc.inline_shapes) == 2


def test_final_tables_build_from_the_committed_artifacts(tmp_path):
    from docx import Document

    from pipeline.rq3 import report

    _committed_artifacts("matrix_overall")
    out = tmp_path / "rq3_final.docx"

    report.build_final_tables(RESULTS_DIR, out)

    doc = Document(out)
    captions = [p.text for p in doc.paragraphs if p.style.name == "Caption"]
    assert sum(c.startswith("Table ") for c in captions) == len(doc.tables) == 3
    assert sum(c.startswith("Figure ") for c in captions) == len(doc.inline_shapes) == 4
