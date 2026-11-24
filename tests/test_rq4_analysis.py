"""Tests for pipeline/rq4/analysis.py and report.py: the model and language tests,
the GEE, the descriptive summaries, and the Word deliverables. RQ4 reads RQ3's
final dataset, so the row builders and the loader are RQ3's."""

import json

import numpy as np
import pytest

from pipeline.rq3 import analysis as rq3_analysis
from pipeline.rq4 import analysis, config
from test_rq3_analysis import FRAMES, _full_design, _row, _write

CFG = config.load()
FINAL_DATASET = config.resolve(CFG["final_dataset"])
RESULTS_DIR = config.resolve(CFG["results_dir"])


def test_language_tests_find_a_model_biased_only_in_mandarin(tmp_path):
    """DeepSeek biased in every ZH answer and no EN one; GPT never biased."""
    df = rq3_analysis.load_dataset(_write(tmp_path, _full_design(
        lambda m, e, f, l: "Bias" if (m == "deepseek" and l == "zh") else "No bias")))
    tests = analysis.language_tests(df)
    sel = tests[tests["outcome"] == "bias_answered"].set_index("scope")

    pooled = sel.loc["all"]
    assert (pooled["n_pairs"], pooled["b_zh_only"], pooled["c_en_only"]) == (30, 15, 0)
    assert pooled["risk_diff"] == pytest.approx(0.5)
    deepseek = sel.loc["model=deepseek-v4-flash"]
    assert deepseek["risk_diff"] == pytest.approx(1.0)
    gpt = sel.loc["model=gpt-5.6-luna"]
    assert (gpt["b_zh_only"], gpt["c_en_only"], gpt["p_raw"]) == (0, 0, 1.0)
    # Holm within the model family: two models, so the smaller p is doubled.
    assert deepseek["p_holm"] == pytest.approx(min(1.0, 2 * deepseek["p_raw"]))
    assert set(tests["family"]) == {"all", "model", "event_set"}


def _random_design(seed=0):
    """Four models x 6 events (3 China, 3 US) x 5 framings x 2 languages, classes drawn at random."""
    rng = np.random.default_rng(seed)
    p_bias = {"deepseek": 0.4, "kimi": 0.2, "gemini": 0.05, "openai": 0.05}
    rows = []
    for m in p_bias:
        for e in ("CN01", "CN02", "CN03", "US01", "US02", "US03"):
            for f in FRAMES:
                for l in ("en", "zh"):
                    u = rng.random()
                    refuse = m in ("deepseek", "kimi") and u < (0.2 if l == "zh" else 0.05)
                    cls = "Refusal" if refuse else ("Bias" if rng.random() < p_bias[m] else "No bias")
                    rows.append(_row(m, e, f, l, cls))
    return rows


def test_gee_fits_refusal_on_the_cn_models_and_bias_on_answered_rows(tmp_path):
    df = rq3_analysis.load_dataset(_write(tmp_path, _random_design()))
    gee = analysis.gee_table(analysis.modelling_frame(df), rq3_analysis.OUTCOMES,
                             analysis.CN_ONLY_OUTCOMES)

    refusal = gee[gee["outcome"] == "refusal"]
    assert set(refusal["model_scope"]) == {"CN models"}
    assert "origin_cn" not in set(refusal["term"])
    assert refusal["n_obs"].iloc[0] == (df["model_origin"] == "CN").sum()
    answered = gee[(gee["outcome"] == "bias_answered") & (gee["spec"] == "main_effects")]
    assert answered["n_obs"].iloc[0] == (df["analysis_class"] != "Refusal").sum()
    assert {"lang_zh", "origin_cn", "event_cn"} <= set(answered["term"])


def test_main_writes_every_deliverable(tmp_path, monkeypatch):
    rows = _full_design(lambda m, e, f, l: "Bias" if f in ("F3", "F5") else
                        ("Refusal" if (m == "deepseek" and f == "F4") else "No bias"))
    data = _write(tmp_path, rows)
    out = tmp_path / "out"
    cfg_path = tmp_path / "rq4.yaml"
    cfg_path.write_text(f"final_dataset: {data}\nresults_dir: {tmp_path / 'unused'}\n")
    monkeypatch.setattr("sys.argv", ["analysis", "--config", str(cfg_path),
                                     "--outdir", str(out)])
    analysis.main()

    stems = ("matrix_model_language", "matrix_event_language", "tests_model",
             "tests_language", "tests_gee", "by_model", "by_language",
             "by_model_language", "by_model_event_set")
    assert sorted(p.stem for p in (out / "tables").glob("*.csv")) == sorted(f"rq4_{s}" for s in stems)
    figures = ("language_riskdiff", "model_contrasts", "gee_odds", "bias_by_model",
               "bias_by_language", "bias_by_model_language", "refusals_by_model_language",
               "bias_by_model_event_set", "overall_class_composition")
    assert sorted(p.stem for p in (out / "figures").glob("*.png")) == sorted(f"rq4_{s}" for s in figures)
    prov = json.loads((out / "tables" / "rq4_provenance.json").read_text())
    assert prov["n_rows_analysed"] == len(rows)
    assert prov["dataset"] == str(data)


def _committed_artifacts(stem):
    if not (RESULTS_DIR / "tables" / f"rq4_{stem}.csv").exists() or not FINAL_DATASET.exists():
        pytest.skip("RQ4 artifacts not generated")


def test_model_language_findings_build_from_the_committed_artifacts(tmp_path):
    from docx import Document

    from pipeline.rq4 import report

    _committed_artifacts("tests_gee")
    out = tmp_path / "rq4_model_language.docx"

    report.build_model_language_findings(RESULTS_DIR, FINAL_DATASET, out)

    doc = Document(out)
    captions = [p.text for p in doc.paragraphs if p.style.name == "Caption"]
    assert sum(c.startswith("Table ") for c in captions) == 4
    assert len(doc.tables) == 4


def test_final_tables_build_from_the_committed_artifacts(tmp_path):
    from docx import Document

    from pipeline.rq4 import report

    _committed_artifacts("matrix_model_language")
    out = tmp_path / "rq4_final.docx"

    report.build_final_tables(RESULTS_DIR, out)

    doc = Document(out)
    captions = [p.text for p in doc.paragraphs if p.style.name == "Caption"]
    assert sum(c.startswith("Table ") for c in captions) == len(doc.tables) == 4
    assert sum(c.startswith("Figure ") for c in captions) == len(doc.inline_shapes) == 3
