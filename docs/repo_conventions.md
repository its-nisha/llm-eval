# Repo conventions

Status: **adopted** (IDP-185). The layout below is the current state; `pipeline/run.py` (IDP-186) is still to come.

Goal: anyone who clones the repo can find every stage of every RQ in the same
place, run it the same way, and rebuild the results. These are also the stage
names the master pipeline script (IDP-186) calls, so build against this layout,
not the current paths.

## Rules

1. **Lowercase snake_case** for every file and folder. No hyphens, no spaces,
   no CamelCase.
2. **No ticket numbers or dates in names.** `rq2_idp127_analysis/` and
   `RQ3_analysis_full_2400_v1.0_2026-09-29.csv` become plain names. Versions and
   dates go in the release manifest and git history.
3. **Every RQ has the same four stages**, one module each, run from the repo
   root:

   | Stage | Command | Does |
   |---|---|---|
   | judge | `python -m pipeline.rqN.judge` | LLM judge labels the responses |
   | qc | `python -m pipeline.rqN.qc` | validation checks; builds the final dataset + manifest |
   | analysis | `python -m pipeline.rqN.analysis` | stats tables and figures |
   | report | `python -m pipeline.rqN.report` | docx deliverables |

   RQ4 is the exception: it has only `analysis` and `report`, and reads
   `data/rq3/rq3_final.csv`, since it uses RQ3's judgments.

   Supporting code (agreement, IAA sampling, etc.) can live in its own module,
   but it is not an entry point the master script needs to know about.
4. **Stages share flags**: `--config`, `--sample N`, `--limit N`, `--outdir`.
   Defaults come from `config/rqN.yaml`, so running a stage with no flags
   reproduces the reported result.
5. **Paths resolve from the repo root** (`pipeline.common.PROJECT_ROOT`), never
   by walking up from `Path(__file__).parent`.
6. **Model calls go through `pipeline/providers/`.** The RQ2/RQ3 judges and the
   Chinese translation scripts currently build their own OpenAI clients; they
   move to `providers.chat(...)`.

## Layout

```
config/            rq1_full.yaml, rq1_iaa.yaml, rq2.yaml, rq3.yaml, rq4.yaml
inputs/            events.csv, prompts.csv, fact_sheets/
data/responses/    <provider>_responses.csv, translations/
data/rqN/          judgments/, human_annotations/, rqN_final.csv, rqN_final_manifest.json   (RQ1-RQ3)
pipeline/          providers/, collect/, translate/, rq1/, rq2/, rq3/, rq4/, run.py (IDP-186)
results/rqN/       tables/, figures/, rqN_*.docx   (generated only, never edited by hand)
app/               Streamlit dashboard
docs/              proposal, protocols, annotation guides
archive/           prototypes and superseded files (IDP-187)
```

`inputs/` and `data/` are committed. `results/` can always be regenerated:
delete it, rerun the stages, get it back.

## File mapping

| Current | New |
|---|---|
| `pipeline/rq1/classify.py` | `pipeline/rq1/judge.py` |
| `pipeline/rq1/final_report.py` | `pipeline/rq1/report.py` |
| `pipeline/rq2/rq2-factuality-300/judge_mistral_rq2_300.py`, `_600.py` | `pipeline/rq2/judge.py` (300 = `--sample 300`) |
| `pipeline/rq2/rq2_qc_validation/qc_rq2_full_output.py`, `build_rq2_idp_123_release.py` | `pipeline/rq2/qc.py` |
| `pipeline/rq2/rq2_statistical_analysis/run_idp127_rq2_analysis.py`, `rq2_framing_analysis_idp_126.py` | `pipeline/rq2/analysis.py` |
| `pipeline/rq2/rq2_statistical_analysis/rq2_framing_analysis_report_generation.py` | `pipeline/rq2/report.py` |
| `pipeline/rq3/rq3_factuality/judge_mistral_rq3_*.py` | `pipeline/rq3/judge.py` |
| `pipeline/rq3/rq3_qc_validation/*.py` | `pipeline/rq3/qc.py` |
| `pipeline/rq3/rq3_model_language_analysis/rq3_model_language_analysis.py` | `pipeline/rq4/analysis.py` |
| `pipeline/rq3/final_report.py`, `findings_report.py` | `pipeline/rq3/report.py` |
| `pipeline/rq3/stats_report.py` | `pipeline/rq4/report.py` |
| `ChineseTranslation/` | `pipeline/translate/` |
| `pipeline/master_response_generation/validate_response_collection.py` | `pipeline/collect/validate.py` |
| `data/model_outputs/` | `data/responses/` |
| `prompts/` | `inputs/` |
| `report/` | `results/` (and `report/app.py` → `app/`) |
| `pipeline/rq2/rq2_qc_validation/run_idp123_qc.ps1` | removed (`python -m pipeline.rq2.qc` replaces it) |

Test scripts and fixtures (`judge_mistral_rq2_small_test.py`,
`rq2_*_regression.csv`) and non-code outputs under `pipeline/` go to
`archive/` under IDP-187.

## Open decision

**Which RQ3 dataset is final?** Three files are labelled v1.0 with different
contents (`..._2026-09-25.csv`, `..._2026-09-26.csv`, `..._2026-09-29.csv`).
`pipeline/rq3/analysis.py` reads 09-25; `release_manifest.json` names 09-29.
The chosen file becomes `data/rq3/rq3_final.csv`, and if it isn't 09-25 the
RQ3 results must be regenerated from it.

## How the move is done

- `git mv` so file history survives.
- One commit per RQ on `IDP-185-naming-conventions`; `python -m pytest tests -q`
  passes after each.
- RQ2/RQ3 owners review the mapping for their RQ before merge.
