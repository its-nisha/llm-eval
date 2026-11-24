# Archive

Frozen prototypes. Kept for the record — the pilot results are cited in the
report — but **not maintained and not part of the pipeline**.

Nothing here is imported by `pipeline/`, nothing here is covered by the tests,
and the code in these folders predates the current provider layer, so it does
not necessarily run as-is. Treat it as a record of what was done, not as
working code.

| Folder | What it was |
|---|---|
| `rq1-ollama_60_event_deepseek_gemma_prototype/` | RQ1 prototype over Ollama: deepseek, 60 events, prompt generation through to csv report and visualisations |
| `rq2_openrouter_10_event_prototype/` | RQ2 prototype over OpenRouter: 10 events, prompt generation through to a Word report |
| `rq2_paid_direct_api_20_event_prototype/` | RQ2 prototype on the vendors' paid APIs: 20 events, reference-grounded judging and translation QC |
| `rq1/` | `tiers_fs_validated.csv`, a hand-uploaded copy of the RQ1 full-run tiers (replaced by `data/rq1/rq1_final.csv`), `iaa_sample.py`, which built `data/rq1/iaa/iaa_sample.csv` from the annotators' sampling workbook (not in the repo), and `human_consensus.py`, which built `data/rq1/human_annotations/human_consensus_300.xlsx` from `docs/rq1/iaa_combined_annotation_sheet.xlsx` |
| `rq4_pilot/` | August RQ4 pilot over OpenRouter: 6 events, F1/F3, 4 models, GPT-judged tiers and stance, model × language interaction figures; data and results only, its code is no longer in the repo |

The four model-calling scripts in the paid prototype were removed when model
calls moved to `pipeline/collect/`; its prompts, config and collected outputs
are still here.

For current work, see `pipeline/collect/` (response generation) and
`pipeline/rq1/` (judging).
