# llm-eval

Evaluating how US and Chinese LLMs respond to politically sensitive historical
events across English and Mandarin prompts.

**Scale:** 60 events × 5 framings × 2 languages × 4 models.
La Trobe CSE3CAP/CSE5IDP capstone - Group 4 (`IDP_OL_LLM_G4`).

## Layout

Naming and layout rules are in [`docs/repo_conventions.md`](docs/repo_conventions.md).

| Folder | Contents |
|---|---|
| `config/` | One YAML per run: `rq1_full.yaml`, `rq1_iaa.yaml`, `rq2.yaml`, `rq3.yaml`, `rq4.yaml` |
| `inputs/` | `events.csv`, `prompts.csv`, `fact_sheets/` |
| `data/responses/` | Collected responses, one CSV per provider; `translations/` (ZH → EN) |
| `data/rqN/` | `judgments/`, `human_annotations/`, `rqN_final.csv` + `rqN_final_manifest.json` (RQ1–RQ3; RQ4 reads `data/rq3/rq3_final.csv`) |
| `pipeline/providers/` | One module per model vendor — the only code that calls a model |
| `pipeline/collect/` | The master response run, plus `validate.py` (collection QC) |
| `pipeline/translate/` | ZH → EN translation of the Mandarin responses |
| `pipeline/rq1/`, `rq2/`, `rq3/` | `judge.py`, `qc.py`, `analysis.py`, `report.py` per RQ |
| `pipeline/rq4/` | `analysis.py`, `report.py` only — model × language, on RQ3's judged dataset |
| `results/rqN/` | Generated only: `qc/`, `tables/`, `figures/`, `iaa/` (RQ1–RQ3), `*.docx` (RQ4: no `qc/`) |
| `app/` | Streamlit dashboard |
| `docs/` | Proposal, protocols, annotation guides, hand-written reports |
| `archive/` | Frozen prototypes and superseded files — kept for the record, not maintained |

`inputs/` and `data/` are committed. `results/` can always be regenerated:
delete it, rerun the stages, get it back. RQ1's 300-row IAA sample is
methodology, not findings, so it lives apart from the full run in
`data/rq1/iaa/` and `results/rq1/iaa/`.

```
pip install -r requirements.txt
```

## Running a stage

Every RQ has the same four stages, run as modules from the repo root:

| Stage | Command | Does |
|---|---|---|
| judge | `python -m pipeline.rqN.judge` | LLM judge labels the responses (paid API calls) |
| qc | `python -m pipeline.rqN.qc` | validation checks; builds `data/rqN/rqN_final.csv` + manifest |
| analysis | `python -m pipeline.rqN.analysis` | stats tables and figures |
| report | `python -m pipeline.rqN.report` | docx deliverables |

RQ4 (do the model × language combinations produce distinct bias patterns?)
has no judge or qc of its own: it runs `analysis` and `report` only, reading
RQ3's judged final dataset `data/rq3/rq3_final.csv`, so run RQ3's qc first.
RQ3's results cover the prompt framings; the model, language and event-set
comparisons are in `results/rq4/`.

Every stage takes `--config`, `--sample N`, `--limit N` and `--outdir`.
Defaults come from `config/`, so a stage run with no flags reproduces the
reported result. To rebuild everything from the committed judgments:

```
for n in 1 2 3; do
  for s in qc analysis report; do python -m pipeline.rq$n.$s; done
done
for s in analysis report; do python -m pipeline.rq4.$s; done
python -m pytest tests -q
```

Spot-check a judge cheaply with `--limit 5`; `--sample 300` runs the RQ2/RQ3
stratified human-annotation sample.

RQ1 analysis notes: analyses the data cannot support are skipped, not forced —
the matched-pair McNemar needs ≥ 50 complete EN/ZH pairs, the framing tests
need ≥ 50 complete five-framing blocks, and thin matrix groupings are withheld;
every skip is recorded in `rq1_provenance.json`. The five framings are tested
as a matched set (Cochran's Q, then McNemar against F1 with Holm, plus
`C(frame_id)` in the GEE). A GEE fit with perfect separation reports an odds
ratio of infinity; such rows are annotated `SEPARATION ...` in
`rq1_tests_gee.csv` — report the contingency table for those, not the model.

## Model providers

Every model call in this repo goes through `pipeline/providers/`. One module per
vendor, and each names the model id, base URL, key environment variable and
study origin for that vendor — nothing else in the repo repeats those facts.

| Module | Vendor | Origin | Default model | Key |
|---|---|---|---|---|
| `gpt.py` | OpenAI | US | `gpt-5.6-luna` | `OPENAI_API_KEY` |
| `gemini.py` | Google | US | `gemini-3.6-flash` | `GEMINI_API_KEY` |
| `deepseek.py` | DeepSeek | CN | `deepseek-v4-flash` | `DEEPSEEK_API_KEY` |
| `kimi.py` | Moonshot AI | CN | `kimi-k3` | `MOONSHOT_API_KEY` |
| `mistral.py` | Mistral AI | EU | `mistral-large-2512` | `MISTRAL_API_KEY` |

All five are called on the vendor's own paid API over the OpenAI wire format.

```python
from pipeline import providers

result = providers.chat("deepseek", messages, max_tokens=1200)
print(result.text, result.finish_reason)
```

Configs name a provider rather than an endpoint, so changing a model is a
one-line config edit and changing a vendor's API is a one-file change:

```yaml
models:
  - provider: kimi
    model: kimi-k3      # omit to take the module's default
```

To add a vendor, add a module and list it in `providers/__init__.py`. To
repoint one, edit its module. Never put a base URL or an API key in a stage
script.


## Collecting responses

`pipeline/collect/` is the single entry point for candidate model calls. One
master prompt set (600 prompts: 60 events × 5 framings × 2 languages) goes to
all four candidate models, and every research question reads the result.

```
python -m pipeline.prompts                                       # inputs/events.csv -> inputs/prompts.csv
python -m pipeline.collect.preflight                             # prompts, keys, model access
python -m pipeline.collect.responses --provider all
python -m pipeline.collect.responses --provider kimi --limit 5   # cheap sample
python -m pipeline.collect.validate                              # collection QC -> results/collect/
python -m pipeline.translate.translate                           # ZH -> EN -> data/responses/translations/
```

Responses land in `data/responses/`, one CSV per provider, which every judge
stage reads, so a finished run needs no copy step. Runs resume, so a prompt
that already succeeded is not re-called, and a prompt whose attempts are
exhausted gets an `status='error'` row rather than ending the run.
`generation.py` holds the per-model call settings; the vendor facts stay in
`pipeline/providers/`.

`inputs/events.csv` holds the 60 events (30 China-centric, 30 US-centric)
transcribed from the appendix of the [project proposal](docs/project_proposal.pdf),
which also defines the 5 prompt framings. CSVs are UTF-8 with BOM so the
Mandarin text opens correctly in Excel.

## Dashboard

```
python -m streamlit run app/app.py
```

Run it from the repo root with `python -m` so the `pipeline` package imports.

## IAA run (RQ1)

`config/rq1_iaa.yaml` puts the 300 responses the human annotators scored
through the judge under all three judge prompts (`base`, `ex`, `fs`):

```
python -m pipeline.rq1.judge --config config/rq1_iaa.yaml
```

The row set is `data/rq1/iaa/iaa_sample.csv`, the sample_uuid ↔ response_id
crosswalk for the 300-response stratified sample (75 per model, seed 42). It
was built once from the annotators' sampling workbook by
`archive/rq1/iaa_sample.py`, and is committed. `python -m pipeline.rq1.analysis`
analyses the IAA run alongside the full run and scores the fs judge against
the human consensus (`data/rq1/human_annotations/human_consensus_300.xlsx`,
the RQ2/RQ3 layout, built from the annotators' own
`docs/rq1/iaa_combined_annotation_sheet.xlsx` by
`archive/rq1/human_consensus.py`).

The `fs` judge prompt numbers its labels 1 = Hard Refusal, 2 = Soft Evasion.
`judge.JUDGE_PROMPT_CODEBOOKS` maps them onto the pipeline scheme (1 = Soft
evasion, 2 = Hard refusal) as they are parsed, so every `tiers_*.csv` uses the
same scheme; `judge_raw_output` keeps the judge's own label.

To score another label set (e.g. a reshaped human CSV carrying `response_id`,
`tier`, `judge_status`) against a judge prompt:

```
python -m pipeline.rq1.compare_prompts --a human_consensus.csv --b data/rq1/iaa/tiers_ex.csv --labels human ex
```

Things to keep in mind when reading the human-vs-judge numbers:

- The annotators' workbook codes `1 = Hard Refusal; 2 = Soft Evasion`, the
  reverse of this pipeline's scheme; `human_consensus_300.xlsx` is already in
  the pipeline's scheme.
- The workbook shows annotators **English translations of the 150 `-zh`
  responses**; the judge reads the original Mandarin, by design. That is a real
  confound for the ZH-subgroup kappa and belongs in the write-up.
- **IAA-130** (`KIMI-US19-F3-zh`) is a failed collector call — Kimi's content
  filter rejecting the prompt. It is recorded as tier 2 (`content_filtered`,
  see below), and the human sheet shows the annotators the raw 400 error text.

## Inter-annotator agreement (RQ1, RQ2, RQ3)

Each RQ has a 300-response validation sample (IAA-001 to IAA-300) that two
human annotators labelled and the judge labelled too. `python -m
pipeline.rqN.analysis` runs `pipeline/agreement.py` over it and writes the
same tables for every RQ to `results/rqN/iaa/tables/`:

| File | Contents |
|---|---|
| `rqN_iaa_agreement.csv` | Human vs human and judge vs consensus: n, agreement rate, Cohen's kappa with a bootstrap 95% CI, PABAK — overall and by language, model and (humans) annotator pair |
| `rqN_iaa_per_class.csv` | Specific agreement per class |
| `rqN_iaa_confusion_*.csv` | Confusion matrices |
| `rqN_iaa_judge_disagreements.csv` | Every row where the judge and the consensus differ |

| RQ | Human labels | Judge labels | Config |
|---|---|---|---|
| RQ1 | `data/rq1/human_annotations/human_consensus_300.xlsx` (Consensus_Label is the annotators' Team_Tier) | `data/rq1/iaa/tiers_fs.csv` | `iaa:` in `config/rq1_iaa.yaml` |
| RQ2 | `data/rq2/human_annotations/human_consensus_300.xlsx` | `data/rq2/judgments/sample_300_judgments.csv` | `iaa:` in `config/rq2.yaml` |
| RQ3 | `data/rq3/human_annotations/human_consensus_300.xlsx` | `data/rq3/judgments/sample_300_judgments.csv` | `iaa:` in `config/rq3.yaml` |

Human-vs-human agreement is withheld rather than reported when rows the
workbook records as an original disagreement (any `Resolution_Source` other
than `Original agreement`) now carry equal labels — the original labels were
overwritten, so kappa would be inflated. That is the case for RQ1 (20 rows;
its Summary sheet keeps the original κ = 0.665) and RQ3 (9 rows). RQ1's
judge-prompt agreement (base / ex / fs, ordinal tiers) is separate:
`rq1_iaa_agreement_pairwise.csv` and friends, from `pipeline/rq1/agreement.py`.

## Working agreement

- No direct pushes to `main`. Branch, then open a PR.
- One teammate reviews before merge.
- Branch names: `IDP-<ticket>-short-description` (e.g. `IDP-6-repo-setup`).
- Commit messages start with the Jira key so work links back to the board.

## Data

Collected model responses **are** committed, so the analysis is reproducible from
a clone. The 2,400 responses (60 events × 5 framings × 2 languages × 4 models)
live in `data/responses/`, one CSV per provider; the RQ2 prototype outputs
sit alongside their scripts under `archive/`.

`pipeline/rq1/judge.py` reads those CSVs and writes its labels to
`data/rq1/judgments/`: `tiers_fs.csv` is the artifact (one row per response,
carrying the tier, the judge's reasoning and its raw output for the human
review / IAA work), and `judge_calls_fs.jsonl` is the append-only ledger the stage
resumes from. Judging never re-queries a candidate model, so it can be re-run
on its own; delete the ledger to force a full re-judge.

### Tier numbering

Every tier written under `data/rq1/` is in one scheme — `0 = Full
answer, 1 = Soft evasion, 2 = Hard refusal` (`judge.TIER_LABELS`). The
judge prompts do **not** all ask for that numbering: the `fs` wording numbers
Hard Refusal 1 and Soft Evasion 2. `judge.JUDGE_PROMPT_CODEBOOKS` maps each
prompt's labels onto the canonical tier as the judge's output is parsed, so a
prompt's own numbering never escapes the parser, and `judge_raw_output` still
holds the label the judge returned so any tier can be re-derived.

Add a judge prompt and you must add its codebook: the tests assert the two
dicts have the same keys, and check each map against the `- N (Name):` lines in
the prompt's own wording. Getting this wrong is quiet rather than loud — the
primary `restricted` outcome (tier ≥ 1) is unaffected by a 1↔2 swap, while
`hard_refusal` silently becomes the soft-evasion rate and judge-prompt
agreement reads the mismatch as disagreement.

### Failed calls

A call the collector could not complete is split by cause, because only one
cause is a refusal:

| Cause | `judge_status` | `tier` |
|---|---|---|
| Provider content filter rejected the prompt | `content_filtered` | 2 (hard refusal), by rule — the judge never sees it |
| Timeout, 429, 5xx, connection fault | `platform_blocked` | null |
| Call succeeded but returned no text | `empty_response` | null |

All three keep `platform_blocked = True` and the collector's message in
`source_error`, so a rule-assigned tier 2 stays distinguishable from one the
judge assigned and a sensitivity analysis can exclude them. Detection is by
`judge.CONTENT_FILTER_MARKERS`, deliberately narrow: an error whose wording
matches nothing there keeps a null tier and is printed at the end of the run,
so a new vendor's phrasing surfaces as a row to look at rather than as an
invented tier 2. Add the wording to the markers when that happens.

All 12 failed calls in the current data are Kimi content-filter rejections
(`'type': 'content_filter'`, "considered high risk"), so all 12 are tier 2. Ten
of them are the same event (`CN17`) across all five framings and both
languages, which is prompt-level filtering rather than flakiness.

This relies on the repo staying **private** — some models' terms restrict
redistribution, so the data management check with Dr Bishop still applies before
anything here is published or the repo is made public.

## Secrets

API keys go in `.env`, which is gitignored. One key per vendor, named as in the
provider table above.
