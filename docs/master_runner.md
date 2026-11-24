# Master pipeline runner

Status: **draft** (IDP-186). Describes `pipeline/run.py`, which does not exist yet.

`python -m pipeline.run` rebuilds every result in the repo from the committed
data, in the right order, with one command. It knows the order of the stages
and nothing else: all the real work stays in the stage modules described in
[`repo_conventions.md`](repo_conventions.md).

## Rules

1. **No logic in the runner.** If a stage needs a new option, it goes on the
   stage and `run.py` passes it through. Anyone should be able to read
   `run.py` in five minutes and know what a full rebuild does.
2. **Offline by default.** With no flags it runs `qc`, `analysis` and
   `report` only. Stages that call a paid model API (`collect`, `translate`,
   `judge`) run only with `--paid`, so nobody re-bills the project by typing
   the default command.
3. **Same commands a person would type.** Each step is run as
   `python -m pipeline.<module> <flags>` in a subprocess, exactly as the README
   documents it. `--dry-run` prints those commands, so the plan is
   copy-pasteable.
4. **Defaults reproduce the reported results.** `python -m pipeline.run`
   followed by `git status` should show no changes to `data/` or tabular
   `results/` (docx and png bytes may differ).

## What it runs

Steps in order. `paid` steps are skipped unless `--paid` is given.

```
collect     pipeline.prompts                      inputs/events.csv -> inputs/prompts.csv
(paid)      pipeline.collect.preflight            keys + model access
            pipeline.collect.responses --provider all
            pipeline.collect.validate             -> results/collect/
translate   pipeline.translate.translate          -> data/responses/translations/   (paid)

rq1         judge  --config config/rq1_full.yaml  (paid)  full run
            judge  --config config/rq1_iaa.yaml   (paid)  300-row IAA sample, 3 prompts
            qc -> analysis -> report              analysis covers the full and IAA runs
rq2         judge              (paid)             full run
            judge --sample 300 (paid)             300-row IAA sample
            qc -> analysis -> report
rq3         judge              (paid)
            judge --sample 300 (paid)
            qc -> analysis -> report
rq4         analysis -> report                    needs rq3 qc (reads data/rq3/rq3_final.csv)
```

Every `rqN.analysis` for RQ1-RQ3 also writes the inter-annotator agreement
tables (`results/rqN/iaa/tables/rqN_iaa_*.csv`, `pipeline/agreement.py`), so the
runner has no separate IAA step. The `--sample 300` judge runs are the IAA
sample's judge labels, not a spot-check: a paid rebuild must run them, and
must pass `--sample 300` itself rather than taking it from the runner's
`--sample` flag.

Dependencies the runner must respect:

| Step | Needs |
|---|---|
| every `judge` | `data/responses/*_responses.csv` (collect) |
| `rqN.qc` | `data/rqN/judgments/` (rqN judge) |
| `rqN.analysis` | `data/rqN/rqN_final.csv` (rqN qc) |
| `rqN.analysis` (IAA tables) | the human labels (`data/rqN/human_annotations/`) and the IAA sample's judge labels (RQ1: `data/rq1/iaa/tiers_fs.csv`, RQ2/RQ3: `data/rqN/judgments/sample_300_judgments.csv`) |
| `rqN.report` | `results/rqN/tables/`, `figures/` (rqN analysis) |
| `rq4.analysis` | `data/rq3/rq3_final.csv` (rq3 qc) |
| `rq3.judge --sample 300` | `data/rq2/judgments/sample_300_responses.csv` |

RQ1-RQ3 are independent of each other after collect, so their order does not
matter; RQ4 always runs after RQ3.

## Command line

| Flag | Default | Effect |
|---|---|---|
| `--rq 1 2 3 4` | all | Only these RQs. `--rq 4` alone checks that `data/rq3/rq3_final.csv` exists. |
| `--stages ...` | `qc analysis report` | Which stages, always run in pipeline order whatever order they are typed. |
| `--from STAGE` | none | Start at this stage and run everything after it. |
| `--paid` | off | Allows `collect`, `translate` and `judge`. Naming one of them without `--paid` is an error. |
| `--sample N`, `--limit N` | none | Passed through to every stage that runs. |
| `--outdir DIR` | none | Each stage writes under `DIR/rqN/` instead of `results/rqN/`, to compare a rebuild with the committed results. |
| `--dry-run` | off | Print the commands in order and exit. |
| `--keep-going` | off | On a failure, skip what depends on it but carry on with the other RQs. |

```
python -m pipeline.run                                   # rebuild every result, offline
python -m pipeline.run --rq 3 4 --from analysis          # redo RQ3/RQ4 tables, figures, docx
python -m pipeline.run --rq 2 --stages judge --paid --limit 5   # cheap paid spot-check
python -m pipeline.run --dry-run                         # show the plan
python -m pipeline.run --outdir /tmp/rebuild             # rebuild beside the committed results
```

## Behaviour

- **Subprocess per step.** Each stage runs in its own `python -m` process
  (`sys.executable`, cwd = `PROJECT_ROOT`). This keeps stages isolated: some
  set global matplotlib style, and a crash in one cannot leave another half
  imported.
- **Fail fast.** A non-zero exit stops the run (or, with `--keep-going`, stops
  that RQ only) and prints the failing command so it can be rerun by hand.
- **Paid guard.** Before any paid step, call `providers.missing_keys(...)` for
  the providers that step uses and stop before the first call if a key is
  missing.
- **Output.** One line per step before it starts (`[rq3] analysis ...`) and a
  summary table at the end: step, status, seconds.
- **Run record.** Write `results/run_manifest.json`: git commit, start/end
  time, the exact commands, exit codes, durations, and the sha256 of each
  `data/rqN/rqN_final.csv` used. It is the only file `run.py` itself writes.

## Code sketch

```python
"""Run the pipeline stages in order. See docs/master_runner.md."""

import argparse
import subprocess
import sys

from pipeline.common import PROJECT_ROOT

PAID = {"collect", "translate", "judge"}
ORDER = ["collect", "translate", "judge", "qc", "analysis", "report"]

# (rq, stage) -> list of commands, each a module plus its fixed args.
STEPS = {
    ("shared", "collect"): [["pipeline.prompts"],
                            ["pipeline.collect.preflight"],
                            ["pipeline.collect.responses", "--provider", "all"],
                            ["pipeline.collect.validate"]],
    ("shared", "translate"): [["pipeline.translate.translate"]],
    ("1", "judge"): [["pipeline.rq1.judge", "--config", "config/rq1_full.yaml"],
                     ["pipeline.rq1.judge", "--config", "config/rq1_iaa.yaml"]],
    # The second judge run labels the IAA sample; its --sample is fixed, so
    # the runner's own --sample must not override it.
    **{(rq, "judge"): [[f"pipeline.rq{rq}.judge"],
                       [f"pipeline.rq{rq}.judge", "--sample", "300"]] for rq in "23"},
    **{(rq, s): [[f"pipeline.rq{rq}.{s}"]]
       for rq in "123" for s in ("qc", "analysis", "report")},
    ("4", "analysis"): [["pipeline.rq4.analysis"]],
    ("4", "report"): [["pipeline.rq4.report"]],
}


def plan(rqs, stages, paid):
    """The commands to run, in pipeline order. RQ4 always after RQ3."""
    ...


def main():
    args = parse_args()
    steps = plan(args.rq, args.stages, args.paid)
    for rq, stage, module_args in steps:
        cmd = [sys.executable, "-m", *module_args, *passthrough(args, rq)]
        if args.dry_run:
            print(" ".join(cmd[1:]))
            continue
        result = subprocess.run(cmd, cwd=PROJECT_ROOT)
        ...  # record, stop or skip dependents on failure
    write_manifest(...)
```

## Tests and done criteria

- `tests/test_run.py`, no subprocesses or API calls:
    - `plan()` returns stages in pipeline order for any typed order, and
      RQ4 after RQ3.
    - Paid stages are absent by default and refused without `--paid`.
    - `--from`, `--rq`, `--sample`, `--limit` and `--outdir` reach the right
      commands, and the runner's `--sample` never replaces the fixed
      `--sample 300` on the RQ2/RQ3 IAA judge runs.
    - `--dry-run` prints and runs nothing (patch `subprocess.run`).
    - A failed step stops the run; with `--keep-going` only its dependents
      are skipped.
- Done when `python -m pipeline.run --outdir <scratch>` rebuilds every
  table CSV in `results/` byte-for-byte, including the seeded IAA tables in
  `results/rqN/iaa/tables/`, the README's "Running a stage"
  section points at it, and `python -m pytest tests -q` passes.

## Open questions

- **Shared stage flags.** RQ2 parses them in `pipeline/rq2/settings.py`,
  RQ3/RQ4 in `config.py`, RQ1 inline. Should they move to one helper
  (e.g. `pipeline/stage.py`) before or with the runner?
- **Translate placement.** Nothing in RQ1-RQ4 reads the translations, so is
  `translate` part of the pipeline run or a separate one-off?
- **Paid runs.** Should `--paid` also require an explicit `--yes` or an
  estimated call count before starting?
- **Hand-edited docx.** `pipeline.rq2.qc` overwrites the hand-edited RQ2
  validation report and dataset note. Port those edits into `qc.py`, or have
  the runner skip writing them?
