"""
The master response run: one response per prompt from each candidate model.

The prompt set (inputs/prompts.csv) and the responses it produces are shared
by every research question, so this stage runs once and everything downstream
reads its CSVs out of data/responses/.

    python -m pipeline.collect.preflight             # check before paying
    python -m pipeline.collect.responses --provider all
    python -m pipeline.collect.validate              # offline QC -> results/collect/
"""
