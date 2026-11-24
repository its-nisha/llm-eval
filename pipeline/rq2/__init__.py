"""RQ2: judge the factuality of collected responses, QC them into a frozen
dataset, then analyse and report.

Stages, each run from the repo root with defaults from config/rq2.yaml:

    python -m pipeline.rq2.judge      Mistral factuality judge (API calls)
    python -m pipeline.rq2.qc         QC checks; builds data/rq2/rq2_final.csv
    python -m pipeline.rq2.analysis   statistical tables and figures
    python -m pipeline.rq2.report     framing-analysis docx
"""
