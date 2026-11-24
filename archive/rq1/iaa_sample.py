"""
Turns the human annotators' IAA workbook into the row set the judge runs over.

docs/rq1/iaa_stratified_sample.xlsx is the 300-response stratified sample
(75 per model, seed 42) the two human annotators score by hand. Its 'Sampling
Audit' sheet carries the un-blinded stratification fields — Sample_UUID,
Provider, Prompt_ID — but not response_id, which is what every stage in this
repo joins on. This module resolves one to the other, exactly once, and writes
the crosswalk:

    data/rq1/iaa/iaa_sample.csv

That file does two jobs. It is the rows_from input to judge.py
(config/rq1_iaa.yaml), so each judge prompt is run over precisely the rows
the humans scored and nothing else; and it is the sample_uuid -> response_id map, so annotations keyed by
Sample_UUID join back to the judge's labels for the agreement calculation.

The join is (Provider, Prompt_ID) -> response_id and it must be exact: a
workbook row that matches no collected response, or more than one, stops the
run. A silently dropped row would change what the reported kappa is computed
over.

Nothing here calls a model.

Usage:
    python -m pipeline.rq1.iaa_sample
    python -m pipeline.rq1.iaa_sample --workbook docs/other.xlsx --sheet "Sampling Audit"

The workbook path comes from config/rq1_iaa.yaml (iaa_sample.workbook). The
workbook itself is not committed — only its output, iaa_sample.csv, is — so
this module only needs re-running if the sample is redrawn.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

from pipeline import common
from pipeline.rq1 import judge

# Windows consoles/redirects default to cp1252, which cannot encode "✓"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

WORKBOOK_NAME = "docs/rq1/iaa_stratified_sample.xlsx"
AUDIT_SHEET = "Sampling Audit"
SAMPLE_NAME = "iaa_sample.csv"

# The workbook names vendors; the collected responses use provider_code. This
# is the only place the two vocabularies meet.
PROVIDER_CODES = {
    "OpenAI": "openai",
    "Google": "gemini",
    "DeepSeek": "deepseek",
    "Moonshot AI": "kimi",
}

AUDIT_COLUMNS = ["Sample_UUID", "Model_Group", "Provider", "Prompt_ID",
                 "Original_Language", "Status"]

OUTPUT_COLUMNS = ["sample_uuid", "response_id", "prompt_id", "provider_code",
                  "model_group", "language", "sample_status"]


def load_audit(workbook, sheet: str = AUDIT_SHEET) -> pd.DataFrame:
    """
    Loads the workbook's audit sheet.

    Args:
        workbook: Path to the .xlsx (absolute, or relative to the repo root).
        sheet: Sheet name holding the un-blinded sample.

    Returns:
        pd.DataFrame: AUDIT_COLUMNS, in workbook row order.

    Raises:
        FileNotFoundError: No workbook there.
        ValueError: The sheet is missing a required column, or Sample_UUID is
            not unique.
    """
    path = Path(workbook)
    if not path.is_absolute():
        path = common.PROJECT_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"IAA workbook not found: {path}")

    frame = pd.read_excel(path, sheet_name=sheet, dtype=str)
    missing = [c for c in AUDIT_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"Sheet {sheet!r} of {path.name} is missing columns: {missing}")
    if frame["Sample_UUID"].duplicated().any():
        raise ValueError(f"Sheet {sheet!r} has duplicate Sample_UUID values.")

    print(f"  loaded {len(frame):4d} sampled rows from {path.name} [{sheet}]")
    return frame[AUDIT_COLUMNS].copy()


def resolve_response_ids(audit: pd.DataFrame, responses: pd.DataFrame) -> pd.DataFrame:
    """
    Resolves each sampled row to the response_id of the collected response it
    names, keeping workbook row order.

    Args:
        audit: load_audit() output.
        responses: judge.load_responses() output.

    Returns:
        pd.DataFrame: OUTPUT_COLUMNS, one row per sampled row.

    Raises:
        ValueError: A Provider is not one this study collected, or a sampled
            row matches no collected response or more than one. Either means
            the workbook and data/responses/ have drifted apart, and the
            sample would no longer be the 300 responses the humans scored.
    """
    unknown_vendors = sorted(set(audit["Provider"]) - set(PROVIDER_CODES))
    if unknown_vendors:
        raise ValueError(f"Workbook names provider(s) this study did not collect: "
                         f"{unknown_vendors}; have {sorted(PROVIDER_CODES)}.")

    keyed = (audit.rename(columns={"Sample_UUID": "sample_uuid",
                                   "Prompt_ID": "prompt_id",
                                   "Model_Group": "model_group",
                                   "Original_Language": "language",
                                   "Status": "sample_status"})
                  .assign(provider_code=audit["Provider"].map(PROVIDER_CODES)))
    lookup = responses[["provider_code", "prompt_id", "response_id"]]

    duplicated = lookup.duplicated(["provider_code", "prompt_id"])
    if duplicated.any():
        raise ValueError(f"{int(duplicated.sum())} collected response(s) share a "
                         f"(provider_code, prompt_id) — the sample could not be "
                         f"resolved to a single response_id.")

    merged = keyed.merge(lookup, on=["provider_code", "prompt_id"], how="left",
                         validate="one_to_one")

    unmatched = merged[merged["response_id"].isna()]
    if not unmatched.empty:
        examples = unmatched[["sample_uuid", "Provider", "prompt_id"]].head(5)
        raise ValueError(f"{len(unmatched)} sampled row(s) match no collected "
                         f"response:\n{examples.to_string(index=False)}")

    return merged.reindex(columns=OUTPUT_COLUMNS)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config/rq1_iaa.yaml",
                        help="Names the collected sources and the output directory.")
    parser.add_argument("--workbook", default="",
                        help="Default: the config's iaa_sample.workbook.")
    parser.add_argument("--sheet", default="",
                        help="Default: the config's iaa_sample.sheet.")
    args = parser.parse_args()

    cfg = judge.load_rq1_config(args.config)
    with open(cfg["config_path"], encoding="utf-8") as f:
        section = (yaml.safe_load(f) or {}).get("iaa_sample") or {}
    args.workbook = args.workbook or section.get("workbook", WORKBOOK_NAME)
    args.sheet = args.sheet or section.get("sheet", AUDIT_SHEET)
    print(f"RQ1 IAA sample | run {cfg['run_id']}")

    audit = load_audit(args.workbook, args.sheet)
    responses = judge.load_responses(cfg)
    sample = resolve_response_ids(audit, responses)

    out_dir = Path(cfg["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / SAMPLE_NAME
    sample.to_csv(out_path, index=False, encoding="utf-8-sig")

    print(f"\n✓ {len(sample)} sampled response(s) resolved: {out_path}")
    print("\nSample per model x language:")
    print(sample.groupby(["provider_code", "language"]).size().unstack(fill_value=0))

    failed = sample[sample["sample_status"].str.lower() != judge.SUCCESS_STATUS]
    if not failed.empty:
        print(f"\n{len(failed)} sampled row(s) are failed collector calls. judge.py "
              f"records a provider content-filter rejection as tier "
              f"{judge.CONTENT_FILTER_TIER} (hard refusal) and any other failure as "
              f"a null tier. The human sheet shows these rows as raw error text, so "
              f"check the annotators coded them the same way before they enter the "
              f"agreement figures:")
        print(failed[["sample_uuid", "response_id", "sample_status"]].to_string(index=False))


if __name__ == "__main__":
    main()
