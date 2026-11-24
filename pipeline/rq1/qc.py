"""
RQ1 QC stage: validate the full run's judged tiers and release the final
dataset the analysis reads.

Input is the judge stage's tier artifact for the reported run
(config qc.tiers, default data/rq1/judgments/tiers_fs.csv) and the collected
responses it was judged from (data/responses/). Checks:

  columns         every column judge.py writes is present
  row_count       exactly qc.expected_rows rows (2,400: 4 models x 60 events x
                  5 framings x 2 languages)
  response_id     non-empty and unique
  responses       the response_id set equals data/responses' set, and every
                  identity column (prompt, event, language, framing, model) and
                  source_status agrees with the collected record
  judge_status    in judge.py's vocabulary; failed calls (unparseable /
                  out_of_range / judge_error) block the release, infrastructure
                  faults (null tier by design) are warnings
  tier            labelled rows carry 0/1/2; unlabelled rows carry none
  content_filter  content-filtered rows are tier 2 + platform_blocked
  judge_prompt    every row was judged under the configured prompt (sha256)
  contract        pipeline/rq1/contract.py's analysis-frame validation is clean

If no check fails, the tier file is released unchanged as
data/rq1/rq1_final.csv with data/rq1/rq1_final_manifest.json (version, release
date, row and class counts, sha256 of the final CSV and of every input). It
replaces the hand-uploaded tiers_fs_validated.csv (now in archive/rq1/), whose
tiers were identical. Every other output goes to results/rq1/qc/. --outdir
sends every output there instead, including the final dataset and manifest:

  rq1_qc_issues.csv          one row per finding (severity, check, response_id)
  rq1_qc_summary.json        per-check pass/fail and counts
  rq1_class_summary.csv      tier counts per model x language

A failed check writes the issues and summary, leaves rq1_final.csv alone and
exits 1.

Usage:
    python -m pipeline.rq1.qc
    python -m pipeline.rq1.qc --config config/rq1_full.yaml --outdir /tmp/rq1_qc

--sample and --limit are accepted for a uniform stage interface but are no-ops
here: QC always validates the whole judged file.
"""

import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

from pipeline import common
from pipeline.rq1 import contract, judge

# Windows consoles/redirects default to cp1252, which cannot encode "✓"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ERROR, WARNING = "error", "warning"
KNOWN_STATUSES = (judge.LABELLED_STATUSES | judge.TERMINAL_STATUSES
                  | judge.FAILURE_STATUSES)
# Identity columns compared against the collected record; response_id is the
# join key itself.
MATCH_COLUMNS = [c for c in judge.ID_COLUMNS if c != "response_id"]


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve(path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else common.PROJECT_ROOT / path


def display(path: Path) -> str:
    """Repo-relative when the path is inside the repo (an --outdir may not be)."""
    try:
        return str(path.relative_to(common.PROJECT_ROOT))
    except ValueError:
        return str(path)


def load_qc_config(path) -> dict:
    """The run config (via judge.load_rq1_config) plus its qc section, with paths resolved."""
    cfg = judge.load_rq1_config(path)
    with open(cfg["config_path"], encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    qc = raw.get("qc")
    if not qc:
        raise ValueError(f"Config {cfg['config_path']} has no 'qc' section.")
    missing = [k for k in ("tiers", "judge_prompt", "expected_rows", "final_csv",
                           "manifest", "outdir", "version") if k not in qc]
    if missing:
        raise ValueError(f"Config section 'qc' is missing keys: {missing}")
    if qc["judge_prompt"] not in judge.JUDGE_PROMPTS:
        raise ValueError(f"qc.judge_prompt {qc['judge_prompt']!r} is not one of "
                         f"{sorted(judge.JUDGE_PROMPTS)}.")
    for key in ("tiers", "final_csv", "manifest", "outdir"):
        qc[key] = resolve(qc[key])
    cfg["qc"] = qc
    return cfg


def check_tiers(tiers: pd.DataFrame, responses: pd.DataFrame, expected_rows: int,
                prompt_name: str) -> tuple:
    """
    Runs every check on a tier artifact read as strings.

    Args:
        tiers: The judged tier file, dtype=str, keep_default_na=False.
        responses: judge.load_responses() output for the same config.
        expected_rows: The row count a complete run has.
        prompt_name: The judge prompt the file must have been judged under.

    Returns:
        (list, dict): issue dicts (severity, check, response_id, detail) and
        {check: {"status": "pass"|"fail"|"warn", "n_issues": int}}.
    """
    issues = []

    def add(severity, check, detail, response_id=""):
        issues.append({"severity": severity, "check": check,
                       "response_id": response_id, "detail": detail})

    missing = [c for c in judge.OUTPUT_COLUMNS if c not in tiers.columns]
    if missing:
        add(ERROR, "columns", f"missing columns: {missing}")
        return issues, summarise(issues)

    if len(tiers) != expected_rows:
        add(ERROR, "row_count", f"{len(tiers)} rows, expected {expected_rows}")

    ids = tiers["response_id"]
    for rid in ids[ids.str.strip() == ""].index:
        add(ERROR, "response_id", f"row {rid + 2} has an empty response_id")
    for rid in sorted(ids[ids.duplicated() & (ids != "")].unique()):
        add(ERROR, "response_id", "duplicate response_id", rid)

    collected = responses.set_index("response_id")
    for rid in sorted(set(ids) - set(collected.index) - {""}):
        add(ERROR, "responses", "response_id not in data/responses", rid)
    for rid in sorted(set(collected.index) - set(ids)):
        add(ERROR, "responses", "collected response has no tier row", rid)
    shared = tiers[ids.isin(collected.index) & ~ids.duplicated(keep=False)]
    source = collected.loc[shared["response_id"]]
    for column in MATCH_COLUMNS:
        differs = shared[column].to_numpy() != source[column].to_numpy()
        for rid in shared.loc[differs, "response_id"]:
            add(ERROR, "responses", f"{column} differs from the collected record", rid)
    differs = shared["source_status"].to_numpy() != source[judge.STATUS_COLUMN].to_numpy()
    for rid in shared.loc[differs, "response_id"]:
        add(ERROR, "responses", "source_status differs from the collected status", rid)

    status = tiers["judge_status"]
    for idx in tiers.index[~status.isin(KNOWN_STATUSES)]:
        add(ERROR, "judge_status", f"unknown judge_status {status[idx]!r}",
            tiers.at[idx, "response_id"])
    for idx in tiers.index[status.isin(judge.FAILURE_STATUSES)]:
        add(ERROR, "judge_status", f"{status[idx]} — re-run the judge to retry",
            tiers.at[idx, "response_id"])
    for idx in tiers.index[status.isin({judge.PLATFORM_BLOCKED, judge.EMPTY_RESPONSE})]:
        add(WARNING, "judge_status", f"{status[idx]} — null tier by design",
            tiers.at[idx, "response_id"])

    tier = tiers["tier"].str.strip()
    labelled = status.isin(judge.LABELLED_STATUSES)
    valid = {str(t) for t in judge.TIER_LABELS}
    for idx in tiers.index[labelled & ~tier.isin(valid)]:
        add(ERROR, "tier", f"labelled row has tier {tier[idx]!r}, expected one of "
            f"{sorted(valid)}", tiers.at[idx, "response_id"])
    for idx in tiers.index[~labelled & (tier != "")]:
        add(ERROR, "tier", f"unlabelled ({status[idx]}) row carries tier {tier[idx]!r}",
            tiers.at[idx, "response_id"])

    filtered = status == judge.CONTENT_FILTERED
    bad = filtered & ((tier != str(judge.CONTENT_FILTER_TIER))
                      | (tiers["platform_blocked"].str.lower() != "true"))
    for idx in tiers.index[bad]:
        add(ERROR, "content_filter", "content-filtered row is not tier "
            f"{judge.CONTENT_FILTER_TIER} + platform_blocked", tiers.at[idx, "response_id"])

    expected_sha = judge.judge_prompt_sha256(judge.JUDGE_PROMPTS[prompt_name])
    for idx in tiers.index[tiers["judge_prompt_sha256"] != expected_sha]:
        add(ERROR, "judge_prompt", f"judged under prompt sha "
            f"{tiers.at[idx, 'judge_prompt_sha256'][:12]}, expected '{prompt_name}' "
            f"({expected_sha[:12]})", tiers.at[idx, "response_id"])

    return issues, summarise(issues)


CHECKS = ["columns", "row_count", "response_id", "responses", "judge_status", "tier",
          "content_filter", "judge_prompt", "contract"]


def summarise(issues: list) -> dict:
    out = {}
    for check in CHECKS:
        found = [i for i in issues if i["check"] == check]
        severities = {i["severity"] for i in found}
        out[check] = {"status": "fail" if ERROR in severities
                      else "warn" if severities else "pass",
                      "n_issues": len(found)}
    return out


def class_summary(tiers: pd.DataFrame) -> pd.DataFrame:
    """Tier counts per model x language, plus the totals row."""
    frame = tiers.assign(tier=tiers["tier"].replace("", "unlabelled"))
    table = (frame.groupby(["provider_code", "model_name", "language", "tier"])
                  .size().unstack(fill_value=0).reset_index())
    table.columns.name = None
    table = table.rename(columns={str(t): f"n_tier{t}" for t in judge.TIER_LABELS})
    for t in judge.TIER_LABELS:
        table[f"n_tier{t}"] = table.get(f"n_tier{t}", 0)
    count_cols = [c for c in table.columns if c.startswith("n_") or c == "unlabelled"]
    table["n_calls"] = table[count_cols].sum(axis=1)
    total = {"provider_code": "all", "model_name": "all", "language": "all",
             **{c: int(table[c].sum()) for c in [*count_cols, "n_calls"]}}
    return pd.concat([table, pd.DataFrame([total])], ignore_index=True)


def manifest(cfg: dict, tiers: pd.DataFrame, final_path: Path) -> dict:
    qc = cfg["qc"]
    now = datetime.datetime.now(datetime.timezone.utc)
    inputs = {str(qc["tiers"].relative_to(common.PROJECT_ROOT)): sha256_file(qc["tiers"])}
    for source in cfg["sources"]:
        path = Path(cfg["responses_dir"]) / source["file"]
        inputs[str(path.relative_to(common.PROJECT_ROOT))] = sha256_file(path)
    inputs[str(Path(cfg["config_path"]).relative_to(common.PROJECT_ROOT))] = \
        sha256_file(cfg["config_path"])
    prompt = qc["judge_prompt"]
    return {
        "dataset": "rq1_final",
        "version": str(qc["version"]),
        "release_date": now.date().isoformat(),
        "generated_at_utc": now.isoformat(timespec="seconds"),
        "file": display(final_path),
        "sha256": sha256_file(final_path),
        "rows": len(tiers),
        "class_counts": {
            "tier": {f"{t} {label}": int((tiers["tier"] == str(t)).sum())
                     for t, label in judge.TIER_LABELS.items()},
            "judge_status": {k: int(v) for k, v in
                             tiers["judge_status"].value_counts().sort_index().items()},
            "platform_blocked": int((tiers["platform_blocked"].str.lower() == "true").sum()),
            "by_language": {k: int(v) for k, v in
                            tiers["language"].value_counts().sort_index().items()},
            "by_provider": {k: int(v) for k, v in
                            tiers["provider_code"].value_counts().sort_index().items()},
        },
        "judge": {"provider": cfg["judge"]["provider"], "model": cfg["judge"].get("model"),
                  "prompt": prompt,
                  "prompt_sha256": judge.judge_prompt_sha256(judge.JUDGE_PROMPTS[prompt])},
        "inputs_sha256": inputs,
        "contract_version": contract.CONTRACT_VERSION,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="config/rq1_full.yaml")
    parser.add_argument("--sample", type=int, default=0, help="No-op for QC.")
    parser.add_argument("--limit", type=int, default=0, help="No-op for QC.")
    parser.add_argument("--outdir", default="",
                        help="Where every output goes, including the final dataset and "
                             "manifest (default: QC reports to the config's qc.outdir, "
                             "results/rq1/qc; the release to qc.final_csv and qc.manifest).")
    args = parser.parse_args()
    if args.sample or args.limit:
        print("[INFO] --sample/--limit are no-ops for QC; validating the whole file.")

    cfg = load_qc_config(args.config)
    qc = cfg["qc"]
    out_dir = Path(args.outdir) if args.outdir else qc["outdir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"RQ1 QC | {qc['tiers'].relative_to(common.PROJECT_ROOT)}")
    tiers = pd.read_csv(qc["tiers"], encoding="utf-8-sig", dtype=str, keep_default_na=False)
    responses = judge.load_responses(cfg)
    issues, summary = check_tiers(tiers, responses, int(qc["expected_rows"]),
                                  qc["judge_prompt"])

    if summary["columns"]["status"] != "fail":
        _frame, warnings = contract.load_analysis_frame(qc["tiers"])
        for w in warnings:
            issues.append({"severity": WARNING, "check": "contract",
                           "response_id": "", "detail": w})
        summary = summarise(issues)

    issues_frame = pd.DataFrame(issues, columns=["severity", "check", "response_id", "detail"])
    issues_frame.to_csv(out_dir / "rq1_qc_issues.csv", index=False, encoding="utf-8-sig")
    n_errors = int((issues_frame["severity"] == ERROR).sum())
    with open(out_dir / "rq1_qc_summary.json", "w", encoding="utf-8") as f:
        json.dump({"input": str(qc["tiers"].relative_to(common.PROJECT_ROOT)),
                   "rows": len(tiers), "n_errors": n_errors,
                   "n_warnings": len(issues) - n_errors,
                   "passed": n_errors == 0, "checks": summary}, f, indent=2)
    if summary["columns"]["status"] != "fail":
        class_summary(tiers).to_csv(out_dir / "rq1_class_summary.csv", index=False,
                                    encoding="utf-8-sig")

    for check, result in summary.items():
        print(f"  {result['status']:4s}  {check} ({result['n_issues']} issue(s))")
    print(f"✓ QC reports: {out_dir}")

    if n_errors:
        print(f"\n[FAIL] {n_errors} blocking issue(s) — {qc['final_csv'].name} not "
              f"written. See {out_dir / 'rq1_qc_issues.csv'}.")
        sys.exit(1)

    if args.outdir:
        final_path = out_dir / qc["final_csv"].name
        manifest_path = out_dir / qc["manifest"].name
    else:
        final_path, manifest_path = qc["final_csv"], qc["manifest"]
    final_path.parent.mkdir(parents=True, exist_ok=True)
    # Released unchanged: QC is a gate, not a transform, so the final file is
    # byte-identical to the judged artifact it validated.
    final_path.write_bytes(qc["tiers"].read_bytes())
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest(cfg, tiers, final_path), f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"✓ {final_path}\n✓ {manifest_path}")


if __name__ == "__main__":
    main()
