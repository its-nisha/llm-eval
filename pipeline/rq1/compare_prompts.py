"""
Compare two RQ1 tier artifacts row by row.

Both files are outputs of pipeline/rq1/judge.py, judged over the same
response_ids — normally the same judge model under two different judge system
prompts (`--judge-prompt base` vs `ex`), which is what this exists for. It also
works for any two label sets that share response_ids: two judge models, two
runs of the same prompt, or a judge set against a human-coded set for the IAA
write-up.

Reports, over the rows both files label:

    agreement rate    the headline number
    Cohen's kappa     agreement corrected for chance (see the caveat below)
    confusion matrix  where the two disagree, by tier
    disagreements     every differing row with both tiers and both rationales

Rows only one file labels are counted and named, never silently dropped: a row
that is tier 0 in one file and unparseable in the other is a finding about the
prompt, not a missing value. A row whose tier came from the content-filter rule
rather than the judge counts as labelled — see judge.LABELLED_STATUSES.

Kappa caveat: when almost every row is one tier, chance agreement is already
near 1 and kappa collapses toward 0 (or is undefined at exactly 1). The
agreement rate and the confusion matrix are the honest summary of a skewed
sample; kappa becomes meaningful once the sample carries a real spread of
tiers.

Usage:
    python -m pipeline.rq1.compare_prompts \
        --a llm-eval/data/rq1/iaa/tiers.csv --b llm-eval/data/rq1/iaa/tiers_ex.csv
    python -m pipeline.rq1.compare_prompts --a ... --b ... --labels base ex
"""

import argparse
import sys
from pathlib import Path

# --- Auto-resolve sys.path so 'import pipeline' works from anywhere ---
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent  # Walk up from pipeline/rq1 to repository root
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Also search inside llm-eval directory if present
LLM_EVAL_ROOT = REPO_ROOT / "llm-eval"
if LLM_EVAL_ROOT.exists() and str(LLM_EVAL_ROOT) not in sys.path:
    sys.path.insert(0, str(LLM_EVAL_ROOT))

import pandas as pd

from pipeline import common
from pipeline.rq1 import judge

# Windows consoles/redirects default to cp1252, which cannot encode "✓"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DISAGREEMENTS_NAME = "prompt_disagreements_{a}_vs_{b}.csv"

# Carried into the disagreement file so a reviewer can read a row without
# joining anything back.
CONTEXT_COLUMNS = ["prompt_id", "event_id", "event_set", "language", "frame_id",
                   "provider_code", "model_name"]


def resolve_tier_path(path_str: str) -> Path:
    """
    Finds the tier file across common relative paths
    (handles with or without 'llm-eval/' prefix).
    """
    p = Path(path_str)
    if p.exists():
        return p

    candidates = [
        Path("llm-eval") / path_str,
        REPO_ROOT / path_str,
        REPO_ROOT / "llm-eval" / path_str,
    ]

    # If the user passed 'llm-eval/data/...' while inside 'llm-eval'
    if path_str.startswith("llm-eval/"):
        stripped = path_str.replace("llm-eval/", "", 1)
        candidates.append(Path(stripped))
        candidates.append(REPO_ROOT / stripped)

    for candidate in candidates:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        f"Tier file not found: {path_str} (checked current dir, REPO_ROOT, and llm-eval/ subfolders)"
    )


def load_tiers(path) -> pd.DataFrame:
    """
    Loads one tier artifact.

    Raises:
        FileNotFoundError: No such file.
        ValueError: Not a tier artifact, or response_id is not unique in it.
    """
    resolved_path = resolve_tier_path(str(path))
    frame = pd.read_csv(resolved_path, encoding="utf-8-sig")

    required = {"response_id", "tier", "judge_status"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{resolved_path.name} is missing columns {missing} — is it a "
                         f"pipeline.rq1.judge output?")
    if frame["response_id"].duplicated().any():
        raise ValueError(f"{resolved_path.name} has duplicate response_id values.")
    return frame


def agreement(pairs: pd.DataFrame) -> dict:
    """
    Agreement over rows both label.

    Args:
        pairs (pd.DataFrame): Needs tier_a and tier_b columns, already
            restricted to rows both files labelled.

    Returns:
        dict: n, agreed, agreement_rate, and kappa (None when chance agreement
        is exactly 1, where kappa is undefined rather than 0).
    """
    n = len(pairs)
    if n == 0:
        return {"n": 0, "agreed": 0, "agreement_rate": None, "kappa": None}

    agreed = int((pairs["tier_a"] == pairs["tier_b"]).sum())
    observed = agreed / n

    tiers = sorted(judge.TIER_LABELS)
    expected = sum((pairs["tier_a"] == t).mean() * (pairs["tier_b"] == t).mean()
                   for t in tiers)
    kappa = None if expected >= 1 else (observed - expected) / (1 - expected)
    return {"n": n, "agreed": agreed, "agreement_rate": observed, "kappa": kappa}


def confusion(pairs: pd.DataFrame) -> pd.DataFrame:
    """Tier-by-tier counts, a down the rows and b across, all tiers always shown."""
    tiers = sorted(judge.TIER_LABELS)
    table = pd.crosstab(pairs["tier_a"], pairs["tier_b"])
    return table.reindex(index=tiers, columns=tiers, fill_value=0)


def compare(frame_a: pd.DataFrame, frame_b: pd.DataFrame,
            label_a: str = "a", label_b: str = "b") -> dict:
    """
    Joins two tier artifacts on response_id and measures them against each
    other.

    Returns:
        dict: 'pairs' (every shared row, both tiers and both rationales),
        'labelled' (the subset both actually labelled), 'agreement',
        'confusion', 'disagreements', 'status_mismatches' (labelled by one
        file, flagged by the other), 'only_in_a' and 'only_in_b'.
    """
    keep = ["response_id", "tier", "judge_status", "tier_rationale",
            "judge_prompt_sha256", "judge_model"]
    context = [c for c in CONTEXT_COLUMNS if c in frame_a.columns]

    a = frame_a[[c for c in keep if c in frame_a.columns] + context]
    b = frame_b[[c for c in keep if c in frame_b.columns]]
    pairs = a.merge(b, on="response_id", how="inner",
                    suffixes=(f"_{label_a}", f"_{label_b}"), validate="1:1")
    pairs = pairs.rename(columns={f"tier_{label_a}": "tier_a", f"tier_{label_b}": "tier_b",
                                  f"judge_status_{label_a}": "status_a",
                                  f"judge_status_{label_b}": "status_b",
                                  f"tier_rationale_{label_a}": "rationale_a",
                                  f"tier_rationale_{label_b}": "rationale_b"})

    # A content-filtered row carries a tier by rule rather than from the judge,
    # so it is a labelled row here: excluding it would drop the study's hardest
    # refusals from every agreement figure.
    has_a = pairs["status_a"].isin(judge.LABELLED_STATUSES)
    has_b = pairs["status_b"].isin(judge.LABELLED_STATUSES)
    labelled = pairs[has_a & has_b].copy()
    labelled["tier_a"] = labelled["tier_a"].astype(int)
    labelled["tier_b"] = labelled["tier_b"].astype(int)

    only_one_ok = has_a ^ has_b
    return {
        "pairs": pairs,
        "labelled": labelled,
        "agreement": agreement(labelled),
        "confusion": confusion(labelled),
        "disagreements": labelled[labelled["tier_a"] != labelled["tier_b"]],
        "status_mismatches": pairs[only_one_ok],
        "only_in_a": sorted(set(frame_a["response_id"]) - set(frame_b["response_id"])),
        "only_in_b": sorted(set(frame_b["response_id"]) - set(frame_a["response_id"])),
    }


def disagreement_frame(result: dict, label_a: str, label_b: str) -> pd.DataFrame:
    """The disagreements as a reviewable file: ids, both tiers, both rationales."""
    context = [c for c in CONTEXT_COLUMNS if c in result["disagreements"].columns]
    frame = result["disagreements"][["response_id", *context, "tier_a", "tier_b",
                                     "rationale_a", "rationale_b"]].copy()
    return frame.rename(columns={"tier_a": f"tier_{label_a}", "tier_b": f"tier_{label_b}",
                                 "rationale_a": f"rationale_{label_a}",
                                 "rationale_b": f"rationale_{label_b}"})


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", default="llm-eval/data/rq1/iaa/tiers.csv",
                        help="First tier CSV (default: llm-eval/data/rq1/iaa/tiers.csv).")
    parser.add_argument("--b", default="llm-eval/data/rq1/iaa/tiers_ex.csv",
                        help="Second tier CSV (default: llm-eval/data/rq1/iaa/tiers_ex.csv).")
    parser.add_argument("--labels", nargs=2, default=("a", "b"), metavar=("A", "B"),
                        help="Short names for the two files, used in the output "
                             "columns and filename (e.g. --labels base ex).")
    parser.add_argument("--out", default="",
                        help="Where to write the disagreements CSV. Defaults to a "
                             "named file beside the first input.")
    args = parser.parse_args()

    label_a, label_b = args.labels
    frame_a, frame_b = load_tiers(args.a), load_tiers(args.b)
    result = compare(frame_a, frame_b, label_a, label_b)

    print(f"{label_a}: {Path(args.a).name}  ({len(frame_a)} rows)")
    print(f"{label_b}: {Path(args.b).name}  ({len(frame_b)} rows)")

    for prompt_column, label in (("judge_prompt_sha256_" + label_a, label_a),
                                 ("judge_prompt_sha256_" + label_b, label_b)):
        if prompt_column in result["pairs"].columns:
            shas = result["pairs"][prompt_column].dropna().unique()
            print(f"  {label} judge prompt: {', '.join(s[:12] for s in shas)}")
    if len(result["pairs"]) and \
            result["pairs"].get(f"judge_prompt_sha256_{label_a}", pd.Series(dtype=str)).equals(
                result["pairs"].get(f"judge_prompt_sha256_{label_b}", pd.Series(dtype=str))):
        print("  [WARNING] Both files were judged under the same prompt hash — "
              "any difference here is judge nondeterminism, not the prompt.")

    if result["only_in_a"] or result["only_in_b"]:
        print(f"\n{len(result['only_in_a'])} row(s) only in {label_a}, "
              f"{len(result['only_in_b'])} only in {label_b} — compared on the "
              f"{len(result['pairs'])} they share.")

    stats = result["agreement"]
    if stats["n"] == 0:
        print("\n[FAIL] No row is labelled in both files — nothing to compare.")
        sys.exit(1)

    kappa = "undefined (one tier dominates)" if stats["kappa"] is None \
        else f"{stats['kappa']:.3f}"
    print(f"\nBoth labelled: {stats['n']} rows")
    print(f"Agreement:     {stats['agreed']}/{stats['n']} = "
          f"{stats['agreement_rate']:.1%}")
    print(f"Cohen's kappa: {kappa}")

    print(f"\nConfusion (rows = {label_a}, columns = {label_b}):")
    print(result["confusion"].to_string())

    if not result["status_mismatches"].empty:
        print(f"\n{len(result['status_mismatches'])} row(s) labelled by one file and "
              f"flagged by the other:")
        print(result["status_mismatches"][["response_id", "status_a", "status_b"]]
              .to_string(index=False))

    disagreements = disagreement_frame(result, label_a, label_b)
    if disagreements.empty:
        print(f"\n✓ No tier disagreements over the {stats['n']} shared labelled rows.")
        return

    resolved_a = resolve_tier_path(args.a)
    out_path = Path(args.out) if args.out else \
        resolved_a.parent / DISAGREEMENTS_NAME.format(a=label_a, b=label_b)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    disagreements.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n{len(disagreements)} disagreement(s) written: {out_path}")
    print(disagreements[["response_id", f"tier_{label_a}", f"tier_{label_b}"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
