"""Master pipeline runner.

Status: draft (IDP-186).
Rebuilds every result in the repo from committed data in the right order.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

# Resolve repository root: llm-eval/ (one level above pipeline/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

PAID: Set[str] = {"collect", "translate", "judge"}
ORDER: List[str] = ["collect", "translate", "judge", "qc", "analysis", "report"]

# Command definitions: (target, stage) -> list of [module, *fixed_args]
STEPS: Dict[Tuple[str, str], List[List[str]]] = {
    ("shared", "collect"): [
        ["pipeline.prompts"],
        ["pipeline.collect.preflight"],
        ["pipeline.collect.responses", "--provider", "all"],
        ["pipeline.collect.validate"],
    ],
    ("shared", "translate"): [
        ["pipeline.translate.translate"],
    ],
    ("1", "judge"): [
        ["pipeline.rq1.judge", "--config", "config/rq1_full.yaml"],
        ["pipeline.rq1.judge", "--config", "config/rq1_iaa.yaml"],
    ],
    # Fixed IAA sample for RQ2 and RQ3
    **{
        (rq, "judge"): [
            [f"pipeline.rq{rq}.judge"],
            [f"pipeline.rq{rq}.judge", "--sample", "300"],
        ]
        for rq in "23"
    },
    **{
        (rq, s): [[f"pipeline.rq{rq}.{s}"]]
        for rq in "123"
        for s in ("qc", "analysis", "report")
    },
    ("4", "analysis"): [["pipeline.rq4.analysis"]],
    ("4", "report"): [["pipeline.rq4.report"]],
}


def compute_sha256(file_path: Path) -> Optional[str]:
    """Calculate sha256 checksum of a file if it exists."""
    if not file_path.is_file():
        return None
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def get_git_commit() -> str:
    """Retrieve current git commit hash, or 'unknown' if git fails."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        return res.stdout.strip()
    except Exception:
        return "unknown"


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run pipeline stages in dependency order."
    )
    parser.add_argument(
        "--rq",
        nargs="+",
        choices=["1", "2", "3", "4"],
        default=["1", "2", "3", "4"],
        help="Only these RQs. --rq 4 alone checks that data/rq3/rq3_final.csv exists.",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=ORDER,
        default=None,
        help="Which stages, always run in pipeline order whatever order they are typed.",
    )
    parser.add_argument(
        "--from",
        dest="from_stage",
        choices=ORDER,
        help="Start at this stage and run everything after it.",
    )
    parser.add_argument(
        "--paid",
        action="store_true",
        help="Allows collect, translate and judge. Naming one of them without --paid is an error.",
    )
    parser.add_argument(
        "--sample",
        type=str,
        help="Passed through to every stage that runs.",
    )
    parser.add_argument(
        "--limit",
        type=str,
        help="Passed through to every stage that runs.",
    )
    parser.add_argument(
        "--outdir",
        type=Path,
        help="Each stage writes under DIR/rqN/ instead of results/rqN/.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the commands in order and exit.",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="On a failure, skip what depends on it but carry on with the other RQs.",
    )
    return parser.parse_args(argv)


def get_active_stages(
    stages: Optional[Sequence[str]], from_stage: Optional[str]
) -> List[str]:
    """Calculate the ordered list of active stages based on CLI arguments."""
    if from_stage:
        start_idx = ORDER.index(from_stage)
        return ORDER[start_idx:]
    if stages is not None:
        return [s for s in ORDER if s in stages]
    return ["qc", "analysis", "report"]


def plan(
    rqs: Sequence[str],
    active_stages: Sequence[str],
    paid: bool,
) -> List[Tuple[str, str, List[str]]]:
    """Determine the steps to run in pipeline order, placing RQ4 after RQ3."""
    requested_paid = [s for s in active_stages if s in PAID]
    if requested_paid and not paid:
        raise ValueError(
            f"Stage(s) {requested_paid} require paid model APIs. "
            "Pass --paid explicitly to allow them."
        )

    sorted_rqs = [r for r in ["1", "2", "3"] if r in rqs]
    if "4" in rqs:
        sorted_rqs.append("4")

    if list(rqs) == ["4"] and any(s in active_stages for s in ["analysis", "report"]):
        rq3_final = PROJECT_ROOT / "data" / "rq3" / "rq3_final.csv"
        if not rq3_final.exists():
            raise FileNotFoundError(
                f"RQ4 requires {rq3_final}, which was not found. "
                "Run RQ3 qc first."
            )

    steps: List[Tuple[str, str, List[str]]] = []

    for stage in active_stages:
        if stage in ("collect", "translate"):
            for cmd in STEPS.get(("shared", stage), []):
                steps.append(("shared", stage, cmd))
            continue

        for rq in sorted_rqs:
            for cmd in STEPS.get((rq, stage), []):
                steps.append((rq, stage, cmd))

    return steps


def _find_qc_dataset(base_dir: Path, rq_num: str) -> Optional[Path]:
    """Check possible QC dataset layouts under a base directory."""
    # Check direct first (where rq1.qc writes when given --outdir)
    candidate_direct = base_dir / f"rq{rq_num}" / f"rq{rq_num}_final.csv"
    if candidate_direct.exists():
        return candidate_direct
    # Check nested under qc/
    candidate_nested = base_dir / f"rq{rq_num}" / "qc" / f"rq{rq_num}_final.csv"
    if candidate_nested.exists():
        return candidate_nested
    return None


def passthrough(
    args: argparse.Namespace,
    rq: str,
    stage: str,
    module_args: Sequence[str],
    active_stages: Sequence[str],
) -> List[str]:
    """Append passthrough flags while preserving fixed module arguments."""
    extra: List[str] = []

    # Only pass --limit and --sample to data-ingestion stages
    if stage in ("collect", "judge", "qc", "analysis"):
        if args.limit:
            extra.extend(["--limit", str(args.limit)])
        if args.sample and "--sample" not in module_args:
            extra.extend(["--sample", str(args.sample)])

    # Forward explicit output directory and dataset overrides
    if args.outdir:
        base_out = Path(args.outdir).resolve()
        dest_dir = base_out if rq == "shared" else base_out / f"rq{rq}"
        extra.extend(["--outdir", str(dest_dir)])

        # Forward dynamic dataset locations only to stages that actually accept --input-dataset
        # RQ1 report and RQ2 report do NOT accept --input-dataset (they consume analysis tables)
        needs_dataset = (
            (rq in ("1", "2", "3") and stage == "analysis")
            or (rq in ("3", "4") and stage in ("analysis", "report"))
        )

        if needs_dataset:
            target_rq = "3" if rq == "4" else rq
            existing_in_out = _find_qc_dataset(base_out, target_rq)
            repo_baseline = PROJECT_ROOT / "data" / f"rq{target_rq}" / f"rq{target_rq}_final.csv"
            
            if existing_in_out:
                dataset_path = existing_in_out
            elif repo_baseline.exists():
                dataset_path = repo_baseline
            else:
                # Default candidate if neither exists yet
                dataset_path = base_out / f"rq{target_rq}" / f"rq{target_rq}_final.csv"
                
            extra.extend(["--input-dataset", str(dataset_path)])

        if rq == "1" and stage == "report":
            analysis_dir = dest_dir / "analysis" if (dest_dir / "analysis").exists() else dest_dir
            
            # Check where IAA actually lives:
            # If the user hasn't run the judge stage in the custom outdir, point to the committed repo IAA directory
            if (dest_dir / "iaa").exists():
                iaa_dir = dest_dir / "iaa"
            elif (PROJECT_ROOT / "results" / "rq1" / "iaa").exists():
                iaa_dir = PROJECT_ROOT / "results" / "rq1" / "iaa"
            else:
                iaa_dir = PROJECT_ROOT / "results" / "rq1"

            extra.extend([
                "--analysis-dir", str(analysis_dir),
                "--iaa-dir", str(iaa_dir),
            ])

    return extra


def step_providers(rq: str, stage: str, module_args: Sequence[str]) -> List[str]:
    """The providers a paid step calls, read from where the stage itself reads them."""
    if stage == "collect":
        from pipeline.collect import generation
        return list(generation.candidate_codes())
    if stage == "translate":
        from pipeline.translate import translate
        return [translate.TRANSLATOR]
    if stage == "judge":
        import yaml
        if "--config" in module_args:
            config = module_args[list(module_args).index("--config") + 1]
        else:
            config = f"config/rq{rq}.yaml"
        with (PROJECT_ROOT / config).open(encoding="utf-8") as f:
            return [yaml.safe_load(f)["judge"]["provider"]]
    return []


def check_api_keys(steps: Sequence[Tuple[str, str, List[str]]]) -> List[str]:
    """Preflight check: the API key variables unset for the paid stages that will run."""
    wanted: List[str] = []
    for rq, stage, module_args in steps:
        if stage in PAID:
            wanted.extend(step_providers(rq, stage, module_args))
    if not wanted:
        return []

    from pipeline import providers
    return providers.missing_keys(sorted(set(wanted)))


def write_manifest(manifest_data: Dict[str, Any], outdir: Optional[Path] = None) -> None:
    """Write results/run_manifest.json with execution details and file hashes."""
    target_dir = outdir if outdir else PROJECT_ROOT / "results"
    target_dir.mkdir(parents=True, exist_ok=True)
    manifest_file = target_dir / "run_manifest.json"

    with manifest_file.open("w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    active_stages = get_active_stages(args.stages, args.from_stage)

    try:
        steps = plan(args.rq, active_stages, args.paid)
    except (ValueError, FileNotFoundError) as err:
        print(f"Error: {err}", file=sys.stderr)
        return 1

    if not steps:
        print("No stages scheduled to run.")
        return 0

    if args.dry_run:
        for rq, stage, module_args in steps:
            full_cmd = [
                "python",
                "-m",
                *module_args,
                *passthrough(args, rq, stage, module_args, active_stages),
            ]
            print(" ".join(full_cmd))
        return 0

    missing = check_api_keys(steps)
    if missing:
        print(
            f"Error: missing API key(s): {', '.join(missing)}. "
            "Set them in the environment or the root .env.",
            file=sys.stderr,
        )
        return 1

    env = os.environ.copy()
    root_str = str(PROJECT_ROOT.resolve())
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{root_str}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else root_str
    )

    start_time = datetime.now(timezone.utc)
    records: List[Dict[str, Any]] = []

    # Track failed targets and stages to prevent cascading failures under --keep-going
    failed_rqs: Set[str] = set()
    failed_stages: Set[Tuple[str, str]] = set()
    exit_code = 0

    for rq, stage, module_args in steps:
        # 1. Skip if shared collection/translation failed
        if "shared" in failed_rqs:
            print(f"[{rq}] Skipping {stage} because shared stage failed.")
            continue

        # 2. Skip if earlier steps in this RQ failed
        if rq in failed_rqs:
            print(f"[{rq}] Skipping {stage} due to previous failure in RQ{rq}.")
            continue

        # 3. Skip RQ4 if RQ3 analysis failed
        if rq == "4" and ("3", "analysis") in failed_stages:
            print(f"[{rq}] Skipping {stage} because upstream RQ3 analysis failed.")
            continue

        flags = passthrough(args, rq, stage, module_args, active_stages)
        target_mod = module_args[0]
        extra_args = [*module_args[1:], *flags]

        cmd = [
            sys.executable,
            "-c",
            (
                "import sys, runpy; "
                f"sys.path.insert(0, {repr(root_str)}); "
                f"runpy.run_module({repr(target_mod)}, run_name='__main__', alter_sys=True)"
            ),
            *extra_args,
        ]

        tag = f"rq{rq}" if rq != "shared" else "shared"
        print(f"[{tag}] {stage} ...", flush=True)

        t0 = time.perf_counter()
        result = subprocess.run(cmd, cwd=root_str, env=env)
        elapsed = round(time.perf_counter() - t0, 2)

        cmd_display = f"python -m {' '.join(module_args)} {' '.join(flags)}".rstrip()
        records.append({
            "rq": rq,
            "stage": stage,
            "command": cmd_display,
            "exit_code": result.returncode,
            "duration_seconds": elapsed,
        })

        if result.returncode != 0:
            print(
                f"\n[FAIL] Step failed with exit code {result.returncode}:\n  {cmd_display}\n",
                file=sys.stderr,
            )
            exit_code = result.returncode
            failed_stages.add((rq, stage))

            if args.keep_going:
                if rq == "shared":
                    # Halts all downstream RQs if collection or translation fails
                    failed_rqs.update(["shared", "1", "2", "3", "4"])
                else:
                    failed_rqs.add(rq)
                    if rq == "3":
                        failed_rqs.add("4")
            else:
                break

    end_time = datetime.now(timezone.utc)

    print("\n" + "=" * 65)
    print(f"{'Step':<10} {'Stage':<12} {'Status':<10} {'Seconds':<12}")
    print("-" * 65)
    for rec in records:
        status_str = "SUCCESS" if rec["exit_code"] == 0 else f"FAIL({rec['exit_code']})"
        print(f"{rec['rq']:<10} {rec['stage']:<12} {status_str:<10} {rec['duration_seconds']:<12}")
    print("=" * 65 + "\n")

    manifest = {
        "git_commit": get_git_commit(),
        "started_at": start_time.isoformat(),
        "ended_at": end_time.isoformat(),
        "data_hashes": {
            f"rq{r}_final": compute_sha256(
                PROJECT_ROOT / "data" / f"rq{r}" / f"rq{r}_final.csv"
            )
            for r in "123"
        },
        "steps": records,
    }
    write_manifest(manifest, args.outdir)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())