"""
Shared configuration and command-line flags for the four RQ3 stages.

Every stage (judge, qc, analysis, report) accepts the same flags:

    --config PATH   run config (default config/rq3.yaml)
    --sample N      judge only: judge the N-response stratified sample
    --limit N       judge only: stop after N responses per input file
    --outdir PATH   write this stage's outputs under PATH instead of the
                    configured locations

Flags a stage has no use for are accepted and ignored, so the master pipeline
can pass one flag set to every stage.
"""

import argparse
from pathlib import Path

import yaml

from pipeline import common

DEFAULT_CONFIG = "config/rq3.yaml"


def resolve(path) -> Path:
    """A config or command-line path, relative paths taken from the repo root."""
    path = Path(path)
    return path if path.is_absolute() else common.PROJECT_ROOT / path


def load(path=DEFAULT_CONFIG) -> dict:
    """Reads the RQ3 run config."""
    with open(resolve(path), encoding="utf-8") as f:
        return yaml.safe_load(f)


def parser(description: str) -> argparse.ArgumentParser:
    """An argument parser carrying the shared stage flags."""
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=DEFAULT_CONFIG,
                   help=f"run config (default {DEFAULT_CONFIG})")
    p.add_argument("--sample", type=int, default=None,
                   help="judge the N-response stratified sample (judge only)")
    p.add_argument("--limit", type=int, default=None,
                   help="stop after N responses per input file (judge only)")
    p.add_argument("--outdir", default=None,
                   help="write outputs under this directory instead of the configured paths")
    return p


def display(path: Path) -> str:
    """A path relative to the repo root where possible, for log lines."""
    path = Path(path)
    return str(path.relative_to(common.PROJECT_ROOT)) if path.is_relative_to(common.PROJECT_ROOT) else str(path)
