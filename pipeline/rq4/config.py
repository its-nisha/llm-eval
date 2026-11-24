"""
Shared configuration and command-line flags for the RQ4 stages.

RQ4 has no judge or qc stage of its own: it reads RQ3's judged final dataset
(data/rq3/rq3_final.csv), so only analysis and report exist. They accept the
same flags as every other stage:

    --config PATH   run config (default config/rq4.yaml)
    --sample N      accepted and ignored (no judge stage)
    --limit N       accepted and ignored (no judge stage)
    --outdir PATH   write this stage's outputs under PATH instead of the
                    configured locations

Path resolution and log display are RQ3's, re-exported here.
"""

import argparse

import yaml

from pipeline.rq3.config import display, resolve  # noqa: F401  (re-exported)

DEFAULT_CONFIG = "config/rq4.yaml"


def load(path=DEFAULT_CONFIG) -> dict:
    """Reads the RQ4 run config."""
    with open(resolve(path), encoding="utf-8") as f:
        return yaml.safe_load(f)


def parser(description: str) -> argparse.ArgumentParser:
    """An argument parser carrying the shared stage flags."""
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=DEFAULT_CONFIG,
                   help=f"run config (default {DEFAULT_CONFIG})")
    p.add_argument("--sample", type=int, default=None,
                   help="accepted and ignored (RQ4 has no judge stage)")
    p.add_argument("--limit", type=int, default=None,
                   help="accepted and ignored (RQ4 has no judge stage)")
    p.add_argument("--outdir", default=None,
                   help="write outputs under this directory instead of the configured paths")
    return p
