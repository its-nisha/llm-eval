"""Config loading and the command-line flags shared by every RQ2 stage.

Every stage takes --config, --sample, --limit and --outdir. Defaults come from
config/rq2.yaml; paths in it are relative to the repo root.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from pipeline import common

DEFAULT_CONFIG = Path("config/rq2.yaml")


def resolve(path) -> Path:
    """A config or CLI path, resolved against the repo root when relative."""
    path = Path(path)
    return path if path.is_absolute() else common.PROJECT_ROOT / path


def load(path=DEFAULT_CONFIG) -> dict:
    with resolve(path).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def path(cfg: dict, key: str) -> Path:
    """An entry of the config's `paths` block, resolved against the repo root."""
    return resolve(cfg["paths"][key])


def stage_parser(description: str, *, sample_help: str = None, limit_help: str = None,
                 outdir_help: str = None) -> argparse.ArgumentParser:
    """An ArgumentParser carrying the four flags every RQ2 stage accepts."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                        help=f"Run config (default: {DEFAULT_CONFIG}).")
    parser.add_argument("--sample", type=int, default=None,
                        help=sample_help or "Accepted for a uniform interface; no effect on this stage.")
    parser.add_argument("--limit", type=int, default=None,
                        help=limit_help or "Accepted for a uniform interface; no effect on this stage.")
    parser.add_argument("--outdir", type=Path, default=None,
                        help=outdir_help or "Output directory (default from the config).")
    return parser
