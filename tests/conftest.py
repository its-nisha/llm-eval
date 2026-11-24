"""Puts the repo root on sys.path so tests import the pipeline package the same
way the stage scripts do (`python -m pipeline.rq1.judge`), and pins
matplotlib to a headless backend.

The backend has to be set before pyplot is imported anywhere. Without it the
figure smoke tests open real Tk windows, and a run with enough of them fails
in whichever test happens to exhaust the window handles — a flaky failure that
has nothing to do with the figure under test.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
