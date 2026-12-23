"""Where things are in the repository. Works because `uv sync` installs the package in editable mode."""

from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
BENCHMARK = PACKAGE / "benchmark"
ROOT = PACKAGE.parents[1]
EXPERIMENT = ROOT / "experiment"   # train.py and program.md
