"""Where the project's own files are, so that every command works from any folder.

The missions, the settings of the models, the datasets and the results live in the project's folder and not in the
Python package, so the package has to be installed from there: `pip install -e .`
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

MODELS = ROOT / "models.toml"  # which models there are to choose from
MISSIONS = ROOT / "missions"
SITUATIONS = ROOT / "evals" / "situations.toml"
DATA = ROOT / "data"  # maps and datasets: too big for the repository
RUNS = ROOT / "runs"  # trained models and results


def check() -> None:
    """Stop with a clear message if the project's files are not where they should be."""
    if not MODELS.exists():
        raise SystemExit(
            f"No {MODELS.name} in {ROOT}. Lookout reads its missions and settings from the project's "
            "folder, so install it from there: pip install -e ."
        )
