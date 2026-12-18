"""Path configuration for metal-SingleCell.

All filesystem paths resolve through here, honoring the ``DATA_ROOT`` environment
variable so the same code runs on any machine. Never hardcode paths in the
library or notebooks — import from this module instead.

Layout (relative to the repo root, or to ``DATA_ROOT`` if set; installed from PyPI rather
than a source checkout, the repo root is the working directory at import)::

    data/raw/         immutable inputs (downloaded datasets)
    data/processed/   derived shared objects (h5ads) — regenerable, gitignored
    data/external/    references / panels
    results/          reportable artifacts (csv/png/pdf), grouped by analysis
"""

from __future__ import annotations

import os
from pathlib import Path

def _find_repo_root(config_file: Path, cwd: Path | None = None) -> Path:
    """The source checkout holding ``src/metalsinglecell/config.py``, else the working directory.

    Installed from PyPI, two levels up is ``lib/pythonX.Y`` inside the environment, so data/
    and results/ fall back to the working directory instead (as scanpy's ``./data`` does).
    """
    root = config_file.resolve().parents[2]
    if (root / "pyproject.toml").is_file():
        return root
    return cwd if cwd is not None else Path.cwd()


REPO_ROOT = _find_repo_root(Path(__file__))

# DATA_ROOT lets you point data/ at an external mount; defaults to the repo.
DATA_ROOT = Path(os.environ.get("DATA_ROOT", REPO_ROOT)).resolve()

DATA_DIR = DATA_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
EXTERNAL_DIR = DATA_DIR / "external"

RESULTS_DIR = REPO_ROOT / "results"


def results_dir(analysis: str, create: bool = True) -> Path:
    """Return ``results/<analysis>/``, creating it by default."""
    p = RESULTS_DIR / analysis
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p


def ensure_data_dirs() -> None:
    """Create the data/ subtree if missing (raw stays immutable once populated)."""
    for d in (RAW_DIR, PROCESSED_DIR, EXTERNAL_DIR):
        d.mkdir(parents=True, exist_ok=True)
