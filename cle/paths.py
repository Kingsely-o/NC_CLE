"""Filesystem locations, resolved from environment variables.

Nothing here points at a specific machine or dataset. Every path defaults to
a folder inside this repository and can be redirected with an environment
variable, so the analysis runs anywhere the input tables are available.

    CLE_STATE    the state layer: the per-frame table, the per-event
                 substrate signatures, the state catalogue and the
                 transition table (see docs/input_schema.md)
    CLE_INPUT    the extracted-CLE inputs the state layer is built from
    CLE_OUT      where analysis results are written
    CLE_FIGURES  where figures are written

Analysis scripts import the resolved paths from this module; they never
build absolute paths of their own.
"""

from __future__ import annotations

import os
import pathlib

REPO = pathlib.Path(__file__).resolve().parents[1]


def _dir(variable: str, default: pathlib.Path) -> pathlib.Path:
    """Resolve one location, environment variable first."""
    value = os.environ.get(variable)
    return pathlib.Path(value).expanduser().resolve() if value else default


INPUT_DIR = _dir("CLE_INPUT", REPO / "data" / "input")
STATE_DIR = _dir("CLE_STATE", REPO / "data" / "state_layer")
OUT_DIR = _dir("CLE_OUT", REPO / "outputs")
FIG_DIR = _dir("CLE_FIGURES", REPO / "figures_out")

# Result folders, one per analysis family, all under OUT_DIR.
DYNAMICS_DIR = OUT_DIR / "dynamics"
WINDOW_DIR = OUT_DIR / "onset_windows"
MODEL_ORDER_DIR = OUT_DIR / "model_order"
DOWNSTREAM_DIR = OUT_DIR / "downstream"

# Canonical input file names inside STATE_DIR.
FRAME_TABLE = "frame_state_table.csv.gz"
FRAME_FEATURES = "frame_features.csv.gz"
SIGNATURES = "event_substrate_signatures.csv"
STATE_CATALOG = "state_catalog.csv"
TRANSITIONS = "transition_probabilities.csv"
K_SELECTION = "k_selection.csv"


def require(path: pathlib.Path) -> pathlib.Path:
    """Fail early, and legibly, when an input table is missing."""
    if not path.exists():
        raise FileNotFoundError(
            f"missing input: {path}\n"
            "Set CLE_STATE (or CLE_INPUT) to the folder holding the tables "
            "described in docs/input_schema.md.")
    return path


def state_file(name: str) -> pathlib.Path:
    return require(STATE_DIR / name)


def ensure(path: pathlib.Path) -> pathlib.Path:
    """Create an output folder on demand."""
    path.mkdir(parents=True, exist_ok=True)
    return path
