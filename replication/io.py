"""Locating and loading one corpus's frames.

A corpus is a folder of results named by the user; its input is a
per-frame table of already-extracted events (see docs/input_schema.md).
Nothing here knows anything about where the events came from.
"""

from __future__ import annotations

import pathlib

import pandas as pd

from cle import paths
from replication import config as C

REQUIRED = C.EVENT_KEYS + ["frame_idx", "ffp"] + C.FEATURES


def corpus_dir(corpus: str) -> pathlib.Path:
    """Where this corpus's results live."""
    return paths.OUT_DIR / "replication" / corpus


def load_frames(corpus: str, override: str | None = None) -> pd.DataFrame:
    """Load and validate one corpus's per-frame table.

    Rows must be ordered by event and then by frame, since the transition
    and dwell machinery reads consecutive rows; the table is sorted here so
    that an unordered input cannot silently produce wrong runs.
    """
    path = (pathlib.Path(override) if override
            else paths.INPUT_DIR / corpus / "frames.parquet")
    paths.require(path)
    frames = (pd.read_parquet(path) if path.suffix == ".parquet"
              else pd.read_csv(path))

    missing = [column for column in REQUIRED if column not in frames.columns]
    if missing:
        raise ValueError(
            f"{path} is missing required columns: {missing}\n"
            "See docs/input_schema.md for the expected table.")

    descriptors = frames[C.FEATURES].to_numpy(float)
    if descriptors.min() < 0.0 or descriptors.max() > 1.0:
        raise ValueError(
            f"{path}: the six descriptors must be on a common [0, 1] scale, "
            "fit within this corpus alone (cle.states.robust_bounds and "
            "cle.states.normalise do this). Found range "
            f"[{descriptors.min():.3f}, {descriptors.max():.3f}].")

    return frames.sort_values(C.EVENT_KEYS + ["frame_idx"]).reset_index(
        drop=True)
