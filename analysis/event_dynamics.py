"""Event table and transition counting for the Singapore descriptive comparisons.

build_events() gives one row per event with the two event-level outcomes of the
Results section: dominance share (share of an event's active frames whose
largest congested component holds at least 80% of the congested length) and
the number of distinct congested states visited. The transition helpers count
strictly adjacent frame steps in 6 x 6 matrices including S0; a step takes the
phase of its source frame (onset, growth and peak_plateau form the formation
phase). They are shared by Table 2 (figures/table_irreversibility.py) and the
summaries in analysis/current_manuscript.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cle import paths
from cle.config import CELL_SIZE

DOMINANCE_THRESHOLD = 0.80
MIN_ROW_TRANSITIONS = 50
SEED = 42

CLASS_ORDER = ["linear_corridor", "radial", "mixed_chaotic", "grid_like", "organic"]
CLASS_LABEL = {
    "linear_corridor": "corridor",
    "radial": "radial",
    "mixed_chaotic": "mixed",
    "grid_like": "gridded",
    "organic": "organic",
}
STATES = ["S0", "S1", "S2", "S3", "S4", "S5"]
GROWTH_PHASES = {"onset", "growth", "peak_plateau"}


def build_events() -> pd.DataFrame:
    """One row per event with meshedness, class, outcomes and 2 km cell."""
    frames = pd.read_csv(
        paths.STATE_DIR / "frame_state_table.csv.gz",
        usecols=["event_id", "state", "A", "Rmax"],
    )
    events = pd.read_csv(
        paths.STATE_DIR / "event_substrate_signatures.csv",
        usecols=[
            "event_id",
            "alpha",
            "peak_cov_km",
            "peak_ts",
            "day",
            "centroid_x",
            "centroid_y",
            "dominant_substrate_type",
        ],
    ).set_index("event_id")
    by_event = frames[frames["A"] > 0].groupby("event_id")
    events["repertoire"] = by_event["state"].nunique().reindex(events.index)
    events["dominance_share"] = (
        by_event["Rmax"]
        .apply(lambda s: (s >= DOMINANCE_THRESHOLD).mean())
        .reindex(events.index)
    )
    events["cell"] = (
        (events["centroid_x"] // CELL_SIZE).astype(int).astype(str)
        + "_"
        + (events["centroid_y"] // CELL_SIZE).astype(int).astype(str)
    )
    events["klass"] = events["dominant_substrate_type"].map(CLASS_LABEL)
    return events.dropna(subset=["repertoire", "dominance_share", "alpha"])


def transition_matrix(src: np.ndarray, dst: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """6 x 6 transition counts over the selected steps."""
    counts = np.zeros((len(STATES), len(STATES)))
    np.add.at(counts, (src[mask], dst[mask]), 1)
    return counts


def row_average_tv(growth: np.ndarray, recovery: np.ndarray, rows: list[int]) -> float:
    """Mean total-variation distance between formation and recovery rows."""
    distances = []
    for r in rows:
        g, c = growth[r].sum(), recovery[r].sum()
        if g == 0 or c == 0:
            continue
        distances.append(0.5 * np.abs(growth[r] / g - recovery[r] / c).sum())
    return float(np.mean(distances)) if distances else float("nan")


def iasym_from_tensor(summed: np.ndarray, rows: list[int]) -> float:
    return row_average_tv(summed[0], summed[1], rows)


def common_rows(steps: pd.DataFrame, classes: list[str]) -> list[int]:
    """Rows with >= MIN_ROW_TRANSITIONS in both phases for every class."""
    supported = []
    for klass in classes:
        block = steps[steps["klass"] == klass]
        src, dst = block["si"].to_numpy(), block["di"].to_numpy()
        growth = transition_matrix(src, dst, block["is_growth"].to_numpy())
        recovery = transition_matrix(src, dst, ~block["is_growth"].to_numpy())
        supported.append(
            {
                i
                for i in range(len(STATES))
                if growth[i].sum() >= MIN_ROW_TRANSITIONS
                and recovery[i].sum() >= MIN_ROW_TRANSITIONS
            }
        )
    return sorted(set.intersection(*supported))


def day_tensors(steps: pd.DataFrame) -> dict[str, np.ndarray]:
    """day -> (2, 6, 6) formation/recovery count tensor."""
    out = {}
    for day, block in steps.groupby("day"):
        tensor = np.zeros((2, len(STATES), len(STATES)))
        phase = np.where(block["is_growth"].to_numpy(), 0, 1)
        np.add.at(tensor, (phase, block["si"].to_numpy(), block["di"].to_numpy()), 1.0)
        out[day] = tensor
    return out
