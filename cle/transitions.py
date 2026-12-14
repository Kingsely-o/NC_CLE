"""Transitions between states, and the formation-recovery asymmetry.

Two step conventions appear in the analysis and must not be mixed:

    bridged   consecutive recorded frames of an event, allowing a step to
              bridge up to two missing observations
    adjacent  strictly adjacent frames only, one sampling step apart

Every figure and table that reports a transition statistic uses the strict
convention; the bridged convention is used only where a recorded-observation
count is wanted. Both include the uncongested state S0, so that onsets and
exits are counted.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from cle.phases import GROWTH_PHASES

TYPE_ORDER = ["grid_like", "linear_corridor", "radial", "tributary",
              "organic", "mixed_chaotic"]
MIN_ROW_TRANSITIONS = 50   # row support required in BOTH phases


def state_order(k: int) -> list[str]:
    """S0 (uncongested) followed by the K learned states."""
    return [f"S{i}" for i in range(k + 1)]


def adjacent_steps(frames: pd.DataFrame) -> pd.DataFrame:
    """One row per strictly adjacent frame pair, with source-frame phase."""
    ordered = frames.sort_values(["event_id", "frame_index"]).copy()
    ordered["next_state"] = ordered.groupby("event_id")["state"].shift(-1)
    ordered["step"] = ordered.groupby("event_id")["frame_index"].diff(-1)
    ordered = ordered[ordered["step"] == -1]
    ordered = ordered.dropna(subset=["next_state"])
    ordered["is_growth"] = ordered["phase"].isin(GROWTH_PHASES)
    return ordered


def count_matrix(source: np.ndarray, destination: np.ndarray,
                 mask: np.ndarray, n_states: int) -> np.ndarray:
    """Transition counts over the selected steps."""
    counts = np.zeros((n_states, n_states))
    np.add.at(counts, (source[mask], destination[mask]), 1)
    return counts


def row_normalise(counts: np.ndarray) -> np.ndarray:
    totals = counts.sum(axis=1, keepdims=True)
    return np.divide(counts, totals, out=np.zeros_like(counts),
                     where=totals > 0)


def supported_rows(growth: np.ndarray, recovery: np.ndarray,
                   minimum: int = MIN_ROW_TRANSITIONS) -> list[int]:
    """States with enough outgoing transitions in both phases to compare."""
    return [i for i in range(len(growth))
            if growth[i].sum() >= minimum and recovery[i].sum() >= minimum]


def row_average_tv(growth: np.ndarray, recovery: np.ndarray,
                   rows: list[int]) -> float:
    """I_asym: row-averaged total variation between the phase matrices.

    Zero means recovery re-uses the growth transition structure exactly, so
    the event dissolves the way it formed. The index has a positive floor
    that falls as more transitions are observed, so values are comparable
    across groups only against a matched null (see the analysis scripts).
    """
    distances = []
    for row in rows:
        g_total, r_total = growth[row].sum(), recovery[row].sum()
        if g_total == 0 or r_total == 0:
            continue
        distances.append(0.5 * np.abs(growth[row] / g_total
                                      - recovery[row] / r_total).sum())
    return float(np.mean(distances)) if distances else float("nan")


def transition_probabilities(frames: pd.DataFrame,
                             states: list[str]) -> pd.DataFrame:
    """Long-format transition table, overall and by substrate class.

    Groups are `overall`, one `type:<class>` per substrate class, and one
    `score_high:<class>` per class holding the events in the top third of
    that class's continuous score. Phases are the assigned life-cycle
    phases plus `all`.
    """
    index = {s: i for i, s in enumerate(states)}
    counts: dict[tuple[str, str], np.ndarray] = defaultdict(
        lambda: np.zeros((len(states), len(states)), dtype=float))
    thresholds = {t: frames[f"substrate_score_{t}"].quantile(0.67)
                  for t in TYPE_ORDER}

    grouped = frames.sort_values(["event_id", "frame_index"]).groupby(
        "event_id", sort=False)
    for _, part in grouped:
        sequence = part["state"].to_numpy(str)
        phases = part["phase"].to_numpy(str)
        dominant = str(part["dominant_substrate_type"].iloc[0])
        high = [t for t in TYPE_ORDER
                if float(part[f"substrate_score_{t}"].iloc[0]) >= thresholds[t]]
        for i in range(len(part) - 1):
            source, destination = sequence[i], sequence[i + 1]
            if source not in index or destination not in index:
                continue
            targets = ["overall", f"type:{dominant}",
                       *[f"score_high:{t}" for t in high]]
            for group in targets:
                counts[(group, phases[i])][index[source], index[destination]] += 1
                counts[(group, "all")][index[source], index[destination]] += 1

    rows = []
    for (group, phase), matrix in counts.items():
        probability = row_normalise(matrix)
        for i, source in enumerate(states):
            for j, destination in enumerate(states):
                rows.append({"group": group, "phase": phase,
                             "from_state": source, "to_state": destination,
                             "count": int(matrix[i, j]),
                             "probability": float(probability[i, j])})
    return pd.DataFrame(rows)


def transition_matrix(table: pd.DataFrame, group: str, phase: str,
                      states: list[str],
                      value: str = "probability") -> np.ndarray:
    """One matrix back out of the long-format table."""
    matrix = np.zeros((len(states), len(states)), dtype=float)
    index = {s: i for i, s in enumerate(states)}
    part = table[(table["group"] == group) & (table["phase"] == phase)]
    for row in part.itertuples(index=False):
        matrix[index[row.from_state], index[row.to_state]] = float(
            getattr(row, value))
    return matrix
