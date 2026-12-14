"""Aggregate statistics of the study corpus that drive the simulator.

    python -m simulation.calibrate --data-root /path/to/singapore-data

Reads the full Singapore inputs (state/ and onset_windows/, see
singapore/README.md) and writes simulation/parameters.json. Only aggregate
quantities are written: counts, quantiles, transition probabilities and
correlation matrices. No event, frame, coordinate or timestamp of the study
corpus is copied. The shipped parameters.json was produced this way from the
103-day corpus; reviewers do not need the full data to use it.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata

from cle.descriptors import DESCRIPTORS
from cle.phases import GROWTH_PHASES
from cle.states import active_mask, normalise, robust_bounds
from simulation.events import CONDITIONING, event_summaries

HERE = pathlib.Path(__file__).resolve().parent
OUTPUT = HERE / "parameters.json"
CLASSES = ["linear_corridor", "radial", "mixed_chaotic", "grid_like", "organic"]
STATES = ["S0", "S1", "S2", "S3", "S4", "S5"]
FRAME_VARIABLES = DESCRIPTORS + ["A", "Rmax", "severity", "n_active_links"]
LEVELS = np.linspace(0, 1, 201)  # quantile levels stored per variable
EVENT_LEVELS = np.linspace(0, 1, 101)
FRAME_FEATURE_COLUMNS = [  # docs/input_schema.md, in the corpus order
    "event_id", "day", "frame_index", "ts", "is_anchor_zero",
    "n_active_links", "peak_cov_km", "duration_min",
    "dominant_substrate_type", *DESCRIPTORS, "A", "Rmax", "severity",
    *[f"substrate_score_{c}" for c in ("grid_like", "linear_corridor",
      "radial", "tributary", "organic", "mixed_chaotic")]]
MIN_CELL_FRAMES = 200  # smaller cells pool strata, then classes
N_STRATA = 4  # event-length quartiles within each class
# event columns the simulator derives from its own frames or labels
FROM_FRAMES = {
    "day",
    "start_ts",
    "end_ts",
    "peak_ts",
    "n_snaps",
    "peak_cov_km",
    "dominant_substrate_type",
    "type6",
    "low_support_type",
    "alpha_raw",
}


def quantiles(values: np.ndarray, levels: np.ndarray = LEVELS) -> list[float]:
    return [round(float(v), 6) for v in np.quantile(values, levels)]


def normal_scores(table: pd.DataFrame) -> np.ndarray:
    """Gaussian-copula correlation of the variables' normal scores."""
    scores = np.column_stack(
        [
            norm.ppf(rankdata(table[c], method="average") / (len(table) + 1))
            for c in table.columns
        ]
    )
    with np.errstate(invalid="ignore", divide="ignore"):  # constant columns
        correlation = np.corrcoef(scores, rowvar=False)
    return np.nan_to_num(correlation, nan=0.0)


def copula(cell: pd.DataFrame) -> dict:
    """Marginal quantiles and normal-score correlation of one cell."""
    table = cell[FRAME_VARIABLES].astype(float)
    constant = [c for c in table.columns if table[c].nunique() == 1]
    correlation = normal_scores(table)
    for column in constant:  # no dependence to model
        i = FRAME_VARIABLES.index(column)
        correlation[i, :] = correlation[:, i] = 0.0
        correlation[i, i] = 1.0
    return {
        "n_frames": int(len(cell)),
        "quantiles": {c: quantiles(table[c].to_numpy()) for c in table},
        "correlation": np.round(correlation, 6).tolist(),
    }


def with_strata(frames: pd.DataFrame) -> pd.DataFrame:
    """Length stratum of each event: quartile of its recorded frames, by class.

    Events of one class differ in more than length (long events visit more
    states and are less often dominated by one cluster), so dynamics and
    frame distributions are calibrated per class and length stratum.
    """
    counts = frames.groupby("event_id").agg(
        n=("frame_index", "size"), klass=("dominant_substrate_type", "first"))
    rank = counts.groupby("klass")["n"].rank(method="first", pct=True)
    stratum = np.minimum((rank * N_STRATA).apply(np.ceil).astype(int) - 1,
                         N_STRATA - 1)
    return frames.assign(stratum=frames["event_id"].map(stratum))


def frame_cells(frames: pd.DataFrame) -> dict:
    """Copula per class x length stratum x congested state.

    A cell with fewer than MIN_CELL_FRAMES frames refers to the pooled
    strata of its class ("<class>|*|<state>"), or failing that to all
    classes ("*|*|<state>"). S0 frames carry no shape and are all zero.
    """
    cells = {}
    for state in STATES[1:]:
        pooled = frames[frames["state"] == state]
        cells[f"*|*|{state}"] = copula(pooled)
        for klass in CLASSES:
            by_class = pooled[pooled["dominant_substrate_type"] == klass]
            fallback = f"*|*|{state}"
            if len(by_class) >= MIN_CELL_FRAMES:
                fallback = f"{klass}|*|{state}"
                cells[fallback] = copula(by_class)
            for stratum in range(N_STRATA):
                cell = by_class[by_class["stratum"] == stratum]
                cells[f"{klass}|{stratum}|{state}"] = (
                    copula(cell) if len(cell) >= MIN_CELL_FRAMES
                    else {"same_as": fallback})
    inactive = frames[frames["state"] == "S0"]["n_active_links"]
    counts = inactive.value_counts(normalize=True).sort_index()
    cells["S0_n_active_links"] = {str(int(k)): round(float(v), 6)
                                  for k, v in counts.items()}
    return cells


def adjacent(frames: pd.DataFrame) -> pd.DataFrame:
    ordered = frames.sort_values(["event_id", "frame_index"])
    grouped = ordered.groupby("event_id")
    return ordered.assign(next_state=grouped["state"].shift(-1),
                          step=grouped["frame_index"].diff(-1).mul(-1))


def phase_matrices(block: pd.DataFrame) -> dict:
    """Row-normalised formation and recovery matrices of strict steps."""
    index = {s: i for i, s in enumerate(STATES)}
    growth = block["phase"].isin(GROWTH_PHASES).to_numpy()
    matrices = {}
    for name, mask in (("formation", growth), ("recovery", ~growth)):
        counts = np.zeros((len(STATES), len(STATES)))
        np.add.at(counts, (block["state"].map(index).to_numpy()[mask],
                           block["next_state"].map(index).to_numpy()[mask]), 1)
        empty = counts.sum(axis=1) == 0
        counts[empty, 0] = 1  # rows never visited in this stratum end at S0
        matrices[name] = np.round(counts / counts.sum(axis=1, keepdims=True),
                                  6).tolist()
    return matrices


def dynamics(frames: pd.DataFrame) -> dict:
    """Transition matrices and sequence ends by class and length stratum."""
    steps = adjacent(frames)
    strict = steps[steps["step"] == 1].dropna(subset=["next_state"])
    out = {}
    for klass in CLASSES:
        out[klass] = []
        for stratum in range(N_STRATA):
            keep = ((steps["dominant_substrate_type"] == klass)
                    & (steps["stratum"] == stratum))
            events = steps[keep].groupby("event_id")
            block = strict[(strict["dominant_substrate_type"] == klass)
                           & (strict["stratum"] == stratum)]
            out[klass].append({
                **phase_matrices(block),
                "first_state": events.first()["state"]
                .value_counts(normalize=True).reindex(STATES, fill_value=0)
                .round(6).tolist(),
                "last_frame_S0": round(float(
                    (events.last()["state"] == "S0").mean()), 6),
            })
    return out


def missing_frames(part: pd.DataFrame) -> dict:
    gaps = part["step"].dropna()
    runs = (gaps[gaps > 1] - 1).value_counts(normalize=True).sort_index()
    return {"missing_step_rate": round(float((gaps > 1).mean()), 6),
            "missing_run": {str(int(k)): round(float(v), 6)
                            for k, v in runs.items()}}


def event_shapes(frames: pd.DataFrame) -> dict:
    """Recorded frames, start, formation share and gaps by class x stratum."""
    steps = adjacent(frames)
    out = {}
    for klass in CLASSES:
        part = steps[steps["dominant_substrate_type"] == klass]
        strata = []
        for stratum in range(N_STRATA):
            grouped = part[part["stratum"] == stratum].groupby("event_id")
            formation = grouped["phase"].agg(
                lambda s: float(s.isin(GROWTH_PHASES).mean()))
            strata.append({
                "events": int(grouped.ngroups),
                "frames": quantiles(grouped.size().to_numpy(), EVENT_LEVELS),
                "start_frame": quantiles(
                    grouped["frame_index"].min().to_numpy(), EVENT_LEVELS),
                "formation_share": quantiles(formation.to_numpy(),
                                             EVENT_LEVELS),
            })
        out[klass] = {"events": int(part["event_id"].nunique()),
                      "strata": strata, **missing_frames(part)}
    return out


def event_measurements(
    signatures: pd.DataFrame, onset: pd.DataFrame, frames: pd.DataFrame
) -> dict:
    """Per-class copula of network and onset-window measurements.

    The first variables are event summaries that the simulator computes
    from each synthetic event's own frames; the measurements are drawn
    conditionally on them, so within-class associations between network
    measurements and congestion dynamics are kept.
    """
    table = (
        signatures.set_index("event_id")
        .join(onset.set_index("event_id").drop(columns="day"))
        .drop(columns=["duration_min"])
        .join(event_summaries(frames))
    )
    measured = [
        c
        for c in table.columns
        if c not in FROM_FRAMES and c not in CONDITIONING and table[c].dtype != object
    ]
    variables = CONDITIONING + measured
    integer = [c for c in measured if np.allclose(table[c].dropna() % 1, 0)]
    by_class = {}
    for klass in CLASSES:
        part = table[table["dominant_substrate_type"] == klass][variables]
        filled = part.fillna(part.median())
        by_class[klass] = {
            "events": int(len(part)),
            "quantiles": {
                c: quantiles(part[c].dropna().to_numpy(), EVENT_LEVELS)
                for c in variables
            },
            "missing": {
                c: round(float(v), 6) for c, v in part.isna().mean().items() if v > 0
            },
            "correlation": np.round(normal_scores(filled), 6).tolist(),
            "type6": table.loc[table["dominant_substrate_type"] == klass, "type6"]
            .value_counts(normalize=True)
            .round(6)
            .to_dict(),
        }
    return {
        "variables": variables,
        "conditioning": CONDITIONING,
        "integer": integer,
        "by_class": by_class,
    }


def state_model(frames: pd.DataFrame) -> dict:
    """The adopted K = 5 model: normalisation bounds and state centroids.

    Methods assign an active frame to its nearest centroid in the
    normalised descriptor space; applying these centroids to the study
    frames reproduces the stored states for 99.3% of active frames.
    """
    active = frames[active_mask(frames)].reset_index(drop=True)
    bounds = robust_bounds(active)
    features = normalise(active, bounds)
    centroids = [
        features[(active["state"] == s).to_numpy()].mean(axis=0) for s in STATES[1:]
    ]
    return {
        "bounds": {k: [round(v, 6) for v in pair] for k, pair in bounds.items()},
        "centroids": np.round(np.vstack(centroids), 6).tolist(),
        "auxiliary_bounds": {
            name: quantiles(active[name].to_numpy(), np.array([0.05, 0.95]))
            for name in ("A", "severity")
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-root", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, default=OUTPUT)
    arguments = parser.parse_args()
    frames = pd.read_csv(arguments.data_root / "state" / "frame_state_table.csv.gz")
    frames = with_strata(frames[frames["dominant_substrate_type"].isin(CLASSES)])
    signatures = pd.read_csv(
        arguments.data_root / "state" / "event_substrate_signatures.csv"
    )
    onset = pd.read_csv(
        arguments.data_root / "onset_windows" / "onset_window_signatures.csv"
    )
    parameters = {
        "source": "Singapore 103-day corpus, 2026-04-20 to 2026-07-31; "
        "aggregate statistics only",
        "frame_minutes": 5,
        "days": sorted(frames["day"].unique().tolist()),
        "classes": CLASSES,
        "n_strata": N_STRATA,
        "states": STATES,
        "frame_variables": FRAME_VARIABLES,
        "events": event_shapes(frames),
        "dynamics": dynamics(frames),
        "frame_cells": frame_cells(frames),
        "state_model": state_model(frames),
        "event_measurements": event_measurements(signatures, onset, frames),
        "columns": {
            "frame_features": FRAME_FEATURE_COLUMNS,
            "event_substrate_signatures": signatures.columns.tolist(),
            "onset_window_signatures": onset.columns.tolist(),
        },
    }
    arguments.out.write_text(json.dumps(parameters) + "\n")
    print(f"wrote {arguments.out}")


if __name__ == "__main__":
    main()
