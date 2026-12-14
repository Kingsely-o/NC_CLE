"""Synthetic Singapore input tables drawn from the corpus's aggregate statistics.

    python -m simulation.generate --out simulation/output/data

writes the three tables the state layer is built from, in the layout and
columns of the full Singapore data (docs/input_schema.md):

    state/frame_features.csv.gz
    state/event_substrate_signatures.csv
    onset_windows/onset_window_signatures.csv

The draws follow simulation/parameters.json, written by simulation.calibrate
from the 103-day corpus:

* events per network class (8,941 at scale 1), with each class's
  distribution of length, start time, share of frames in formation and
  missing observations;
* each event's sequence of morphological states, S0 to S5, from the class's
  formation and recovery transition matrices;
* each frame's six descriptors, occupancy A, Rmax, severity and segment
  count from a Gaussian copula fitted to that class and state, kept only
  where the adopted five-state model assigns the frame to that state;
* event-level network measurements and onset-window signatures, drawn
  conditionally on each synthetic event's peak extent, duration and
  dominance share (simulation.events).

No record of the study corpus is reused: every row is drawn anew.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pathlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from cle.states import active_mask, normalise

HERE = pathlib.Path(__file__).resolve().parent
PARAMETERS = HERE / "parameters.json"
DAY_FRAMES = 288  # five-minute frames per day, frame 0 at 00:00
MIN_SPAN = 7  # shortest event in the corpus, frames
MAX_REDRAWS = 50  # rejection rounds per class x state cell
DISCRETE = {"frag", "loops", "n_active_links"}
CLOCK_OFFSET = pd.Timedelta(minutes=2, seconds=52)  # first frame of a day
REQUIRED = {
    "days",
    "classes",
    "n_strata",
    "states",
    "frame_variables",
    "events",
    "dynamics",
    "frame_cells",
    "state_model",
    "event_measurements",
    "columns",
}


@dataclass(frozen=True)
class SimulationConfig:
    """Corpus size relative to the study, and the random seed."""

    scale: float = 1.0
    seed: int = 2026

    def __post_init__(self) -> None:
        if not 0 < self.scale <= 2:
            raise ValueError(f"scale must be in (0, 2], got {self.scale}")


def load_parameters(path: pathlib.Path = PARAMETERS) -> dict:
    parameters = json.loads(path.read_text())
    missing = REQUIRED - set(parameters)
    if missing:
        raise ValueError(f"{path} lacks {sorted(missing)}; rerun simulation.calibrate")
    return parameters


# ---------------------------------------------------------------- copulas


def from_quantiles(
    grid: list[float], u: np.ndarray, discrete: bool = False
) -> np.ndarray:
    """Inverse distribution function from stored quantiles."""
    grid = np.asarray(grid, dtype=float)
    levels = np.linspace(0, 1, len(grid))
    if discrete:
        return grid[np.clip(np.searchsorted(levels, u), 0, len(grid) - 1)]
    return np.interp(u, levels, grid)


def to_uniform(grid: list[float], values: np.ndarray) -> np.ndarray:
    """Distribution function from stored quantiles; ties take the mid level."""
    grid = np.asarray(grid, dtype=float)
    last = len(grid) - 1
    low = np.searchsorted(grid, values, side="left")
    high = np.searchsorted(grid, values, side="right")
    inside = np.interp(values, grid, np.linspace(0, 1, len(grid)))
    tied = (low + high - 1) / 2 / last
    return np.clip(np.where(high > low, tied, inside), 1e-4, 1 - 1e-4)


def nearest_correlation(matrix: np.ndarray) -> np.ndarray:
    """Positive-definite version of a stored correlation matrix."""
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    fixed = vectors @ np.diag(np.clip(values, 1e-6, None)) @ vectors.T
    scale = np.sqrt(np.diag(fixed))
    return fixed / np.outer(scale, scale)


def draw_cell(
    cell: dict, variables: list[str], n: int, rng: np.random.Generator
) -> pd.DataFrame:
    """n frames from one class x state Gaussian copula."""
    correlation = nearest_correlation(np.asarray(cell["correlation"]))
    z = rng.standard_normal((n, len(variables))) @ np.linalg.cholesky(correlation).T
    u = norm.cdf(z)
    return pd.DataFrame(
        {
            name: from_quantiles(
                cell["quantiles"][name], u[:, i], discrete=name in DISCRETE
            )
            for i, name in enumerate(variables)
        }
    )


def nearest_state(values: pd.DataFrame, model: dict) -> np.ndarray:
    """Index (1-5) of the adopted state centroid nearest to each frame."""
    features = normalise(values, model["bounds"])
    centroids = np.asarray(model["centroids"])
    distance = ((features[:, None, :] - centroids[None]) ** 2).sum(axis=2)
    return distance.argmin(axis=1) + 1


def draw_state_frames(
    cell: dict,
    variables: list[str],
    state: int,
    n: int,
    model: dict,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Copula draws kept only where the adopted model assigns `state`.

    A learned state is the set of frames nearest its centroid, so its
    descriptor distribution ends at the boundaries with its neighbours;
    rejection reproduces that truncation.
    """
    kept: list[pd.DataFrame] = []
    needed = n
    for _ in range(MAX_REDRAWS):
        draw = draw_cell(cell, variables, max(2 * needed, 64), rng)
        draw = draw[nearest_state(draw, model) == state]
        kept.append(draw.iloc[:needed])
        needed -= len(kept[-1])
        if needed == 0:
            return pd.concat(kept, ignore_index=True)
    raise RuntimeError(
        f"state S{state}: acceptance too low after "
        f"{MAX_REDRAWS} redraws ({needed} frames short)"
    )


# ------------------------------------------------------------ event paths


def state_path(
    dynamics: dict, n: int, formation_frames: int, rng: np.random.Generator
) -> np.ndarray:
    """State indices (0 = S0) of n consecutive recorded frames."""
    formation = np.cumsum(np.asarray(dynamics["formation"]), axis=1)
    recovery = np.cumsum(np.asarray(dynamics["recovery"]), axis=1)
    first = np.cumsum(dynamics["first_state"])
    states = np.empty(n, dtype=int)
    states[0] = int(np.searchsorted(first, rng.random() * first[-1]))
    for t in range(1, n):
        table = formation if t <= formation_frames else recovery
        row = table[states[t - 1]]
        states[t] = int(np.searchsorted(row, rng.random() * row[-1]))
    if rng.random() < dynamics["last_frame_S0"]:
        states[-1] = 0
    return states


def frame_offsets(n: int, shape: dict, rng: np.random.Generator) -> np.ndarray:
    """Frame offsets from the event start, with the class's missing frames."""
    runs = np.array([int(k) for k in shape["missing_run"]])
    weights = np.array(list(shape["missing_run"].values()), dtype=float)
    skip = np.zeros(n, dtype=int)
    missing = rng.random(n - 1) < shape["missing_step_rate"]
    skip[1:][missing] = rng.choice(runs, missing.sum(), p=weights / weights.sum())
    return np.cumsum(1 + skip) - 1


def event_skeleton(klass: str, parameters: dict,
                   rng: np.random.Generator) -> pd.DataFrame | None:
    """One event's frames and generating states, before measurements."""
    shape = parameters["events"][klass]
    stratum = int(rng.integers(parameters["n_strata"]))  # length quartile
    strata = shape["strata"][stratum]
    n = max(int(round(from_quantiles(strata["frames"], rng.random()))),
            MIN_SPAN)
    formation = int(round(n * from_quantiles(strata["formation_share"],
                                             rng.random())))
    states = state_path(parameters["dynamics"][klass][stratum], n,
                        formation, rng)
    offsets = frame_offsets(n, shape, rng)
    start = int(from_quantiles(strata["start_frame"], rng.random()))
    start = min(start, max(DAY_FRAMES - 1 - int(offsets[-1]), 0))
    keep = start + offsets < DAY_FRAMES
    if keep.sum() < MIN_SPAN or not (states[keep] > 0).any():
        return None
    day = parameters["days"][int(rng.integers(len(parameters["days"])))]
    return pd.DataFrame({
        "day": day, "frame_index": start + offsets[keep],
        "dominant_substrate_type": klass, "stratum": stratum,
        "generating_state": np.asarray(parameters["states"])[states[keep]]})


def skeletons(
    parameters: dict, config: SimulationConfig, rng: np.random.Generator
) -> pd.DataFrame:
    """All events, numbered per day as in the corpus (YYYY-MM-DD_00001)."""
    parts = []
    for klass in parameters["classes"]:
        target = int(round(parameters["events"][klass]["events"] * config.scale))
        drawn = 0
        while drawn < target:
            event = event_skeleton(klass, parameters, rng)
            if event is not None:
                parts.append(event.assign(draw=len(parts)))
                drawn += 1
    frames = pd.concat(parts, ignore_index=True)
    starts = frames.groupby("draw").agg(
        day=("day", "first"), start=("frame_index", "min")
    )
    starts = starts.sort_values(["day", "start"]).assign(
        number=lambda t: t.groupby("day").cumcount() + 1
    )
    names = starts["day"] + "_" + starts["number"].map("{:05d}".format)
    return (
        frames.assign(event_id=frames["draw"].map(names))
        .drop(columns="draw")
        .sort_values(["event_id", "frame_index"], ignore_index=True)
    )


# ------------------------------------------------------- frame measurements


def measure_frames(frames: pd.DataFrame, parameters: dict,
                   rng: np.random.Generator) -> pd.DataFrame:
    """Draw every frame's descriptors and auxiliaries by cell."""
    variables = parameters["frame_variables"]
    values = pd.DataFrame(0.0, index=frames.index, columns=variables)
    s0_counts = parameters["frame_cells"]["S0_n_active_links"]
    groups = frames.groupby(["dominant_substrate_type", "stratum",
                             "generating_state"]).groups
    for (klass, stratum, state), index in groups.items():
        if state == "S0":  # fewer than four segments: everything else zero
            values.loc[index, "n_active_links"] = rng.choice(
                [int(k) for k in s0_counts], len(index),
                p=np.asarray(list(s0_counts.values()))
                / sum(s0_counts.values()))
            continue
        cell = parameters["frame_cells"][f"{klass}|{stratum}|{state}"]
        cell = parameters["frame_cells"].get(cell.get("same_as"), cell)
        values.loc[index, variables] = draw_state_frames(
            cell, variables, int(state[1:]), len(index),
            parameters["state_model"], rng).to_numpy()
    values["n_active_links"] = values["n_active_links"].round().astype(int)
    return frames.join(values)


def event_clock(frames: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Timestamps, anchors and the per-event extent and duration columns."""
    grouped = frames.groupby("event_id")
    first = grouped["frame_index"].transform("min")
    last = grouped["frame_index"].transform("max")
    stamp = (
        pd.to_datetime(frames["day"])
        + CLOCK_OFFSET
        + pd.to_timedelta(frames["frame_index"] * minutes, unit="min")
    )
    inactive = ~active_mask(frames)
    return frames.assign(
        ts=stamp.dt.strftime("%Y-%m-%dT%H:%M:%S.000000+08:00"),
        is_anchor_zero=inactive
        & ((frames["frame_index"] == first) | (frames["frame_index"] == last)),
        duration_min=((last - first - 1) * minutes).astype(float),
        peak_cov_km=np.expm1(grouped["size"].transform("max")),
    )


def simulate_frames(
    parameters: dict, config: SimulationConfig, rng: np.random.Generator
) -> pd.DataFrame:
    frames = measure_frames(skeletons(parameters, config, rng), parameters, rng)
    return event_clock(frames, parameters["frame_minutes"])


# ----------------------------------------------------------------- output


def write_tables(tables: dict[str, pd.DataFrame], root: pathlib.Path) -> None:
    for relative, table in tables.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if relative.endswith(".gz"):
            with gzip.GzipFile(path, "wb", mtime=0) as raw:  # reproducible
                raw.write(table.to_csv(index=False, float_format="%.6g").encode())
        else:
            table.to_csv(path, index=False, float_format="%.6g")


def simulate(parameters: dict, config: SimulationConfig) -> dict:
    """The three input tables, keyed by their path in the data folder."""
    from simulation.events import event_tables  # avoids an import cycle

    rng = np.random.default_rng(config.seed)
    frames = simulate_frames(parameters, config, rng)
    signatures, onset = event_tables(frames, parameters, rng)
    scores = signatures.set_index("event_id")[
        [c for c in signatures.columns if c.startswith("substrate_score_")]
    ]
    features = frames.join(scores, on="event_id")
    return {
        "state/frame_features.csv.gz": features[
            parameters["columns"]["frame_features"]
        ],
        "state/event_substrate_signatures.csv": signatures,
        "onset_windows/onset_window_signatures.csv": onset,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=pathlib.Path, default=HERE / "output" / "data")
    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="corpus size relative to the study (default 1)",
    )
    parser.add_argument("--seed", type=int, default=2026)
    arguments = parser.parse_args()
    config = SimulationConfig(scale=arguments.scale, seed=arguments.seed)
    tables = simulate(load_parameters(), config)
    write_tables(tables, arguments.out)
    frames = tables["state/frame_features.csv.gz"]
    print(
        f"wrote {frames['event_id'].nunique():,} events and "
        f"{len(frames):,} frames to {arguments.out}"
    )


if __name__ == "__main__":
    main()
