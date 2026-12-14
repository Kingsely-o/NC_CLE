"""Simulated events in the frame-table schema of docs/input_schema.md.

Every event has an occupancy curve that rises to a peak and falls back,
with a few uncongested frames before and after. Each congested frame sits
in one of four planted shape states; its six descriptors are the state's
centroid plus Gaussian noise. Two network classes differ only in their
dynamics:

    linear_corridor  formation and recovery follow different transition
                     matrices, so the planted phase dependence is large
    grid_like        both phases follow the same matrix; its phase dependence
                     comes only from leaving S0 during formation and
                     returning to S0 during recovery, which the index counts

The analysis never sees the planted columns (`planted_state`,
`planted_growth`); they are kept for scoring the recovery.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cle.descriptors import DESCRIPTORS, MIN_SEGMENTS

CLASSES = ("linear_corridor", "grid_like")

# Planted centroids in raw descriptor units, ordered by size so that the
# analysis's size ordering (S1 smallest) numbers them P1..P4.
CENTROIDS = np.array(
    [
        # size  frag  solidity elong branchy loops
        [0.35, 0.05, 0.25, 2.20, 0.40, 0.05],  # P1 short corridor
        [0.60, 0.20, 0.60, 0.80, 2.80, 1.00],  # P2 branched cluster
        [1.10, 0.40, 0.20, 2.70, 0.80, 0.30],  # P3 long corridor
        [1.70, 1.70, 0.70, 0.70, 1.60, 2.00],  # P4 extensive fragmented
    ]
)
DESCRIPTOR_RANGE = np.array([2.0, 2.0, 1.0, 3.0, 4.0, 2.5])
LOWER_LIMIT = np.zeros(len(DESCRIPTORS))
SOLIDITY_COLUMN = DESCRIPTORS.index("solidity")

# Rows: from P1..P4, columns: to P1..P4.
CORRIDOR_FORMATION = np.array(
    [
        [0.70, 0.02, 0.25, 0.03],
        [0.05, 0.70, 0.20, 0.05],
        [0.02, 0.03, 0.70, 0.25],
        [0.02, 0.03, 0.05, 0.90],
    ]
)
CORRIDOR_RECOVERY = np.array(
    [
        [0.90, 0.05, 0.03, 0.02],
        [0.25, 0.70, 0.03, 0.02],
        [0.10, 0.15, 0.70, 0.05],
        [0.03, 0.25, 0.02, 0.70],
    ]
)
GRID_BOTH_PHASES = np.array(
    [
        [0.70, 0.10, 0.10, 0.10],
        [0.10, 0.70, 0.10, 0.10],
        [0.10, 0.10, 0.70, 0.10],
        [0.10, 0.10, 0.10, 0.70],
    ]
)
DYNAMICS = {
    "linear_corridor": (CORRIDOR_FORMATION, CORRIDOR_RECOVERY),
    "grid_like": (GRID_BOTH_PHASES, GRID_BOTH_PHASES),
}


@dataclass(frozen=True)
class SimulationConfig:
    """Size and noise of the simulated corpus."""

    events_per_class: int = 150
    n_days: int = 20
    min_active_frames: int = 16
    max_active_frames: int = 40
    inactive_frames: int = 3  # uncongested frames before and after
    noise_share: float = 0.07  # noise s.d. as a share of each range
    seed: int = 2026


def occupancy_curve(n_active: int, rng: np.random.Generator) -> np.ndarray:
    """Triangular rise and fall to a random peak, values in (0, 1]."""
    peak = int(rng.integers(n_active // 3, 2 * n_active // 3 + 1))
    position = np.arange(n_active)
    rise = (position + 1) / (peak + 1)
    fall = (n_active - position) / (n_active - peak)
    return np.minimum(rise, fall).clip(0.05, 1.0)


def state_sequence(
    klass: str, growth: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Planted state (0..3) of each congested frame, by phase."""
    formation, recovery = DYNAMICS[klass]
    states = np.empty(len(growth), dtype=int)
    states[0] = 0 if klass == "linear_corridor" else int(rng.integers(4))
    for i in range(1, len(growth)):
        matrix = formation if growth[i - 1] else recovery
        states[i] = rng.choice(4, p=matrix[states[i - 1]])
    return states


def simulate_event(
    event_id: str,
    day: str,
    klass: str,
    config: SimulationConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """One event: inactive lead, congested frames, inactive tail."""
    n_active = int(rng.integers(config.min_active_frames, config.max_active_frames + 1))
    occupancy = occupancy_curve(n_active, rng)
    growth = np.arange(n_active) <= int(np.argmax(occupancy))
    planted = state_sequence(klass, growth, rng)
    noise = rng.normal(
        0, config.noise_share * DESCRIPTOR_RANGE, (n_active, len(DESCRIPTORS))
    )
    values = np.maximum(CENTROIDS[planted] + noise, LOWER_LIMIT)
    values[:, SOLIDITY_COLUMN] = values[:, SOLIDITY_COLUMN].clip(0, 1)

    lead = config.inactive_frames
    total = n_active + 2 * lead
    active = slice(lead, lead + n_active)
    descriptors = np.zeros((total, len(DESCRIPTORS)))
    descriptors[active] = values
    occupancy_all = np.zeros(total)
    occupancy_all[active] = 0.3 * occupancy
    links = rng.integers(0, MIN_SEGMENTS, total)
    links[active] = MIN_SEGMENTS + np.round(60 * occupancy).astype(int)
    planted_all = np.full(total, -1)
    planted_all[active] = planted
    growth_all = np.zeros(total, dtype=bool)
    growth_all[:lead] = True
    growth_all[active] = growth

    start = int(rng.integers(0, 200))
    return pd.DataFrame(
        {
            "event_id": event_id,
            "day": day,
            "frame_index": np.arange(start, start + total),
            "n_active_links": links,
            **{name: descriptors[:, i] for i, name in enumerate(DESCRIPTORS)},
            "A": occupancy_all,
            "Rmax": np.where(links >= MIN_SEGMENTS, rng.uniform(0.3, 1.0, total), 0.0),
            "severity": np.where(
                links >= MIN_SEGMENTS, rng.uniform(0.2, 0.6, total), 0.0
            ),
            "dominant_substrate_type": klass,
            "planted_state": planted_all,
            "planted_growth": growth_all,
        }
    )


def simulate(config: SimulationConfig = SimulationConfig()) -> pd.DataFrame:
    """The whole corpus, one row per frame."""
    if not 0 < config.min_active_frames <= config.max_active_frames:
        raise ValueError(
            "need 0 < min_active_frames <= max_active_frames, "
            f"got {config.min_active_frames} and "
            f"{config.max_active_frames}"
        )
    rng = np.random.default_rng(config.seed)
    parts = []
    for klass in CLASSES:
        for number in range(config.events_per_class):
            day = f"day{int(rng.integers(config.n_days)):02d}"
            parts.append(
                simulate_event(f"{klass}_{number:04d}", day, klass, config, rng)
            )
    return pd.concat(parts, ignore_index=True)
