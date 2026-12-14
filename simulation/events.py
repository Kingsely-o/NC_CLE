"""Event-level tables of the synthetic corpus.

Network measurements (event_substrate_signatures.csv) and onset-window
signatures (onset_window_signatures.csv) are drawn per network class from a
Gaussian copula, conditionally on three quantities computed from each
synthetic event's own frames: log peak extent, duration and dominance share.
Within-class associations between road-network measurements and congestion
dynamics are therefore those of the corpus, while no event of the corpus is
reproduced.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from cle.states import active_mask
from simulation.generate import from_quantiles, nearest_correlation, to_uniform

DOMINANCE_THRESHOLD = 0.8  # largest cluster share defining a dominant frame
CONDITIONING = ["log_peak_cov_km", "duration_min", "dominance_share"]
SCORE_CLASSES = [
    "grid_like",
    "linear_corridor",
    "radial",
    "tributary",
    "organic",
    "mixed_chaotic",
]


def event_summaries(frames: pd.DataFrame) -> pd.DataFrame:
    """The conditioning quantities, one row per event (used by calibrate)."""
    active = frames[active_mask(frames)]
    grouped = frames.groupby("event_id")
    dominance = (
        (active["Rmax"] >= DOMINANCE_THRESHOLD).groupby(active["event_id"]).mean()
    )
    return pd.DataFrame(
        {
            "log_peak_cov_km": np.log1p(grouped["peak_cov_km"].first()),
            "duration_min": grouped["duration_min"].first(),
            "dominance_share": dominance,
        }
    ).fillna({"dominance_share": 0.0})


def conditional_draw(
    block: dict, variables: list[str], given: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Measurements given the conditioning variables, one row per event."""
    correlation = nearest_correlation(np.asarray(block["correlation"]))
    c = [variables.index(v) for v in CONDITIONING]
    r = [i for i in range(len(variables)) if i not in c]
    z_given = norm.ppf(
        np.column_stack(
            [
                to_uniform(block["quantiles"][v], given[v].to_numpy())
                for v in CONDITIONING
            ]
        )
    )
    weights = correlation[np.ix_(r, c)] @ np.linalg.inv(correlation[np.ix_(c, c)])
    covariance = (correlation[np.ix_(r, r)]
                  - weights @ correlation[np.ix_(c, r)])
    values, vectors = np.linalg.eigh((covariance + covariance.T) / 2)
    covariance = vectors @ np.diag(np.clip(values, 1e-8, None)) @ vectors.T
    noise = rng.standard_normal((len(given), len(r))) @ np.linalg.cholesky(
        covariance).T
    u = norm.cdf(z_given @ weights.T + noise)
    names = [variables[i] for i in r]
    return pd.DataFrame(
        {
            name: from_quantiles(block["quantiles"][name], u[:, j])
            for j, name in enumerate(names)
        },
        index=given.index,
    )


def consistent_scores(table: pd.DataFrame, klass: str) -> pd.DataFrame:
    """Make the class's own substrate score the largest, as in the corpus."""
    columns = [f"substrate_score_{c}" for c in SCORE_CLASSES]
    scores = table[columns].to_numpy(copy=True)
    if klass != "mixed_chaotic":
        own = SCORE_CLASSES.index(klass)
        top = scores.argmax(axis=1)
        rows = np.arange(len(scores))
        scores[rows, own], scores[rows, top] = (
            scores[rows, top].copy(),
            scores[rows, own].copy(),
        )
    ordered = np.sort(scores, axis=1)
    return table.assign(
        **dict(zip(columns, scores.T)),
        dominant_substrate_score=ordered[:, -1],
        dominant_score_margin=ordered[:, -1] - ordered[:, -2],
    )


def timestamps(frames: pd.DataFrame) -> pd.DataFrame:
    """Start, peak and end time and snapshot count per event."""
    grouped = frames.groupby("event_id")
    recorded = frames[~frames["is_anchor_zero"]].groupby("event_id")
    peak = frames.loc[grouped["size"].idxmax(), ["event_id", "ts"]]
    return pd.DataFrame(
        {
            "day": grouped["day"].first(),
            "start_ts": grouped["ts"].first(),
            "end_ts": recorded["ts"].last(),
            "peak_ts": peak.set_index("event_id")["ts"],
            "n_snaps": recorded.size(),
            "peak_cov_km": grouped["peak_cov_km"].first(),
            "duration_min": grouped["duration_min"].first(),
            "dominant_substrate_type": grouped["dominant_substrate_type"].first(),
        }
    )


def class_measurements(
    events: pd.DataFrame, klass: str, spec: dict, rng: np.random.Generator
) -> pd.DataFrame:
    """All drawn event columns for the events of one class."""
    block = spec["by_class"][klass]
    drawn = conditional_draw(block, spec["variables"], events, rng)
    for column in spec["integer"]:
        drawn[column] = drawn[column].round().astype(int)
    missing = block["missing"]
    if missing:  # the corpus's undefined onset windows co-occur
        rate = max(missing.values())
        mask = rng.random(len(drawn)) < rate
        drawn.loc[mask, list(missing)] = np.nan
    types = block["type6"]
    drawn["type6"] = rng.choice(
        list(types),
        len(drawn),
        p=np.asarray(list(types.values())) / sum(types.values()),
    )
    return consistent_scores(drawn, klass)


def event_tables(
    frames: pd.DataFrame, parameters: dict, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Signature and onset-window tables in the corpus column order."""
    spec = parameters["event_measurements"]
    events = timestamps(frames).join(
        event_summaries(frames).drop(columns="duration_min"))
    parts = [
        class_measurements(part, klass, spec, rng)
        for klass, part in events.groupby("dominant_substrate_type")
    ]
    table = events.join(pd.concat(parts)).assign(
        alpha_raw=lambda t: t["alpha"], low_support_type=np.nan
    )
    table = table.rename_axis("event_id").reset_index()
    columns = parameters["columns"]
    return (
        table[columns["event_substrate_signatures"]],
        table[columns["onset_window_signatures"]],
    )
