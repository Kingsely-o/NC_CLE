"""Shared computation for the independent-corpus check.

    fit                mini-batch k-means to the frozen specification
    transitions        growth and recovery count matrices over S0..SK
    iasym_from_counts  the growth-recovery asymmetry over supported rows
    iasym_null         its within-event phase-permutation null
    dwell              mean dwell per state against a within-event shuffle

The phase of a frame is taken from its position relative to the event's
peak: frames before the peak are growth, the rest recovery. Events are
followed over whole days with no period window and no linking across
midnight, so the first frame of an event is a true birth and the last is a
true dissolution; both are counted as transitions through the uncongested
state S0, which is why the matrices run over S0..SK rather than the
learned states alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

from replication import config as C


def event_key(frames: pd.DataFrame) -> np.ndarray:
    """One string per event, so events never merge across days."""
    return (frames[C.EVENT_KEYS[0]].astype(str) + "|"
            + frames[C.EVENT_KEYS[1]].astype(str)).to_numpy()


def fit(matrix: np.ndarray, k: int, seed: int, n_init: int):
    return MiniBatchKMeans(k, n_init=n_init, random_state=seed,
                           batch_size=C.BATCH).fit(matrix)


def _steps(frames: pd.DataFrame, labels: np.ndarray):
    """Strictly adjacent within-event steps, and their source phase."""
    states = labels + 1                       # S0 is reserved
    keys = event_key(frames)
    index = frames["frame_idx"].to_numpy()
    from_peak = frames["ffp"].to_numpy()
    same = (keys[1:] == keys[:-1]) & (index[1:] == index[:-1] + 1)
    growth_source = from_peak[:-1] < 0
    return states, keys, same, growth_source


def transitions(frames: pd.DataFrame, labels: np.ndarray,
                k: int) -> tuple[np.ndarray, np.ndarray]:
    """Growth and recovery count matrices, births and deaths included."""
    states, keys, same, growth_source = _steps(frames, labels)
    growth = np.zeros((k + 1, k + 1))
    recovery = np.zeros((k + 1, k + 1))
    np.add.at(growth, (states[:-1][same & growth_source],
                       states[1:][same & growth_source]), 1)
    np.add.at(recovery, (states[:-1][same & ~growth_source],
                         states[1:][same & ~growth_source]), 1)
    first = np.r_[True, keys[1:] != keys[:-1]]
    last = np.r_[keys[1:] != keys[:-1], True]
    np.add.at(growth, (np.zeros(first.sum(), int), states[first]), 1)
    np.add.at(recovery, (states[last], np.zeros(last.sum(), int)), 1)
    return growth, recovery


def iasym_from_counts(growth: np.ndarray, recovery: np.ndarray,
                      min_n: int = C.MIN_ROW_SUPPORT
                      ) -> tuple[float, list[int]]:
    """Mean total variation between corresponding rows, supported rows only."""
    distances, rows = [], []
    for i in range(growth.shape[0]):
        n_growth, n_recovery = growth[i].sum(), recovery[i].sum()
        if n_growth >= min_n and n_recovery >= min_n:
            distances.append(0.5 * np.abs(growth[i] / n_growth
                                          - recovery[i] / n_recovery).sum())
            rows.append(i)
    return (float(np.mean(distances)) if distances else np.nan), rows


def iasym_null(frames: pd.DataFrame, labels: np.ndarray, k: int,
               rng: np.random.Generator):
    """The asymmetry against a within-event phase permutation.

    Growth and recovery labels are permuted within each event, preserving
    that event's phase counts, so the null holds the corpus's transition
    structure and its support fixed and isolates the phase distinction.
    Births and deaths keep their true phase, being definitional rather than
    observed.
    """
    states, keys, same, _ = _steps(frames, labels)
    from_peak = frames["ffp"].to_numpy()
    source, destination = states[:-1][same], states[1:][same]
    growth_mask = from_peak[:-1][same] < 0
    events = pd.factorize(keys)[0][:-1][same]

    observed_growth, observed_recovery = transitions(frames, labels, k)
    observed, rows = iasym_from_counts(observed_growth, observed_recovery)

    order = np.argsort(events, kind="stable")
    source, destination = source[order], destination[order]
    growth_mask, events = growth_mask[order], events[order]
    bounds = np.r_[0, np.flatnonzero(np.diff(events)) + 1, len(events)]

    null = []
    for _ in range(C.N_PERM_IASYM):
        permuted = growth_mask.copy()
        for start, stop in zip(bounds[:-1], bounds[1:]):
            rng.shuffle(permuted[start:stop])
        growth = np.zeros((k + 1, k + 1))
        recovery = np.zeros((k + 1, k + 1))
        np.add.at(growth, (source[permuted], destination[permuted]), 1)
        np.add.at(recovery, (source[~permuted], destination[~permuted]), 1)
        growth[0] = observed_growth[0]              # births stay births
        recovery[:, 0] = observed_recovery[:, 0]    # deaths stay deaths
        value, _ = iasym_from_counts(growth, recovery)
        null.append(value)

    null = np.array([v for v in null if np.isfinite(v)])
    p = (float((np.sum(null >= observed) + 1) / (len(null) + 1))
         if len(null) else np.nan)
    median = float(np.median(null)) if len(null) else np.nan
    return observed, rows, median, p, null


def dwell(frames: pd.DataFrame, labels: np.ndarray, k: int,
          rng: np.random.Generator) -> pd.DataFrame:
    """Mean dwell per state against a within-event sequence shuffle.

    The shuffle destroys the order of an event's states while keeping how
    often each occurs, so it tests persistence rather than composition.
    """
    codes = pd.factorize(event_key(frames))[0]

    def run_means(states: np.ndarray) -> np.ndarray:
        changed = np.r_[True, (states[1:] != states[:-1])
                        | (codes[1:] != codes[:-1])]
        run_id = np.cumsum(changed) - 1
        lengths = np.bincount(run_id)
        starts = states[changed]
        means = np.zeros(k)
        for state in range(k):
            mask = starts == state
            means[state] = (lengths[mask].mean() * C.CADENCE_MIN
                            if mask.any() else np.nan)
        return means

    observed = run_means(labels)
    bounds = np.r_[0, np.flatnonzero(np.diff(codes)) + 1, len(codes)]
    nulls = np.zeros((C.N_SHUFFLE_DWELL, k))
    shuffled = labels.copy()
    for i in range(C.N_SHUFFLE_DWELL):
        for start, stop in zip(bounds[:-1], bounds[1:]):
            rng.shuffle(shuffled[start:stop])
        nulls[i] = run_means(shuffled)

    null_mean = np.nanmean(nulls, axis=0)
    p = ((np.sum(nulls >= observed[None, :], axis=0) + 1)
         / (C.N_SHUFFLE_DWELL + 1))
    return pd.DataFrame({"state": [f"S{i + 1}" for i in range(k)],
                         "dwell_min": observed, "null_min": null_mean,
                         "ratio": observed / null_mean, "p": p})
