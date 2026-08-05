"""v8: direct between-class contrasts of the growth-recovery asymmetry.

The manuscript reports each class's I_asym against its own permutation
null; this script adds the direct open-versus-closed contrasts, under the same conventions as v8_dynamics_contrasts
(strictly adjacent steps, 6x6 including S0, source-frame phase collapse,
common row set fixed at the full-data intersection).

For each of the six open x closed pairs (corridor, radial) x (gridded,
organic, mixed):

* delta_obs = I_common(open) - I_common(closed) on the fixed common rows.
* A day-blocked joint bootstrap (500 draws): one day resample per draw is
  applied to BOTH classes, so shared calendar shocks cancel; 95%
  percentile CI and the share of draws at or below zero.
* An event-level class-label permutation test (1,000 draws): labels are
  permuted across the pair's pooled events preserving each class's EVENT
  count, an exact test that the labels are irrelevant; one-sided
  upper-tail p = (1 + #{delta_null >= delta_obs}) / (1 + B), smallest
  attainable 1/(B+1). NOTE this does not hold the index's small-sample
  floor fixed: open-class events are shorter, so a pseudo-open class
  drawn under the null holds MORE transitions than the true class and a
  lower floor. The floor is addressed separately by delta_excess, the
  difference of each class's excess over its own phase-permutation null
  (I_common_minus_null of dynamics_contrasts.json, estimated at each
  class's true transition count).
* The same permutation stratified within pooled quartiles of peak
  congested extent, so a size-driven difference cannot masquerade as a
  class difference.

Writes <CLE_OUT>/dynamics/asymmetry_class_contrasts.json.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd


from analysis.dynamics_contrasts import (  # noqa: E402
    CLASS_LABEL, GROWTH_PHASES, MIN_ROW_TRANSITIONS, STATE, STATES,
    build_events, row_average_tv, transition_matrix)

from cle import paths

OUT = paths.DYNAMICS_DIR
OPEN_CLASSES = ["linear_corridor", "radial"]
CLOSED_CLASSES = ["grid_like", "organic", "mixed_chaotic"]
BOOTSTRAP_DRAWS = 500
PERMUTATION_DRAWS = 1000
SEED = 42


def load_steps(events: pd.DataFrame) -> pd.DataFrame:
    """Strictly adjacent frame steps with class labels, as in
    v8_dynamics_contrasts.irreversibility."""
    frames = pd.read_csv(STATE / "frame_state_table.csv.gz",
                         usecols=["event_id", "frame_index", "state", "phase",
                                  "day"])
    frames = frames.sort_values(["event_id", "frame_index"])
    frames["next_state"] = frames.groupby("event_id")["state"].shift(-1)
    frames["step"] = frames.groupby("event_id")["frame_index"].diff(-1)
    frames = frames[frames["step"] == -1]
    frames["klass"] = frames["event_id"].map(
        events["dominant_substrate_type"])
    frames = frames.dropna(subset=["next_state", "klass"])
    index = {s: i for i, s in enumerate(STATES)}
    frames["si"] = frames["state"].map(index).astype(int)
    frames["di"] = frames["next_state"].map(index).astype(int)
    frames["is_growth"] = frames["phase"].isin(GROWTH_PHASES)
    return frames


def per_event_tensors(steps: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(n_events, 2, 6, 6) growth/recovery count tensors and event ids."""
    event_ids = steps["event_id"].unique()
    pos = {e: k for k, e in enumerate(event_ids)}
    tensors = np.zeros((len(event_ids), 2, len(STATES), len(STATES)))
    rows = steps["event_id"].map(pos).to_numpy()
    phase = np.where(steps["is_growth"].to_numpy(), 0, 1)
    np.add.at(tensors,
              (rows, phase, steps["si"].to_numpy(), steps["di"].to_numpy()),
              1.0)
    return tensors, event_ids


def iasym_from_tensor(summed: np.ndarray, rows: list[int]) -> float:
    return row_average_tv(summed[0], summed[1], rows)


def common_rows(steps: pd.DataFrame, classes: list[str]) -> list[int]:
    """Rows supported (>= MIN_ROW_TRANSITIONS in both phases) by every
    class, on the full data."""
    supported = []
    for klass in classes:
        block = steps[steps["klass"] == klass]
        growth = transition_matrix(block["si"].to_numpy(),
                                   block["di"].to_numpy(),
                                   block["is_growth"].to_numpy())
        recovery = transition_matrix(block["si"].to_numpy(),
                                     block["di"].to_numpy(),
                                     ~block["is_growth"].to_numpy())
        supported.append({i for i in range(len(STATES))
                          if growth[i].sum() >= MIN_ROW_TRANSITIONS
                          and recovery[i].sum() >= MIN_ROW_TRANSITIONS})
    return sorted(set.intersection(*supported))


def day_tensors(steps: pd.DataFrame) -> dict[str, np.ndarray]:
    """day -> (2, 6, 6) count tensor."""
    out = {}
    for day, block in steps.groupby("day"):
        tensor = np.zeros((2, len(STATES), len(STATES)))
        phase = np.where(block["is_growth"].to_numpy(), 0, 1)
        np.add.at(tensor,
                  (phase, block["si"].to_numpy(), block["di"].to_numpy()),
                  1.0)
        out[day] = tensor
    return out


def pair_contrast(steps: pd.DataFrame, events: pd.DataFrame,
                  open_class: str, closed_class: str,
                  rows: list[int], rng: np.random.Generator) -> dict:
    open_steps = steps[steps["klass"] == open_class]
    closed_steps = steps[steps["klass"] == closed_class]

    def total(block: pd.DataFrame) -> np.ndarray:
        tensor = np.zeros((2, len(STATES), len(STATES)))
        phase = np.where(block["is_growth"].to_numpy(), 0, 1)
        np.add.at(tensor,
                  (phase, block["si"].to_numpy(), block["di"].to_numpy()),
                  1.0)
        return tensor

    i_open = iasym_from_tensor(total(open_steps), rows)
    i_closed = iasym_from_tensor(total(closed_steps), rows)
    delta_obs = i_open - i_closed

    # --- day-blocked joint bootstrap -------------------------------------
    open_days = day_tensors(open_steps)
    closed_days = day_tensors(closed_steps)
    all_days = sorted(set(open_days) | set(closed_days))
    zero = np.zeros((2, len(STATES), len(STATES)))
    deltas = []
    for _ in range(BOOTSTRAP_DRAWS):
        pick = rng.choice(len(all_days), len(all_days), replace=True)
        g_open = sum((open_days.get(all_days[k], zero) for k in pick),
                     start=np.zeros_like(zero))
        g_closed = sum((closed_days.get(all_days[k], zero) for k in pick),
                       start=np.zeros_like(zero))
        value = iasym_from_tensor(g_open, rows) - iasym_from_tensor(g_closed,
                                                                    rows)
        if np.isfinite(value):
            deltas.append(value)
    deltas = np.array(deltas)

    # --- event-level class-label permutation -----------------------------
    pair_steps = steps[steps["klass"].isin([open_class, closed_class])]
    tensors, event_ids = per_event_tensors(pair_steps)
    labels = events.loc[event_ids, "dominant_substrate_type"].to_numpy()
    is_open = labels == open_class
    n_open = int(is_open.sum())

    def delta_for(mask: np.ndarray) -> float:
        summed_open = tensors[mask].sum(axis=0)
        summed_closed = tensors[~mask].sum(axis=0)
        return (iasym_from_tensor(summed_open, rows)
                - iasym_from_tensor(summed_closed, rows))

    null = []
    order = np.arange(len(event_ids))
    for _ in range(PERMUTATION_DRAWS):
        rng.shuffle(order)
        mask = np.zeros(len(event_ids), dtype=bool)
        mask[order[:n_open]] = True
        value = delta_for(mask)
        if np.isfinite(value):
            null.append(value)
    null = np.array(null)
    p_perm = float((1 + int((null >= delta_obs).sum())) / (1 + len(null)))

    # --- size-stratified permutation (pooled pair quartiles) -------------
    size = events.loc[event_ids, "peak_cov_km"]
    quartile = pd.qcut(size, 4, labels=False).to_numpy()
    strata = [np.flatnonzero(quartile == q) for q in range(4)]
    null_strat = []
    for _ in range(PERMUTATION_DRAWS):
        mask = is_open.copy()
        for members in strata:
            mask[members] = mask[members][rng.permutation(len(members))]
        value = delta_for(mask)
        if np.isfinite(value):
            null_strat.append(value)
    null_strat = np.array(null_strat)
    p_strat = float((1 + int((null_strat >= delta_obs).sum()))
                    / (1 + len(null_strat)))

    return {
        "I_common_open": round(i_open, 4),
        "I_common_closed": round(i_closed, 4),
        "delta_obs": round(delta_obs, 4),
        "ci95_day_bootstrap": [round(float(np.percentile(deltas, 2.5)), 4),
                               round(float(np.percentile(deltas, 97.5)), 4)],
        "share_draws_at_or_below_zero": float((deltas <= 0).mean()),
        "p_permutation_onesided": p_perm,
        "p_permutation_size_stratified": p_strat,
        "n_permutation_draws": int(len(null)),
        "n_events": {CLASS_LABEL[open_class]: n_open,
                     CLASS_LABEL[closed_class]: int((~is_open).sum())},
        "n_transitions": {CLASS_LABEL[open_class]: int(len(open_steps)),
                          CLASS_LABEL[closed_class]: int(len(closed_steps))},
    }


def main() -> None:
    events = build_events()
    steps = load_steps(events)
    rows = common_rows(steps, OPEN_CLASSES + CLOSED_CLASSES)
    rng = np.random.default_rng(SEED)
    excess = {label: entry["I_common_minus_null"]
              for label, entry in json.loads(
                  (OUT / "dynamics_contrasts.json").read_text())
              ["irreversibility"]["classes"].items()}

    report = {
        "conventions": {
            "steps": "strictly adjacent frames, 6x6 including S0, "
                     "source-frame phase collapse",
            "common_rows": [STATES[i] for i in rows],
            "row_rule": "rows with no transitions in a resample are "
                        "skipped by row_average_tv",
            "bootstrap": f"day-blocked joint resample, {BOOTSTRAP_DRAWS} "
                         "draws, same day draw applied to both classes",
            "permutation": "event-level class-label permutation preserving "
                           f"each class's event count, {PERMUTATION_DRAWS} "
                           "draws, one-sided upper tail, smallest "
                           f"attainable p = 1/{PERMUTATION_DRAWS + 1}; "
                           "does NOT hold the index floor fixed (see "
                           "delta_excess)",
            "stratification": "pooled-pair quartiles of peak congested "
                              "extent",
            "delta_excess": "difference of I_common_minus_null values "
                            "from dynamics_contrasts.json, each class's "
                            "floor estimated at its true transition "
                            "count",
        },
        "pairs": {},
    }
    for open_class in OPEN_CLASSES:
        for closed_class in CLOSED_CLASSES:
            key = f"{CLASS_LABEL[open_class]}_vs_{CLASS_LABEL[closed_class]}"
            report["pairs"][key] = pair_contrast(
                steps, events, open_class, closed_class, rows, rng)
            report["pairs"][key]["delta_excess"] = round(
                excess[CLASS_LABEL[open_class]]
                - excess[CLASS_LABEL[closed_class]], 4)
            entry = report["pairs"][key]
            print(f"{key}: delta={entry['delta_obs']:+.4f} "
                  f"CI[{entry['ci95_day_bootstrap'][0]:+.4f},"
                  f"{entry['ci95_day_bootstrap'][1]:+.4f}] "
                  f"p_perm={entry['p_permutation_onesided']:.4g} "
                  f"p_strat={entry['p_permutation_size_stratified']:.4g}",
                  flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "asymmetry_class_contrasts.json"
    path.write_text(json.dumps(report, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
