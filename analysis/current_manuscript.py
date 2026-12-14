"""Singapore summaries quoted in Results and Supplementary Notes 3-7.

Inputs are the recorded frame and event tables and the onset-disc signatures.
Every value is descriptive: counts, means, shares, quantiles, rank
correlations and whole-day bootstrap intervals. Table 2
(figures/table_irreversibility.py) must be computed first.
Writes <CLE_OUT>/dynamics/current_manuscript.json and event_dynamics_table.csv.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from analysis import event_dynamics as dynamics
from analysis import occupancy
from analysis.event_dynamics import day_tensors, iasym_from_tensor
from analysis.onset_windows import selfcal
from cle import paths
from figures import table_irreversibility as table


def class_means(events: pd.DataFrame) -> dict:
    """Keep observed classes and denominators explicit."""
    return {
        klass: {"n_events": int(len(group)),
                "dominance_share": float(group["dominance_share"].mean()),
                "distinct_states": float(group["repertoire"].mean())}
        for klass, group in events.groupby("dominant_substrate_type", observed=True)
    }


def stratified_means(events: pd.DataFrame, strata: pd.Series) -> dict:
    data = events.assign(stratum=strata)
    return {str(label): class_means(group)
            for label, group in data.groupby("stratum", observed=True)}


def occupancy_quartiles(events: pd.DataFrame) -> dict:
    """Pooled onset-disc strata, with no pairing or significance test."""
    strata = pd.qcut(events["occ_disc_0.5"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    means = stratified_means(events, strata)
    for classes in means.values():
        opened, closed = classes.get("linear_corridor"), classes.get("grid_like")
        if opened is not None and closed is not None:
            classes["corridor_minus_gridded_pp"] = 100 * (
                opened["dominance_share"] - closed["dominance_share"])
    return means


def onset_windows(events: pd.DataFrame, discs: pd.DataFrame) -> dict:
    shared = discs.index.intersection(events.index)
    events, discs = events.loc[shared], discs.loc[shared]
    result = {}
    for radius in occupancy.RADII:
        labels = selfcal(discs.copy(), f"r{radius}")["label"].to_numpy()
        relabelled = events.assign(dominant_substrate_type=labels)
        means = class_means(relabelled)
        result[radius] = {
            "n_events": int(len(events)),
            "agreement_with_footprint": float(
                (labels == events["dominant_substrate_type"].to_numpy()).mean()),
            "classes": means,
            "corridor_minus_gridded_pp": 100 * (
                means["linear_corridor"]["dominance_share"]
                - means["grid_like"]["dominance_share"]),
        }
    return result


def spatial_repetition(events: pd.DataFrame) -> dict:
    cells = events.groupby("cell")["alpha"].std()
    return {
        "occupied_2km_cells": int(events["cell"].nunique()),
        "mean_within_cell_meshedness_sd": float(cells.mean()),
        "overall_meshedness_sd": float(events["alpha"].std()),
        "share_in_five_busiest_cells": {
            str(klass): float(group["cell"].value_counts().nlargest(5).sum() / len(group))
            for klass, group in events.groupby("dominant_substrate_type", observed=True)
        },
    }


def advance_archived_rng(rng: np.random.Generator, steps: pd.DataFrame,
                         events: pd.DataFrame, draws: int) -> None:
    """Advance the generator past draws that served no reported quantity.

    The reported intervals were computed with one generator that, after each
    class pair's bootstrap, also drew 1,000 event-label shuffles and 1,000
    size-stratified shuffles. Those draws are consumed here, without computing
    any statistic, so that the next pair's bootstrap reproduces the reported
    interval.
    """
    event_ids = steps["event_id"].unique()
    order = np.arange(len(event_ids))
    for _ in range(draws):
        rng.shuffle(order)
    quartile = pd.qcut(events.loc[event_ids, "peak_cov_km"], 4, labels=False).to_numpy()
    lengths = [int((quartile == q).sum()) for q in range(4)]
    for _ in range(draws):
        for count in lengths:
            rng.permutation(count)


def phase_contrasts(steps: pd.DataFrame, table_report: dict,
                    events: pd.DataFrame | None = None, *, draws=500,
                    seed=42, archived_draws=1000) -> dict:
    """Joint whole-day bootstrap, preserving the original six-pair RNG stream."""
    if archived_draws and events is None:
        raise ValueError("Event sizes are required to retain the archived bootstrap stream")
    source_rows = [table.STATES.index(s) for s in table_report["common_rows"]]
    result = {}
    rng = np.random.default_rng(seed)
    for opened in ("linear_corridor", "radial"):
        for closed in ("grid_like", "organic", "mixed_chaotic"):
            blocks = [steps[steps["klass"] == klass] for klass in (opened, closed)]
            daily = [day_tensors(block) for block in blocks]
            days = sorted(set(daily[0]) | set(daily[1]))
            zero = np.zeros((2, len(table.STATES), len(table.STATES)))
            tensors = [np.array([data.get(day, zero) for day in days]) for data in daily]
            point = [iasym_from_tensor(data.sum(axis=0), source_rows) for data in tensors]
            differences = []
            for _ in range(draws):
                pick = rng.choice(len(days), len(days), replace=True)
                values = [iasym_from_tensor(data[pick].sum(axis=0), source_rows)
                          for data in tensors]
                if np.isfinite(values).all():
                    differences.append(values[0] - values[1])
            assembly = table_report["assembly"]
            result[f"{opened}_minus_{closed}"] = {
                "difference": float(point[0] - point[1]),
                "ci95_joint_day_bootstrap": [float(v) for v in
                    np.percentile(differences, [2.5, 97.5])] if differences else [None, None],
                "baseline_adjusted_difference": (
                    assembly[opened]["I_common_minus_null"]
                    - assembly[closed]["I_common_minus_null"]),
            }
            if archived_draws:
                pair_steps = steps[steps["klass"].isin([opened, closed])]
                advance_archived_rng(rng, pair_steps, events, archived_draws)
    return result


def state_shares(frames: pd.DataFrame) -> dict:
    """Frame counts and the share of all recorded frames in each state."""
    counts = frames["state"].value_counts().sort_index()
    return {"n_frames": int(len(frames)),
            "n_active_frames": int(frames["A"].gt(0).sum()),
            "share_of_frames": {str(k): float(v / len(frames)) for k, v in counts.items()}}


def meshedness_summary(events: pd.DataFrame) -> dict:
    """Local meshedness across events (Supplementary Fig. 5)."""
    alpha = events["alpha"].dropna()
    return {"n_events": int(len(alpha)), "median": float(alpha.median()),
            "mean": float(alpha.mean()), "sd": float(alpha.std())}


def disc_occupancy_above(events: pd.DataFrame, threshold: float = 0.5) -> dict:
    """Share of events whose 0.5 km onset-disc occupancy exceeds the threshold."""
    high = events[f"occ_disc_{occupancy.PRIMARY_RADIUS}"] > threshold
    return {"threshold": threshold, "all_events": float(high.mean()),
            "by_class": {str(c): float(v) for c, v in
                         high.groupby(events["dominant_substrate_type"]).mean().items()}}


def main() -> None:
    output = paths.ensure(paths.DYNAMICS_DIR)
    events = dynamics.build_events()
    events.to_csv(output / "event_dynamics_table.csv")
    frames = pd.read_csv(paths.STATE_DIR / "frame_state_table.csv.gz")
    active = frames[frames["A"] > 0]
    five = events[events["dominant_substrate_type"].isin(table.CLASSES)].copy()
    active_counts = active.groupby("event_id").size().reindex(five.index)
    discs = pd.read_csv(paths.WINDOW_DIR / "onset_window_signatures.csv").set_index("event_id")
    occupancy_events = occupancy.build_events()
    occupied = occupancy_events[np.isfinite(occupancy_events["occ_disc_0.5"])
                                & np.isfinite(occupancy_events["occ_buffer"])]
    table_report = json.loads((paths.FIG_DIR / "table2_irreversibility.json").read_text())
    steps = table.strict_steps(frames)
    quartiles = pd.qcut(events["peak_cov_km"], 4, labels=["Q1", "Q2", "Q3", "Q4"])
    size_indices = {}
    for quartile in ("Q1", "Q2", "Q3", "Q4"):
        identifiers = events.index[quartiles.eq(quartile)]
        size_indices[quartile] = {}
        for klass in ("linear_corridor", "grid_like"):
            block = steps[steps["event_id"].isin(identifiers) & steps["klass"].eq(klass)]
            n_events = int(events.loc[identifiers, "dominant_substrate_type"].eq(klass).sum())
            value, _ = table.class_supported_value(block)
            size_indices[quartile][klass] = {
                "n_events": n_events,
                "I_asym": table.finite_or_none(value) if n_events >= 25 else None,
            }
    regimes = table.event_regimes(frames)
    report = {
        "scope": "observed descriptive comparisons",
        "n_events": int(len(events)), "class_means": class_means(five),
        "states": state_shares(frames),
        "meshedness": meshedness_summary(events),
        "peak_extent_quartiles": stratified_means(events, quartiles),
        "timing_strata": stratified_means(five, five.index.to_series().map(regimes)),
        "occupancy_quartiles": occupancy_quartiles(occupied),
        "occupancy_medians": {
            name: {str(c): float(v) for c, v in occupied.groupby(
                "dominant_substrate_type", observed=True)[name].median().items()}
            for name in ["occ_buffer"] + [f"occ_disc_{r}" for r in occupancy.RADII]},
        "disc_occupancy_above_half": disc_occupancy_above(occupied),
        "meshedness_decile_overlap": occupancy.meshedness_decile_overlap(occupancy_events),
        "onset_windows": onset_windows(events, discs),
        "spatial_repetition": spatial_repetition(events),
        "mean_active_frames": {
            str(c): float(v) for c, v in active_counts.groupby(
                five["dominant_substrate_type"]).mean().items()},
        "spearman_distinct_states_active_frames": float(
            five["repertoire"].rank().corr(active_counts.rank())),
        "phase_dependence_peak_quartiles": size_indices,
        "phase_size_stratum_minimum_events": 25,
        "phase_dependence_by_regime": table_report["iasym"],
        "phase_contrasts": phase_contrasts(steps, table_report, events),
        "phase_contrast_bootstrap": {"draws": 500, "seed": 42,
            "unit": "whole day; same resample for both classes",
            "rng": "seed 42; draws that served no reported quantity are consumed "
                   "between class pairs (advance_archived_rng)"},
    }
    (output / "current_manuscript.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Wrote current descriptive summaries for {len(events)} events")


if __name__ == "__main__":
    main()
