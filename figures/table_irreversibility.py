"""Rebuild every Main Table 2 column from the recorded frame-state table.

Only within-event steps whose frame indices differ by exactly one count.
The historical transition-probability CSV can bridge gaps and is not an
input. Pathways use Fig. 5's numerical helpers; no previous figure or
downstream JSON is required.

Two original random streams are retained. Class-supported confidence
intervals use the Table 2 bootstrap (support rechecked in each resample).
Permutation baselines use the dynamics-contrasts stream, including its
preceding bootstrap draws, on fixed full-data common source rows. Those
streams have different class orders; display order changes neither.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from analysis.asymmetry_class_contrasts import common_rows, day_tensors
from analysis.dynamics_contrasts import (
    CLASS_LABEL, CLASS_ORDER, GROWTH_PHASES, MIN_ROW_TRANSITIONS, SEED,
    STATES, row_average_tv, transition_matrix)
from cle import paths
from figures.fig_regime_pathways import backbone, cell_data, event_regimes

STATE = paths.STATE_DIR
OUT = paths.FIG_DIR
CLASSES = ["linear_corridor", "radial", "grid_like", "organic",
           "mixed_chaotic"]
REGIMES = ["AM", "PM", "Weekend", "offpeak"]
BOOTSTRAP_DRAWS = 500
PERMUTATION_DRAWS = 200


def strict_steps(frames: pd.DataFrame) -> pd.DataFrame:
    """Build steps before grouping; phase belongs to the source frame."""
    seq = frames.sort_values(["event_id", "frame_index"]).copy()
    grouped = seq.groupby("event_id")
    seq["next_state"] = grouped["state"].shift(-1)
    steps = seq.loc[grouped["frame_index"].diff(-1).eq(-1)].copy()
    index = {state: i for i, state in enumerate(STATES)}
    steps["si"] = steps["state"].map(index).astype(int)
    steps["di"] = steps["next_state"].map(index).astype(int)
    steps["is_growth"] = steps["phase"].isin(GROWTH_PHASES)
    steps["klass"] = steps["dominant_substrate_type"]
    return steps


def count_matrices(steps: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    src, dst = steps["si"].to_numpy(), steps["di"].to_numpy()
    growth = steps["is_growth"].to_numpy()
    return (transition_matrix(src, dst, growth),
            transition_matrix(src, dst, ~growth))


def supported_rows(growth: np.ndarray, recovery: np.ndarray) -> list[int]:
    return np.flatnonzero((growth.sum(axis=1) >= MIN_ROW_TRANSITIONS)
                          & (recovery.sum(axis=1)
                             >= MIN_ROW_TRANSITIONS)).tolist()


def finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def manuscript_adjustment(value: float | None) -> str | None:
    """Match Table 2's display from the archived four-decimal dynamics JSON."""
    return f"{round(value, 4):+.3f}" if value is not None else None


def class_supported_value(steps: pd.DataFrame) -> tuple[float, list[int]]:
    growth, recovery = count_matrices(steps)
    rows = supported_rows(growth, recovery)
    return row_average_tv(growth, recovery, rows), rows


def bootstrap_intervals(steps: pd.DataFrame, classes: list[str],
                        draws: int, seed: int) -> dict:
    """Original Table 2 stream, rechecking support in each day resample."""
    rng = np.random.default_rng(seed)
    intervals = {}
    for klass in classes:
        per_day = day_tensors(steps[steps["klass"] == klass])
        tensors = np.array([per_day[day] for day in sorted(per_day)])
        values = []
        if len(tensors):
            for _ in range(draws):
                pick = rng.choice(len(tensors), len(tensors), replace=True)
                growth, recovery = tensors[pick].sum(axis=0)
                value = row_average_tv(growth, recovery,
                                       supported_rows(growth, recovery))
                if np.isfinite(value):
                    values.append(value)
        intervals[klass] = ([float(v) for v in
                             np.percentile(values, [2.5, 97.5])]
                            if values else [None, None])
    return intervals


def permutation_baselines(steps: pd.DataFrame, classes: list[str],
                          rows: list[int], bootstrap_draws: int,
                          permutation_draws: int, seed: int) -> dict:
    """Preserve dynamics_contrasts.irreversibility's RNG and null exactly.

    Its preceding 500 day draws advance the same generator before each
    class's permutations. Their values are not Table 2's CI (the source
    uses fixed supported rows), so only the RNG draws are needed here.
    """
    rng = np.random.default_rng(seed)
    out = {}
    order = [klass for klass in CLASS_ORDER if klass in classes]
    for klass in order:
        block = steps[steps["klass"] == klass]
        days = np.unique(block["day"].to_numpy())
        for _ in range(bootstrap_draws):
            rng.choice(days, len(days), replace=True)
        src, dst = block["si"].to_numpy(), block["di"].to_numpy()
        grow = block["is_growth"].to_numpy()
        growth, recovery = count_matrices(block)
        shared = row_average_tv(growth, recovery, rows)
        null = []
        for _ in range(permutation_draws):
            shuffled = rng.permutation(grow)
            value = row_average_tv(transition_matrix(src, dst, shuffled),
                                   transition_matrix(src, dst, ~shuffled),
                                   rows)
            if np.isfinite(value):
                null.append(value)
        baseline = float(np.mean(null)) if null else float("nan")
        out[klass] = {
            "I_common_rows": finite_or_none(shared),
            "null_mean": finite_or_none(baseline),
            "I_common_minus_null": finite_or_none(shared - baseline),
            "p_permutation_common_rows": (
                float((1 + np.count_nonzero(np.asarray(null) >= shared))
                      / (1 + len(null))) if null else None),
            "n_null_draws": len(null),
        }
    return out


def pathway_data(frames: pd.DataFrame) -> dict:
    """Use the published Fig. 5 rule, including its recovery start."""
    if frames.empty or not frames["A"].gt(0).any():
        return {"rise": [], "fall": [], "n": int(frames["event_id"].nunique()),
                "p_exit": None, "peak_km": None}
    occ, prob, entry, entry_pr, p_exit, peak_km, n = cell_data(frames)
    rise, fall = backbone(occ, prob, entry, entry_pr)
    return {"rise": rise, "fall": fall, "n": n,
            "p_exit": finite_or_none(p_exit),
            "peak_km": finite_or_none(peak_km)}


def pathway_states(edges: list) -> list[str]:
    return [edges[0][0]] + [edge[1] for edge in edges] if edges else []


def build_report(frames: pd.DataFrame, *, classes: list[str] | None = None,
                 bootstrap_draws: int = BOOTSTRAP_DRAWS,
                 permutation_draws: int = PERMUTATION_DRAWS,
                 seed: int = SEED) -> dict:
    """Compute the table without legacy analysis/figure artifacts."""
    classes = CLASSES if classes is None else classes
    if not classes or len(set(classes)) != len(classes):
        raise ValueError("classes must be a nonempty list of distinct classes")
    if set(classes) - set(CLASS_ORDER):
        raise ValueError("classes contain an unknown network class")
    bootstrap_order = [klass for klass in CLASSES if klass in classes]
    steps = strict_steps(frames)
    rows = common_rows(steps, classes)
    ci = bootstrap_intervals(steps, bootstrap_order, bootstrap_draws, seed)
    baseline = permutation_baselines(steps, classes, rows, bootstrap_draws,
                                     permutation_draws, seed)
    regimes = event_regimes(frames)
    steps["regime"] = steps["event_id"].map(regimes)
    assembly, regime_table = {}, {}
    for klass in classes:
        block = steps[steps["klass"] == klass]
        value, own_rows = class_supported_value(block)
        row = {"All": finite_or_none(value), "All_rows": len(own_rows)}
        for regime in REGIMES:
            estimate, supported = class_supported_value(
                block[block["regime"] == regime])
            row[regime] = finite_or_none(estimate)
            row[f"{regime}_rows"] = len(supported)
        regime_table[klass] = row
        assembly[klass] = {
            **pathway_data(frames[frames["dominant_substrate_type"] == klass]),
            "I_All": finite_or_none(value), "I_CI95": ci[klass],
            "supported_rows": [STATES[i] for i in own_rows],
            "n_supported_rows": len(own_rows),
            "n_transitions": len(block),
            "I_regimes": {regime: row[regime] for regime in REGIMES},
            **baseline[klass],
        }
    display_order = sorted(classes, key=lambda klass: (
        assembly[klass]["I_All"] is None,
        -(assembly[klass]["I_All"] or 0)))
    table_rows = []
    for klass in display_order:
        row = assembly[klass]
        table_rows.append({
            "class": klass, "label": CLASS_LABEL[klass].capitalize(),
            "formation_pathway": pathway_states(row["rise"]),
            "recovery_pathway": pathway_states(row["fall"]),
            "supported_rows": row["supported_rows"],
            "n_supported_rows": row["n_supported_rows"],
            "n_transitions": row["n_transitions"],
            "I_class_supported": row["I_All"],
            "ci95_lower": row["I_CI95"][0],
            "ci95_upper": row["I_CI95"][1],
            "I_common_rows": row["I_common_rows"],
            "permutation_baseline": row["null_mean"],
            "I_common_minus_null": row["I_common_minus_null"],
            "I_common_minus_null_display": manuscript_adjustment(
                row["I_common_minus_null"]),
            "p_permutation_common_rows": row["p_permutation_common_rows"],
        })
    return {
        "common_rows": [STATES[i] for i in rows],
        "assembly": assembly, "iasym": regime_table, "table_rows": table_rows,
        "conventions": {
            "steps": "strictly adjacent frames within each event",
            "phase": "source frame; onset/growth/peak_plateau vs other phases",
            "states": STATES,
            "minimum_row_support_both_phases": MIN_ROW_TRANSITIONS,
            "bootstrap": {"draws": bootstrap_draws, "seed": seed,
                          "class_order": bootstrap_order,
                          "support_rule": "recompute supported rows in each day resample"},
            "permutation": {"draws": permutation_draws, "seed": seed,
                            "class_order": [c for c in CLASS_ORDER if c in classes],
                            "rule": "within-class source-frame phase-label permutation",
                            "rng": "original dynamics stream, including preceding day draws"},
            "common_rows": "full-data supported-row intersection, fixed for every null draw",
            "unavailable": "null when no supported source rows or finite resamples",
            "baseline_adjusted_display": "historical four-decimal dynamics JSON "
                                         "rounded to three decimals; raw estimate retained",
        },
    }


def main() -> None:
    paths.ensure(OUT)
    frames = pd.read_csv(
        STATE / "frame_state_table.csv.gz",
        usecols=["event_id", "day", "frame_index", "state", "A", "phase",
                 "dominant_substrate_type", "peak_cov_km"])
    report = build_report(frames)
    json_path = OUT / "table2_irreversibility.json"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    exported = pd.DataFrame(report["table_rows"])
    for column in ("formation_pathway", "recovery_pathway"):
        exported[column] = exported[column].map(" -> ".join)
    exported["supported_rows"] = exported["supported_rows"].map(", ".join)
    exported.to_csv(OUT / "table2_irreversibility.csv", index=False)
    print(exported.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"Common source rows: {', '.join(report['common_rows'])}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
