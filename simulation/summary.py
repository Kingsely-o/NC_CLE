"""Collect the manuscript's reported quantities from a simulation run.

Each section of simulation_summary.json names the manuscript item it
corresponds to and the output file it is read from, so a reader can trace
every number to the script that computed it.
"""

from __future__ import annotations

import json
import math
import pathlib

import pandas as pd

DIGITS = 4
REL_TOLERANCE = 1e-3  # cross-platform floating-point noise
ABS_TOLERANCE = 1e-3
NOTE = (
    "Synthetic corpus drawn from aggregate statistics of the Singapore "
    "corpus (simulation/parameters.json). These numbers show what the "
    "code computes; they are not the Singapore results."
)


def rounded(value):
    if isinstance(value, float):
        return round(value, DIGITS)
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return value


def corpus(state: pathlib.Path) -> dict:
    frames = pd.read_csv(
        state / "frame_state_table.csv.gz",
        usecols=["event_id", "A", "dominant_substrate_type"],
    )
    events = frames.groupby("event_id")["dominant_substrate_type"].first()
    return {
        "source": "data/state/frame_state_table.csv.gz",
        "n_events": int(len(events)),
        "n_frames": int(len(frames)),
        "n_active_frames": int((frames["A"] > 0).sum()),
        "events_by_class": events.value_counts().sort_index().to_dict(),
    }


def state_layer(state: pathlib.Path) -> dict:
    layer = json.loads((state / "state_layer_summary.json").read_text())
    return {
        "manuscript": "Methods (Morphological state identification); "
        "Supplementary Note 3",
        "source": "data/state/state_layer_summary.json",
        "K": layer["k"],
        "state_tags": layer["state_tags"],
        "support_fraction": layer["support_fraction"],
    }


def fig3(results: pathlib.Path) -> dict:
    dwell = json.loads((results / "downstream" / "dwell_asymmetry.json").read_text())
    return {
        "manuscript": "Fig. 3a-c",
        "source": "results/downstream/dwell_asymmetry.json",
        "mean_dwell_minutes": {
            s: d["mean_minutes"]
            for s, d in dwell["dwell_by_state"].items()
            if s != "S0"
        },
        "expected_steps_to_S0": dwell["L_rec_expected_steps_to_S0"],
        "I_asym_pooled": dwell["I_asym_row_avg_tv"],
        "reversal_residual": dwell["reversal_residual_row_avg_tv"],
        "supported_rows": dwell["supported_rows"],
    }


def fig4(results: pathlib.Path) -> dict:
    current = json.loads((results / "dynamics" / "current_manuscript.json").read_text())
    means = current["class_means"]
    return {
        "manuscript": "Fig. 4a,b",
        "source": "results/dynamics/current_manuscript.json (class_means)",
        "dominance_share": {c: m["dominance_share"] for c, m in means.items()},
        "distinct_states": {c: m["distinct_states"] for c, m in means.items()},
    }


def table2(results: pathlib.Path) -> dict:
    table = json.loads(
        (results / "figures" / "table2_irreversibility.json").read_text()
    )
    rows = pd.read_csv(results / "figures" / "table2_irreversibility.csv")
    keep = [
        "class",
        "formation_pathway",
        "recovery_pathway",
        "n_supported_rows",
        "n_transitions",
        "I_class_supported",
        "ci95_lower",
        "ci95_upper",
        "I_common_rows",
        "I_common_minus_null",
    ]
    return {
        "manuscript": "Table 2",
        "source": "results/figures/table2_irreversibility.{csv,json}",
        "common_source_rows": table["common_rows"],
        "rows": rows[keep].to_dict(orient="records"),
    }


def summarise(out: pathlib.Path, seed: int) -> dict:
    state, results = out / "data" / "state", out / "results"
    return rounded(
        {
            "note": NOTE,
            "seed": seed,
            "corpus": corpus(state),
            "state_layer": state_layer(state),
            "fig3": fig3(results),
            "fig4": fig4(results),
            "table2": table2(results),
        }
    )


def compare(found, expected, where: str = "") -> list[str]:
    """Differences beyond floating-point noise, as readable lines."""
    if isinstance(expected, dict) and isinstance(found, dict):
        keys = sorted(set(expected) | set(found))
        return [
            line
            for k in keys
            for line in (
                compare(found.get(k), expected.get(k), f"{where}.{k}")
                if k in found and k in expected
                else [f"{where}.{k}: missing on one side"]
            )
        ]
    if isinstance(expected, list) and isinstance(found, list):
        if len(found) != len(expected):
            return [f"{where}: {len(found)} items, expected {len(expected)}"]
        return [
            line
            for i, (f, e) in enumerate(zip(found, expected))
            for line in compare(f, e, f"{where}[{i}]")
        ]
    if type(found) is int and type(expected) is int:  # counts: exact
        return [] if found == expected else [
            f"{where}: {found!r}, expected {expected!r}"]
    numbers = (int, float)
    if (
        isinstance(found, numbers)
        and isinstance(expected, numbers)
        and not isinstance(found, bool)
    ):
        if math.isclose(found, expected, rel_tol=REL_TOLERANCE, abs_tol=ABS_TOLERANCE):
            return []
    elif found == expected:
        return []
    return [f"{where}: {found!r}, expected {expected!r}"]
