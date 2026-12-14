"""Data of Main Fig. 4 (network configuration by local network class).

  summary.csv      a, b: per class, event means of dominance share and distinct
                   states with normal-approximation 95% half-widths
                   (1.96 SD / sqrt(n))
  composition.csv  c: pooled active-frame state composition per class, S1-S5
  size.csv         d: corridor and gridded dominance (with 95% interval clipped
                   to [0, 100]) and distinct states in fixed peak-extent bins
                   (bins with at least eight events)
  deciles.csv      e: dominance and distinct states across pooled meshedness
                   deciles of the five-class events

Writes <CLE_FIGURES>/fig4/*.csv. singapore/check_reproduction.py compares them
with the plotting inputs in paper_figures/data/fig4/.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis.event_dynamics import CLASS_LABEL, DOMINANCE_THRESHOLD, build_events
from cle import paths

ORDER = ["linear_corridor", "radial", "mixed_chaotic", "organic", "grid_like"]
SIZE_CLASSES = ["linear_corridor", "grid_like"]
SIZE_BINS = [0.0, 0.5, 0.8, 1.2, 1.6, 2.2, 3.0, 4.5, np.inf]  # km, fixed in advance
MIN_BIN_EVENTS = 8
STATES = ["S1", "S2", "S3", "S4", "S5"]
Z95 = 1.96


def half_width(values: pd.Series) -> float:
    return float(Z95 * values.std(ddof=1) / np.sqrt(len(values)))


def event_outcomes(frames: pd.DataFrame, peak_km: pd.Series) -> pd.DataFrame:
    active = frames[frames["A"] > 0]
    by_event = active.groupby("event_id")
    events = pd.DataFrame(
        {
            "rep": by_event["state"].nunique(),
            "cls": by_event["dominant_substrate_type"].first(),
        }
    )
    events["dom"] = (
        (active["Rmax"] >= DOMINANCE_THRESHOLD)
        .groupby(active["event_id"])
        .mean()
        .reindex(events.index)
    )
    events["peak"] = peak_km.reindex(events.index)
    return events


def summary(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for klass in ORDER:
        block = events[events["cls"] == klass]
        rows.append(
            {
                "class": klass,
                "label": CLASS_LABEL[klass].capitalize(),
                "n_events": len(block),
                "dom_mean": block["dom"].mean(),
                "dom_half95": half_width(block["dom"]),
                "rep_mean": block["rep"].mean(),
                "rep_half95": half_width(block["rep"]),
            }
        )
    return pd.DataFrame(rows)


def composition(frames: pd.DataFrame) -> pd.DataFrame:
    active = frames[(frames["A"] > 0) & frames["state"].isin(STATES)]
    shares = (
        active.groupby("dominant_substrate_type")["state"]
        .value_counts(normalize=True)
        .unstack(fill_value=0.0)
    )
    return shares.reindex(index=ORDER, columns=STATES)


def size_profile(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for klass in SIZE_CLASSES:
        block = events[events["cls"] == klass]
        for lower, upper in zip(SIZE_BINS[:-1], SIZE_BINS[1:]):
            b = block[(block["peak"] >= lower) & (block["peak"] < upper)]
            if len(b) < MIN_BIN_EVENTS:
                continue
            mean, half = b["dom"].mean(), half_width(b["dom"])
            rows.append(
                {
                    "class": klass,
                    "bin_lower_km": lower,
                    "bin_upper_km": upper,
                    "n_events": len(b),
                    "peak_median_km": b["peak"].median(),
                    "dominance_percent": 100 * mean,
                    "ci_lower_percent": max(0.0, 100 * (mean - half)),
                    "ci_upper_percent": min(100.0, 100 * (mean + half)),
                    "distinct_states_mean": b["rep"].mean(),
                }
            )
    return pd.DataFrame(rows)


def meshedness_deciles(events: pd.DataFrame) -> pd.DataFrame:
    five = events[events["dominant_substrate_type"] != "tributary"]
    decile = pd.qcut(five["alpha"], 10, labels=False)
    table = five.groupby(decile).agg(
        alpha=("alpha", "median"),
        dominance=("dominance_share", "mean"),
        repertoire=("repertoire", "mean"),
        n_events=("alpha", "size"),
    )
    return table.rename_axis("decile")


def main() -> None:
    out = paths.ensure(paths.FIG_DIR / "fig4")
    frames = pd.read_csv(
        paths.STATE_DIR / "frame_state_table.csv.gz",
        usecols=["event_id", "state", "A", "Rmax", "dominant_substrate_type"],
    )
    signatures = pd.read_csv(
        paths.STATE_DIR / "event_substrate_signatures.csv",
        usecols=["event_id", "peak_cov_km"],
    ).set_index("event_id")
    events = event_outcomes(frames, signatures["peak_cov_km"])
    summary(events).to_csv(out / "summary.csv", index=False)
    composition(frames).to_csv(out / "composition.csv")
    size_profile(events).to_csv(out / "size.csv", index=False)
    meshedness_deciles(build_events()).to_csv(out / "deciles.csv")
    print(f"Wrote Fig. 4 data to {out}")


if __name__ == "__main__":
    main()
