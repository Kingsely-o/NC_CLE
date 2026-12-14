"""Local occupancy of Singapore events (Supplementary Note 5).

Occupancy is congested road length divided by local network length, averaged
over active frames. The numerator is recovered from the extent descriptor,
size = log(1 + congested length in km). Two denominators are used: the
footprint-buffer network length and the network length of fixed-radius discs
centred on the first active frame's length-weighted centroid
(onset_window_signatures.csv).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from cle import paths
from analysis.event_dynamics import CLASS_ORDER, DOMINANCE_THRESHOLD

RADII = ["0.3", "0.5", "0.8", "1.0"]
PRIMARY_RADIUS = "0.5"
OPEN_CLASS, CLOSED_CLASS = "linear_corridor", "grid_like"
MIN_DECILE_EVENTS = 10


def build_events() -> pd.DataFrame:
    """Five-class events with outcomes and both occupancy definitions."""
    frames = pd.read_csv(
        paths.STATE_DIR / "frame_state_table.csv.gz",
        usecols=["event_id", "state", "A", "Rmax", "size"],
    )
    events = pd.read_csv(
        paths.STATE_DIR / "event_substrate_signatures.csv",
        usecols=[
            "event_id",
            "alpha",
            "peak_cov_km",
            "dominant_substrate_type",
            "substrate_length_km",
        ],
    ).set_index("event_id")
    active = frames[frames["A"] > 0].assign(congested_km=lambda d: np.expm1(d["size"]))
    by_event = active.groupby("event_id")
    events["repertoire"] = by_event["state"].nunique().reindex(events.index)
    events["dominance_share"] = (
        by_event["Rmax"]
        .apply(lambda s: (s >= DOMINANCE_THRESHOLD).mean())
        .reindex(events.index)
    )
    congested = by_event["congested_km"].mean().reindex(events.index)
    discs = pd.read_csv(paths.WINDOW_DIR / "onset_window_signatures.csv").set_index(
        "event_id"
    )
    events["occ_buffer"] = congested / events["substrate_length_km"]
    for radius in RADII:
        events[f"occ_disc_{radius}"] = congested / discs[
            f"r{radius}_length_km"
        ].reindex(events.index)
    keep = events["dominant_substrate_type"].isin(CLASS_ORDER)
    return events[keep].dropna(
        subset=["repertoire", "dominance_share", "alpha", f"occ_disc_{PRIMARY_RADIUS}"]
    )


def meshedness_decile_overlap(events: pd.DataFrame) -> dict:
    """Corridor minus gridded dominance within pooled meshedness deciles that
    hold at least ten events of each class (Supplementary Note 5)."""
    deciles = events.assign(decile=pd.qcut(events["alpha"], 10, labels=False))
    out = {}
    for decile, block in deciles.groupby("decile"):
        corridor = block[block["dominant_substrate_type"] == OPEN_CLASS]
        gridded = block[block["dominant_substrate_type"] == CLOSED_CLASS]
        if len(corridor) < MIN_DECILE_EVENTS or len(gridded) < MIN_DECILE_EVENTS:
            continue
        out[f"decile_{int(decile)}"] = {
            "n_corridor": int(len(corridor)),
            "n_gridded": int(len(gridded)),
            "dominance_gap": float(
                corridor["dominance_share"].mean() - gridded["dominance_share"].mean()
            ),
        }
    return {
        "supported_deciles": len(out),
        "deciles": out,
        "minimum_events_per_class": MIN_DECILE_EVENTS,
    }
