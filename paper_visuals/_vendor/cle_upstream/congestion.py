"""Per-link congestion indicator: relative speed vs the link's own free-flow.

SpeedBand is an absolute bucket, not comparable across road categories, so we
use v(t)=midpoint(MinimumSpeed,MaximumSpeed) and free-flow v_ff = high quantile
of the link's own observed speed. Congested iff v/v_ff < q.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .io_min import values


def speed_mid(rec) -> float | None:
    try:
        lo = float(rec.get("MinimumSpeed") or "nan")
        hi = float(rec.get("MaximumSpeed") or "nan")
    except (ValueError, TypeError):
        return None
    if np.isnan(lo) and np.isnan(hi):
        return None
    if np.isnan(hi):
        return lo + 5.0
    if np.isnan(lo):
        return hi
    # SpeedBand 8 is encoded "70-999"; cap the open band so its midpoint is a
    # sane free-flow (~75 km/h) instead of 534, which corrupts v_ff on fast roads.
    if hi - lo > 15:
        hi = lo + 10.0
    return (lo + hi) / 2.0


def snapshot_speeds(payload, link_index: dict[str, int]) -> dict[int, float]:
    """LinkID->speed midpoint for links present in the graph."""
    out: dict[int, float] = {}
    for rec in values(payload):
        lid = str(rec.get("LinkID", ""))
        idx = link_index.get(lid)
        if idx is None:
            continue
        v = speed_mid(rec)
        if v is not None:
            out[idx] = v
    return out


def freeflow_from_samples(idx_list: list[int], spd_list: list[float], n_links: int,
                          q: float = 0.85) -> np.ndarray:
    """Per-link free-flow speed = q-quantile of observed midpoints (NaN if unseen)."""
    df = pd.DataFrame({"idx": idx_list, "spd": spd_list})
    ff = df.groupby("idx")["spd"].quantile(q)
    out = np.full(n_links, np.nan, dtype=np.float32)
    out[ff.index.to_numpy()] = ff.to_numpy()
    return out


def congested_mask(speeds: dict[int, float], v_ff: np.ndarray, q: float = 0.5) -> set[int]:
    """Return set of link idx with v/v_ff < q (both available)."""
    out = set()
    for idx, v in speeds.items():
        ff = v_ff[idx]
        if not np.isnan(ff) and ff > 1e-6 and (v / ff) < q:
            out.add(idx)
    return out
