"""Life-cycle phase of every frame, from the occupancy curve alone.

Each event's occupancy series is lightly smoothed and its peak located.
Frames before the peak are growth, frames within a tolerance of the peak
are the plateau, frames after it that still carry appreciable occupancy
are recovery, and what remains is onset (before anything is active) or
residual. The phase never enters state learning; it is assigned after the
states are known and is used only to split transitions into a growth and a
recovery matrix.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

GROWTH_PHASES = {"onset", "growth", "peak_plateau"}
RECOVERY_PHASES = {"recovery", "residual"}

SMOOTHING_SIGMA = 1.0
ONSET_FRACTION = 0.01     # below this share of the peak, before any activity
PLATEAU_TOLERANCE = 0.08  # within this share of the peak counts as plateau
RECOVERY_FLOOR = 0.12     # above this share after the peak counts as recovery


def assign_phase(frames: pd.DataFrame) -> pd.DataFrame:
    """Add a `phase` column to a per-frame table carrying `A`."""
    out = frames.copy()
    out["phase"] = "residual"
    for _, index in out.groupby("event_id").groups.items():
        part = out.loc[index].sort_values("frame_index")
        occupancy = part["A"].to_numpy(float)
        if len(occupancy) == 0:
            continue
        smooth = (gaussian_filter1d(occupancy, sigma=SMOOTHING_SIGMA,
                                    mode="nearest")
                  if len(occupancy) >= 4 else occupancy)
        peak_index = int(np.argmax(smooth))
        peak = max(float(smooth[peak_index]), 1e-9)
        phases = []
        active_seen = False
        for i, value in enumerate(smooth):
            if value <= ONSET_FRACTION * peak and not active_seen:
                phases.append("onset")
            elif i < peak_index:
                active_seen = True
                phases.append("growth")
            elif abs(value - peak) <= PLATEAU_TOLERANCE * peak:
                active_seen = True
                phases.append("peak_plateau")
            elif i > peak_index and value > RECOVERY_FLOOR * peak:
                phases.append("recovery")
            else:
                phases.append("residual")
        out.loc[part.index, "phase"] = phases
    return out
