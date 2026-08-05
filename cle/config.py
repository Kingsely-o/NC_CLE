"""Corpus properties the analysis cannot infer from the tables themselves.

Set these to match the corpus being analysed. They are read once, from the
environment, so a run is reproducible from its environment alone.
"""

from __future__ import annotations

import os

# Minutes between consecutive frames of an event. Only durations reported
# in minutes depend on it: dwell times, recovery and clearance times, and
# the clock hour derived from a within-day frame counter. Everything else
# is measured in frames and is unaffected.
FRAME_MINUTES = float(os.environ.get("CLE_FRAME_MINUTES", "5"))

# Side length, in the units of the centroid coordinates, of the spatial
# cells that standard errors are clustered on. The coordinates are
# projected kilometres, so the default is a 2 km cell.
CELL_SIZE = float(os.environ.get("CLE_CELL_SIZE", "2"))
