"""Frozen constants for re-applying the framework to a further corpus.

Each corpus is processed completely independently: its own normalisation,
its own model-order selection, its own alphabet, its own transition
matrices. Nothing is pooled and no state is compared across corpora, so
the check is of the framework and of the process-level findings, never of
one corpus reproducing another's absolute values.

The selection rule differs from the main analysis in one deliberate way.
Split halves are whole-event random halves rather than frame-level ones,
so no event contributes frames to both halves; over a short window there
are too few distinct day-blocked splits to estimate the agreement, and
frame-level halves would let neighbouring frames of one event sit on both
sides. Set these before the first run and do not edit them afterwards.
"""

from __future__ import annotations

SEED = 61
K_RANGE = range(3, 12)          # candidate resolutions
ARI_GATE = 0.75                 # split-half agreement a resolution must reach
MIN_OCCUPANCY = 0.005           # smallest share of frames a state may hold
N_SPLITS = 40                   # whole-event split halves per candidate K
BATCH = 8192
N_INIT_SELECT = 10              # initialisations during selection
N_INIT_PRODUCTION = 30          # initialisations of the adopted fit

CADENCE_MIN = 4.0               # minutes between consecutive frames
MIN_ROW_SUPPORT = 50            # transitions per row per phase for I_asym
N_PERM_IASYM = 400              # within-event phase permutations
N_SHUFFLE_DWELL = 200           # within-event sequence shuffles

FEATURES = ["size", "frag", "solidity", "elong", "branchy", "loops"]
EVENT_KEYS = ["day", "cles_id"]
