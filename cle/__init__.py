"""Congestion life-cycle event (CLE) analysis.

The library covers everything downstream of event extraction: the
morphological descriptors of a congested footprint, the learned state
alphabet, the substrate classification, and the transition machinery the
statistical analyses are built on.

Event extraction itself is not part of this package. The analysis begins
from the tables documented in docs/input_schema.md.
"""

__all__ = ["descriptors", "phases", "states", "substrate", "transitions",
           "paths"]
