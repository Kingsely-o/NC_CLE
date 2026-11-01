"""Match manuscript route geometry to explicit cell and directed-edge identities."""
from __future__ import annotations

import numpy as np
import pandas as pd

from route_v11 import Route


class FrozenRoutes:
    """A complete route reference that fails on missing or unexpected edges."""

    def __init__(self, table: pd.DataFrame, expected_cells: set[str]):
        required = {"cell", "edge", "bow", "arrow_idx", "clearance_pt",
                    "reroute_reason"}
        if not required.issubset(table.columns):
            raise ValueError("Frozen route reference is missing required columns")
        if table[["cell", "edge"]].isna().any().any():
            raise ValueError("Frozen route identities cannot be empty")
        if table.duplicated(["cell", "edge"]).any():
            raise ValueError("Frozen route reference contains duplicate edges")
        actual_cells = set(table["cell"])
        if actual_cells != expected_cells:
            raise ValueError("Frozen route cells do not match current figure cells: "
                             f"missing={sorted(expected_cells - actual_cells)}, "
                             f"extra={sorted(actual_cells - expected_cells)}")
        numeric = table[["bow", "arrow_idx", "clearance_pt"]].to_numpy(float)
        if not np.isfinite(numeric).all():
            raise ValueError("Frozen route geometry must be finite")
        indices = table["arrow_idx"].to_numpy(float)
        if not ((indices == np.floor(indices))
                & (indices >= 0) & (indices < 200)).all():
            raise ValueError("Frozen arrow indices must be integers from 0 to 199")
        self._routes = {}
        self._used = set()
        for row in table.itertuples(index=False):
            self._routes.setdefault(row.cell, {})[row.edge] = Route(
                float(row.bow), int(row.arrow_idx), float(row.clearance_pt),
                "" if pd.isna(row.reroute_reason) else str(row.reroute_reason))

    def for_cell(self, cell: str, edges: list) -> list[Route]:
        """Return routes in current edge order, after exact identity matching."""
        identities = [f"{e.kind}:{e.frm}->{e.to}" for e in edges]
        if len(set(identities)) != len(identities):
            raise ValueError(f"Current cell contains duplicate edges: {cell}")
        stored = self._routes.get(cell, {})
        expected, actual = set(identities), set(stored)
        if expected != actual:
            raise ValueError(f"Frozen routes do not match current edges in {cell}: "
                             f"missing={sorted(expected - actual)}, "
                             f"extra={sorted(actual - expected)}")
        if cell in self._used:
            raise ValueError(f"Frozen route cell was consumed twice: {cell}")
        self._used.add(cell)
        return [stored[identity] for identity in identities]

    def validate_complete(self) -> None:
        if self._used != set(self._routes):
            raise ValueError("Some frozen route cells were not drawn: "
                             f"{sorted(set(self._routes) - self._used)}")
