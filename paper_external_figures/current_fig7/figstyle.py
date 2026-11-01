"""Shared Nature-style plotting conventions for Figs 7-8."""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

from . import config as C         # noqa: E402

MM = 1 / 25.4
plt.rcParams.update({
    "font.family": "sans-serif",
    # Nimbus Sans = metric clone of Helvetica (no Arial on the cluster)
    "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.fonttype": "none", "savefig.dpi": 600,
})

K_COLORS = {3: "#c6dbef", 4: "#9ecae1", 5: "#6baed6", 6: "#4292c6",
            7: "#2171b5", 8: "#08306b"}
NA_COLOR = "#ffffff"
SG_COLOR = "#d62728"
GRAY = "#8c8c8c"
TEAL, OCHRE, UNC = "#2a9d8f", "#d4a24c", "#d9d9d9"
INK = "#1a1a1a"                    # text
NAVY = "#1f4e79"                   # 100-city summaries
LAND = "#e2e7eb"                   # map land (7a design)
ELIG, NOT_ELIG = "#6f7a85", "#e3e7eb"   # Corridor-Gridded eligibility


def panel_label(ax, s, dx=-0.12, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight="bold",
            va="bottom", ha="left")


def panel_label_fig(fig, x, y, s):
    """Panel letter at figure coordinates (8 pt bold, Nature style)."""
    fig.text(x, y, s, fontsize=8, fontweight="bold", va="top", ha="left")


def load_metrics():
    """Per-city plotting inputs, rebuilt from the bundled CSVs in the layout
    of the pipeline's per-city metrics JSON:
    {city: {"diversity": {"K": {...}}, "phase": {"K": {...}}}} (Fig 8b)."""
    out = {}
    for r in pd.read_csv(C.DATA / "fig8b_by_K.csv").itertuples():
        m = out.setdefault(r.city, {})
        m.setdefault("diversity", {})[str(r.K)] = (
            {"ok": True, "Q": r.Q, "ci": [r.Q_lo, r.Q_hi]} if r.div_ok else {"ok": False})
        m.setdefault("phase", {})[str(r.K)] = (
            {"ok": True, "delta": r.delta, "ci": [r.delta_lo, r.delta_hi]} if r.phase_ok
            else {"ok": False})
    return out


def load_event_iasym():
    """Read the externally supplied complete event table for current Fig. 7a."""
    value = os.environ.get("PAPER_FIG7_EVENTS")
    if not value:
        raise FileNotFoundError(
            "Current Fig. 7 requires the complete 76,894-event table, which is "
            "not distributed in this repository. Set PAPER_FIG7_EVENTS to its "
            "external CSV path; a reduced sample cannot reproduce this figure."
        )
    events = pd.read_csv(Path(value).expanduser())
    if list(events.columns) != ["alpha", "I", "base"] or len(events) != 76894:
        raise ValueError(
            "Current Fig. 7 requires the complete 76,894-row CSV with columns "
            "alpha,I,base. Reduced samples are not valid inputs for the paper figure."
        )
    if not np.isfinite(events.to_numpy()).all() or not events.ge(0).all().all() or not events.le(1).all().all():
        raise ValueError("Current Fig. 7 event values must be finite and within [0, 1].")
    return events


def load_world():
    g = json.loads((C.DATA / "ne_110m_countries.geojson").read_text())
    rings = []
    for f in g["features"]:
        geom = f["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        for poly in polys:
            rings.append(np.asarray(poly[0]))
    return rings
