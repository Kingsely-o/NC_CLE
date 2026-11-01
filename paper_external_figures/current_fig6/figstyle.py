"""Shared Nature-style plotting conventions for Figs 7-8."""

import json

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import config as C  # noqa: E402

MM = 1 / 25.4
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        # Nimbus Sans = metric clone of Helvetica (no Arial on the cluster)
        "font.sans-serif": ["Arial"],
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.dpi": 600,
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.default": "regular",
    }
)
FONT_PATH = font_manager.findfont("Arial", fallback_to_default=False)

K_COLORS = {
    3: "#c6dbef",
    4: "#9ecae1",
    5: "#6baed6",
    6: "#4292c6",
    7: "#2171b5",
    8: "#08306b",
}
NA_COLOR = "#ffffff"
SG_COLOR = "#d62728"
GRAY = "#8c8c8c"
TEAL, OCHRE, UNC = "#2a9d8f", "#d4a24c", "#d9d9d9"
INK = "#1a1a1a"  # text
NAVY = "#1f4e79"  # 100-city summaries
LAND = "#e2e7eb"  # map land (7a design)


def panel_label(ax, s, dx=-0.12, dy=1.04):
    ax.text(
        dx,
        dy,
        s,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def panel_label_fig(fig, x, y, s):
    """Panel letter at figure coordinates, matching the main manuscript."""
    fig.text(x, y, s, fontsize=9, fontweight="bold", va="top", ha="left")


def load_world():
    g = json.loads((C.DATA / "ne_110m_countries.geojson").read_text())
    rings = []
    for f in g["features"]:
        geom = f["geometry"]
        polys = (
            geom["coordinates"]
            if geom["type"] == "MultiPolygon"
            else [geom["coordinates"]]
        )
        for poly in polys:
            rings.append(np.asarray(poly[0]))
    return rings
