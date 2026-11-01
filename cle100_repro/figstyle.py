"""Shared Nature-style plotting conventions for Figs 7-8."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402

import config as C                # noqa: E402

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
    out = {}
    for p in sorted((C.OUT / "metrics").glob("*.json")):
        out[p.stem] = json.loads(p.read_text())
    return out


def load_event_iasym():
    """Events with local alpha and event-level I_asym (S6, city's selected K)
    in the 100-city set, shuffled with seed C.SEED (Fig 8a draws each distinct (alpha, I) pair once)."""
    import pandas as pd
    E = pd.concat([pd.read_parquet(p) for p in sorted((C.OUT / "event_iasym").glob("*.parquet"))],
                  ignore_index=True)
    S = pd.read_csv(C.OUT / "cities_summary.csv")
    E = E[E.city.isin(S.loc[S.rank_events <= C.NCITY, "city"])]
    E = E.dropna(subset=["alpha", "I"]).sample(frac=1.0, random_state=C.SEED)
    return E[["alpha", "I", "base", "cls"]].reset_index(drop=True)


def load_world():
    g = json.loads(C.BASEMAP.read_text())
    rings = []
    for f in g["features"]:
        geom = f["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        for poly in polys:
            rings.append(np.asarray(poly[0]))
    return rings
