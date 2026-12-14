"""Shared plotting conventions for the 100-city figures (manuscript Fig. 6 and the
optional supplementary K = 3..8 figure)."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
from matplotlib import font_manager  # noqa: E402
import numpy as np                # noqa: E402

import config as C                # noqa: E402

MM = 1 / 25.4
plt.rcParams.update({
    "font.family": "sans-serif",
    # Nimbus Sans and Liberation Sans are metric-compatible with Helvetica and Arial
    "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "Liberation Sans", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.fonttype": "none", "savefig.dpi": 600,
})
# math text (I_asym) in the same sans family as the labels: the first family of
# the list above that is installed
_installed = {f.name for f in font_manager.fontManager.ttflist}
_sans = next((f for f in plt.rcParams["font.sans-serif"] if f in _installed), "DejaVu Sans")
plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": _sans,
                     "mathtext.it": f"{_sans}:italic", "mathtext.bf": f"{_sans}:bold"})

K_COLORS = {3: "#c6dbef", 4: "#9ecae1", 5: "#6baed6", 6: "#4292c6",
            7: "#2171b5", 8: "#08306b"}
NA_COLOR = "#ffffff"
SG_COLOR = "#d62728"
TEAL, OCHRE, UNC = "#2a9d8f", "#d4a24c", "#d9d9d9"
INK = "#1a1a1a"                    # text
NAVY = "#1f4e79"                   # 100-city summaries
LAND = "#e2e7eb"                   # map land


def panel_label_fig(fig, x, y, s):
    """Panel letter at figure coordinates (8 pt bold, Nature style)."""
    fig.text(x, y, s, fontsize=8, fontweight="bold", va="top", ha="left")


def load_metrics():
    out = {}
    for p in sorted((C.OUT / "metrics").glob("*.json")):
        out[p.stem] = json.loads(p.read_text())
    return out


def load_event_class_iasym():
    """Classified events with an event-level I_asym (S6, city's selected K) in
    the 100-city set (manuscript Fig. 6d); local meshedness is not required."""
    import pandas as pd
    S = pd.read_csv(C.OUT / "cities_summary.csv")
    S = S[(S.status == "ok") & (S.rank_events <= C.NCITY)]
    if not len(S) or S.city.duplicated().any():
        raise ValueError("Current city summary must contain unique retained cities")
    tables = []
    for row in S.itertuples():
        path = C.OUT / "event_iasym" / f"{row.city}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing current-city event-index table: {path}")
        events = pd.read_parquet(path)
        if (len(events) != row.n_events or "city" not in events
                or not events.city.eq(row.city).all()
                or events.duplicated(["day", "cles_id"]).any()):
            raise ValueError(f"Event population differs from city summary: {path}")
        tables.append(events)
    E = pd.concat(tables, ignore_index=True)
    if "I" not in E:
        raise ValueError("No event-level index is available in the retained cities")
    observed = E.I.dropna()
    if not np.isfinite(observed).all() or not observed.between(0, 1).all():
        raise ValueError("Event-level indices must be finite and in [0, 1]")
    E = E.dropna(subset=["cls", "I"])
    E = E[E.cls.isin(C.CLASS_ORDER)]
    return E[["city", "cls", "I"]].reset_index(drop=True)


def load_world():
    g = json.loads((C.BASEMAP).read_text())
    rings = []
    for f in g["features"]:
        geom = f["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        for poly in polys:
            rings.append(np.asarray(poly[0]))
    return rings
