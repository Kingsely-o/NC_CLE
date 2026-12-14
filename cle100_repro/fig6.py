"""Manuscript Fig. 6 - geographic coverage, local network
structure, class composition and event-level I_asym by local network class (100
external cities, 2-8 Feb 2026; Singapore reference values from the paper).
Double column (183 mm), no panel titles; explanatory notes are in the caption.

  a  world map of per-city class pies (radius from the event count); enlarged
     insets of Europe and E & SE Asia in a column to the right of the map;
     legend strip below (size key, classes)
  b  per-city alpha median and IQR, cities ranked by median alpha; the rank
     axis is shared with the selected-K strip and with c
  c  class composition of each city's events, same ranking; Singapore bar
  d  event-level I_asym by local network class, in the class order of a and c
     (a nominal order): violins of the events, interquartile range and median,
     and the class mean. Description only: no baseline, no interval on the
     mean, and no lines joining the classes
Output: figs/fig6.pdf/.png/.svg and out/fig6d_class_summary.csv (the numbers of d)
Usage: python fig6.py
"""
import sys

sys.path.insert(0, '.')
import numpy as np
import pandas as pd
from matplotlib import patheffects as pe
from matplotlib.collections import PatchCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch, Polygon, Rectangle, Wedge

import config as C
import figstyle as F
from figstyle import plt
from singapore_ref import SG

S = pd.read_csv(C.OUT / "cities_summary.csv")
S[["lat", "lng"]] = S[["lat", "lng"]].round(4)        # city coordinates, 4 decimals
S["city_name"] = S.city.map(pd.read_csv(C.CITIES_CSV).set_index("city_dir").city_name)
WORLD = F.load_world()
# increasing median meshedness; ties: increasing upper quartile, decreasing zero
# fraction, then alphabetical city name (Supplementary Note 8)
S = S.sort_values(["alpha_med", "alpha_q75", "alpha_zero", "city_name"],
                  ascending=[True, True, False, True]).reset_index(drop=True)
S["rank"] = np.arange(1, len(S) + 1)
N = len(S)
CLS = C.CLASS_ORDER
INK, SOFT = F.INK, "#5f6b77"

# ------------------------------------------------------------------ layout (mm)
W, H = 183.0, 156.1
X0, X1 = 2.5, 180.5                 # content width: map + inset column, legend strip
MAP_EXT = (-175.0, 180.0, -52.0, 82.0)
MAP_X0, MAP_W = X0, 136.0
MAP_K = MAP_W / (MAP_EXT[1] - MAP_EXT[0])                 # mm per degree
MAP_H = MAP_K * (MAP_EXT[3] - MAP_EXT[2])
MAP_Y0 = 102.3
MAP_Y1 = MAP_Y0 + MAP_H             # shared top edge of the map and the inset column
# enlarged insets in a column right of the map, top to bottom. Each is given by
# its west edge and latitude range; the east edge follows from the box so that
# the map fills it at equal aspect. "height" is the frame height in mm (None =
# the rest of the column).
INS_X0, INS_X1 = MAP_X0 + MAP_W + 2.0, X1
INS_GAP, INS_PAD = 1.5, 0.8
INSETS = [
    {"title": "Europe", "west": -14.0, "lat": (33.0, 58.0), "height": 20.8},
    {"title": "E & SE Asia", "west": 92.0, "lat": (-1.0, 43.5), "height": None},
]
INSET_PIE_MM = 1.25                 # inset pies: radius 1.25 mm x (0.25 + sqrt(n/8000)) in both boxes
LEG_Y0, LEG_H = MAP_Y0 - 11.8, 10.6
LB_X0, LB_X1 = 14.0, 112.0          # b, strip, c (shared rank axis)
SG_X0, SG_X1 = 113.6, 117.4         # Singapore column
B_Y0, B_Y1 = 60.3, 87.0
K_Y0, K_Y1 = 56.2, 58.7
C_Y0, C_Y1 = 13.0, 54.0
D_X0, D_X1 = 132.5, 181.0           # d: event-level I_asym by local network class
D_Y0, D_Y1 = 31.0, 87.0
BAR = "#7d8691"                     # d: interquartile range
HALO = [pe.withStroke(linewidth=1.4, foreground="white")]


FALLBACK_MK = dict(marker="o", ms=1.6, mfc="white", mec=INK, mew=0.3, ls="none")


def ax_mm(fig, x0, y0, x1, y1, **kw):
    return fig.add_axes([x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H], **kw)


def radius_deg(n, factor):
    """Event-count sizing of the pies (radius in map degrees)."""
    return factor * (0.25 + np.sqrt(n / 8000.0))


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


# ------------------------------------------------------------------ a
def draw_base(ax, ext):
    ax.add_collection(PatchCollection([Polygon(r, closed=True) for r in WORLD],
                                      facecolor=F.LAND, edgecolor="white", lw=0.25, zorder=0))
    ax.set_xlim(ext[:2]); ax.set_ylim(ext[2:])
    ax.set_aspect("equal", adjustable="box", anchor="C")
    ax.set_axis_off()


def draw_pies(ax, rows, rad_fn):
    """Large pies first so that small cities stay visible on top; rad_fn maps
    the event count to a radius in map degrees."""
    for r in rows.sort_values(["n_events", "city"], ascending=[False, True]).itertuples():
        cnt = np.array([getattr(r, f"n_{c}") for c in CLS], float)
        if cnt.sum() == 0:
            continue
        rad, a0 = rad_fn(r.n_events), 90.0
        for c, share in zip(CLS, cnt / cnt.sum()):
            if share > 0:
                ax.add_patch(Wedge((r.lng, r.lat), rad, a0 - 360 * share, a0,
                                   facecolor=C.CLASS_COLOR[c], edgecolor="white",
                                   lw=0.25, zorder=2))
            a0 -= 360 * share
        ax.add_patch(Circle((r.lng, r.lat), rad, fill=False, edgecolor="white",
                            lw=0.3, zorder=2))


def sg_star(ax, ms):
    ax.plot(SG["lng"], SG["lat"], marker="*", ms=ms, color=F.SG_COLOR, mec="white",
            mew=0.45, ls="none", zorder=4)


def panel_a(fig):
    ax = ax_mm(fig, MAP_X0, MAP_Y0, MAP_X0 + MAP_W, MAP_Y1, zorder=1)
    draw_base(ax, MAP_EXT)
    draw_pies(ax, S, lambda n: radius_deg(n, 4.5))
    sg_star(ax, 6.0)
    ax.annotate("Singapore ref.", (SG["lng"], SG["lat"]), xytext=(4.5, -0.5),
                textcoords="offset points", fontsize=6, color=F.SG_COLOR,
                fontweight="bold", va="center", ha="left", zorder=5)
    y1, shown = MAP_Y1, []
    for cfg in INSETS:
        lon0, (lat0, lat1) = cfg["west"], cfg["lat"]
        h = y1 - MAP_Y0 if cfg["height"] is None else cfg["height"]
        y0 = y1 - h
        frame = ax_mm(fig, INS_X0, y0, INS_X1, y1, zorder=5)
        frame.set_facecolor("white")
        frame.set_xticks([]); frame.set_yticks([])
        for sp in frame.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.4); sp.set_edgecolor(SOFT); sp.set_linestyle((0, (2, 1.5)))
        iw, ih = INS_X1 - INS_X0 - 2 * INS_PAD, h - 2 * INS_PAD
        k = ih / (lat1 - lat0)                   # mm per degree in the inset
        lon1 = lon0 + iw / k                     # the map fills the box at equal aspect
        ia = ax_mm(fig, INS_X0 + INS_PAD, y0 + INS_PAD, INS_X1 - INS_PAD, y1 - INS_PAD, zorder=6)
        draw_base(ia, (lon0, lon1, lat0, lat1))
        inside = S[S.lng.between(lon0, lon1) & S.lat.between(lat0, lat1)]
        draw_pies(ia, inside, lambda n, k=k: radius_deg(n, INSET_PIE_MM) / k)
        if lon0 <= SG["lng"] <= lon1 and lat0 <= SG["lat"] <= lat1:
            sg_star(ia, 5)
        ia.text(0.5 / iw, 1 - 0.2 / ih, cfg["title"], transform=ia.transAxes, fontsize=6.2,
                va="top", ha="left", color=INK, zorder=7, path_effects=HALO)
        shown.append(f"{cfg['title']}: lon {lon0:g} to {lon1:.1f}, lat {lat0:g} to {lat1:g}, "
                     f"{k:.3f} mm/deg, {len(inside)} cities")
        y1 = y0 - INS_GAP
    F.panel_label_fig(fig, 1.2 / W, (H - 2.0) / H, "a")
    legend_strip(fig)
    return shown


def legend_strip(fig):
    """Strip under the map: size key (pie sizes of the main map) and the six
    class colours in a two-row grid; entries are laid out from measured text
    widths and the strip is centred on the content width (map and inset
    column)."""
    sw = X1 - X0
    lg = ax_mm(fig, X0, LEG_Y0, X1, LEG_Y0 + LEG_H)
    lg.set_xlim(0, sw); lg.set_ylim(0, LEG_H); lg.set_aspect("equal")
    clean(lg)
    yc, rend = LEG_H / 2, fig.canvas.get_renderer()
    items = []                                  # (kind, payload, width mm)

    def text_w(s, fs):
        t = lg.text(0, 0, s, fontsize=fs)
        w = t.get_window_extent(rend).width / fig.dpi * 25.4
        t.remove()
        return w

    def add(kind, payload, w):
        items.append((kind, payload, w))

    add("text", ("Events per city", 6, INK), text_w("Events per city", 6) + 1.8)
    for n in (500, 2000, 8000):
        r = radius_deg(n, 4.5) * MAP_K
        add("size", (n, r), 2 * r + 0.7 + text_w(f"{n:,}", 5.6) + 1.8)
    add("rule", None, 5.0)
    colw = max(text_w(c, 5.8) for c in CLS) + 2.2 + 0.8 + 6.0
    add("grid", None, 3 * colw)
    total = sum(w for *_, w in items)
    if total > sw - 2:
        raise SystemExit(f"legend strip too wide: {total:.1f} mm")
    x = (sw - total) / 2
    for kind, p, w in items:
        if kind == "text":
            lg.text(x, yc, p[0], fontsize=p[1], ha="left", va="center", color=p[2])
        elif kind == "size":
            n, r = p
            lg.add_patch(Circle((x + r, yc), r, facecolor="#cfd5db", edgecolor="#7d8792", lw=0.4))
            lg.text(x + 2 * r + 0.7, yc, f"{n:,}", fontsize=6.2, ha="left", va="center", color=INK)
        elif kind == "rule":
            lg.plot([x + w / 2 - 0.6] * 2, [1.2, LEG_H - 1.2], color="#c3cad2", lw=0.5)
        elif kind == "grid":
            for i, c in enumerate(CLS):
                cx, cy = x + (i % 3) * colw, yc + (2.4 if i < 3 else -2.4)
                lg.add_patch(Circle((cx + 1.1, cy), 1.1, facecolor=C.CLASS_COLOR[c], lw=0))
                lg.text(cx + 3.0, cy, c, fontsize=6.2, ha="left", va="center", color=INK)
        x += w


# ------------------------------------------------------------------ b, strips, c
def rank_axis(ax, labels):
    ax.set_xlim(0.4, N + 0.6)
    ax.set_xticks([1, 25, 50, 75, 100] if N >= 100 else [1, N // 2, N])
    if not labels:
        ax.tick_params(axis="x", labelbottom=False)


def panel_b(fig):
    ax = ax_mm(fig, LB_X0, B_Y0, LB_X1, B_Y1)
    x = S["rank"].to_numpy()
    ax.vlines(x, S.alpha_q25, S.alpha_q75, color="#b7c1cb", lw=0.7, zorder=1)
    ax.plot(x, S.alpha_med, "o", ms=1.9, color=F.NAVY, mec="none", zorder=2)
    rank_axis(ax, labels=False)
    top = float(np.nanmax(S.alpha_q75)) * 1.06
    ax.set_ylim(-0.012, top)
    ax.set_ylabel("Local meshedness, α\n(median, IQR)")
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    # keys in the empty upper left (low-alpha cities), laid out in mm
    bw, bh = LB_X1 - LB_X0, B_Y1 - B_Y0
    fs, sw, sh = 6.2, 2.9, 2.5                     # font, swatch width/height (mm)

    def at(x, y):
        return x / bw, y / bh

    def swatch(x, y, **kw):
        ax.add_patch(Rectangle(at(x, y - sh / 2), sw / bw, sh / bh, transform=ax.transAxes,
                               clip_on=False, **kw))

    def label(x, y, s, **kw):
        ax.text(*at(x, y), s, transform=ax.transAxes, fontsize=fs, va="center",
                color=INK, **kw)

    xk, yk = 1.9, bh - 1.9
    label(xk, yk, "Local K")
    for i, k in enumerate(range(3, 9)):
        xx = xk + 8.2 + i * 3.3
        swatch(xx, yk, facecolor=F.K_COLORS[k], lw=0)
        label(xx + sw / 2, yk - 2.6, str(k), ha="center")
    xf = xk + 8.2 + 6 * 3.3 + 1.9
    swatch(xf, yk, facecolor=F.K_COLORS[6], lw=0)
    ax.plot(*at(xf + sw / 2, yk), transform=ax.transAxes, **FALLBACK_MK)
    label(xf + 3.9, yk, "fallback rule")
    xn = xf + 17.0
    swatch(xn, yk, facecolor=F.NA_COLOR, edgecolor="#b5bcc4", lw=0.3)
    label(xn + 3.9, yk, "no state model")
    # Singapore column: the paper's meshedness median and IQR (street graph)
    sb = ax_mm(fig, SG_X0, B_Y0, SG_X1, B_Y1)
    sb.set_ylim(ax.get_ylim()); sb.set_xlim(0, 1); clean(sb)
    sb.vlines(0.5, *SG["alpha_iqr"], color=F.SG_COLOR, lw=0.7)
    sb.plot([0.5], [SG["alpha_median"]], "o", ms=1.9, mec="none", color=F.SG_COLOR)
    return ax


def strips(fig):
    x = S["rank"].to_numpy()
    ak = ax_mm(fig, LB_X0, K_Y0, LB_X1, K_Y1)
    for xi, k, fb in zip(x, S.k_star, S.k_fallback.eq(True)):
        if pd.notna(k):
            ak.add_patch(Rectangle((xi - 0.5, 0), 1, 1, facecolor=F.K_COLORS[int(k)], lw=0))
            if bool(fb):
                ak.plot([xi], [0.5], **FALLBACK_MK)
        else:
            ak.add_patch(Rectangle((xi - 0.45, 0.05), 0.9, 0.9, facecolor=F.NA_COLOR,
                                   edgecolor="#b5bcc4", lw=0.3))
    ak.set_ylim(0, 1); rank_axis(ak, labels=False); clean(ak)
    ak.text(-0.012, 0.5, "Local K", transform=ak.transAxes, fontsize=6.2, ha="right",
            va="center", color=INK)
    # Singapore column (paper values)
    sk = ax_mm(fig, SG_X0, K_Y0, SG_X1, K_Y1)
    sk.add_patch(Rectangle((0, 0), 1, 1, facecolor=F.K_COLORS[SG["k_star"]], lw=0))
    sk.plot([0.5], [0.5], **FALLBACK_MK)                            # paper: fallback rule
    sk.set_xlim(0, 1); sk.set_ylim(0, 1); clean(sk)


def panel_c(fig):
    ax = ax_mm(fig, LB_X0, C_Y0, LB_X1, C_Y1)
    tot = S[[f"n_{c}" for c in CLS]].sum(1).replace(0, np.nan)
    bottom = np.zeros(N)
    x = S["rank"].to_numpy()
    for c in CLS:
        h = (S[f"n_{c}"] / tot * 100).fillna(0).to_numpy()
        ax.bar(x, h, bottom=bottom, width=0.84, color=C.CLASS_COLOR[c], lw=0)
        bottom += h
    rank_axis(ax, labels=True)
    ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Share of classified events (%)")
    ax.set_xlabel("City rank by median local meshedness, α")
    sg = ax_mm(fig, SG_X0, C_Y0, SG_X1, C_Y1)
    b = 0.0
    for c in CLS:
        h = SG["class_share"].get(c, 0.0) * 100     # five classes; Tributary set aside
        if h > 0:
            sg.bar([0], [h], bottom=b, width=1.0, color=C.CLASS_COLOR[c], lw=0)
        b += h
    sg.set_xlim(-0.5, 0.5); sg.set_ylim(0, 100); clean(sg)
    sg.text(0.5, -0.025, "SG\nref.", transform=sg.transAxes, fontsize=6.2, ha="center",
            va="top", color=F.SG_COLOR, linespacing=1.0)
    return ax


def kde01(x, grid, bw=0.04):
    """Gaussian KDE on [0, 1], reflected at both bounds."""
    z = np.concatenate([x, -x, 2 - x])
    h, e = np.histogram(z, bins=2400, range=(-1, 2))
    c = 0.5 * (e[1:] + e[:-1])
    k = np.exp(-0.5 * ((grid[:, None] - c[None, :]) / bw) ** 2)
    return (k * h[None, :]).sum(1) / (len(x) * bw * np.sqrt(2 * np.pi))


def lighten(hex_colour, f):
    rgb = np.array([int(hex_colour[i:i + 2], 16) for i in (1, 3, 5)]) / 255
    return tuple(1 - f * (1 - rgb))


def panel_d(fig):
    """Event-level I_asym by local network class, in the class order of a and c
    (a nominal order; no lines join the classes). Violins (KDE, bandwidth 0.04,
    reflected at 0 and 1, scaled to equal maximum width) in the class colours,
    interquartile range with white median, and the class mean. Description
    only: no baseline and no interval on the mean. All classified events with
    an event-level index at the city's selected K."""
    d = F.load_event_class_iasym()
    ax = ax_mm(fig, D_X0, D_Y0, D_X1, D_Y1)
    grid = np.linspace(0, 1, 401)
    rows = []

    def stats(name, sel):
        x = d.I.to_numpy()[sel]
        q1, med, q3 = np.quantile(x, [0.25, 0.5, 0.75])
        rows.append(dict(cls=name, n_events=len(x), n_cities=d.city[sel].nunique(), mean=x.mean(),
                         sd=x.std(ddof=1), q25=q1, median=med, q75=q3,
                         share_one=np.isclose(x, 1).mean()))
        return x, q1, med, q3

    for i, c in enumerate(CLS):
        x, q1, med, q3 = stats(c, (d.cls == c).to_numpy())
        dens = kde01(x, grid)
        w = 0.42 * dens / dens.max()
        ax.fill_betweenx(grid, i - w, i + w, color=lighten(C.CLASS_COLOR[c], 0.45),
                         ec=C.CLASS_COLOR[c], lw=0.35, zorder=1)
        ax.plot([i, i], [q1, q3], color=BAR, lw=1.8, solid_capstyle="butt", zorder=2)
        ax.plot([i - 0.11, i + 0.11], [med, med], color="white", lw=0.9, solid_capstyle="butt", zorder=6)
        ax.plot([i], [x.mean()], "o", color=INK, ms=2.2, zorder=5)
    stats("All", np.ones(len(d), bool))
    ax.set_xlim(-0.6, len(CLS) - 0.4)
    ax.set_ylim(-0.01, 1.01)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticks(range(len(CLS)))
    ax.set_xticklabels(CLS, rotation=35, ha="right", rotation_mode="anchor", fontsize=6.2)
    for t, c in zip(ax.get_xticklabels(), CLS):
        t.set_color(C.CLASS_COLOR[c])
    ax.set_xlabel("Local network class", labelpad=1.5)
    ax.set_ylabel("Event-level $I_{\\mathrm{asym}}$")
    hs = [Patch(facecolor="#e6e9ec", edgecolor="#8a939e", lw=0.35, label="Event density"),
          Line2D([], [], color=BAR, lw=1.8, label="IQR (white: median)"),
          Line2D([], [], color=INK, marker="o", ms=2.2, lw=0, label="Class mean")]
    lax = ax_mm(fig, D_X0 - 10.0, 3.5, D_X1, 15.5)
    clean(lax)
    lax.legend(handles=hs, loc="center", ncol=2, fontsize=6.2, frameon=False, handlelength=1.6,
               handletextpad=0.4, columnspacing=0.9, labelspacing=0.45)
    return pd.DataFrame(rows)


def main():
    C.FIGS.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(W * F.MM, H * F.MM))
    shown = panel_a(fig)
    panel_b(fig)
    strips(fig)
    panel_c(fig)
    r = panel_d(fig)
    for s, x, y in (("b", 1.2, B_Y1 + 2.6), ("c", 1.2, C_Y1 + 2.0), ("d", D_X0 - 12.5, B_Y1 + 2.6)):
        F.panel_label_fig(fig, x / W, y / H, s)
    print("a insets:", *shown, sep="\n  ")
    print("d:")
    print(r.round(4).to_string(index=False))
    r.to_csv(C.OUT / "fig6d_class_summary.csv", index=False, float_format="%.6f")
    for ext in ("pdf", "png", "svg"):
        fig.savefig(C.FIGS / f"fig6.{ext}")
    print(f"saved {C.FIGS.relative_to(C.ROOT)}/fig6.pdf/.png/.svg and "
          f"{C.OUT.relative_to(C.ROOT)}/fig6d_class_summary.csv "
          f"({N} cities, {W:.0f} x {H:.1f} mm)")


if __name__ == "__main__":
    main()
