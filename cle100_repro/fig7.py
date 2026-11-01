"""Fig. 7 (manuscript Fig. 6) - geographic coverage, local network structure and class
composition (100 external cities, 2-8 Feb 2026; Singapore reference from the
paper). Nature Communications double column (183 mm), no panel
titles; explanatory notes are in the manuscript caption, not in the panels.

  a  world map of per-city class pies (radius from the event count) with
     Europe and E & SE Asia insets set into the empty Arctic band;
     legend strip below the map (size key, classes, Singapore)
  b  per-city alpha median and IQR, cities ranked by median alpha; the rank
     axis is shared with the Local-K and Corridor-Gridded strips and with c
  c  class composition of each city's events, same ranking; Singapore bar
Output: figs/fig7.pdf/.png/.svg
Usage: python fig7.py
"""
import sys

sys.path.insert(0, '.')
import numpy as np
import pandas as pd
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle, Polygon, Rectangle, Wedge

import config as C
import figstyle as F
from figstyle import plt
from singapore_ref import SG

S = pd.read_csv(C.OUT / "cities_summary.csv")
S = S[(S.status == "ok") & (S.rank_events <= C.NCITY)].reset_index(drop=True)
WORLD = F.load_world()
S = S.sort_values(["alpha_med", "alpha_q75", "alpha_zero", "city"],
                  ascending=[True, True, False, True]).reset_index(drop=True)
S["rank"] = np.arange(1, len(S) + 1)
N = len(S)
CLS = C.CLASS_ORDER
INK, SOFT = F.INK, "#5f6b77"

# ------------------------------------------------------------------ layout (mm)
W, H = 183.0, 180.5
MAP_EXT = (-175.0, 180.0, -52.0, 82.0)
MAP_X0, MAP_W = 2.5, 178.0
MAP_K = MAP_W / (MAP_EXT[1] - MAP_EXT[0])                 # mm per degree
MAP_H = MAP_K * (MAP_EXT[3] - MAP_EXT[2])
MAP_Y0 = H - 11.0 - MAP_H
INSET_TOP = H - 2.5
# zooms sit in the Arctic band (no city north of 46 N east of 44 E); boxes
# are given in main-map degrees (left, right, bottom) and run up to INSET_TOP
INSETS = {
    "Europe": {"box": (54.0, 130.5, 46.0), "extent": (-8.0, 32.0, 33.0, 57.0),
               "title": "Europe"},
    "East Asia": {"box": (133.0, 180.0, 46.0), "extent": (98.0, 143.0, -1.0, 43.5),
                  "title": "E & SE Asia"},
}
INSET_PIE_MM = 1.25                 # zoom pies: radius 1.25 mm x (0.25 + sqrt(n/8000)) in both boxes
LEG_Y0, LEG_H = MAP_Y0 - 9.5, 8.0
LB_X0, LB_X1 = 14.0, 172.0          # b, strips, c (shared rank axis)
SG_X0, SG_X1 = 173.6, 177.4         # Singapore column
B_Y0, B_Y1 = 60.3, 87.0
K_Y0, K_Y1 = 56.2, 58.7
E_Y0, E_Y1 = 52.8, 55.3
C_Y0, C_Y1 = 13.0, 50.0


FALLBACK_MK = dict(marker="o", ms=1.6, mfc="white", mec=INK, mew=0.3, ls="none")


def ax_mm(fig, x0, y0, x1, y1, **kw):
    return fig.add_axes([x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H], **kw)


def map_xy(lon, lat):
    return (MAP_X0 + (lon - MAP_EXT[0]) * MAP_K, MAP_Y0 + (lat - MAP_EXT[2]) * MAP_K)


def radius_deg(n, factor):
    """Event-count sizing of the pies (map degrees), as in the 7a design."""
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
    ax = ax_mm(fig, MAP_X0, MAP_Y0, MAP_X0 + MAP_W, MAP_Y0 + MAP_H, zorder=1)
    draw_base(ax, MAP_EXT)
    draw_pies(ax, S, lambda n: radius_deg(n, 4.5))
    sg_star(ax, 6.5)
    ax.annotate("Singapore ref.", (SG["lng"], SG["lat"]), xytext=(5, -0.5),
                textcoords="offset points", fontsize=6, color=F.SG_COLOR,
                fontweight="bold", va="center", ha="left", zorder=5)
    for name, cfg in INSETS.items():
        x0, x1, yb = cfg["box"]
        e = cfg["extent"]
        bx0, by0 = map_xy(x0, yb)
        bx1, _ = map_xy(x1, yb)
        frame = ax_mm(fig, bx0, by0, bx1, INSET_TOP, zorder=5)
        frame.set_facecolor("white")
        frame.set_xticks([]); frame.set_yticks([])
        for sp in frame.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.4); sp.set_edgecolor(SOFT); sp.set_linestyle((0, (2, 1.5)))
        frame.text(1.2 / (bx1 - bx0), 1 - 0.8 / (INSET_TOP - by0), cfg["title"],
                   transform=frame.transAxes, fontsize=5.8, va="top", ha="left", color=INK)
        ia = ax_mm(fig, bx0 + 0.8, by0 + 0.8, bx1 - 0.8, INSET_TOP - 3.4, zorder=6)
        draw_base(ia, e)
        # mm per degree of the equal-aspect zoom inside its box
        k_in = min((bx1 - bx0 - 1.6) / (e[1] - e[0]), (INSET_TOP - 3.4 - by0 - 0.8) / (e[3] - e[2]))
        inside = S[S.lng.between(e[0], e[1]) & S.lat.between(e[2], e[3])]
        draw_pies(ia, inside, lambda n, k_in=k_in: radius_deg(n, INSET_PIE_MM) / k_in)
        if e[0] <= SG["lng"] <= e[1] and e[2] <= SG["lat"] <= e[3]:
            sg_star(ia, 5)
    check_insets(fig, ax)
    F.panel_label_fig(fig, 1.2 / W, (H - 2.0) / H, "a")
    legend_strip(fig)


def check_insets(fig, ax):
    """No main-map pie may sit under a zoom box (the design's occlusion rule)."""
    hit = []
    for r in S.itertuples():
        rad = radius_deg(r.n_events, 4.5)
        for cfg in INSETS.values():
            x0, x1, yb = cfg["box"]
            if r.lng + rad > x0 and r.lng - rad < x1 and r.lat + rad > yb:
                hit.append(r.city)
    if hit:
        raise SystemExit(f"zoom boxes cover main-map cities: {hit}")


def legend_strip(fig):
    """One row under the map: size key (main-map scale, in mm), class colours,
    Singapore marker; entries are spaced by their measured text widths and
    the row is centred on the map."""
    lg = ax_mm(fig, MAP_X0, LEG_Y0, MAP_X0 + MAP_W, LEG_Y0 + LEG_H)
    lg.set_xlim(0, MAP_W); lg.set_ylim(0, LEG_H); lg.set_aspect("equal")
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
    add("rule", None, 3.2)
    add("text", ("Road-network class", 6, INK), text_w("Road-network class", 6) + 1.8)
    for c in CLS:
        add("cls", c, 2.2 + 0.8 + text_w(c, 5.8) + 1.9)
    add("rule", None, 3.2)
    add("sg", None, 2.6 + text_w("Singapore ref.", 5.8))
    total = sum(w for *_, w in items)
    if total > MAP_W - 2:
        raise SystemExit(f"legend strip too wide: {total:.1f} mm")
    x = (MAP_W - total) / 2
    for kind, p, w in items:
        if kind == "text":
            lg.text(x, yc, p[0], fontsize=p[1], ha="left", va="center", color=p[2])
        elif kind == "size":
            n, r = p
            lg.add_patch(Circle((x + r, yc), r, facecolor="#cfd5db", edgecolor="#7d8792", lw=0.4))
            lg.text(x + 2 * r + 0.7, yc, f"{n:,}", fontsize=5.6, ha="left", va="center", color=INK)
        elif kind == "rule":
            lg.plot([x + w / 2 - 0.6] * 2, [1.2, LEG_H - 1.2], color="#c3cad2", lw=0.5)
        elif kind == "cls":
            lg.add_patch(Circle((x + 1.1, yc), 1.1, facecolor=C.CLASS_COLOR[p], lw=0))
            lg.text(x + 3.0, yc, p, fontsize=5.8, ha="left", va="center", color=INK)
        elif kind == "sg":
            lg.plot([x + 0.9], [yc], marker="*", ms=6, color=F.SG_COLOR, mec="white", mew=0.4)
            lg.text(x + 2.6, yc, "Singapore ref.", fontsize=5.8, ha="left", va="center",
                    color=F.SG_COLOR)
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
    fs, sw, sh = 5.6, 2.9, 2.5                     # font, swatch width/height (mm)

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
    ye = yk - 6.7
    label(xk, ye, "C–G")
    for xx, fc, lab in ((xk + 8.2, F.ELIG, "eligible"), (xk + 19.9, F.NOT_ELIG, "not eligible")):
        swatch(xx, ye, facecolor=fc, lw=0)
        label(xx + 3.9, ye, lab)
    # Singapore column: the paper's class medians of alpha (street graph)
    sb = ax_mm(fig, SG_X0, B_Y0, SG_X1, B_Y1)
    sb.set_ylim(ax.get_ylim()); sb.set_xlim(0, 1); clean(sb)
    cm = list(SG["alpha_class_median"].values())
    sb.vlines(0.5, min(cm), max(cm), color=F.SG_COLOR, lw=0.7)
    sb.plot([0.5] * len(cm), cm, "o", ms=1.9, mec="none", color=F.SG_COLOR)
    return ax


def strips(fig):
    x = S["rank"].to_numpy()
    ak = ax_mm(fig, LB_X0, K_Y0, LB_X1, K_Y1)
    for xi, k, fb in zip(x, S.k_star, S.k_fallback.fillna(False)):
        if pd.notna(k):
            ak.add_patch(Rectangle((xi - 0.5, 0), 1, 1, facecolor=F.K_COLORS[int(k)], lw=0))
            if bool(fb):
                ak.plot([xi], [0.5], **FALLBACK_MK)
        else:
            ak.add_patch(Rectangle((xi - 0.45, 0.05), 0.9, 0.9, facecolor=F.NA_COLOR,
                                   edgecolor="#b5bcc4", lw=0.3))
    ae = ax_mm(fig, LB_X0, E_Y0, LB_X1, E_Y1)
    for xi, e in zip(x, S.eligible_cg):
        ae.add_patch(Rectangle((xi - 0.5, 0), 1, 1, facecolor=F.ELIG if e else F.NOT_ELIG,
                               edgecolor="white", lw=0.25))
    for a, lab in ((ak, "Local K"), (ae, "C–G")):
        a.set_ylim(0, 1); rank_axis(a, labels=False); clean(a)
        a.text(-0.012, 0.5, lab, transform=a.transAxes, fontsize=5.6, ha="right",
               va="center", color=INK)
    # Singapore column (paper values)
    sk = ax_mm(fig, SG_X0, K_Y0, SG_X1, K_Y1)
    sk.add_patch(Rectangle((0, 0), 1, 1, facecolor=F.K_COLORS[SG["k_star"]], lw=0))
    sk.plot([0.5], [0.5], **FALLBACK_MK)                            # paper: fallback rule
    se = ax_mm(fig, SG_X0, E_Y0, SG_X1, E_Y1)
    se.add_patch(Rectangle((0, 0), 1, 1, facecolor=F.ELIG, lw=0))
    for a in (sk, se):
        a.set_xlim(0, 1); a.set_ylim(0, 1); clean(a)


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
    ax.set_ylabel("Share of events (%)")
    ax.set_xlabel("City rank by median local meshedness, α")
    sg = ax_mm(fig, SG_X0, C_Y0, SG_X1, C_Y1)
    b = 0.0
    for c in CLS:
        h = SG["class_share"].get(c, 0.0) * 100     # paper: five classes, tributary set aside
        if h > 0:
            sg.bar([0], [h], bottom=b, width=1.0, color=C.CLASS_COLOR[c], lw=0)
        b += h
    sg.set_xlim(-0.5, 0.5); sg.set_ylim(0, 100); clean(sg)
    sg.text(0.5, -0.025, "SG\nref.", transform=sg.transAxes, fontsize=5.6, ha="center",
            va="top", color=F.SG_COLOR, linespacing=1.0)
    return ax


def main():
    C.FIGS.mkdir(exist_ok=True)
    fig = plt.figure(figsize=(W * F.MM, H * F.MM))
    panel_a(fig)
    panel_b(fig)
    strips(fig)
    panel_c(fig)
    for s, x, y in (("b", 1.2, B_Y1 + 2.6), ("c", 1.2, C_Y1 + 2.0)):
        F.panel_label_fig(fig, x / W, y / H, s)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(C.FIGS / f"fig7.{ext}")
    print(f"saved {C.FIGS.relative_to(C.ROOT)}/fig7.pdf/.png/.svg "
          f"({N} cities, variant '{C.VARIANT or 'main'}', {W:.0f} x {H:.0f} mm)")


if __name__ == "__main__":
    main()
