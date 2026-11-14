"""Current manuscript Fig. 6: coverage, structural range and class coverage.
Three panels at the current manuscript width (162 mm); Singapore references
are exported from the current local event table. No dominance comparison.

  a  world map of per-city class pies (radius from the event count) with
     Europe and E & SE Asia zooms set into the empty Arctic band, after the
     stand-alone 7a design of 2026-10-28 (archive/plot_fig7a_reference.py);
     legend strip below the map (size key, classes, Singapore)
  b  per-city alpha median and IQR, cities ranked by median alpha; the rank
     axis is shared with the Local-K strip and with c
  c  class composition of each city's events, same ranking; Singapore bar
Original source filename: fig7.py (before the manuscript renumbering).
Output: output/fig6_city_coverage.pdf/.png/.svg
Entry point: python render_current_artwork.py --figure 6
"""

import numpy as np
import pandas as pd
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle, Polygon, Rectangle, Wedge

from . import config as C
from . import figstyle as F
from .figstyle import plt
from .singapore_ref import SG

S = pd.read_csv(C.OUT / "cities_summary.csv")
S = S[(S.status == "ok") & (S.rank_events <= C.NCITY)].reset_index(drop=True)
WORLD = F.load_world()
S = S.sort_values(
    ["alpha_med", "alpha_q75", "alpha_zero", "city"],
    ascending=[True, True, False, True],
).reset_index(drop=True)
S["rank"] = np.arange(1, len(S) + 1)
N = len(S)
CLS = C.CLASS_ORDER
INK, SOFT = F.INK, "#5f6b77"

# ------------------------------------------------------------------ layout (mm)
W, H = 162.0, 157.0
MAP_EXT = (-175.0, 180.0, -52.0, 82.0)
MAP_X0, MAP_W = 2.5, 157.0
MAP_K = MAP_W / (MAP_EXT[1] - MAP_EXT[0])  # mm per degree
MAP_H = MAP_K * (MAP_EXT[3] - MAP_EXT[2])
MAP_Y0 = H - 10.0 - MAP_H
INSET_TOP = H - 2.5
# zooms sit in the Arctic band (no city north of 46 N east of 44 E); boxes
# are given in main-map degrees (left, right, bottom) and run up to INSET_TOP
INSETS = {
    "Europe": {
        "box": (54.0, 130.5, 46.0),
        "extent": (-8.0, 32.0, 33.0, 57.0),
        "title": "Europe",
    },
    "East Asia": {
        "box": (133.0, 180.0, 46.0),
        "extent": (98.0, 143.0, -1.0, 43.5),
        "title": "E & SE Asia",
    },
}
INSET_PIE_MM = 1.25  # zoom pies: radius 1.25 mm x (0.25 + sqrt(n/8000)) in both boxes
LEG_Y0, LEG_H = MAP_Y0 - 10.5, 9.5
LB_X0, LB_X1 = 13.0, 149.0  # b and c share all 100 city columns
SG_X0, SG_X1 = 152.0, 156.0  # independently plotted Singapore reference
B_Y0, B_Y1 = 47.0, 74.0
K_Y0, K_Y1 = 43.0, 45.1
C_Y0, C_Y1 = 12.5, 40.1


FALLBACK_MK = dict(marker="o", ms=1.6, mfc="white", mec=INK, mew=0.3, ls="none")


def ax_mm(fig, x0, y0, x1, y1, **kw):
    return fig.add_axes([x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H], **kw)


def map_xy(lon, lat):
    return (MAP_X0 + (lon - MAP_EXT[0]) * MAP_K, MAP_Y0 + (lat - MAP_EXT[2]) * MAP_K)


def radius_deg(n, factor):
    """Event-count sizing of the pies (map degrees), as in the 7a design."""
    return factor * (0.25 + np.sqrt(n / 8000.0))


def clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


# ------------------------------------------------------------------ a
def draw_base(ax, ext):
    ax.add_collection(
        PatchCollection(
            [Polygon(r, closed=True) for r in WORLD],
            facecolor=F.LAND,
            edgecolor="white",
            lw=0.25,
            zorder=0,
        )
    )
    ax.set_xlim(ext[:2])
    ax.set_ylim(ext[2:])
    ax.set_aspect("equal", adjustable="box", anchor="C")
    ax.set_axis_off()


def draw_pies(ax, rows, rad_fn):
    """Large pies first so that small cities stay visible on top; rad_fn maps
    the event count to a radius in map degrees."""
    for r in rows.sort_values(
        ["n_events", "city"], ascending=[False, True]
    ).itertuples():
        cnt = np.array([getattr(r, f"n_{c}") for c in CLS], float)
        if cnt.sum() == 0:
            continue
        rad, a0 = rad_fn(r.n_events), 90.0
        for c, share in zip(CLS, cnt / cnt.sum()):
            if share > 0:
                ax.add_patch(
                    Wedge(
                        (r.lng, r.lat),
                        rad,
                        a0 - 360 * share,
                        a0,
                        facecolor=C.CLASS_COLOR[c],
                        edgecolor="white",
                        lw=0.25,
                        zorder=2,
                    )
                )
            a0 -= 360 * share
        ax.add_patch(
            Circle((r.lng, r.lat), rad, fill=False, edgecolor="white", lw=0.3, zorder=2)
        )


def sg_star(ax, ms):
    ax.plot(
        SG["lng"],
        SG["lat"],
        marker="*",
        ms=ms,
        color=F.SG_COLOR,
        mec="white",
        mew=0.45,
        ls="none",
        zorder=4,
    )


def panel_a(fig):
    ax = ax_mm(fig, MAP_X0, MAP_Y0, MAP_X0 + MAP_W, MAP_Y0 + MAP_H, zorder=1)
    draw_base(ax, MAP_EXT)
    draw_pies(ax, S, lambda n: radius_deg(n, 4.5))
    sg_star(ax, 6.5)
    ax.annotate(
        "Singapore ref.",
        (SG["lng"], SG["lat"]),
        xytext=(5, -0.5),
        textcoords="offset points",
        fontsize=6,
        color=F.SG_COLOR,
        fontweight="bold",
        va="center",
        ha="left",
        zorder=5,
    )
    for name, cfg in INSETS.items():
        x0, x1, yb = cfg["box"]
        e = cfg["extent"]
        bx0, by0 = map_xy(x0, yb)
        bx1, _ = map_xy(x1, yb)
        frame = ax_mm(fig, bx0, by0, bx1, INSET_TOP, zorder=5)
        frame.set_facecolor("white")
        frame.set_xticks([])
        frame.set_yticks([])
        for sp in frame.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.4)
            sp.set_edgecolor(SOFT)
            sp.set_linestyle((0, (2, 1.5)))
        frame.text(
            1.2 / (bx1 - bx0),
            1 - 0.8 / (INSET_TOP - by0),
            cfg["title"],
            transform=frame.transAxes,
            fontsize=5.8,
            va="top",
            ha="left",
            color=INK,
        )
        ia = ax_mm(fig, bx0 + 0.8, by0 + 0.8, bx1 - 0.8, INSET_TOP - 3.4, zorder=6)
        draw_base(ia, e)
        # mm per degree of the equal-aspect zoom inside its box
        k_in = min(
            (bx1 - bx0 - 1.6) / (e[1] - e[0]),
            (INSET_TOP - 3.4 - by0 - 0.8) / (e[3] - e[2]),
        )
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
    """Two compact rows keep map keys readable at the actual print width."""
    lg = ax_mm(fig, MAP_X0, LEG_Y0, MAP_X0 + MAP_W, LEG_Y0 + LEG_H)
    lg.set_xlim(0, MAP_W)
    lg.set_ylim(0, LEG_H)
    lg.set_aspect("equal")
    clean(lg)
    lg.text(1, 7.7, "Events per city", fontsize=6.5, ha="left", va="center")
    for n, x in zip((500, 2000, 8000), (26, 42, 61)):
        r = radius_deg(n, 4.5) * MAP_K
        lg.add_patch(
            Circle((x, 5), r, facecolor="#cfd5db", edgecolor="#7d8792", lw=0.4)
        )
        lg.text(x + r + 1.0, 5, f"{n:,}", fontsize=6.5, ha="left", va="center")
    lg.plot([80, 80], [0.8, 9], color="#c3cad2", lw=0.5)
    for i, c in enumerate(CLS):
        x, y = 84 + (i % 3) * 24.0, 7.1 - (i // 3) * 4.5
        lg.add_patch(Circle((x + 1, y), 0.95, facecolor=C.CLASS_COLOR[c], lw=0))
        lg.text(x + 3, y, c, fontsize=6.5, ha="left", va="center")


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
    # keys in the empty upper left (low-alpha cities)
    fs, xk, yk = 6.0, 0.02, 0.93
    ax.text(
        xk, yk, "Local K", transform=ax.transAxes, fontsize=fs, va="center", color=INK
    )
    for i, k in enumerate(range(3, 9)):
        xx = xk + 0.085 + i * 0.034
        ax.add_patch(
            Rectangle(
                (xx, yk - 0.045),
                0.03,
                0.09,
                transform=ax.transAxes,
                facecolor=F.K_COLORS[k],
                lw=0,
                clip_on=False,
            )
        )
        ax.text(
            xx + 0.015,
            yk - 0.1,
            str(k),
            transform=ax.transAxes,
            fontsize=5,
            ha="center",
            va="top",
            color=INK,
        )
    xf = xk + 0.085 + 6 * 0.034 + 0.02
    ax.add_patch(
        Rectangle(
            (xf, yk - 0.045),
            0.03,
            0.09,
            transform=ax.transAxes,
            facecolor=F.K_COLORS[6],
            lw=0,
        )
    )
    ax.plot([xf + 0.015], [yk], transform=ax.transAxes, **FALLBACK_MK)
    ax.text(
        xf + 0.04,
        yk,
        "fallback rule",
        transform=ax.transAxes,
        fontsize=fs,
        va="center",
        color=INK,
    )
    xn = xf + 0.175
    ax.add_patch(
        Rectangle(
            (xn, yk - 0.045),
            0.03,
            0.09,
            transform=ax.transAxes,
            facecolor=F.NA_COLOR,
            edgecolor="#b5bcc4",
            lw=0.3,
        )
    )
    ax.text(
        xn + 0.04,
        yk,
        "no state model",
        transform=ax.transAxes,
        fontsize=fs,
        va="center",
        color=INK,
    )
    # Same event-level median/IQR statistic, separate measurement source/window.
    sb = ax_mm(fig, SG_X0, B_Y0, SG_X1, B_Y1)
    sb.set_ylim(ax.get_ylim())
    sb.set_xlim(0, 1)
    clean(sb)
    sb.vlines(0.5, SG["alpha_q25"], SG["alpha_q75"], color=F.SG_COLOR, lw=0.8)
    sb.plot([0.5], [SG["alpha_med"]], "o", ms=2.6, mec="none", color=F.SG_COLOR)
    return ax


def strips(fig):
    x = S["rank"].to_numpy()
    ak = ax_mm(fig, LB_X0, K_Y0, LB_X1, K_Y1)
    for xi, k, fb in zip(x, S.k_star, S.k_fallback.eq(True)):
        if pd.notna(k):
            ak.add_patch(
                Rectangle((xi - 0.5, 0), 1, 1, facecolor=F.K_COLORS[int(k)], lw=0)
            )
            if bool(fb):
                ak.plot([xi], [0.5], **FALLBACK_MK)
        else:
            ak.add_patch(
                Rectangle(
                    (xi - 0.45, 0.05),
                    0.9,
                    0.9,
                    facecolor=F.NA_COLOR,
                    edgecolor="#b5bcc4",
                    lw=0.3,
                )
            )
    for a, lab in ((ak, "Local K"),):
        a.set_ylim(0, 1)
        rank_axis(a, labels=False)
        clean(a)
        a.text(
            -0.012,
            0.5,
            lab,
            transform=a.transAxes,
            fontsize=5.6,
            ha="right",
            va="center",
            color=INK,
        )
    # Singapore column (paper values)
    sk = ax_mm(fig, SG_X0, K_Y0, SG_X1, K_Y1)
    sk.add_patch(Rectangle((0, 0), 1, 1, facecolor=F.K_COLORS[SG["k_star"]], lw=0))
    if SG["k_fallback"]:
        sk.plot([0.5], [0.5], **FALLBACK_MK)
    sk.set_xlim(0, 1)
    sk.set_ylim(0, 1)
    clean(sk)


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
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Share of classified events (%)")
    ax.set_xlabel("City rank by median local meshedness, α")
    sg = ax_mm(fig, SG_X0, C_Y0, SG_X1, C_Y1)
    b = 0.0
    for c in CLS:
        h = SG["class_share"].get(c, 0.0) * 100
        if h > 0:
            sg.bar([0], [h], bottom=b, width=1.0, color=C.CLASS_COLOR[c], lw=0)
        b += h
    sg.set_xlim(-0.5, 0.5)
    sg.set_ylim(0, 100)
    clean(sg)
    sg.text(
        0.5,
        -0.025,
        "SG\nref.",
        transform=sg.transAxes,
        fontsize=5.6,
        ha="center",
        va="top",
        color=F.SG_COLOR,
        linespacing=1.0,
    )
    return ax


def main():
    C.FIGS.mkdir(exist_ok=True)
    fig = plt.figure(figsize=(W * F.MM, H * F.MM))
    panel_a(fig)
    panel_b(fig)
    strips(fig)
    panel_c(fig)
    for s, x, y in (("b", 1.2, B_Y1 + 2.0), ("c", 1.2, C_Y1 + 0.8)):
        F.panel_label_fig(fig, x / W, y / H, s)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(C.FIGS / f"fig6_city_coverage.{ext}")
    fig.savefig(C.FIGS / "fig6_city_coverage_preview.png", dpi=180)
    print(
        f"saved {C.FIGS.relative_to(C.ROOT)}/fig6_city_coverage.pdf/.png/.svg "
        f"({N} cities, variant '{C.VARIANT or 'main'}', {W:.0f} x {H:.0f} mm)"
    )


if __name__ == "__main__":
    main()
