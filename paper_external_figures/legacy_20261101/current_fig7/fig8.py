"""Current manuscript Fig. 7 - event-level phase dependence and the
resolution check of the class comparisons. a local alpha vs event-level
I_asym (one grey point per distinct (alpha, I) position; bin means and the
permutation baseline over all events; descriptive), b Corridor-Gridded diversity and
phase-dependence comparisons at K = 3..8 in the C-G-eligible cities. No panel
titles. The earlier forest panels (dominance, diversity ratio, phase contrast)
are in archive/fig8_abcd_20261028.py; the class-coloured one-point-per-event
panel a is in archive/fig8_2panel_classcolour_20261030.py.
Original source filename: fig8.py (before manuscript renumbering).
Output: output/fig7_city_comparisons.pdf/.png.
Entry point: python render_current_artwork.py --figure 7
Requires the complete external event CSV configured by PAPER_FIG7_EVENTS.
"""
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D

from . import config as C
from . import figstyle as F
from .figstyle import plt, MM

S = pd.read_csv(C.OUT / "cities_summary.csv")
S = S[(S.status == "ok") & (S.rank_events <= C.NCITY)].reset_index(drop=True)
MET = F.load_metrics()
N = len(S)
PT = "#6b7480"                      # point colour of panel a (no class colours)


def cell_colour(est, lo, hi, null, expect_gt):
    if est is None or lo is None or not np.isfinite(est):
        return None
    if lo > null:
        return F.TEAL if expect_gt else F.OCHRE
    if hi < null:
        return F.OCHRE if expect_gt else F.TEAL
    return F.UNC


def panel_b(ax_l, ax_r):
    rows = S[S.k_star.notna() & (S.eligible_cg == True)].copy()
    rows["k_star"] = rows.k_star.astype(int)
    rows = rows.sort_values(["k_star", "delta"], ascending=[True, False]).reset_index(drop=True)
    Ks = C.KRANGE
    for ax, key, null, expect_gt, lab in ((ax_l, "diversity", 1.0, True, "diversity contrast"),
                                          (ax_r, "phase", 0.0, True, "phase-dependence contrast")):
        for i, r in rows.iterrows():
            m = MET[r.city][key]
            for j, k in enumerate(Ks):
                v = m.get(str(k), {})
                if key == "diversity":
                    est, (lo, hi) = (v.get("Q"), v.get("ci", [None, None])) if v.get("ok") else (None, (None, None))
                else:
                    est, (lo, hi) = (v.get("delta"), v.get("ci", [None, None])) if v.get("ok") else (None, (None, None))
                col = cell_colour(est, lo, hi, null, expect_gt)
                if col is None:
                    ax.add_patch(Rectangle((j, i), 1, 1, facecolor="white", edgecolor="#cfcfcf", lw=0.3))
                else:
                    ax.add_patch(Rectangle((j, i), 1, 1, facecolor=col, edgecolor="white", lw=0.2))
        # one outline per contiguous block of rows sharing the selected K
        ks = rows.k_star.to_numpy()
        i0 = 0
        while i0 < len(ks):
            i1 = i0
            while i1 + 1 < len(ks) and ks[i1 + 1] == ks[i0]:
                i1 += 1
            j = Ks.index(int(ks[i0]))
            ax.add_patch(Rectangle((j, i0), 1, i1 - i0 + 1, facecolor="none",
                                   edgecolor="black", lw=0.8, zorder=3))
            i0 = i1 + 1
        ax.set_xlim(0, len(Ks)); ax.set_ylim(len(rows), 0)
        ax.set_xticks(np.arange(len(Ks)) + 0.5); ax.set_xticklabels([str(k) for k in Ks], fontsize=6.5)
        ax.set_xlabel(f"K ({lab})")
        ax.set_yticks([0.5, len(rows) - 0.5]); ax.set_yticklabels(["1", f"{len(rows)}"], fontsize=6.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.tick_params(length=0)
    ax_l.set_ylabel("Cities (eligible, ordered by K)")
    hs = [Patch(facecolor=F.TEAL, label="Expected direction, 95% CI excludes null"),
          Patch(facecolor=F.OCHRE, label="Opposite direction, 95% CI excludes null"),
          Patch(facecolor=F.UNC, label="Uncertain (CI includes null)"),
          Patch(facecolor="white", edgecolor="#cfcfcf", label="NA (insufficient support)"),
          Line2D([0], [0], marker="s", mfc="none", mec="black", ms=6, ls="none", label="Selected K (per block of cities)")]
    ax_l.legend(handles=hs, loc="upper left", bbox_to_anchor=(-0.02, -0.16), ncol=2,
                fontsize=6, handlelength=1.0, columnspacing=1.0, labelspacing=0.35)


def panel_a(ax):
    """Distinct (alpha, I_asym) positions as grey points (events at an identical
    position, matched to 6 decimals, drawn once); bin means of I_asym over all
    events (95% CI, events treated as independent) and of its within-event
    permutation baseline. alpha = 0 is one bin, positive alpha 19 quantile bins.
    The means use every event: means of the distinct points alone would drop
    far more high, simple values (1, 1/2, ...) at alpha = 0, where alpha takes
    one value, than at high alpha. Raw alpha pools cities: descriptive only."""
    d = F.load_event_iasym()
    u = pd.DataFrame({"alpha": d.alpha.round(6), "I": d.I.round(6)}).drop_duplicates()
    pos = d[d.alpha > 0]
    edges = np.unique(np.quantile(pos.alpha, np.linspace(0, 1, 20)))
    b = np.where(d.alpha == 0, -1,
                 np.clip(np.searchsorted(edges, d.alpha, "right") - 1, 0, len(edges) - 2))
    g = d.groupby(b)
    r = pd.DataFrame({"a": g.alpha.median(), "I": g.I.mean(), "se": g.I.std() / np.sqrt(g.size()),
                      "base": g.base.mean(), "n": g.size()})
    ax.scatter(u.alpha, u.I, s=0.9, color=PT, alpha=0.35, lw=0, rasterized=True)
    ax.fill_between(r.a, r.I - 1.96 * r.se, r.I + 1.96 * r.se, color=F.INK, alpha=0.18, lw=0, zorder=3)
    ax.plot(r.a, r.I, "-o", color=F.INK, ms=1.5, lw=0.9, zorder=4)
    ax.plot(r.a, r.base, "--", color=F.INK, lw=0.8, zorder=4)
    ax.set_xlim(-0.006, np.nanquantile(d.alpha, 0.995))
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Local meshedness α")
    ax.set_ylabel("Event $I_{\\mathrm{asym}}$")
    hs = [Line2D([], [], marker="o", ls="none", ms=2.6, color=PT, alpha=0.6,
                 label=f"Distinct (α, $I_{{\\mathrm{{asym}}}}$) position ({len(u):,} for {len(d):,} events)"),
          Line2D([], [], color=F.INK, marker="o", ms=1.5, lw=0.9, label="Bin mean, all events (95% CI)"),
          Line2D([], [], color=F.INK, ls="--", lw=0.8, label="Permutation baseline, all events")]
    ax.legend(handles=hs, loc="upper left", bbox_to_anchor=(-0.02, -0.16), ncol=1, fontsize=6,
              handletextpad=0.4, labelspacing=0.35, handlelength=1.6)
    return d, r, u


def main():
    C.FIGS.mkdir(exist_ok=True)
    fig = plt.figure(figsize=(183 * MM, 88 * MM))
    gs = fig.add_gridspec(1, 2, left=0.065, right=0.985, top=0.95, bottom=0.25, wspace=0.20,
                          width_ratios=[1.0, 1.0])
    ax_a = fig.add_subplot(gs[0, 0])
    sub = gs[0, 1].subgridspec(1, 2, wspace=0.14)
    ax_bl, ax_br = fig.add_subplot(sub[0]), fig.add_subplot(sub[1])
    d, r, u = panel_a(ax_a)
    panel_b(ax_bl, ax_br)
    F.panel_label(ax_a, "a", dx=-0.14, dy=1.02)
    F.panel_label(ax_bl, "b", dx=-0.32, dy=1.02)
    for ext in ("pdf", "png"):
        fig.savefig(C.FIGS / f"fig7_city_comparisons.{ext}", bbox_inches="tight")
    print(f"saved {C.FIGS.relative_to(C.ROOT)}/fig7_city_comparisons.pdf/.png ({N} cities, variant '{C.VARIANT or 'main'}')")
    print(f"a: {len(d)} events, {len(u)} distinct positions "
          f"({int((u.alpha <= ax_a.get_xlim()[1]).sum())} within the axis); alpha=0 share {(d.alpha == 0).mean():.3f}")
    print((r.assign(gap=r.I - r.base)).round(3).to_string())


if __name__ == "__main__":
    main()
