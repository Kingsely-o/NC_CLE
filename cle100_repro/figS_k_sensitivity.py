"""Unnumbered optional diagnostic figure: Corridor-Gridded class comparisons at
K = 3..8 in the cities with >= 30 Corridor and >= 30 Gridded events. Left:
adjusted Gridded/Corridor distinct-state ratio; right: baseline-adjusted
Corridor-minus-Gridded phase contrast. Rows are cities grouped by selected K,
ordered within each group by decreasing phase contrast at the selected K.
Output: figs/figS_k_sensitivity.pdf/.png.  Usage: python figS_k_sensitivity.py
"""
import sys

sys.path.insert(0, '.')
import numpy as np
import pandas as pd
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D

import config as C
import figstyle as F
from figstyle import plt, MM

S = pd.read_csv(C.OUT / "cities_summary.csv")
S = S[(S.status == "ok") & (S.rank_events <= C.NCITY)].reset_index(drop=True)
MET = F.load_metrics()


def cell_colour(est, lo, hi, null, expect_gt):
    if est is None or lo is None or not np.isfinite(est):
        return None
    if lo > null:
        return F.TEAL if expect_gt else F.OCHRE
    if hi < null:
        return F.OCHRE if expect_gt else F.TEAL
    return F.UNC


def draw_panels(ax_l, ax_r):
    rows = S[S.k_star.notna() & (S.eligible_cg == True)].copy()
    rows["k_star"] = rows.k_star.astype(int)
    rows["delta"] = [MET[city].get("phase", {}).get(str(int(k)), {}).get("delta", np.nan)
                     for city, k in zip(rows.city, rows.k_star)]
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
    ax_l.set_ylabel("Cities (grouped by selected K)")
    hs = [Patch(facecolor=F.TEAL, label="Singapore's direction, 95% CI excludes null"),
          Patch(facecolor=F.OCHRE, label="Opposite to Singapore, 95% CI excludes null"),
          Patch(facecolor=F.UNC, label="Uncertain (CI includes null)"),
          Patch(facecolor="white", edgecolor="#cfcfcf", label="NA (insufficient support)"),
          Line2D([0], [0], marker="s", mfc="none", mec="black", ms=6, ls="none", label="Selected K (per block of cities)")]
    ax_l.legend(handles=hs, loc="upper left", bbox_to_anchor=(-0.02, -0.16), ncol=2,
                fontsize=6, handlelength=1.0, columnspacing=1.0, labelspacing=0.35)



def main():
    C.FIGS.mkdir(exist_ok=True)
    fig = plt.figure(figsize=(120 * MM, 105 * MM))
    gs = fig.add_gridspec(1, 2, left=0.12, right=0.98, top=0.97, bottom=0.30, wspace=0.14)
    draw_panels(fig.add_subplot(gs[0]), fig.add_subplot(gs[1]))
    for ext in ("pdf", "png"):
        fig.savefig(C.FIGS / f"figS_k_sensitivity.{ext}", bbox_inches="tight", dpi=600)
    print(f"saved {C.FIGS.relative_to(C.ROOT)}/figS_k_sensitivity.pdf/.png")


if __name__ == "__main__":
    main()
