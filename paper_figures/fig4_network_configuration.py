"""Redraw the five retained descriptive panels from frozen plotting CSVs.

Run: python paper_figures/fig4_network_configuration.py
No raw extraction, clustering, or explanatory regression is performed.
"""
from pathlib import Path
import json
import hashlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.container import BarContainer
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data/fig4"
OUTPUT = HERE / "output/fig4_network_configuration"
ORDER = ["linear_corridor", "radial", "mixed_chaotic", "organic", "grid_like"]
NAME = dict(zip(ORDER, ["Corridor", "Radial", "Mixed", "Organic", "Gridded"]))
COL = dict(zip(ORDER, ["#e07b39", "#3b6bb5", "#7b5cb8", "#2a8a8c", "#3d8b4f"]))
STATES = [f"S{i}" for i in range(1, 6)]
SCOL = {s: matplotlib.colors.to_hex(plt.cm.viridis(v))
        for s, v in zip(STATES, [0.88, 0.70, 0.50, 0.30, 0.10])}
DOM_COL, REP_COL = "#7c3aed", "#b45309"


def load_source_data():
    data = {name: pd.read_csv(DATA / f"{name}.csv") for name in ("summary", "size")}
    data["composition"] = pd.read_csv(DATA / "composition.csv", index_col=0).loc[ORDER, STATES]
    data["deciles"] = pd.read_csv(DATA / "deciles.csv", index_col=0)
    return data

def base_axis(ax, letter: str) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=6.5, length=2.6, pad=2)
    ax.text(-0.075 if letter == "c" else -0.16, 1.07, letter, transform=ax.transAxes, fontsize=9, weight="bold", va="bottom")


def draw_figure(data: dict) -> tuple[Figure, list[Axes], Axes, Axes]:
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6.5, "axes.labelsize": 7, "axes.linewidth": 0.7,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "legend.frameon": False,
    })
    fig = plt.figure(figsize=(162 / 25.4, 169 / 25.4), dpi=600)
    grid = fig.add_gridspec(3, 2)
    fig.subplots_adjust(left=0.085, right=0.91, bottom=0.075, top=0.95,
                        wspace=0.56, hspace=0.63)
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]),
            fig.add_subplot(grid[1, :]), fig.add_subplot(grid[2, 0]),
            fig.add_subplot(grid[2, 1])]
    for ax, letter in zip(axes, "abcde"):
        base_axis(ax, letter)
    summary = data["summary"]
    xs = np.arange(len(ORDER))
    labels = [NAME[c] for c in ORDER]
    for ax, key, scale in ((axes[0], "dom", 100), (axes[1], "rep", 1)):
        values = scale * summary[f"{key}_mean"]
        half = scale * summary[f"{key}_half95"]
        ax.bar(xs, values, yerr=half, capsize=2, color=[COL[c] for c in ORDER],
               width=0.69, edgecolor="white", linewidth=0.5, error_kw={"lw": 0.75})
        for x, mean, error in zip(xs, values, half):
            text = f"{mean:.0f}%" if key == "dom" else f"{mean:.2f}"
            ax.text(x, mean + error + (1.7 if key == "dom" else 0.065), text,
                    fontsize=6.5, weight="bold", ha="center")
        ax.set_xticks(xs, labels)
        if key == "dom":
            ax.set_ylim(0, 100)
            ax.set_ylabel("Dominance share (%)")
        else:
            ax.set_ylim(0, 3.45)
            ax.set_ylabel("Distinct states per event")
            for x, n in zip(xs, summary["n_events"]):
                ax.text(x, 0.10, f"{n:,}", color="white", ha="center", fontsize=6.5)
    ax = axes[2]
    bottom = np.zeros(len(ORDER))
    for st in STATES:
        values = data["composition"][st].to_numpy()
        ax.bar(xs, values, bottom=bottom, color=SCOL[st], width=0.69, label=st,
               edgecolor="white", linewidth=0.35)
        for x, val, lo in zip(xs, values, bottom):
            if val >= 0.06:
                ax.text(x, lo + val / 2, f"{val:.0%}", ha="center", va="center", fontsize=6.5,
                        color="white" if st in ("S4", "S5") else "#1f2937")
        bottom += values
    ax.set_xticks(xs, labels)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("Share of active frames")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.025), ncols=5,
              fontsize=6.5, handlelength=0.8, columnspacing=0.7, handletextpad=0.3, borderaxespad=0)

    ax = axes[3]
    for c, marker in (("linear_corridor", "o"), ("grid_like", "s")):
        block = data["size"][data["size"]["class"] == c]
        ax.fill_between(block["peak_median_km"], block["ci_lower_percent"], block["ci_upper_percent"],
                        color=COL[c], alpha=0.16, lw=0)
        ax.plot(block["peak_median_km"], block["dominance_percent"], marker=marker,
                ms=3.2, lw=1.3, color=COL[c], label=NAME[c])
    ax.set_xscale("log")
    ax.set_xticks([0.3, 0.5, 1, 2, 4, 8])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.minorticks_off()
    ax.set_xlim(0.25, 9)
    ax.set_ylim(0, 100)
    ax.set_xlabel("Peak congested length (km)")
    ax.set_ylabel("Dominance share (%)")
    ax.legend(loc="upper left", fontsize=6.5, handlelength=1.1, labelspacing=0.3, borderaxespad=0.1)
    inset = ax.inset_axes([0.11, 0.09, 0.44, 0.27])
    for c, marker in (("linear_corridor", "o"), ("grid_like", "s")):
        block = data["size"][data["size"]["class"] == c]
        inset.plot(block["peak_median_km"], block["distinct_states_mean"], marker=marker,
                   ms=2.1, lw=0.9, color=COL[c])
    inset.set_xscale("log")
    inset.set_xticks([0.5, 2, 8])
    inset.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    inset.minorticks_off()
    inset.tick_params(labelsize=6.5, length=1.8, pad=0.8)
    inset.set_ylabel("States", fontsize=6.5, labelpad=1)
    inset.set_title("Distinct states", fontsize=6.5, pad=2)
    inset.spines[["top", "right"]].set_visible(False)

    ax = axes[4]
    deciles = data["deciles"]
    ax.plot(deciles["alpha"], 100 * deciles["dominance"], "o-", color=DOM_COL, lw=1.3, ms=3.2)
    ax.set_xlabel(r"Local meshedness, $\alpha$ (decile median)")
    ax.set_ylabel("Mean dominance share (%)", color=DOM_COL)
    ax.tick_params(axis="y", colors=DOM_COL)
    ax.set_ylim(35, 80)
    ax2 = ax.twinx()
    ax2.plot(deciles["alpha"], deciles["repertoire"], "s--", color=REP_COL, lw=1.1, ms=3)
    ax2.set_ylabel("Distinct states per event", color=REP_COL, fontsize=7)
    ax2.set_ylim(1.8, 3.05)
    ax2.tick_params(axis="y", labelsize=6.5, colors=REP_COL, length=2.6, pad=2)
    ax2.spines["top"].set_visible(False)
    fig.canvas.draw()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(OUTPUT.with_suffix(f".{extension}"), facecolor="white", dpi=600)
    return fig, axes, inset, ax2



def main():
    data = load_source_data()
    fig, axes, inset, right = draw_figure(data)
    def same(a, b):
        np.testing.assert_allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=1e-12)
    for ax, key, scale in [(axes[0], "dom", 100), (axes[1], "rep", 1)]:
        bars = next(c for c in ax.containers if isinstance(c, BarContainer))
        same([b.get_height() for b in bars], scale*data["summary"][f"{key}_mean"])
        same([s[:, 1] for s in bars.errorbar.lines[2][0].get_segments()], np.column_stack([
            scale*(data["summary"][f"{key}_mean"]-data["summary"][f"{key}_half95"]),
            scale*(data["summary"][f"{key}_mean"]+data["summary"][f"{key}_half95"])]))
    for i, state in enumerate(STATES):
        same([b.get_height() for b in axes[2].containers[i]], data["composition"][state])
    for i, cls in enumerate(("linear_corridor", "grid_like")):
        block=data["size"][data["size"]["class"]==cls]
        same(axes[3].lines[i].get_xdata(), block["peak_median_km"])
        same(axes[3].lines[i].get_ydata(), block["dominance_percent"])
        same(inset.lines[i].get_ydata(), block["distinct_states_mean"])
        vertices = axes[3].collections[i].get_paths()[0].vertices
        for j, x in enumerate(block["peak_median_km"]):
            at_x = vertices[np.isclose(vertices[:, 0], x, rtol=0, atol=1e-12), 1]
            same([min(at_x), max(at_x)], block.iloc[j][["ci_lower_percent", "ci_upper_percent"]])
    same(axes[4].lines[0].get_xdata(), data["deciles"]["alpha"])
    same(axes[4].lines[0].get_ydata(), 100*data["deciles"]["dominance"])
    same(right.lines[0].get_ydata(), data["deciles"]["repertoire"])
    report={"passed":True,"absolute_tolerance":1e-12,
            "panel_map":{"a":"dominance","b":"diversity","c":"state composition",
                         "d":"size-stratified dominance and diversity inset","e":"meshedness decile means"},
            "checks":["bar heights and 95% normal intervals", "state composition",
                      "size curves and intervals", "diversity inset", "both non-monotonic alpha curves"],
            "inputs":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in DATA.glob("*.csv")}}
    (OUTPUT.parent/"fig4_numeric_qa.json").write_text(json.dumps(report,indent=2))
    plt.close(fig)
    print("Saved descriptive five-panel Fig.4; all plotted values match frozen CSVs.")

if __name__ == "__main__":
    main()
