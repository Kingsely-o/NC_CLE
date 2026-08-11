"""Pathway statistics and diagram for one replication corpus.

Joins the corpus's frames with the states written by
replication.fit_states, optionally restricts to one substrate class, and
produces:

    <CLE_OUT>/replication/<corpus>/pathway_cell.json
        occupancy, transition matrices, both walks, peak, p(exit), the
        mean self-transition probability, and the growth-walk terminus
        under the absolute AND the dwell-invariant stopping rule
    <CLE_FIGURES>/pathway_<corpus>.{png,pdf}
        the state pathway diagram, drawn to the same cell convention as
        the main-analysis regime-pathway figure

    python -m replication.pathway_diagram --corpus NAME \
        [--classes substrate.csv --class-label NAME] \
        [--ground-sampling-m 6.0]

The optional classes table has one row per event: the two event key
columns and a `class` column. `--ground-sampling-m` converts the peak
area to kilometres; without it the peak is reported in grid units.
"""

from __future__ import annotations

import argparse
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Helvetica",
                                          "DejaVu Sans"]
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402
import pandas as pd              # noqa: E402

from cle import paths                              # noqa: E402
from figures.fig_regime_pathways import bezier_edge  # noqa: E402
from replication import config as C                # noqa: E402
from replication.io import corpus_dir, load_frames  # noqa: E402
from replication.pathways import backbone_depth, cell_stats  # noqa: E402

DARK, REC = "#1f2937", "#d1495b"
YMAX = 0.88
NODE_S, S0_S = 120.0, 200.0


def draw_cell(ax, cs, accent, header, sub_header, cell_w, cell_h):
    """One pathway panel in the visual convention of the main-analysis
    regime-pathway cells, generalised to the corpus's own K."""
    k = cs["kstar"]
    ax.set_xlim(-0.6, k + 0.6)
    ax.set_ylim(0, YMAX)
    ax.set_xticks(range(k + 1), [f"S{i}" for i in range(k + 1)],
                  fontsize=6.0)
    ax.tick_params(axis="y", labelsize=6.0, length=2, pad=1.5)
    ax.tick_params(axis="x", length=2, pad=1.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(False)
    ax.set_ylabel("share of active frames", fontsize=6.8)
    ppx = cell_w * 72 / (k + 1.2)
    ppy = cell_h * 72 / YMAX
    occ = cs["occ"]

    def node_pos(s):
        return (float(s), 0.0 if s == 0 else min(float(occ[s - 1]), 0.82))

    r_pt = np.sqrt(NODE_S) / 2.0
    for a, b in zip([0] + cs["walk"][:-1], cs["walk"]):
        bezier_edge(ax, node_pos(a), node_pos(b), DARK, "-",
                    0.45 + 1.7 * cs["Pg"][a, b], ppx, ppy,
                    r_pt / ppx, r_pt / ppy)
    for a, b in zip(cs["rec"][:-1], cs["rec"][1:]):
        bezier_edge(ax, node_pos(a), node_pos(b), REC, "--",
                    0.45 + 1.7 * cs["Pr"][a, b], ppx, ppy,
                    r_pt / ppx, r_pt / ppy)

    ax.axhline(0.0, color="#d1d5db", lw=0.6, zorder=1)
    drawn = set(cs["shown"]) | set(cs["walk"]) | set(cs["rec"])
    drawn.discard(0)
    for s in range(k + 1):
        x, y = node_pos(s)
        if s == 0:
            ax.scatter([x], [y], s=S0_S, marker="s", facecolor="#f3f4f6",
                       edgecolor="#6b7280", linewidth=0.8, zorder=4)
            ax.text(x, y, "S0", ha="center", va="center", fontsize=5.2,
                    fontweight="bold", color="#374151", zorder=5)
            continue
        if s not in drawn:
            continue
        ax.scatter([x], [y], s=NODE_S, facecolor="white", edgecolor=accent,
                   linewidth=1.0, zorder=4)
        ax.text(x, y, f"S{s}", ha="center", va="center", fontsize=5.2,
                fontweight="bold", color="#111827", zorder=5)
    ax.set_title(f"{header}\n{sub_header}", fontsize=6.6,
                 fontweight="bold", color=accent, pad=3.0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--frames", default=None)
    parser.add_argument("--classes", default=None,
                        help="optional per-event substrate table: the two "
                             "event key columns plus `class`")
    parser.add_argument("--class-label", default=None,
                        help="restrict the corpus to this substrate class")
    parser.add_argument("--ground-sampling-m", type=float, default=1.0,
                        help="metres per grid unit, for the peak "
                             "conversion (default: report in grid units)")
    parser.add_argument("--accent", default="#1f6fb2",
                        help="node ring colour of the diagram")
    arguments = parser.parse_args()

    out = corpus_dir(arguments.corpus)
    frames = load_frames(arguments.corpus, arguments.frames)
    if "area" not in frames.columns:
        raise ValueError("the pathway diagram needs an `area` column, the "
                         "frame's congested area in squared grid units "
                         "(docs/input_schema.md)")
    labels = pd.read_parquet(paths.require(out / "labels.parquet"))
    frames = frames.merge(labels[C.EVENT_KEYS + ["frame_idx", "state"]],
                          on=C.EVENT_KEYS + ["frame_idx"], how="inner")

    if arguments.class_label:
        if not arguments.classes:
            raise SystemExit("--class-label needs --classes")
        classes = pd.read_csv(arguments.classes)
        keep = classes[classes["class"] == arguments.class_label]
        frames = frames.merge(keep[C.EVENT_KEYS], on=C.EVENT_KEYS,
                              how="inner")
        if not len(frames):
            raise SystemExit(f"no events carry class "
                             f"{arguments.class_label!r}")

    k = int(json.loads((out / "summary.json").read_text())["k"])
    cs = cell_stats(frames, k, arguments.ground_sampling_m)

    payload = {
        "corpus": arguments.corpus,
        "class": arguments.class_label,
        "k": k,
        "n_events": cs["n_events"],
        "peak_km": round(cs["peak_km"], 3),
        "p_exit": round(cs["p_exit"], 3),
        "mean_self_transition": round(cs["mean_self_transition"], 4),
        "occupancy_active": {f"S{i + 1}": round(float(v), 4)
                             for i, v in enumerate(cs["occ"])},
        "growth_walk": [int(v) for v in cs["walk"]],
        "recovery_walk": [int(v) for v in cs["rec"]],
        "deepest_absolute": backbone_depth(cs["Pg"], False),
        "deepest_dwell_invariant": backbone_depth(cs["Pg"], True),
        "growth_matrix": [[round(float(v), 4) for v in row]
                          for row in cs["Pg"]],
        "recovery_matrix": [[round(float(v), 4) for v in row]
                            for row in cs["Pr"]],
    }
    (out / "pathway_cell.json").write_text(json.dumps(payload, indent=1))

    width = 162 / 25.4 * 0.42
    height = width * 0.95
    fig, ax = plt.subplots(figsize=(width, height), dpi=300)
    fig.subplots_adjust(left=0.16, right=0.97, top=0.82, bottom=0.10)
    title = arguments.corpus if not arguments.class_label else \
        f"{arguments.class_label} | {arguments.corpus}"
    draw_cell(ax, cs, arguments.accent,
              f"{title}   ($K$ = {k})",
              f"n = {cs['n_events']:,}   peak {cs['peak_km']:.1f} km   "
              f"p(exit) {cs['p_exit']:.2f}",
              width * 0.80, height * 0.72)
    fig_dir = paths.ensure(paths.FIG_DIR)
    for extension in ("png", "pdf"):
        fig.savefig(fig_dir / f"pathway_{arguments.corpus}.{extension}",
                    facecolor="white")
    plt.close(fig)
    print(json.dumps({key: payload[key] for key in
                      ("k", "n_events", "peak_km", "p_exit",
                       "growth_walk", "recovery_walk",
                       "deepest_absolute", "deepest_dwell_invariant")},
                     indent=1))
    print(f"wrote {out / 'pathway_cell.json'} and "
          f"{fig_dir / f'pathway_{arguments.corpus}.png'}")


if __name__ == "__main__":
    main()
