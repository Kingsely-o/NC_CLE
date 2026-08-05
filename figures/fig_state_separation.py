"""State separation: how distinct the learned states are.

Three panels, drawn as standalone files and as one combined figure by the
same functions so the two cannot drift:

  a  active frames in the first two principal components of the descriptor
     space, with the state centroids
  b  mean silhouette per state
  c  pairwise centroid distances, closest pair marked

Panel b carries the state numbers rather than their names, which are long
enough to claim most of the panel width and are given in the catalogue and
the caption. Panel c draws the full matrix, diagonal included, so it reads
as a complete distance matrix; the diagonal is zero by construction and so
takes the light end of the scale.

Reads the state layer only. Everything is computed on the same normalised
descriptor matrix the states were learned from.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from sklearn.decomposition import PCA    # noqa: E402
from sklearn.metrics import silhouette_samples  # noqa: E402

from cle import paths                    # noqa: E402
from cle.states import active_mask, normalise, robust_bounds  # noqa: E402

PALETTE = ["#4e79a7", "#e15759", "#59a14f", "#f28e2b", "#b07aa1",
           "#76b7b2", "#edc948"]
MM = 1 / 25.4
PANEL_W, PANEL_H = 62 * MM, 56 * MM
TEXT_W_IN = 162 * MM
SEED = 7
SAMPLE = 30_000
TITLE_FS, LABEL_FS, TICK_FS = 7.5, 7.0, 6.5


def prepare() -> dict:
    """Everything the three panels need, computed once."""
    rng = np.random.default_rng(SEED)
    frames = pd.read_csv(paths.state_file(paths.FRAME_TABLE))
    catalog = pd.read_csv(paths.state_file(paths.STATE_CATALOG))
    k = len(catalog) - 1                     # S0 is not a learned state

    mask = active_mask(frames)
    normalised = normalise(frames, robust_bounds(frames[mask]))
    active = normalised[mask]
    states = frames["state"].to_numpy()[mask]

    order = [f"S{i + 1}" for i in range(k)]
    colour = {s: PALETTE[i % len(PALETTE)] for i, s in enumerate(order)}

    draw = rng.choice(len(active), min(SAMPLE, len(active)), replace=False)
    pca = PCA(2).fit(active[draw])
    score = rng.choice(len(active), min(SAMPLE, len(active)), replace=False)
    silhouette = silhouette_samples(active[score], states[score])
    centroids = np.stack([active[states == s].mean(axis=0) for s in order])

    return {
        "k": k, "order": order, "colour": colour, "pca": pca,
        "tags": dict(zip(catalog["state"], catalog["state_tag"])),
        "points": pca.transform(active[draw]), "labels": states[draw],
        "centroids": centroids,
        "silhouette": {s: float(np.mean(silhouette[states[score] == s]))
                       for s in order},
        "distance": np.linalg.norm(
            centroids[:, None, :] - centroids[None, :, :], axis=2),
    }


def _title(ax, text: str, letter: str | None) -> None:
    ax.set_title(text if letter is None else f"{letter}   {text}",
                 fontsize=TITLE_FS, fontweight="bold", loc="left", pad=5)


def draw_a(ax, d: dict, letter: str | None = None) -> None:
    for state in d["order"]:
        mask = d["labels"] == state
        ax.scatter(d["points"][mask, 0], d["points"][mask, 1], s=1.0,
                   color=d["colour"][state], alpha=0.28, linewidths=0)
    for i, state in enumerate(d["order"]):
        centre = d["pca"].transform(d["centroids"][i][None, :])[0]
        ax.scatter(*centre, s=60, facecolor=d["colour"][state],
                   edgecolor="black", linewidth=0.7, zorder=5)
        ax.text(*centre, state, ha="center", va="center", fontsize=5.0,
                fontweight="bold", zorder=6)
    ratio = d["pca"].explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({ratio[0]:.0%})", fontsize=LABEL_FS)
    ax.set_ylabel(f"PC2 ({ratio[1]:.0%})", fontsize=LABEL_FS)
    ax.tick_params(labelsize=TICK_FS)
    _title(ax, "Active frames in descriptor space", letter)


def draw_b(ax, d: dict, letter: str | None = None) -> None:
    k = d["k"]
    ys = np.arange(k)[::-1]
    values = [d["silhouette"][s] for s in d["order"]]
    ax.barh(ys, values, color=[d["colour"][s] for s in d["order"]],
            height=0.62)
    for y, value in zip(ys, values):
        ax.text(value + 0.010, y, f"{value:.2f}", fontsize=6.4, va="center")
    ax.axvline(0.25, ls="--", lw=0.7, color="#9aa3ad")
    ax.text(0.258, ys.min() - 0.60, "weak", fontsize=5.8, color="#9aa3ad",
            ha="left", va="bottom")
    ax.set_yticks(ys, d["order"], fontsize=TICK_FS)
    ax.set_ylim(ys.min() - 0.72, ys.max() + 0.55)
    ax.set_xlim(0, max(values) * 1.20)
    ax.set_xlabel("mean silhouette", fontsize=LABEL_FS)
    ax.tick_params(axis="x", labelsize=TICK_FS)
    ax.tick_params(axis="y", length=0, pad=2.5)
    ax.spines[["top", "right"]].set_visible(False)
    _title(ax, "State distinctness", letter)


def draw_c(ax, d: dict, letter: str | None = None) -> None:
    k = d["k"]
    distance = d["distance"]
    off_diagonal = np.where(np.eye(k, dtype=bool), np.nan, distance)
    closest = np.unravel_index(np.nanargmin(off_diagonal), distance.shape)

    image = ax.imshow(distance, cmap="magma_r", vmin=0.0,
                      vmax=distance.max(), aspect="auto")
    for i in range(k):
        for j in range(k):
            ax.text(j, i, f"{distance[i, j]:.1f}", ha="center", va="center",
                    fontsize=6.2,
                    color="white" if distance[i, j] > 0.55 * distance.max()
                    else "#111111")
    for corner in (closest, closest[::-1]):
        ax.add_patch(plt.Rectangle((corner[1] - 0.5, corner[0] - 0.5), 1, 1,
                                   fill=False, edgecolor="#2563eb",
                                   linewidth=1.1))
    ax.set_xticks(range(k), d["order"], fontsize=TICK_FS)
    ax.set_yticks(range(k), d["order"], fontsize=TICK_FS)
    ax.tick_params(length=0, pad=3.0)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    bar = ax.figure.colorbar(image, cax=ax.inset_axes([1.04, 0.0, 0.05, 1.0]))
    bar.ax.tick_params(labelsize=5.8, length=1.8, pad=1.2)
    bar.outline.set_visible(False)
    _title(ax, "Centroid distance", letter)


def save(fig, stem: str) -> None:
    out = paths.ensure(paths.FIG_DIR)
    for extension in ("pdf", "png"):
        path = out / f"{stem}.{extension}"
        fig.savefig(path, bbox_inches="tight", facecolor="white")
        print("wrote", path)
    plt.close(fig)


def standalone(d: dict) -> None:
    for stem, draw in (("state_separation_a_pca", draw_a),
                       ("state_separation_b_silhouette", draw_b),
                       ("state_separation_c_centroid_distance", draw_c)):
        fig, ax = plt.subplots(figsize=(PANEL_W, PANEL_H), dpi=600)
        draw(ax, d)
        fig.tight_layout()
        save(fig, stem)


def combined(d: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_W_IN, TEXT_W_IN * 0.36),
                             dpi=600,
                             gridspec_kw={"width_ratios": [1.20, 0.95, 1.05]})
    draw_a(axes[0], d, "a")
    draw_b(axes[1], d, "b")
    draw_c(axes[2], d, "c")
    # Explicit placement: tight_layout keeps squeezing the image axes in
    # panel c once its colour bar is in play.
    fig.subplots_adjust(left=0.070, right=0.930, top=0.87, bottom=0.155,
                        wspace=0.40)
    save(fig, "state_separation")


def main() -> None:
    d = prepare()
    standalone(d)
    combined(d)
    lower = np.tril_indices(d["k"], -1)
    nearest = int(np.argmin(d["distance"][lower]))
    row, col = lower[0][nearest], lower[1][nearest]
    print(f"silhouettes {min(d['silhouette'].values()):.2f}"
          f"-{max(d['silhouette'].values()):.2f}; closest pair "
          f"{d['order'][col]}-{d['order'][row]} at "
          f"{d['distance'][row, col]:.2f}, most separated "
          f"{d['distance'][lower].max():.2f}")


if __name__ == "__main__":
    main()
