"""SI figure: pairwise correlation of the six morphological descriptors.

Computed over active frames from the six-descriptor state layer. Two panels: (a) Pearson correlation heatmap
on the raw descriptors, (b) the same on the 5-95 normalized descriptors used
for clustering (identical up to the monotone clip). A short caption reports
the largest |r| and confirms solidity is now independent of elongation.
"""
from __future__ import annotations

import pathlib
import os

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__:
    from .check_reproduction import load_json, verify_file_hash
else:
    from check_reproduction import load_json, verify_file_hash

matplotlib.use("Agg")

ROOT = pathlib.Path(__file__).resolve().parents[1]
STATE = pathlib.Path(os.environ.get("CLE_STATE", pathlib.Path(
    os.environ.get("SINGAPORE_DATA_ROOT", ROOT / "singapore/data")) / "state"))
OUT = pathlib.Path(os.environ.get("CLE_FIGURES", ROOT / "singapore/output/figures"))
TEXT_W_IN = 162 / 25.4   # SI text width, same geometry as the main text
DESC = ["size", "frag", "solidity", "elong", "branchy", "loops"]
LABEL = {"size": "Extent", "frag": "Fragmentation", "solidity": "Solidity",
         "elong": "Elongation", "branchy": "Branchiness", "loops": "Loopiness"}


def heat(ax, C, title, ylabels=True):
    im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1, aspect="equal")
    n = len(DESC)
    ax.set_xticks(range(n), [LABEL[d] for d in DESC], fontsize=6,
                  rotation=35, ha="right")
    # the second matrix shares the row order, so its labels would only
    # crowd the first one
    ax.set_yticks(range(n),
                  [LABEL[d] for d in DESC] if ylabels else [""] * n,
                  fontsize=6)
    ax.tick_params(length=2, pad=1.5)
    for i in range(n):
        for j in range(n):
            v = C[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=5.8,
                    color="white" if abs(v) > 0.55 else "#111827",
                    fontweight="bold" if i == j else "normal")
    ax.set_title(title, fontsize=7.5, fontweight="bold")
    return im


def main() -> None:
    source = STATE / "frame_state_table.csv.gz"
    expected = load_json(ROOT / "singapore/data_manifest.json")["files"][
        "state/frame_state_table.csv.gz"]
    verify_file_hash(source, expected)
    OUT.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(source,
                    usecols=DESC + [f"{f}_norm" for f in DESC] + ["n_active_links"])
    act = d[d["n_active_links"] >= 4]
    Craw = act[DESC].corr().to_numpy()
    Cnorm = act[[f"{f}_norm" for f in DESC]].corr().to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=(TEXT_W_IN, TEXT_W_IN * 0.48),
                             dpi=600)
    heat(axes[0], Craw, "Raw descriptors")
    im = heat(axes[1], Cnorm, "Normalised descriptors\n(clustering space)",
              ylabels=False)
    cb = fig.colorbar(im, ax=axes, shrink=0.68, pad=0.02)
    cb.set_label("Pearson r", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)

    off = Craw[np.triu_indices(len(DESC), k=1)]
    i, j = np.unravel_index(np.argmax(np.abs(np.triu(Craw, 1))), Craw.shape)
    sol_elo = Craw[DESC.index("solidity"), DESC.index("elong")]
    fig.suptitle(
        f"Largest absolute correlation {np.abs(off).max():.2f} "
        f"({LABEL[DESC[i]]} and {LABEL[DESC[j]]}); "
        f"Solidity against Elongation {sol_elo:+.2f}",
        fontsize=7, fontweight="bold", y=0.99)
    fig.savefig(OUT / "figS1_descriptor_correlation.png", bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "figS1_descriptor_correlation.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("written figS1_descriptor_correlation")
    print("max |r| raw:", round(float(np.abs(off).max()), 3),
          "| solidity-elong:", round(float(sol_elo), 3))


if __name__ == "__main__":
    main()
