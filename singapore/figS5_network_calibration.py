"""Retained 60-bin event-level raw-meshedness distribution (current Fig.S5)."""
from pathlib import Path
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if __package__:
    from .check_reproduction import load_json, verify_file_hash
else:
    from check_reproduction import load_json, verify_file_hash

ROOT = Path(__file__).resolve().parents[1]
STATE = Path(os.environ.get("CLE_STATE", Path(
    os.environ.get("SINGAPORE_DATA_ROOT", ROOT / "singapore/data")) / "state"))
OUT = Path(os.environ.get("CLE_FIGURES", ROOT / "singapore/output/figures"))


def main() -> None:
    source = STATE / "event_substrate_signatures.csv"
    expected = load_json(ROOT / "singapore/data_manifest.json")["files"][
        "state/event_substrate_signatures.csv"]
    verify_file_hash(source, expected)
    events = pd.read_csv(source,
                         usecols=["event_id", "alpha_raw"])
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7, "axes.labelsize": 7, "axes.linewidth": 0.7,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    fig, ax = plt.subplots(figsize=(88 / 25.4, 62 / 25.4), dpi=600)
    fig.subplots_adjust(left=0.17, right=0.97, bottom=0.22, top=0.94)
    ax.hist(events["alpha_raw"], bins=60, color="#3d5a80", alpha=0.85)
    median = events["alpha_raw"].median()
    ax.axvline(median, color="#d1495b", ls="--", lw=1.4)
    ax.text(median, ax.get_ylim()[1] * 0.94, f"  median {median:.3f}",
            color="#d1495b", fontsize=7)
    ax.set_xlabel(r"Local meshedness, $\alpha$ (per event)")
    ax.set_ylabel("Events")
    ax.spines[["top", "right"]].set_visible(False)
    OUT.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "svg", "png"):
        fig.savefig(OUT / f"figS5_network_calibration.{extension}",
                    bbox_inches="tight", facecolor="white")
    counts, edges = np.histogram(events["alpha_raw"], bins=60)
    pd.DataFrame({"left": edges[:-1], "right": edges[1:], "events": counts}).to_csv(
        OUT / "figS5_histogram.csv", index=False)
    plt.close(fig)


if __name__ == "__main__":
    main()
