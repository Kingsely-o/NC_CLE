"""Network classes in onset-centred discs (Supplementary Note 5).

The disc signatures (onset_window_signatures.csv) describe the network inside
discs of radius 0.3, 0.5, 0.8 and 1.0 km centred on the first active frame's
length-weighted centroid. selfcal() places each axis on the within-network
5th-95th percentile scale, scores the five templates of cle.substrate and
applies the 0.03 Mixed margin. Unlike the footprint classifier, the meshedness
axis is the disc's raw meshedness and the branching axis its junction density.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TYPES5 = ["grid_like", "linear_corridor", "radial", "tributary", "organic"]
MIXED_MARGIN = 0.03


def selfcal(df: pd.DataFrame, pref: str) -> pd.DataFrame:
    """Template scores and labels for the disc with column prefix `pref`."""
    ax = {}
    raw = {
        "E": df[f"{pref}_sig_elong"], "Ht": df[f"{pref}_sig_H_theta"],
        "single": df[f"{pref}_sig_single_dir"],
        "ortho": df[f"{pref}_sig_ortho"], "rad": df[f"{pref}_sig_radiality"],
        "mesh": df[f"{pref}_alpha"], "branch": df[f"{pref}_junc_per_km"]}
    for k, v in raw.items():
        lo, hi = np.nanpercentile(v, 5), np.nanpercentile(v, 95)
        ax[k] = np.clip((v - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    s = pd.DataFrame({
        "grid_like": 0.55 * ax["ortho"] + 0.35 * ax["mesh"] + 0.10 * (1 - ax["Ht"]),
        "linear_corridor": 0.60 * ax["single"] + 0.35 * ax["E"]
        - 0.25 * ax["branch"] - 0.20 * ax["mesh"],
        "radial": 0.75 * ax["rad"] - 0.20 * ax["mesh"],
        "tributary": 0.55 * ax["branch"] + 0.35 * (1 - ax["mesh"])
        - 0.30 * ax["E"] - 0.20 * ax["ortho"],
        "organic": 0.50 * ax["Ht"] + 0.30 * ax["mesh"]
        + 0.20 * (1 - ax["ortho"]) - 0.20 * ax["E"]}).clip(0, 1)
    arr = s[TYPES5].to_numpy(float)
    srt = np.sort(arr, axis=1)
    lab = np.array(TYPES5, dtype=object)[arr.argmax(1)]
    lab[(srt[:, -1] - srt[:, -2]) < MIXED_MARGIN] = "mixed_chaotic"
    out = s.copy()
    out["label"] = lab
    return out
