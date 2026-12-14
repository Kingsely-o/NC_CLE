"""Supplementary Fig. 3b: distinct states per event by network class, K = 3..8.

At each K the active frames (at least four congested segments) are clustered
again with the production settings of cle.states.fit_states (5-95% bounds of
the six descriptors, MiniBatchKMeans with batch 8,192, 30 initialisations,
seed 42, 240 iterations). Each event's diversity is the number of distinct
states among its active frames. Per class the mean diversity is reported,
with a two-sided Mann-Whitney test of corridor against gridded events and
whether the means increase across the class order below.

Writes <CLE_OUT>/model_order/k_sensitivity.csv.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import MiniBatchKMeans

from cle import paths
from cle.descriptors import DESCRIPTORS
from cle.states import (
    BATCH_SIZE,
    PRODUCTION_INITS,
    SEED,
    active_mask,
    normalise,
    robust_bounds,
)

K_GRID = range(3, 9)
MAX_ITER = 240
ORDER = ["linear_corridor", "radial", "mixed_chaotic", "grid_like", "organic"]
DECIMALS = 3


def diversity_at_k(features: np.ndarray, event_ids: pd.Series, k: int) -> pd.Series:
    model = MiniBatchKMeans(
        k,
        random_state=SEED,
        n_init=PRODUCTION_INITS,
        batch_size=BATCH_SIZE,
        max_iter=MAX_ITER,
    ).fit(features)
    labels = pd.Series(model.predict(features), index=event_ids.index)
    return labels.groupby(event_ids).nunique()


def class_row(k: int, diversity: pd.Series, classes: pd.Series) -> dict:
    table = pd.DataFrame({"rep": diversity}).join(classes.rename("cls"), how="inner")
    means = {
        c: round(float(table.loc[table["cls"] == c, "rep"].mean()), DECIMALS)
        for c in ORDER
    }
    corridor = table.loc[table["cls"] == "linear_corridor", "rep"]
    gridded = table.loc[table["cls"] == "grid_like", "rep"]
    _, p_value = stats.mannwhitneyu(corridor, gridded, alternative="two-sided")
    ordered = [means[c] for c in ORDER]
    return {
        "K": k,
        **means,
        "p_linear_lt_grid": float(p_value),
        "monotone": bool(all(a < b for a, b in zip(ordered, ordered[1:]))),
    }


def main() -> None:
    frames = pd.read_csv(paths.STATE_DIR / paths.FRAME_FEATURES,
                         usecols=["event_id", "n_active_links", *DESCRIPTORS])
    signatures = pd.read_csv(
        paths.STATE_DIR / paths.SIGNATURES,
        usecols=["event_id", "dominant_substrate_type"],
    )
    if frames["event_id"].nunique() != len(signatures):
        raise ValueError(
            f"frame features cover {frames['event_id'].nunique()} events, "
            f"signatures {len(signatures)}"
        )
    active = frames[active_mask(frames)]
    features = normalise(active, robust_bounds(active))
    classes = signatures.set_index("event_id")["dominant_substrate_type"]
    rows = [
        class_row(k, diversity_at_k(features, active["event_id"], k), classes)
        for k in K_GRID
    ]
    out = paths.ensure(paths.MODEL_ORDER_DIR) / "k_sensitivity.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
