"""Learning the state alphabet from the six descriptors.

Frames are described by the six morphological descriptors only. Auxiliary
quantities (occupancy, dominance, severity) and the life-cycle phase are
deliberately excluded from clustering, so the states are shapes and nothing
else, and the dominance results stay independent of the resolution K.

Model order is chosen by a pre-registered rule rather than assumed: among
the K whose split-half prediction agreement reaches the stability floor and
whose smallest cluster keeps a minimum share of active frames, take the
largest, that is the best-resolved stable partition. When no K reaches the
floor the rule falls back to the maximum agreement, and the alphabet must
then be read as a chosen resolution rather than a discovered cardinality.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score

from cle.descriptors import AUXILIARY, DESCRIPTORS, MIN_SEGMENTS

ARI_FLOOR = 0.75          # pre-registered split-half stability floor
MIN_SUPPORT = 0.005       # pre-registered smallest-cluster share
SPLIT_REPEATS = 3
EVAL_SAMPLE = 60_000      # frames redrawn per split for the agreement score
BATCH_SIZE = 8192
PRODUCTION_INITS = 30     # initialisations of the adopted fit
SELECTION_INITS = 10
SWEEP_INITS = 5
SEED = 42


def active_mask(frames: pd.DataFrame) -> np.ndarray:
    """Frames large enough to carry a shape vector."""
    return (frames["n_active_links"] >= MIN_SEGMENTS).to_numpy()


def robust_bounds(active: pd.DataFrame) -> dict:
    """5th-95th percentile scale of each descriptor, fit on active frames."""
    return {f: [float(np.percentile(active[f], 5)),
                float(np.percentile(active[f], 95))] for f in DESCRIPTORS}


def normalise(frames: pd.DataFrame, bounds: dict) -> np.ndarray:
    low = np.array([bounds[f][0] for f in DESCRIPTORS])
    high = np.array([bounds[f][1] for f in DESCRIPTORS])
    raw = frames[DESCRIPTORS].to_numpy(float)
    return np.clip((raw - low) / np.maximum(high - low, 1e-9), 0, 1)


def select_k(features: np.ndarray, mask: np.ndarray, k_min: int,
             k_max: int) -> tuple[pd.DataFrame, int, str]:
    """The pre-registered sweep: split-half agreement and cluster support."""
    rng = np.random.default_rng(11)
    active = features[mask]
    rows = []
    for k in range(k_min, k_max + 1):
        agreements = []
        for repeat in range(SPLIT_REPEATS):
            permutation = rng.permutation(len(active))
            half = len(active) // 2
            first = MiniBatchKMeans(k, random_state=repeat, n_init=SWEEP_INITS,
                                    batch_size=BATCH_SIZE).fit(
                                        active[permutation[:half]])
            second = MiniBatchKMeans(k, random_state=repeat + 50,
                                     n_init=SWEEP_INITS,
                                     batch_size=BATCH_SIZE).fit(
                                         active[permutation[half:]])
            sample = active[rng.choice(len(active),
                                       min(EVAL_SAMPLE, len(active)),
                                       replace=False)]
            agreements.append(adjusted_rand_score(first.predict(sample),
                                                  second.predict(sample)))
        fitted = MiniBatchKMeans(k, random_state=7, n_init=SELECTION_INITS,
                                 batch_size=BATCH_SIZE).fit(active)
        support = np.bincount(fitted.predict(active), minlength=k) / len(active)
        rows.append({"K": k, "bootstrap_ari": float(np.mean(agreements)),
                     "ari_min": float(np.min(agreements)),
                     "min_support": float(support.min())})
        print(f"K={k}: ARI={np.mean(agreements):.3f} "
              f"min_support={support.min():.4f}", flush=True)

    table = pd.DataFrame(rows)
    passing = table[(table.bootstrap_ari >= ARI_FLOOR)
                    & (table.min_support >= MIN_SUPPORT)]
    if len(passing):
        return (table, int(passing["K"].max()),
                f"largest K with ARI>={ARI_FLOOR} and support>={MIN_SUPPORT}")
    return (table, int(table.loc[table.bootstrap_ari.idxmax(), "K"]),
            "fallback: maximum agreement, no K reached the stability floor")


def order_and_tag(active: pd.DataFrame,
                  labels: np.ndarray) -> tuple[dict, pd.DataFrame]:
    """Number the learned states by increasing size; S0 is uncongested."""
    tagged = active.assign(cluster=labels)
    medians = tagged.groupby("cluster")[DESCRIPTORS + AUXILIARY].median()
    order = medians.sort_values("size").index.tolist()
    return {int(c): f"S{i + 1}" for i, c in enumerate(order)}, medians


def fit_states(frames: pd.DataFrame, k: int,
               bounds: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Cluster at a fixed K and label every frame.

    Frames too small to carry a shape vector take S0, the uncongested
    state, so onsets and exits are part of the sequence.
    """
    mask = active_mask(frames)
    active = frames[mask].reset_index(drop=True)
    bounds = bounds or robust_bounds(active)
    features = normalise(frames, bounds)

    model = MiniBatchKMeans(k, random_state=SEED, n_init=PRODUCTION_INITS,
                            batch_size=BATCH_SIZE, max_iter=240)
    model.fit(features[mask])
    labels = model.predict(features[mask])
    mapping, _ = order_and_tag(active, labels)

    out = frames.copy()
    state = np.array(["S0"] * len(out), dtype=object)
    state[mask] = pd.Series(labels).map(mapping).to_numpy()
    out["state"] = state
    out["state_index"] = out["state"].str.replace("S", "", regex=False).astype(int)
    out["cluster"] = -1
    out.loc[mask, "cluster"] = labels
    for i, name in enumerate(DESCRIPTORS):
        out[f"{name}_norm"] = features[:, i]
    # auxiliaries are normalised for downstream controls, never clustered on
    for name in ("A", "severity"):
        low = float(np.percentile(active[name], 5))
        high = float(np.percentile(active[name], 95))
        out[f"{name}_norm"] = np.clip(
            (out[name].to_numpy(float) - low) / max(high - low, 1e-9), 0, 1)
    out["relative_t"] = (out["frame_index"]
                         - out.groupby("event_id")["frame_index"].transform("min"))
    return out, bounds


def tag_states(catalog: pd.DataFrame) -> dict:
    """Descriptive, mutually distinct names from the six descriptors.

    Size sets a coarse family (small single-component corridors, then
    medium multi-component clusters, then large fragmented sprawls). Within
    the small family the dominant shape descriptor resolves the state,
    branchiness first and elongation second. These are the fine names at
    the adopted resolution; the coarse family is recorded separately.
    """
    tags = {"S0": "uncongested"}
    active = catalog[catalog["state"] != "S0"].sort_values("size")
    small = active[active["size"] < 0.45]
    medium = active[(active["size"] >= 0.45) & (active["size"] < 1.0)]
    large = active[active["size"] >= 1.0].sort_values("size")

    branch_max = small["branchy"].max() if len(small) else 0.0
    plain_elong_max = (small.loc[small["branchy"] <= 1e-9, "elong"].max()
                       if len(small) else 0.0)
    for _, row in small.iterrows():
        if row["branchy"] >= branch_max - 1e-9 and branch_max > 0:
            tag = "branched_fragment"
        elif row["branchy"] > 1e-9:
            tag = "branched_corridor"
        elif row["elong"] >= plain_elong_max - 1e-9 and plain_elong_max > 0:
            tag = "long_corridor"
        else:
            tag = "single_corridor"
        tags[row["state"]] = tag
    for _, row in medium.iterrows():
        tags[row["state"]] = "compact_multicluster"
    for i, (_, row) in enumerate(large.iterrows()):
        tags[row["state"]] = ("extensive_fragmented" if i == len(large) - 1
                              else "large_fragmented")
    return tags


def family_of(tag: str) -> str:
    """Collapse a fine state tag to its coarse morphological family.

    The four families are the structure that survives below the
    pre-registered stability floor; a finer K sub-resolves within them.
    """
    if tag in ("branched_fragment", "branched_corridor"):
        return "branched"
    if tag in ("single_corridor", "long_corridor"):
        return "linear"
    if tag == "compact_multicluster":
        return "compact_multicluster"
    if tag in ("large_fragmented", "extensive_fragmented"):
        return "extensive_fragmented"
    return "uncongested"


def build_catalog(frames: pd.DataFrame) -> pd.DataFrame:
    """Median descriptor profile, support and name of every state."""
    columns = (DESCRIPTORS + [f"{f}_norm" for f in DESCRIPTORS] + AUXILIARY
               + ["A_norm", "severity_norm"])
    catalog = frames[frames["state"] != "S0"].groupby(
        "state")[columns].median().reset_index()
    anchor = {"state": "S0", **{c: 0.0 for c in columns}}
    catalog = pd.concat([pd.DataFrame([anchor]), catalog], ignore_index=True)
    catalog["state_index"] = catalog["state"].str.replace(
        "S", "", regex=False).astype(int)
    catalog = catalog.sort_values("state_index").reset_index(drop=True)
    support = frames["state"].value_counts()
    catalog["support_n"] = catalog["state"].map(support).fillna(0).astype(int)
    catalog["support_fraction"] = catalog["support_n"] / len(frames)
    catalog["state_tag"] = catalog["state"].map(tag_states(catalog))
    catalog["morphological_family"] = catalog["state_tag"].map(family_of)
    return catalog
