"""Model-order selection for one corpus, on whole-event split halves.

For each candidate K the corpus's events are split at random into halves,
a partition is fitted on each half and both are used to predict the whole
corpus; their adjusted Rand index is the agreement. The median over the
splits is the score, and a resolution also has to keep every cluster above
a minimum share of frames.

One row per K is written, so a long sweep can be run as several short jobs
and resumed. The random draw is seeded per K, so a result does not depend
on the order the jobs ran in.

    python -m replication.select_k --corpus NAME              # every K
    python -m replication.select_k --corpus NAME --k 5        # one K
"""

from __future__ import annotations

import argparse
import pathlib

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from cle import paths
from replication import config as C
from replication.io import corpus_dir, load_frames
from replication.lib import fit


def score_k(matrix: np.ndarray, events: np.ndarray, k: int) -> dict:
    unique_events = np.unique(events)
    rng = np.random.default_rng(C.SEED + 10_000 * k)

    support = np.bincount(fit(matrix, k, C.SEED, C.N_INIT_SELECT).labels_,
                          minlength=k).min() / len(matrix)
    agreements = []
    for split in range(C.N_SPLITS):
        half = rng.permutation(unique_events)[:len(unique_events) // 2]
        mask = np.isin(events, half)
        first = fit(matrix[mask], k, C.SEED + split, C.N_INIT_SELECT)
        second = fit(matrix[~mask], k, C.SEED + 1000 + split,
                     C.N_INIT_SELECT)
        agreements.append(adjusted_rand_score(first.predict(matrix),
                                              second.predict(matrix)))
    return {"k": k,
            "ari_median": float(np.median(agreements)),
            "ari_mean": float(np.mean(agreements)),
            "ari_p10": float(np.percentile(agreements, 10)),
            "min_occupancy": float(support),
            "occ_ok": bool(support > C.MIN_OCCUPANCY),
            "n_splits": len(agreements)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True,
                        help="name of the corpus, used as the folder name")
    parser.add_argument("--frames", default=None,
                        help="per-frame table (default: "
                             "<CLE_INPUT>/<corpus>/frames.parquet)")
    parser.add_argument("--k", type=int, default=None,
                        help="score one resolution instead of the sweep")
    arguments = parser.parse_args()

    frames = load_frames(arguments.corpus, arguments.frames)
    matrix = frames[C.FEATURES].to_numpy(np.float64)
    events = frames.groupby(C.EVENT_KEYS, sort=False).ngroup().to_numpy()
    out = paths.ensure(corpus_dir(arguments.corpus))

    for k in ([arguments.k] if arguments.k else list(C.K_RANGE)):
        path = out / f"selection_K{k}.csv"
        if path.exists():
            print(f"K={k}: exists, skipping {path.name}")
            continue
        row = score_k(matrix, events, k)
        pd.DataFrame([row]).to_csv(path, index=False)
        print(f"{arguments.corpus} K={k}: "
              f"ARI median {row['ari_median']:.3f}, "
              f"smallest cluster {row['min_occupancy']:.4f}", flush=True)


if __name__ == "__main__":
    main()
