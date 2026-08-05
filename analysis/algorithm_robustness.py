"""Two questions about alternative clusterers, settings fixed in advance.

A. Does another algorithm family's criterion landscape favour K=5?
   Ward linkage on three independent 10k subsamples: silhouette, DB, CH
   across K=3..11 (one tree per draw gives every K).
B. At K=5, do alternative algorithms recover the PUBLISHED five states?
   ARI between the published frame labels and (i) Ward@5 on each draw,
   (ii) full-covariance GMM@5 fit on 100k and evaluated on each draw,
   (iii) a fresh KMeans@5 (algorithm-noise baseline: how much ARI two
   runs of the SAME family lose to seed noise).
Output: <CLE_OUT>/model_order/algorithm_robustness.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import cut_tree, linkage
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.mixture import GaussianMixture

from cle import paths

STATE = paths.STATE_DIR
OUT = paths.MODEL_ORDER_DIR
KS = list(range(3, 12))
SEED = 20260803
NORM = ["size_norm", "frag_norm", "solidity_norm", "elong_norm",
        "branchy_norm", "loops_norm"]

def main() -> None:
    fr = pd.read_csv(STATE / "frame_state_table.csv.gz", usecols=NORM + ["A", "state"])
    act = fr[fr["A"] > 0].reset_index(drop=True)
    x_all = act[NORM].to_numpy(np.float64)
    pub = act["state"].to_numpy()
    rng = np.random.default_rng(SEED)

    report = {"ward_sweeps": [], "ari_at_k5": {"ward": [], "gmm": [], "kmeans_reseed": []}}

    gmm = GaussianMixture(n_components=5, covariance_type="full", n_init=3,
                          random_state=SEED, max_iter=200)
    gmm.fit(x_all[rng.choice(len(x_all), 100000, replace=False)])

    for draw in range(3):
        idx = rng.choice(len(x_all), 10000, replace=False)
        xs, ps = x_all[idx], pub[idx]
        z = linkage(xs, method="ward")
        sweep = {}
        for k in KS:
            lab = cut_tree(z, n_clusters=k).ravel()
            sweep[k] = {
                "silhouette": round(float(silhouette_score(xs, lab)), 4),
                "davies_bouldin": round(float(davies_bouldin_score(xs, lab)), 4),
                "calinski_harabasz": round(float(calinski_harabasz_score(xs, lab)), 1),
            }
        report["ward_sweeps"].append(sweep)
        report["ari_at_k5"]["ward"].append(
            round(float(adjusted_rand_score(ps, cut_tree(z, n_clusters=5).ravel())), 4))
        report["ari_at_k5"]["gmm"].append(
            round(float(adjusted_rand_score(ps, gmm.predict(xs))), 4))
        km = KMeans(n_clusters=5, n_init=10, random_state=SEED + 100 + draw).fit(xs)
        report["ari_at_k5"]["kmeans_reseed"].append(
            round(float(adjusted_rand_score(ps, km.labels_)), 4))

    for crit, better in (("silhouette", max), ("davies_bouldin", min),
                         ("calinski_harabasz", max)):
        winners = [better(KS, key=lambda k: s[k][crit]) for s in report["ward_sweeps"]]
        report[f"ward_winner_{crit}"] = winners
    (paths.ensure(OUT) / "algorithm_robustness.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "ward_sweeps"}, indent=1))
    for i, s in enumerate(report["ward_sweeps"]):
        print(f"draw{i}: sil@5={s[5]['silhouette']} sil@7={s[7]['silhouette']} "
              f"DB@5={s[5]['davies_bouldin']} DB@7={s[7]['davies_bouldin']}")



if __name__ == "__main__":
    main()
