"""Model-order criterion battery for the state alphabet, K = 3..11
(Supplementary Note 3, "Adopted resolution and its limits").

No candidate K reaches the 0.75 split-half stability floor, so the selection
rule falls back to the maximum ARI, K = 5 at 0.680 (k_selection.csv). This
battery asks whether standard model-order criteria, run once with fixed
settings on the same normalised descriptors, agree on a resolution. No
setting is tuned to any K. Reported in the SI: silhouette and
Calinski-Harabasz favour K = 3, Davies-Bouldin and prediction strength K = 7
(peak 0.59), the 20-split ARI K = 8, and Gaussian-mixture BIC keeps falling
through K = 11.

Criteria:
  A  split-half ARI with frame-level halves, MiniBatchKMeans n_init=5 per
     half and a shared 20k evaluation sample (the selection rule itself uses
     60,000 frames), mean over 3 splits, plus a 20-split mean +- sd.
  B  mean silhouette, 10k stratified subsample, 5 draws.
  C  Davies-Bouldin (lower better), 50k subsample, 5 draws.
  D  Calinski-Harabasz (higher better), 50k subsample, 5 draws.
  E  prediction strength (Tibshirani & Walther 2005), frame-level halves,
     contingency form, 10 splits; conventional threshold 0.8-0.9.
  F  inertia elbow (second difference of the inertia curve; descriptive).
  G  Gaussian-mixture BIC, 50k subsample, 3 inits, full covariance
     (different model family; reported for completeness).

Production-style fits use MiniBatchKMeans(batch_size=8192) as in Methods.
Seeds fixed. Output: <CLE_OUT>/model_order/model_order_battery.json
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

from cle import paths

FRAMES = paths.STATE_DIR / "frame_state_table.csv.gz"
OUTDIR = paths.MODEL_ORDER_DIR
KS = list(range(3, 12))
SEED = 20260803
NORM = ["size_norm", "frag_norm", "solidity_norm", "elong_norm",
        "branchy_norm", "loops_norm"]


def fit_km(x: np.ndarray, k: int, seed: int, n_init: int = 5) -> MiniBatchKMeans:
    model = MiniBatchKMeans(n_clusters=k, batch_size=8192, n_init=n_init,
                            random_state=seed, max_iter=200)
    model.fit(x)
    return model


def split_half_ari(x: np.ndarray, k: int, rng: np.random.Generator,
                   n_splits: int) -> list[float]:
    scores = []
    for s in range(n_splits):
        perm = rng.permutation(len(x))
        half = len(x) // 2
        a, b = x[perm[:half]], x[perm[half:]]
        seed_a, seed_b = int(rng.integers(1 << 30)), int(rng.integers(1 << 30))
        ma, mb = fit_km(a, k, seed_a), fit_km(b, k, seed_b)
        ev = x[rng.choice(len(x), 20000, replace=False)]
        scores.append(float(adjusted_rand_score(ma.predict(ev), mb.predict(ev))))
    return scores


def prediction_strength(x: np.ndarray, k: int, rng: np.random.Generator,
                        n_splits: int = 10) -> list[float]:
    scores = []
    for s in range(n_splits):
        perm = rng.permutation(len(x))
        half = len(x) // 2
        train, test = x[perm[:half]], x[perm[half:]]
        seed_a, seed_b = int(rng.integers(1 << 30)), int(rng.integers(1 << 30))
        m_tr, m_te = fit_km(train, k, seed_a), fit_km(test, k, seed_b)
        lab_te = m_te.predict(test)
        lab_tr_on_te = m_tr.predict(test)
        ps_j = []
        for j in range(k):
            idx = lab_te == j
            n_j = int(idx.sum())
            if n_j < 2:
                continue
            counts = np.bincount(lab_tr_on_te[idx], minlength=k)
            same = float((counts * (counts - 1)).sum())
            ps_j.append(same / (n_j * (n_j - 1)))
        scores.append(float(min(ps_j)))
    return scores


def subsample_scores(x: np.ndarray, k: int, rng: np.random.Generator,
                     n_draws: int, n_sil: int = 10000, n_idx: int = 50000):
    sil, dbi, chi = [], [], []
    for s in range(n_draws):
        seed = int(rng.integers(1 << 30))
        model = fit_km(x, k, seed, n_init=5)
        labels = model.predict(x)
        pick_s = rng.choice(len(x), n_sil, replace=False)
        sil.append(float(silhouette_score(x[pick_s], labels[pick_s])))
        pick_i = rng.choice(len(x), n_idx, replace=False)
        dbi.append(float(davies_bouldin_score(x[pick_i], labels[pick_i])))
        chi.append(float(calinski_harabasz_score(x[pick_i], labels[pick_i])))
    return sil, dbi, chi


def main() -> None:
    paths.ensure(OUTDIR)
    fr = pd.read_csv(FRAMES, usecols=NORM + ["A"])
    x = fr.loc[fr["A"] > 0, NORM].to_numpy(np.float64)
    print(f"active frames: {len(x)}", flush=True)
    report: dict = {"n_frames": int(len(x)), "ks": KS}

    for k in KS:
        rng = np.random.default_rng(SEED + k)
        ari = split_half_ari(x, k, rng, n_splits=20)
        ps = prediction_strength(x, k, rng)
        sil, dbi, chi = subsample_scores(x, k, rng, n_draws=5)
        model = fit_km(x, k, SEED, n_init=30)
        report[f"K{k}"] = {
            "ari_protocol3": round(float(np.mean(ari[:3])), 4),
            "ari_mean20": round(float(np.mean(ari)), 4),
            "ari_sd20": round(float(np.std(ari)), 4),
            "silhouette": round(float(np.mean(sil)), 4),
            "silhouette_sd": round(float(np.std(sil)), 4),
            "davies_bouldin": round(float(np.mean(dbi)), 4),
            "calinski_harabasz": round(float(np.mean(chi)), 1),
            "prediction_strength": round(float(np.mean(ps)), 4),
            "prediction_strength_sd": round(float(np.std(ps)), 4),
            "inertia": round(float(model.inertia_), 1),
            "min_cluster_share": round(
                float(np.bincount(model.predict(x), minlength=k).min() / len(x)), 5),
        }
        print(f"K={k}: " + json.dumps(report[f"K{k}"]), flush=True)

    # GMM BIC on one fixed 50k subsample
    rng = np.random.default_rng(SEED)
    pick = rng.choice(len(x), 50000, replace=False)
    xb = x[pick]
    for k in KS:
        gm = GaussianMixture(n_components=k, covariance_type="full",
                             n_init=3, random_state=SEED, max_iter=200)
        gm.fit(xb)
        report[f"K{k}"]["gmm_bic"] = round(float(gm.bic(xb)), 1)
        print(f"K={k} gmm_bic={report[f'K{k}']['gmm_bic']}", flush=True)

    winners = {
        "ari_mean20": max(KS, key=lambda k: report[f"K{k}"]["ari_mean20"]),
        "silhouette": max(KS, key=lambda k: report[f"K{k}"]["silhouette"]),
        "davies_bouldin": min(KS, key=lambda k: report[f"K{k}"]["davies_bouldin"]),
        "calinski_harabasz": max(KS, key=lambda k: report[f"K{k}"]["calinski_harabasz"]),
        "prediction_strength": max(KS, key=lambda k: report[f"K{k}"]["prediction_strength"]),
        "gmm_bic": min(KS, key=lambda k: report[f"K{k}"]["gmm_bic"]),
    }
    report["winners"] = winners
    (OUTDIR / "model_order_battery.json").write_text(json.dumps(report, indent=2))
    print("winners:", json.dumps(winners), flush=True)


if __name__ == "__main__":
    main()
