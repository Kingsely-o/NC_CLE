"""Apply the selection rule to one corpus, fit its alphabet, and measure it.

Reads the per-K scores written by replication.select_k, adopts the largest
resolution that clears both gates, and falls back to the best agreement
when none does; a fallback is recorded in the summary, and an alphabet
adopted that way is a chosen resolution, not a discovered one.

Writes, into <CLE_OUT>/replication/<corpus>/:

    selection.csv     the per-K scores, assembled
    centroids.csv     state centroids in the normalised space, with occupancy
    labels.parquet    the state of every frame
    transitions_growth.csv, transitions_recovery.csv
    dwell.csv         mean dwell per state against the shuffle null
    iasym_null.npy    the phase-permutation null draws
    summary.json      resolution, occupancy, asymmetry, dwell range

    python -m replication.fit_states --corpus NAME
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from cle import paths
from replication import config as C
from replication.io import corpus_dir, load_frames
from replication.lib import dwell, fit, iasym_null, transitions


def adopt_k(scores: pd.DataFrame) -> tuple[int, bool]:
    """The largest resolution clearing both gates, else the best agreement."""
    passing = scores[(scores.ari_median >= C.ARI_GATE) & scores.occ_ok]
    if len(passing):
        return int(passing.k.max()), False
    return int(scores.loc[scores.ari_median.idxmax(), "k"]), True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--frames", default=None)
    parser.add_argument("--allow-partial-sweep", action="store_true",
                        help="adopt a resolution from an incomplete "
                             "sweep; the rule is then applied to the "
                             "resolutions present only")
    arguments = parser.parse_args()

    out = paths.ensure(corpus_dir(arguments.corpus))
    frames = load_frames(arguments.corpus, arguments.frames)

    files = sorted(out.glob("selection_K*.csv"))
    if not files:
        raise FileNotFoundError(
            f"no selection scores in {out}; run "
            f"python -m replication.select_k --corpus {arguments.corpus}")
    scores = pd.concat([pd.read_csv(f) for f in files]).sort_values("k")
    scores.to_csv(out / "selection.csv", index=False)
    missing = sorted(set(C.K_RANGE) - set(scores.k))
    if missing and not arguments.allow_partial_sweep:
        raise SystemExit(
            f"no selection scores for K = {missing}. Adopting a resolution "
            "from a partial sweep can change K silently; finish the sweep, "
            "or pass --allow-partial-sweep to accept the risk.")
    k, fell_back = adopt_k(scores)
    print(scores.to_string(index=False))
    print(f"K* = {k}   fell back = {fell_back}", flush=True)

    rng = np.random.default_rng(C.SEED)
    matrix = frames[C.FEATURES].to_numpy(np.float64)
    model = fit(matrix, k, C.SEED, C.N_INIT_PRODUCTION)

    # number the states by increasing size, as in the main analysis
    order = np.argsort(model.cluster_centers_[:, 0])
    remap = np.zeros(k, int)
    remap[order] = np.arange(k)
    labels = remap[model.labels_]
    centroids = model.cluster_centers_[order]
    occupancy = np.bincount(labels, minlength=k) / len(labels)

    carried = [c for c in C.EVENT_KEYS + ["frame_idx", "ffp", "stratum"]
               if c in frames.columns]
    labelled = frames[carried].copy()
    labelled["state"] = labels + 1                  # S0 is reserved
    labelled.to_parquet(out / "labels.parquet")

    growth, recovery = transitions(frames, labels, k)
    observed, rows, null_median, p_iasym, null = iasym_null(
        frames, labels, k, rng)
    np.save(out / "iasym_null.npy", null)
    dwell_table = dwell(frames, labels, k, rng)

    names = ["S0"] + [f"S{i + 1}" for i in range(k)]
    pd.DataFrame(centroids, columns=C.FEATURES,
                 index=names[1:]).assign(occupancy=occupancy).to_csv(
                     out / "centroids.csv")
    pd.DataFrame(growth, index=names, columns=names).to_csv(
        out / "transitions_growth.csv")
    pd.DataFrame(recovery, index=names, columns=names).to_csv(
        out / "transitions_recovery.csv")
    dwell_table.to_csv(out / "dwell.csv", index=False)

    summary = {
        "corpus": arguments.corpus,
        "n_frames": int(len(frames)),
        "n_events": int(frames.groupby(C.EVENT_KEYS).ngroups),
        "k": k,
        "fell_back": fell_back,
        "occupancy": {f"S{i + 1}": round(float(o), 4)
                      for i, o in enumerate(occupancy)},
        "iasym": observed,
        "iasym_supported_rows": rows,
        "iasym_null_median": null_median,
        "iasym_p": p_iasym,
        "n_permutation_draws": int(len(null)),
        "dwell_ratio_min": float(np.nanmin(dwell_table.ratio)),
        "dwell_ratio_max": float(np.nanmax(dwell_table.ratio)),
        "dwell_all_above_null": bool((dwell_table.p <= 0.05).all()),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
