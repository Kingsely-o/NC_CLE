"""Two threats to the descriptive claim that are independent of the
substrate-window question, tested on the published labels.

A. Spatial pseudo-replication. Events recur on the same corridors and in
   the same neighbourhoods, so day-clustered errors do not describe the
   effective sample. Every class contrast is re-estimated with errors
   clustered on 2 km spatial cells, with a spatial block bootstrap, and
   with a spatial holdout (fit west, test east) and a temporal holdout
   (first half of the window, tested on the second).

B. Size confound in the irreversibility ordering. Corridor events are
   three times larger than gridded events at the peak, so the ordering of
   the growth-recovery asymmetry could be a size effect. I is recomputed
   within peak-extent quartiles.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

from cle import paths
from cle.config import CELL_SIZE

STATE = paths.STATE_DIR
OUT = paths.WINDOW_DIR
GROWTH_PHASES = {"onset", "growth", "peak_plateau"}
ALL6 = [f"S{i}" for i in range(6)]
CLASSES = ["linear_corridor", "radial", "grid_like", "organic",
           "mixed_chaotic"]


def iasym(sub: pd.DataFrame, min_row: int = 50) -> float:
    seq = sub.sort_values(["event_id", "frame_index"])
    same = seq["event_id"].to_numpy()[1:] == seq["event_id"].to_numpy()[:-1]
    cons = seq["frame_index"].to_numpy()[1:] == \
        seq["frame_index"].to_numpy()[:-1] + 1
    ok = same & cons
    frm = seq["state"].to_numpy()[:-1][ok]
    to = seq["state"].to_numpy()[1:][ok]
    grow = np.isin(seq["phase"].to_numpy()[:-1][ok], list(GROWTH_PHASES))
    idx = {s: i for i, s in enumerate(ALL6)}
    C = {}
    for name, m in (("g", grow), ("r", ~grow)):
        M = np.zeros((6, 6))
        for a, b in zip(frm[m], to[m]):
            M[idx[a], idx[b]] += 1
        C[name] = M
    P = {k: np.divide(v, v.sum(1, keepdims=True), out=np.zeros_like(v),
                      where=v.sum(1, keepdims=True) > 0)
         for k, v in C.items()}
    supp = [i for i in range(6)
            if C["g"][i].sum() >= min_row and C["r"][i].sum() >= min_row]
    if not supp:
        return np.nan
    return float(np.mean([0.5 * np.abs(P["g"][i] - P["r"][i]).sum()
                          for i in supp]))


def main() -> None:
    sig = pd.read_csv(STATE / "event_substrate_signatures.csv",
                      usecols=["event_id", "alpha_raw", "peak_cov_km",
                               "centroid_x", "centroid_y",
                               "dominant_substrate_type"]).set_index(
        "event_id")
    ft = pd.read_csv(STATE / "frame_state_table.csv.gz",
                     usecols=["event_id", "frame_index", "state", "A",
                              "Rmax", "phase", "day"])
    act = ft[ft["A"] > 0]

    ev = sig.copy()
    ev["cls"] = ev["dominant_substrate_type"]
    ev["giant"] = ((act["Rmax"] >= 0.8) & (act["A"] >= 0.03)) \
        .groupby(act["event_id"]).any().reindex(ev.index).fillna(False)
    ev["rep"] = act.groupby("event_id")["state"].nunique().reindex(ev.index)
    ev["day"] = ft.groupby("event_id")["day"].first().reindex(ev.index)
    ev["cell"] = (ev["centroid_x"] // CELL_SIZE).astype(int).astype(str) \
        + "_" + (ev["centroid_y"] // CELL_SIZE).astype(int).astype(str)
    ev["log_size"] = np.log(ev["peak_cov_km"] + 1e-9)
    ev = ev.dropna(subset=["rep"])
    rep_out: dict = {}

    print("=== A1. how many distinct places does each class occupy? ===")
    for c in CLASSES:
        s = ev[ev["cls"] == c]
        cells = s["cell"].nunique()
        top = s["cell"].value_counts()
        print(f"  {c:16s} n={len(s):5d}  cells={cells:4d}  "
              f"events per cell median {top.median():.0f}, max {top.max()}"
              f"  top-5 cells hold {top.head(5).sum() / len(s):.0%}")
        rep_out[f"places_{c}"] = {"n": int(len(s)), "cells": int(cells),
                                  "top5_share": round(
                                      float(top.head(5).sum() / len(s)), 3)}

    print("\n=== A2. corridor vs gridded repertoire gap under three "
          "inference regimes ===")
    two = ev[ev["cls"].isin(["linear_corridor", "grid_like"])].copy()
    two["grid"] = (two["cls"] == "grid_like").astype(float)
    m_plain = smf.ols("rep ~ grid + log_size", data=two).fit(cov_type="HC3")
    m_day = smf.ols("rep ~ grid + log_size", data=two).fit(
        cov_type="cluster", cov_kwds={"groups": two["day"]})
    m_cell = smf.ols("rep ~ grid + log_size", data=two).fit(
        cov_type="cluster", cov_kwds={"groups": two["cell"]})
    for tag, m in (("HC3", m_plain), ("day-clustered", m_day),
                   ("2 km cell-clustered", m_cell)):
        ci = m.conf_int().loc["grid"]
        print(f"  {tag:22s} grid {m.params['grid']:+.3f}  "
              f"CI [{ci[0]:+.3f}, {ci[1]:+.3f}]  p={m.pvalues['grid']:.2e}")
        rep_out[f"rep_gap_{tag}"] = {
            "coef": round(float(m.params["grid"]), 3),
            "ci": [round(float(ci[0]), 3), round(float(ci[1]), 3)],
            "p": float(m.pvalues["grid"])}

    rng = np.random.default_rng(42)
    cells = two["cell"].unique()
    draws = []
    by_cell = {c: two[two["cell"] == c] for c in cells}
    for _ in range(400):
        pick = rng.choice(cells, len(cells), replace=True)
        samp = pd.concat([by_cell[c] for c in pick])
        if samp["grid"].nunique() < 2:
            continue
        draws.append(smf.ols("rep ~ grid + log_size",
                             data=samp).fit().params["grid"])
    draws = np.array(draws)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    print(f"  spatial block bootstrap   grid {draws.mean():+.3f}  "
          f"CI [{lo:+.3f}, {hi:+.3f}]  "
          f"share of draws <= 0: {(draws <= 0).mean():.3f}")
    rep_out["rep_gap_spatial_bootstrap"] = {
        "mean": round(float(draws.mean()), 3),
        "ci": [round(float(lo), 3), round(float(hi), 3)],
        "share_le_zero": round(float((draws <= 0).mean()), 4)}

    print("\n=== A3. consolidation contrast under the same regimes ===")
    two["giant_f"] = two["giant"].astype(float)
    for tag, kw in (("HC3", {"cov_type": "HC3"}),
                    ("day-clustered", {"cov_type": "cluster",
                                       "cov_kwds": {"groups": two["day"]}}),
                    ("2 km cell-clustered",
                     {"cov_type": "cluster",
                      "cov_kwds": {"groups": two["cell"]}})):
        m = smf.logit("giant_f ~ grid + log_size", data=two).fit(disp=0, **kw)
        ci = m.conf_int().loc["grid"]
        print(f"  {tag:22s} grid {m.params['grid']:+.3f}  "
              f"CI [{ci[0]:+.3f}, {ci[1]:+.3f}]  p={m.pvalues['grid']:.2e}")
        rep_out[f"giant_gap_{tag}"] = {
            "coef": round(float(m.params["grid"]), 3),
            "p": float(m.pvalues["grid"])}

    print("\n=== A4. holdouts (fit on one part, test on the held-out "
          "part) ===")
    med_x = ev["centroid_x"].median()
    days_sorted = sorted(ev["day"].unique())
    half = set(days_sorted[: len(days_sorted) // 2])
    for tag, mask in (("west -> east", ev["centroid_x"] <= med_x),
                      ("first half -> second half", ev["day"].isin(half))):
        held = ev[~mask]
        h2 = held[held["cls"].isin(["linear_corridor", "grid_like"])].copy()
        h2["grid"] = (h2["cls"] == "grid_like").astype(float)
        if len(h2) < 50:
            continue
        m = smf.ols("rep ~ grid + log_size", data=h2).fit(
            cov_type="cluster", cov_kwds={"groups": h2["cell"]})
        g = h2.groupby("cls").agg(rep=("rep", "mean"),
                                  giant=("giant", "mean"), n=("rep", "size"))
        print(f"  held-out {tag:26s} corridor rep "
              f"{g.loc['linear_corridor', 'rep']:.2f} vs gridded "
              f"{g.loc['grid_like', 'rep']:.2f}; giant "
              f"{g.loc['linear_corridor', 'giant']:.0%} vs "
              f"{g.loc['grid_like', 'giant']:.0%}; "
              f"adj gap {m.params['grid']:+.3f} p={m.pvalues['grid']:.1e}")
        rep_out[f"holdout_{tag}"] = {
            "coef": round(float(m.params["grid"]), 3),
            "p": float(m.pvalues["grid"]),
            "n": int(len(h2))}

    print("\n=== B. irreversibility within peak-extent quartiles ===")
    ev["q"] = pd.qcut(ev["peak_cov_km"], 4, labels=False, duplicates="drop")
    ftx = ft.merge(ev[["cls", "q"]], left_on="event_id", right_index=True)
    tab = {}
    for c in CLASSES:
        row = {"all": round(iasym(ftx[ftx["cls"] == c]), 3)}
        for q in sorted(ev["q"].dropna().unique()):
            sub = ftx[(ftx["cls"] == c) & (ftx["q"] == q)]
            if sub["event_id"].nunique() < 25:
                continue
            v = iasym(sub)
            if np.isfinite(v):
                row[f"Q{int(q) + 1}"] = round(v, 3)
        tab[c] = row
        print(f"  {c:16s} " + "  ".join(f"{k} {v:.3f}"
                                        for k, v in row.items()))
    rep_out["iasym_by_quartile"] = tab

    # pooled within-quartile contrast: is the corridor excess still there
    # once corridor and gridded events are compared at the same size?
    print("\n  within-quartile corridor minus gridded:")
    for q in sorted(ev["q"].dropna().unique()):
        a = ftx[(ftx["cls"] == "linear_corridor") & (ftx["q"] == q)]
        b = ftx[(ftx["cls"] == "grid_like") & (ftx["q"] == q)]
        if a["event_id"].nunique() < 25 or b["event_id"].nunique() < 25:
            continue
        va, vb = iasym(a), iasym(b)
        if np.isfinite(va) and np.isfinite(vb):
            print(f"    Q{int(q) + 1}: corridor {va:.3f} (n="
                  f"{a['event_id'].nunique()}) vs gridded {vb:.3f} (n="
                  f"{b['event_id'].nunique()})  diff {va - vb:+.3f}")

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "spatial_and_size_report.json").write_text(
        json.dumps(rep_out, indent=1, default=str))
    print(f"\n-> {OUT / 'spatial_and_size_report.json'}")


if __name__ == "__main__":
    main()
