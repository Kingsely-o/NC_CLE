"""Re-run the paper's core comparisons on OUTCOME-INDEPENDENT substrate
windows (fixed-radius discs at the onset centroid) and with spatially
clustered inference.

Two things are tested at once:
  1. does the fabric contrast survive when the window can no longer inherit
     the event's own extent and shape;
  2. how much of the apparent precision survives when events are treated as
     clustered in space rather than independent.

Everything is reported side by side with the published footprint-buffer
numbers so the change is legible.
"""
from __future__ import annotations

import itertools
import json
import pathlib

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import mannwhitneyu

from cle import paths
from cle.config import FRAME_MINUTES

STATE = paths.STATE_DIR
WIN = paths.WINDOW_DIR / "onset_window_signatures.csv"
OUT = paths.WINDOW_DIR
RADII = [0.3, 0.5, 0.8, 1.0]
TYPES5 = ["grid_like", "linear_corridor", "radial", "tributary", "organic"]
CLASSES = ["linear_corridor", "radial", "grid_like", "organic",
           "mixed_chaotic"]
MIXED_MARGIN = 0.03
GROWTH_PHASES = {"onset", "growth", "peak_plateau"}
STATES = [f"S{i}" for i in range(1, 6)]
ALL6 = [f"S{i}" for i in range(6)]


def selfcal(df: pd.DataFrame, pref: str) -> pd.DataFrame:
    """Place the seven axes on the within-network 5th-95th percentile
    scale, exactly the calibration philosophy of the published classifier,
    then score the five templates and apply the mixed-margin rule."""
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
        "grid_like": 0.55 * ax["ortho"] + 0.35 * ax["mesh"]
        + 0.10 * (1 - ax["Ht"]),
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


def iasym(sub: pd.DataFrame) -> float:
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
            if C["g"][i].sum() >= 50 and C["r"][i].sum() >= 50]
    if not supp:
        return np.nan
    return float(np.mean([0.5 * np.abs(P["g"][i] - P["r"][i]).sum()
                          for i in supp]))


def main() -> None:
    paths.ensure(OUT)
    win = pd.read_csv(WIN)
    sig = pd.read_csv(STATE / "event_substrate_signatures.csv",
                      usecols=["event_id", "alpha_raw", "peak_cov_km",
                               "dominant_substrate_type"])
    ft = pd.read_csv(STATE / "frame_state_table.csv.gz",
                     usecols=["event_id", "frame_index", "state", "A",
                              "Rmax", "phase", "day"])
    act = ft[ft["A"] > 0]

    ev = win.set_index("event_id")
    ev["published_class"] = sig.set_index("event_id")[
        "dominant_substrate_type"]
    ev["published_alpha"] = sig.set_index("event_id")["alpha_raw"]
    ev["peak_cov_km"] = sig.set_index("event_id")["peak_cov_km"]
    ev["giant"] = ((act["Rmax"] >= 0.8) & (act["A"] >= 0.03)) \
        .groupby(act["event_id"]).any().reindex(ev.index).fillna(False)
    ev["repertoire"] = act.groupby("event_id")["state"].nunique() \
        .reindex(ev.index)
    pk = act.loc[act.groupby("event_id")["A"].idxmax()].set_index("event_id")
    ev["peak_hour"] = pk["frame_index"] * FRAME_MINUTES / 60
    ev["weekend"] = pd.to_datetime(
        ft.groupby("event_id")["day"].first()).dt.dayofweek.reindex(
        ev.index) >= 5
    ev["cell"] = (ev["onset_x"] // 2).astype(int).astype(str) + "_" + \
        (ev["onset_y"] // 2).astype(int).astype(str)
    ev = ev.dropna(subset=["repertoire", "published_class"])
    print(f"events with both windows: {len(ev)}\n")

    report: dict = {"n_events": int(len(ev))}
    for r in RADII:
        pref = f"r{r}"
        sc = selfcal(ev, pref)
        ev[f"class_{r}"] = sc["label"].to_numpy()
        agree = float((ev[f"class_{r}"] == ev["published_class"]).mean())
        shares = ev[f"class_{r}"].value_counts(normalize=True)
        print(f"=== disc radius {r} km ===")
        print(f"  agreement with published labels: {agree:.1%}")
        print("  class shares:", {k: f"{v:.1%}" for k, v in
                                  shares.items()})
        rr = {"agreement": round(agree, 3),
              "shares": {k: round(float(v), 4) for k, v in shares.items()},
              "n": {k: int(v) for k, v in
                    ev[f"class_{r}"].value_counts().items()}}

        # core contrasts under the exogenous label
        for name, col in (("repertoire", "repertoire"),
                          ("giant", "giant")):
            vals = {c: float(ev.loc[ev[f"class_{r}"] == c, col].mean())
                    for c in CLASSES if (ev[f"class_{r}"] == c).sum() >= 20}
            rr[name] = {k: round(v, 3) for k, v in vals.items()}
            print(f"  {name}: " + ", ".join(f"{k.split('_')[0]} {v:.2f}"
                                            for k, v in vals.items()))
        a = ev.loc[ev[f"class_{r}"] == "linear_corridor", "repertoire"]
        b = ev.loc[ev[f"class_{r}"] == "grid_like", "repertoire"]
        if len(a) >= 20 and len(b) >= 20:
            u, p = mannwhitneyu(a, b, alternative="two-sided")
            rr["repertoire_MW_p"] = float(p)
            print(f"  corridor {a.mean():.2f} (n={len(a)}) vs gridded "
                  f"{b.mean():.2f} (n={len(b)}), MW p={p:.2e}")
        report[f"disc_{r}"] = rr
        print()

    # T3 with exogenous alpha, three inference regimes
    print("=== T3 consolidation logit: published vs exogenous alpha ===")
    z = lambda s: (s - s.mean()) / s.std()
    y = ev["giant"].astype(float)
    base = pd.DataFrame({
        "z_logcov": z(np.log(ev["peak_cov_km"] + 1e-9)),
        "sin_h": np.sin(2 * np.pi * ev["peak_hour"] / 24),
        "cos_h": np.cos(2 * np.pi * ev["peak_hour"] / 24),
        "weekend": ev["weekend"].astype(float)}, index=ev.index)
    t3 = {}
    for tag, alpha_col in [("published_footprint_buffer", "published_alpha")] \
            + [(f"onset_disc_{r}km", f"r{r}_alpha") for r in RADII]:
        X = base.copy()
        X["z_alpha"] = z(ev[alpha_col])
        X = sm.add_constant(X)
        keep = X.notna().all(axis=1) & y.notna()
        Xk, yk = X[keep], y[keep]
        cellk = ev.loc[keep, "cell"]
        dayk = ft.groupby("event_id")["day"].first().reindex(ev.index)[keep]
        m = sm.Logit(yk, Xk).fit(disp=0)
        mc = sm.Logit(yk, Xk).fit(disp=0, cov_type="cluster",
                                  cov_kwds={"groups": cellk})
        md = sm.Logit(yk, Xk).fit(disp=0, cov_type="cluster",
                                  cov_kwds={"groups": dayk})
        t3[tag] = {"coef": round(float(m.params["z_alpha"]), 3),
                   "p_hc": float(m.pvalues["z_alpha"]),
                   "p_spatial_cluster": float(mc.pvalues["z_alpha"]),
                   "ci_spatial": [round(float(v), 3) for v in
                                  mc.conf_int().loc["z_alpha"]],
                   "p_day_cluster": float(md.pvalues["z_alpha"])}
        print(f"  {tag:28s} n={len(yk)} z_alpha {m.params['z_alpha']:+.3f}  "
              f"p(plain) {m.pvalues['z_alpha']:.1e}  "
              f"p(space-clustered) {mc.pvalues['z_alpha']:.1e}  "
              f"CI {mc.conf_int().loc['z_alpha'].round(3).tolist()}")
    report["T3"] = t3

    # irreversibility ordering under the exogenous label (r = 0.5 km)
    print("\n=== irreversibility by exogenous class (0.5 km disc) ===")
    cls_map = ev["class_0.5"]
    ftx = ft.merge(cls_map.rename("cls"), left_on="event_id",
                   right_index=True)
    iso = {}
    for c in CLASSES:
        sub = ftx[ftx["cls"] == c]
        if sub["event_id"].nunique() < 20:
            continue
        iso[c] = round(iasym(sub), 3)
        print(f"  {c:16s} I = {iso[c]:.3f}  "
              f"(n = {sub['event_id'].nunique()})")
    report["iasym_exogenous_0.5km"] = iso

    # size-matched irreversibility, the size confound
    print("\n=== size-matched irreversibility (peak-extent quartiles) ===")
    ev["q"] = pd.qcut(ev["peak_cov_km"], 4, labels=False, duplicates="drop")
    matched = {}
    for c in ["linear_corridor", "grid_like", "organic"]:
        vals = []
        for q in sorted(ev["q"].dropna().unique()):
            ids = ev[(ev["class_0.5"] == c) & (ev["q"] == q)].index
            if len(ids) < 25:
                continue
            v = iasym(ftx[ftx["event_id"].isin(ids)])
            if np.isfinite(v):
                vals.append((int(q), round(v, 3), len(ids)))
        matched[c] = vals
        print(f"  {c:16s} " + "  ".join(f"Q{q + 1} {v:.3f} (n={n})"
                                        for q, v, n in vals))
    report["iasym_size_matched"] = matched

    (OUT / "exogenous_window_report.json").write_text(
        json.dumps(report, indent=1, default=str))
    print(f"\n-> {OUT / 'exogenous_window_report.json'}")


if __name__ == "__main__":
    main()
