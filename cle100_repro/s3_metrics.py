"""S3 - per-city statistics behind Figs 7-8 (one JSON per city).

Event table: retained events (>= 6 active frames, QC-clean) with dominance
share D_e = fraction of active frames whose largest component holds >= 80%
of congested area, local class and planar meshedness alpha (S1), peak extent
(km^2), peak hour, weekend flag, 2 km site cell, and per-K morphological
diversity (distinct states visited over active frames).

  7b  alpha median / IQR;  7c class shares + Corridor-Gridded eligibility
  7d  within-city alpha deciles: median alpha and mean D_e per decile
  8a  fractional logit D_e ~ z(alpha) + log(1+peak km^2) + sin/cos peak hour
      + weekend, SEs clustered on 2 km cells; average marginal effect of
      +1 SD alpha (pp) and of +0.05 alpha; cluster bootstrap 95% CI
  8b  negative-binomial diversity ~ Gridded + covariates + log active frames
      on Corridor + Gridded events; Q = exp(beta_Gridded), cluster-robust CI
  8c  phase dependence I_asym (mean TV distance over rows supported with
      >= 50 transitions in both phases, common to both classes, incl. S0 and
      self-transitions; intermediate inactive frames count as S0; birth
      S0 -> first state in growth, dissolution last -> S0 in recovery), each
      class minus its own 200-draw phase-label permutation baseline; the
      contrast Delta = J_Corridor - J_Gridded with a 500-draw event bootstrap
  8d  8b and 8c repeated for every K in 3..8
Usage: python s3_metrics.py --city Chicago
"""
import argparse
import json
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, '.')
import config as C

warnings.filterwarnings("ignore")
OUT = C.OUT / "metrics"
N_BOOT_GLM = 300


# ------------------------------------------------------------------ loading
def load_city(city):
    fr = pd.read_parquet(C.DATA / "frames" / f"{city}.parquet")
    fr = fr[(fr.n_active >= C.MIN_ACTIVE_FRAMES) & (fr.area_km2 > 0)]
    fr = fr.dropna(subset=["solidity", "elong", "branchy", "n_holes", "rmax"])  # as in S2
    fr = fr.sort_values(["day", "cles_id", "frame_idx"]).reset_index(drop=True)
    sub = pd.read_parquet(C.SUB_DIR / f"{city}.parquet")
    # class from the stored template so that the class set (six classes incl.
    # tributary since 2026-10-27) is decided here, not by the S1 run date
    sub["cls"] = sub.template.map(C.CLASS_FROM_TEMPLATE)
    g = fr.groupby(["day", "cles_id"])
    ev = g.agg(n_active=("frame_idx", "size"), first_idx=("frame_idx", "min"),
               last_idx=("frame_idx", "max"),
               D_e=("rmax", lambda s: float((s >= C.RMAX_THRESH).mean())),
               peak_km2=("area_km2", "max")).reset_index()
    pk = fr.loc[fr.groupby(["day", "cles_id"]).area_km2.idxmax(),
                ["day", "cles_id", "frame_idx", "minute"]].rename(
        columns={"frame_idx": "peak_idx", "minute": "peak_minute"})
    ev = ev.merge(pk, on=["day", "cles_id"]).merge(
        sub[["day", "cles_id", "cls", "template", "alpha", "site"]],
        on=["day", "cles_id"], how="left")
    ev["weekend"] = pd.to_datetime(ev.day).dt.dayofweek >= 5
    ev["peak_hour"] = ev.peak_minute / 60.0
    ks_path = C.DATA / "states" / f"{city}_kselect.json"
    ks = json.loads(ks_path.read_text()) if ks_path.exists() else {"k_star": None}
    st_path = C.DATA / "states" / f"{city}.parquet"
    if ks.get("k_star") and st_path.exists():
        st = pd.read_parquet(st_path)
        fr = fr.merge(st, on=["day", "cles_id", "frame_idx"], how="left")
        for k in C.KRANGE:
            dv = fr.groupby(["day", "cles_id"])[f"state_K{k}"].nunique().rename(f"div_K{k}")
            ev = ev.merge(dv.reset_index(), on=["day", "cles_id"], how="left")
    return ev, fr, ks


# ------------------------------------------------------------------ 7b-7d
def covariates(d):
    """Intercept + log peak extent + sin/cos peak hour + weekend; columns
    without variation (e.g. no weekend events in a thin city) are dropped so
    the design stays full rank."""
    X = np.column_stack([np.ones(len(d)), np.log1p(d.peak_km2.to_numpy(float)),
                         np.sin(2 * np.pi * d.peak_hour / 24),
                         np.cos(2 * np.pi * d.peak_hour / 24),
                         d.weekend.to_numpy(float)])
    keep = X.std(0) > 1e-9
    keep[0] = True
    return X[:, keep]


def decile_curve(ev):
    d = ev.dropna(subset=["alpha", "D_e"])
    if len(d) < 50 or d.alpha.nunique() < 10:
        return []
    q = pd.qcut(d.alpha.rank(method="first"), C.N_DECILES, labels=False)
    out = []
    for dec, gg in d.groupby(q):
        out.append({"decile": int(dec), "alpha_med": float(gg.alpha.median()),
                    "dom_mean": float(gg.D_e.mean()), "n": int(len(gg))})
    return out


# ------------------------------------------------------------------ 8a
def ame_alpha(ev, rng):
    d = ev.dropna(subset=["alpha", "D_e", "peak_km2", "peak_hour", "site"]).copy()
    if len(d) < 30 or d.alpha.std() == 0:
        return {"ok": False, "n": int(len(d))}
    mu, sd = float(d.alpha.mean()), float(d.alpha.std())
    z = ((d.alpha - mu) / sd).to_numpy(float)
    Xc = covariates(d)
    X = np.column_stack([Xc, z])
    y = d.D_e.to_numpy(float)
    sites = pd.factorize(d.site)[0]

    def fit_ame(Xm, ym, dz_list):
        m = sm.GLM(ym, Xm, family=sm.families.Binomial()).fit()
        p0 = m.predict(Xm)
        out = []
        for dz in dz_list:
            X1 = Xm.copy(); X1[:, -1] += dz
            out.append(float((m.predict(X1) - p0).mean() * 100))
        return m, out
    try:
        m, (ame_sd, ame_005) = fit_ame(X, y, [1.0, C.ALPHA_STEP / sd])
        mc = sm.GLM(y, X, family=sm.families.Binomial()).fit(
            cov_type="cluster", cov_kwds={"groups": sites})
    except Exception as e:
        return {"ok": False, "n": int(len(d)), "err": type(e).__name__}
    boots = []
    us = np.unique(sites)
    for _ in range(N_BOOT_GLM):
        take = rng.choice(us, len(us), replace=True)
        idx = np.concatenate([np.flatnonzero(sites == s) for s in take])
        try:
            _, b = fit_ame(X[idx], y[idx], [1.0, C.ALPHA_STEP / sd])
            boots.append(b)
        except Exception:
            continue
    boots = np.array(boots) if boots else np.full((1, 2), np.nan)
    ci = lambda j: [float(np.nanpercentile(boots[:, j], 2.5)),
                    float(np.nanpercentile(boots[:, j], 97.5))]
    return {"ok": True, "n": int(len(d)), "n_sites": int(len(us)),
            "sd_alpha": sd, "mean_alpha": mu,
            "ame_sd": ame_sd, "ci_sd": ci(0), "ame_005": ame_005, "ci_005": ci(1),
            "coef_z": float(mc.params[-1]), "se_z": float(mc.bse[-1]),
            "p_z": float(mc.pvalues[-1]), "n_boot": int(len(boots))}


# ------------------------------------------------------------------ 8b
def diversity_ratio(ev, k):
    col = f"div_K{k}"
    if col not in ev.columns:
        return {"ok": False, "reason": "no states"}
    d = ev[ev.cls.isin(["Corridor", "Gridded"])].dropna(
        subset=[col, "peak_km2", "peak_hour", "site"]).copy()
    nC, nG = int((d.cls == "Corridor").sum()), int((d.cls == "Gridded").sum())
    if min(nC, nG) < C.MIN_CLASS_EVENTS:
        return {"ok": False, "reason": "support", "nC": nC, "nG": nG}
    X = np.column_stack([covariates(d), np.log(d.n_active.to_numpy(float)),
                         (d.cls == "Gridded").to_numpy(float)])
    y = d[col].to_numpy(float)
    sites = pd.factorize(d.site)[0]
    model = "nb"
    try:
        m = sm.NegativeBinomial(y, X).fit(disp=0, maxiter=300,
                                          cov_type="cluster",
                                          cov_kwds={"groups": sites})
        beta, se = float(m.params[-2]), float(m.bse[-2])   # last param = alpha
        if not np.isfinite(se) or se == 0:
            raise ValueError("nb se")
    except Exception:
        model = "poisson"
        try:
            m = sm.GLM(y, X, family=sm.families.Poisson()).fit(
                cov_type="cluster", cov_kwds={"groups": sites})
            beta, se = float(m.params[-1]), float(m.bse[-1])
        except Exception as e:
            return {"ok": False, "reason": type(e).__name__, "nC": nC, "nG": nG}
    return {"ok": True, "nC": nC, "nG": nG, "model": model, "beta": beta,
            "se": se, "Q": float(np.exp(beta)),
            "ci": [float(np.exp(beta - 1.96 * se)), float(np.exp(beta + 1.96 * se))]}


# ------------------------------------------------------------------ 8c
def event_transitions(fr, ev, k):
    """Per event: arrays (src, dst, growth_flag) incl. S0 gaps and endpoints."""
    col = f"state_K{k}"
    out = {}
    peak = ev.set_index(["day", "cles_id"]).peak_idx
    for key, g in fr.groupby(["day", "cles_id"], sort=False):
        fi = g.frame_idx.to_numpy()
        st = g[col].to_numpy()
        if np.isnan(st.astype(float)).any():
            continue
        lo, hi = int(fi.min()), int(fi.max())
        full = np.zeros(hi - lo + 1, int)
        full[fi - lo] = st.astype(int) + 1              # S0 = 0, states 1..K
        pk = int(peak.loc[key])
        seq = np.r_[0, full, 0]
        src, dst = seq[:-1], seq[1:]
        # phase of the source frame (frame idx lo-1 .. hi): growth if <= peak
        src_idx = np.arange(lo - 1, hi + 1)
        growth = src_idx <= pk
        growth[0] = True            # birth
        growth[-1] = False          # dissolution
        out[key] = (src, dst, growth)
    return out


def iasym_from_lists(trs, K, rows=None, growth_override=None):
    src = np.concatenate([t[0] for t in trs]); dst = np.concatenate([t[1] for t in trs])
    gro = (np.concatenate([t[2] for t in trs]) if growth_override is None
           else growth_override)
    Cg = np.zeros((K + 1, K + 1)); Cr = np.zeros((K + 1, K + 1))
    np.add.at(Cg, (src[gro], dst[gro]), 1)
    np.add.at(Cr, (src[~gro], dst[~gro]), 1)
    ng, nr = Cg.sum(1), Cr.sum(1)
    if rows is None:
        rows = np.flatnonzero((ng >= C.MIN_ROW_TRANSITIONS) & (nr >= C.MIN_ROW_TRANSITIONS))
    if len(rows) == 0:
        return np.nan, rows, (src, dst, gro)
    Pg = Cg[rows] / np.maximum(ng[rows, None], 1)
    Pr = Cr[rows] / np.maximum(nr[rows, None], 1)
    return float((0.5 * np.abs(Pg - Pr).sum(1)).mean()), rows, (src, dst, gro)


def phase_contrast(fr, ev, k, rng):
    if f"state_K{k}" not in fr.columns:
        return {"ok": False, "reason": "no states"}
    tr = event_transitions(fr, ev, k)
    cls = ev.set_index(["day", "cles_id"]).cls
    byc = {c: [tr[key] for key in tr if cls.get(key) == c] for c in ("Corridor", "Gridded")}
    if min(len(byc["Corridor"]), len(byc["Gridded"])) < C.MIN_CLASS_EVENTS:
        return {"ok": False, "reason": "support",
                "nC": len(byc["Corridor"]), "nG": len(byc["Gridded"])}
    _, rowsC, _ = iasym_from_lists(byc["Corridor"], k)
    _, rowsG, _ = iasym_from_lists(byc["Gridded"], k)
    rows = np.intersect1d(rowsC, rowsG)
    if len(rows) == 0:
        return {"ok": False, "reason": "no common rows",
                "nC": len(byc["Corridor"]), "nG": len(byc["Gridded"])}
    res = {"ok": True, "rows": [int(r) for r in rows],
           "nC": len(byc["Corridor"]), "nG": len(byc["Gridded"])}
    base = {}
    for c in ("Corridor", "Gridded"):
        I, _, (src, dst, gro) = iasym_from_lists(byc[c], k, rows)
        perms = []
        for _ in range(C.N_PERM_PHASE):
            I_p, _, _ = iasym_from_lists(byc[c], k, rows,
                                         growth_override=rng.permutation(gro))
            perms.append(I_p)
        base[c] = float(np.nanmean(perms))
        res[f"I_{c}"] = I; res[f"base_{c}"] = base[c]; res[f"J_{c}"] = I - base[c]
    res["delta"] = res["J_Corridor"] - res["J_Gridded"]
    boots = []
    for _ in range(C.N_BOOT):
        d = {}
        for c in ("Corridor", "Gridded"):
            lst = byc[c]
            take = rng.integers(0, len(lst), len(lst))
            d[c], _, _ = iasym_from_lists([lst[i] for i in take], k, rows)
        boots.append((d["Corridor"] - base["Corridor"]) - (d["Gridded"] - base["Gridded"]))
    boots = np.array(boots)
    res["ci"] = [float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))]
    return res


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--city", required=True)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(C.SEED)
    ev, fr, ks = load_city(a.city)
    cc = ev.cls.value_counts()
    out = {
        "city": a.city, "n_events": int(len(ev)),
        "n_classified": int(ev.cls.notna().sum()),
        "n_tributary": int((ev.template == "tributary").sum()),
        "class_counts": {c: int(cc.get(c, 0)) for c in C.CLASS_ORDER},
        "alpha": {"n": int(ev.alpha.notna().sum()),
                  "median": float(ev.alpha.median()),
                  "q25": float(ev.alpha.quantile(0.25)),
                  "q75": float(ev.alpha.quantile(0.75)),
                  "frac_zero": float(ev.alpha.dropna().eq(0).mean()) if ev.alpha.notna().any() else np.nan,
                  "n_distinct": int(ev.alpha.dropna().round(4).nunique())},
        "frac_zero_basis": "alpha",
        "k_star": ks.get("k_star"), "k_fallback": ks.get("fallback"),
        "k_table": {kk: {"ari": v["ari"], "min_share": v["min_share"]}
                    for kk, v in ks.get("table", {}).items()},
        "eligible_cg": bool(cc.get("Corridor", 0) >= C.MIN_CLASS_EVENTS
                            and cc.get("Gridded", 0) >= C.MIN_CLASS_EVENTS),
        "dominance_mean": float(ev.D_e.mean()),
        "dominance_by_class": {c: float(ev.loc[ev.cls == c, "D_e"].mean())
                               for c in C.CLASS_ORDER if cc.get(c, 0) > 0},
        "decile": decile_curve(ev),
        "ame": ame_alpha(ev, rng),
    }
    out["diversity"] = {str(k): diversity_ratio(ev, k) for k in C.KRANGE}
    out["phase"] = {str(k): phase_contrast(fr, ev, k, rng) for k in C.KRANGE}
    (OUT / f"{a.city}.json").write_text(json.dumps(out, indent=1, default=float))
    ks_ = out["k_star"]
    dv = out["diversity"].get(str(ks_), {}); ph = out["phase"].get(str(ks_), {})
    print(f"DONE S3 {a.city}: n={out['n_events']} classes={out['class_counts']} "
          f"alpha med={out['alpha']['median']:.3f} K*={ks_} elig={out['eligible_cg']} "
          f"AME_sd={out['ame'].get('ame_sd')} Q={dv.get('Q')} delta={ph.get('delta')}",
          flush=True)


if __name__ == "__main__":
    main()
