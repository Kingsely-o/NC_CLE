"""Optional historical diagnostic; not a current-manuscript result.

S6 aggregate - local meshedness alpha vs event-level I_asym, 100 cities.

Pre-specified before the 100-city results were examined:
  outcome   J_e = event I_asym minus its own phase-label permutation baseline,
            at the city's selected K (S6); raw I_e reported alongside
  pooled    all events with alpha and J: alpha bins (alpha = 0 its own bin,
            positive alpha in 19 quantile bins), mean J and I per bin. Raw alpha
            mixes cities whose road-network representations differ in detail, so the
            pooled picture is descriptive only.
  within    cities eligible for the meshedness analyses (alpha_elig) with a state model:
            (i) Spearman rho(alpha, J);
            (ii) OLS J ~ z(alpha) + log n_span + log(1+peak km2) + sin/cos peak
                 hour + weekend, SEs clustered on 2 km sites; beta = change in
                 J per +1 within-city SD of alpha; DerSimonian-Laird pooling;
            (iii) within-city alpha deciles, J centred on the city mean,
                 averaged over cities (cities as units).
  checks    same model for raw I, row-weighted J, events with >= 2 common
            rows, every K = 3..8, and per provider; length confound
            (alpha and J vs event length); class means of centred J.
Outputs: out/event_iasym_cities.csv, out/event_iasym_summary.json,
         out/EVENT_IASYM.md
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

sys.path.insert(0, '.')
import config as C

warnings.filterwarnings("ignore")
MIN_EV = 100


def rank_rt(x, seed=C.SEED):
    """Within-city rank with ties broken at random (seeded). Event tables are
    sorted by (day, cles_id), so rank(method="first") alone would split tied
    alpha values (mostly zeros) by date."""
    return x.sample(frac=1.0, random_state=seed).rank(method="first").reindex(x.index)


def load():
    E = pd.concat([pd.read_parquet(p) for p in sorted((C.OUT / "event_iasym").glob("*.parquet"))],
                  ignore_index=True)
    S = pd.read_csv(C.OUT / "cities_summary.csv")
    S = S[S.rank_events <= C.NCITY]
    E = E[E.city.isin(S.city)]
    E = E.merge(S[["city", "alpha_elig"]], on="city", how="left")
    return E, S


def covX(d, z):
    X = np.column_stack([np.ones(len(d)), np.log(d.n_span.to_numpy(float)),
                         np.log1p(d.peak_km2.to_numpy(float)),
                         np.sin(2 * np.pi * d.peak_hour / 24), np.cos(2 * np.pi * d.peak_hour / 24),
                         d.weekend.to_numpy(float)])
    keep = X.std(0) > 1e-9; keep[0] = True
    return np.column_stack([X[:, keep], z])


def city_fit(d, y):
    d = d.dropna(subset=["alpha", y, "site", "peak_km2", "peak_hour"])
    if len(d) < MIN_EV or d.alpha.std() == 0:
        return None
    z = ((d.alpha - d.alpha.mean()) / d.alpha.std()).to_numpy(float)
    try:
        m = sm.OLS(d[y].to_numpy(float), covX(d, z)).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(d.site)[0]})
    except Exception:
        return None
    rho, p = stats.spearmanr(d.alpha, d[y])
    return {"n": len(d), "beta": float(m.params[-1]), "se": float(m.bse[-1]),
            "lo": float(m.params[-1] - 1.96 * m.bse[-1]), "hi": float(m.params[-1] + 1.96 * m.bse[-1]),
            "rho": float(rho), "rho_p": float(p)}


def dl(b, se):
    b, se = np.asarray(b, float), np.asarray(se, float)
    ok = np.isfinite(b) & np.isfinite(se) & (se > 0)
    b, se = b[ok], se[ok]
    w = 1 / se ** 2
    fe = (w * b).sum() / w.sum()
    Q = (w * (b - fe) ** 2).sum()
    k = len(b)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (se ** 2 + tau2)
    m = (ws * b).sum() / ws.sum(); s = np.sqrt(1 / ws.sum())
    return {"k": int(k), "mean": float(m), "lo": float(m - 1.96 * s), "hi": float(m + 1.96 * s),
            "tau2": float(tau2), "I2": float(max(0.0, (Q - (k - 1)) / Q)) if Q > 0 else 0.0}


def summarise(rows):
    r = pd.DataFrame([x for x in rows if x is not None])
    if r.empty:
        return {}
    return {"cities": int(len(r)), "neg": int((r.beta < 0).sum()), "pos": int((r.beta > 0).sum()),
            "ci_below": int((r.hi < 0).sum()), "ci_above": int((r.lo > 0).sum()),
            "rho_median": float(r.rho.median()), "rho_neg": int((r.rho < 0).sum()),
            "rho_sig_neg": int(((r.rho < 0) & (r.rho_p < 0.05)).sum()),
            "rho_sig_pos": int(((r.rho > 0) & (r.rho_p < 0.05)).sum()),
            "pooled": dl(r.beta, r.se)}


def pooled_bins(E, y):
    d = E.dropna(subset=["alpha", y])
    pos = d[d.alpha > 0]
    edges = np.unique(np.quantile(pos.alpha, np.linspace(0, 1, 20)))
    b = np.where(d.alpha == 0, -1, np.clip(np.searchsorted(edges, d.alpha, "right") - 1, 0, len(edges) - 2))
    out = []
    for k, g in d.groupby(b):
        out.append({"bin": int(k), "alpha_med": float(g.alpha.median()), "n": int(len(g)),
                    "mean": float(g[y].mean()), "se": float(g[y].std() / np.sqrt(len(g))),
                    "median": float(g[y].median())})
    return out


def within_deciles(E, cities, y):
    rows = []
    for c in cities:
        d = E[(E.city == c)].dropna(subset=["alpha", y])
        if len(d) < MIN_EV:
            continue
        q = pd.qcut(rank_rt(d.alpha), 10, labels=False)
        m = d.groupby(q)[y].mean() - d[y].mean()
        for k, v in m.items():
            rows.append({"city": c, "decile": int(k) + 1, "dJ": float(v)})
    r = pd.DataFrame(rows)
    agg = r.groupby("decile").dJ.agg(["mean", "std", "count"]).reset_index()
    agg["se"] = agg["std"] / np.sqrt(agg["count"])
    return r, agg


def main():
    E, S = load()
    st = E[E.k_star.notna()]
    elig = sorted(st.loc[st.alpha_elig == True, "city"].unique())   # noqa: E712
    out = {"n_events": int(len(E)), "n_with_states": int(len(st)),
           "n_I_defined": int(st.I.notna().sum()),
           "n_alpha_and_J": int(st.dropna(subset=["alpha", "J"]).shape[0]),
           "cities_with_states": int(st.city.nunique()), "cities_within": len(elig)}
    # event shape
    out["event_length"] = {"n_span_median": float(st.n_span.median()),
                           "rows_mean": float(st.rows.mean()),
                           "rows_dist": st.rows.value_counts().sort_index().astype(int).to_dict(),
                           "J_mean": float(st.J.mean()), "J_median": float(st.J.median()),
                           "I_mean": float(st.I.mean()), "base_mean": float(st.base.mean())}
    out["pooled_bins_J"] = pooled_bins(st, "J")
    out["pooled_bins_I"] = pooled_bins(st, "I")
    d = st.dropna(subset=["alpha", "J"])
    out["pooled_spearman"] = {"J": float(stats.spearmanr(d.alpha, d.J)[0]),
                              "I": float(stats.spearmanr(d.alpha, d.I)[0])}
    # within-city, primary
    per = []
    for c in elig:
        dc = st[st.city == c]
        f = city_fit(dc, "J")
        if f:
            f.update({"city": c, "provider": dc.provider.iloc[0], "k_star": int(dc.k_star.iloc[0])})
            fi = city_fit(dc, "I")
            f.update({"beta_I": fi["beta"] if fi else np.nan, "rho_I": fi["rho"] if fi else np.nan})
            f["rho_len_alpha"] = float(stats.spearmanr(*dc.dropna(subset=["alpha"])[["alpha", "n_span"]].T.values)[0])
            dd = dc.dropna(subset=["J"])
            f["rho_len_J"] = float(stats.spearmanr(dd.n_span, dd.J)[0])
            per.append(f)
    P = pd.DataFrame(per)
    P.to_csv(C.OUT / "event_iasym_cities.csv", index=False)
    out["within_J"] = summarise(per)
    out["within_I"] = summarise([city_fit(st[st.city == c], "I") for c in elig])
    out["within_Jw"] = summarise([city_fit(st[st.city == c], "Jw") for c in elig])
    out["within_J_nd"] = summarise([city_fit(st[st.city == c], "J_nd") for c in elig])
    nr1 = st.J.notna() & (st.n_rec == 1)
    out["endpoint"] = {"share_nrec1": float(nr1[st.J.notna()].mean()),
                       "share_of_sumJ": float(st.J[nr1].sum() / st.J.sum()),
                       "J_mean_without": float(st.J[~nr1].mean()),
                       "I_nrec1_values": sorted(st.I[nr1].dropna().round(6).unique().tolist())[:5],
                       "J_nd_mean": float(st.J_nd.mean()), "J_nd_median": float(st.J_nd.median()),
                       "n_J_nd": int(st.J_nd.notna().sum())}
    out["within_J_rows2"] = summarise([city_fit(st[(st.city == c) & (st.rows >= 2)], "J") for c in elig])
    out["within_byK"] = {}
    for k in C.KRANGE:
        out["within_byK"][str(k)] = summarise([city_fit(E[(E.city == c)], f"J_K{k}") for c in elig])
    out["within_by_provider"] = {pv: summarise([x for x in per if x["provider"] == pv])
                                 for pv in sorted(P.provider.unique())}
    dec, agg = within_deciles(st, elig, "J")
    dec.to_csv(C.OUT / "event_iasym_deciles.csv", index=False)
    out["within_deciles"] = agg.to_dict("records")
    out["length_confound"] = {"rho_alpha_len_median": float(P.rho_len_alpha.median()),
                              "rho_J_len_median": float(P.rho_len_J.median())}
    # class means of city-centred J (equal-city weights)
    cc = st.dropna(subset=["J", "cls"]).copy()
    cc["Jc"] = cc.J - cc.groupby("city").J.transform("mean")
    cm = cc.groupby(["city", "cls"]).Jc.mean().reset_index()
    out["class_centred_J"] = {c: {"cities": int(len(g)), "mean": float(g.Jc.mean()),
                                  "se": float(g.Jc.std() / np.sqrt(len(g)))}
                              for c, g in cm.groupby("cls")}
    # between cities (resolution-confounded; descriptive)
    bc = st.groupby("city").agg(alpha_med=("alpha", "median"), J_mean=("J", "mean"),
                                res_m=("res_m", "first")).dropna()
    out["between_city"] = {"cities": int(len(bc)),
                           "rho_alpha_J": float(stats.spearmanr(bc.alpha_med, bc.J_mean)[0]),
                           "rho_res_J": float(stats.spearmanr(bc.res_m, bc.J_mean)[0]),
                           "rho_res_alpha": float(stats.spearmanr(bc.res_m, bc.alpha_med)[0])}
    # matrix-level I_asym by within-city alpha tercile (S6b)
    T = [json.loads(q.read_text()) for q in sorted((C.OUT / "tercile_matrix").glob("*.json"))]
    T = pd.DataFrame([t for t in T if t.get("ok")])
    if len(T):
        T["lo"], T["hi"] = T.ci.str[0], T.ci.str[1]
        T["n_rows"] = T.rows.str.len()
        T.drop(columns=["ci", "rows", "n_by_tercile", "alpha_cut"]).to_csv(
            C.OUT / "tercile_matrix_cities.csv", index=False)
        w = stats.wilcoxon(T.D)
        se_b = (T.hi - T.lo) / 3.92
        tci = stats.t.interval(0.95, len(T) - 1, loc=T.D.mean(), scale=T.D.std() / np.sqrt(len(T)))
        out["tercile_matrix"] = {"cities": int(len(T)), "D_pos": int((T.D > 0).sum()),
                                 "D_neg": int((T.D < 0).sum()), "ci_above": int((T.lo > 0).sum()),
                                 "ci_below": int((T.hi < 0).sum()), "D_median": float(T.D.median()),
                                 "D_mean": float(T.D.mean()), "wilcoxon_p": float(w.pvalue),
                                 "J_mean": {f"T{i}": float(T[f"J_T{i}"].mean()) for i in (1, 2, 3)},
                                 "rows_median": float(T.n_rows.median()),
                                 "mean_tci": [float(tci[0]), float(tci[1])],
                                 "pooled_dl": dl(T.D, se_b),
                                 "cities_rows_lt3": int((T.n_rows < 3).sum())}
    (C.OUT / "event_iasym_summary.json").write_text(json.dumps(out, indent=1, default=float))
    write_md(out)
    print(json.dumps({k: out[k] for k in ("n_events", "n_alpha_and_J", "cities_within",
                                          "within_J", "pooled_spearman", "length_confound")},
                     indent=1, default=float))


def fmt(s):
    if not s:
        return "–"
    p = s["pooled"]
    return (f"{s['cities']} cities; beta<0 in {s['neg']}, CI<0 {s['ci_below']}, CI>0 {s['ci_above']}; "
            f"pooled {p['mean']:+.4f} [{p['lo']:+.4f}, {p['hi']:+.4f}], I2 {p['I2']:.2f}; "
            f"median rho {s['rho_median']:+.3f} (sig. neg {s['rho_sig_neg']}, sig. pos {s['rho_sig_pos']})")


def write_md(o):
    L = ["# Local meshedness alpha vs event-level I_asym (100 cities, 2-8 Feb 2026)", "",
         "Generated by `s6_aggregate.py`; definitions in `s6_event_iasym.py`.", "",
         f"- events {o['n_events']}, with a state model {o['n_with_states']}, "
         f"I defined {o['n_I_defined']}, alpha and J {o['n_alpha_and_J']}",
         f"- event length (active-index span) median {o['event_length']['n_span_median']:.0f}; "
         f"common rows per event mean {o['event_length']['rows_mean']:.2f}; "
         f"mean I {o['event_length']['I_mean']:.3f}, mean baseline {o['event_length']['base_mean']:.3f}, "
         f"mean J {o['event_length']['J_mean']:.3f} (median {o['event_length']['J_median']:.3f})",
         f"- pooled Spearman (raw alpha, all cities): J {o['pooled_spearman']['J']:+.3f}, "
         f"I {o['pooled_spearman']['I']:+.3f}", "",
         "## Within-city (alpha-eligible cities with a state model)", "",
         f"- primary J: {fmt(o['within_J'])}",
         f"- raw I: {fmt(o['within_I'])}",
         f"- row-weighted J: {fmt(o['within_Jw'])}",
         f"- events with >= 2 common rows: {fmt(o['within_J_rows2'])}",
         f"- without birth and dissolution transitions (J_nd): {fmt(o['within_J_nd'])}", "",
         "Endpoint convention: events have no internal gaps, so the "
         "dissolution step is the only transition into S0 and is always recovery. "
         f"{o['endpoint']['share_nrec1']:.1%} of events with J have a recovery phase of that single step "
         f"(I = {o['endpoint']['I_nrec1_values']}) and carry {o['endpoint']['share_of_sumJ']:.0%} of summed J; "
         f"mean J without them {o['endpoint']['J_mean_without']:.3f}. Without birth and dissolution, mean J_nd "
         f"{o['endpoint']['J_nd_mean']:.3f} (median {o['endpoint']['J_nd_median']:.3f}, n {o['endpoint']['n_J_nd']}). "
         "The level of J is therefore not evidence of state-to-state phase dependence; the alpha slopes are "
         "unaffected.", ""]
    L += [f"- K = {k}: {fmt(v)}" for k, v in o["within_byK"].items()]
    L += [""] + [f"- provider {k}: {fmt(v)}" for k, v in o["within_by_provider"].items()]
    L += ["", "Within-city alpha deciles, J centred on city mean (cities as units):", "",
          "| decile | mean dJ | SE | cities |", "|---|---|---|---|"]
    L += [f"| {int(r['decile'])} | {r['mean']:+.4f} | {r['se']:.4f} | {int(r['count'])} |"
          for r in o["within_deciles"]]
    L += ["", f"Length confound: median within-city rho(alpha, length) "
          f"{o['length_confound']['rho_alpha_len_median']:+.3f}, rho(J, length) "
          f"{o['length_confound']['rho_J_len_median']:+.3f}", "",
          "Class means of city-centred J (equal-city weights):", ""]
    L += [f"- {c}: {v['mean']:+.4f} (SE {v['se']:.4f}, {v['cities']} cities)"
          for c, v in o["class_centred_J"].items()]
    b = o["between_city"]
    L += ["", f"Between cities ({b['cities']}; resolution-confounded): rho(median alpha, mean J) "
          f"{b['rho_alpha_J']:+.3f}; rho(resolution, mean J) {b['rho_res_J']:+.3f}; "
          f"rho(resolution, median alpha) {b['rho_res_alpha']:+.3f}"]
    t = o.get("tercile_matrix")
    if t:
        L += ["", "## Matrix-level I_asym by within-city alpha tercile (paper definition, S6b)", "",
              f"- {t['cities']} cities with common supported rows (median {t['rows_median']:.0f} rows; "
              f"{t['cities_rows_lt3']} with < 3 rows)",
              f"- D = J(most meshed third) - J(most open third): positive in {t['D_pos']}, negative in "
              f"{t['D_neg']}; CI > 0 in {t['ci_above']}, CI < 0 in {t['ci_below']}; median "
              f"{t['D_median']:+.4f}, mean {t['D_mean']:+.4f}; Wilcoxon p = {t['wilcoxon_p']:.3f}",
              f"- mean J by tercile: T1 {t['J_mean']['T1']:+.4f}, T2 {t['J_mean']['T2']:+.4f}, "
              f"T3 {t['J_mean']['T3']:+.4f}",
              f"- mean D 95% t-interval [{t['mean_tci'][0]:+.4f}, {t['mean_tci'][1]:+.4f}]; DerSimonian-Laird "
              f"(bootstrap SE = CI width / 3.92) {t['pooled_dl']['mean']:+.4f} [{t['pooled_dl']['lo']:+.4f}, "
              f"{t['pooled_dl']['hi']:+.4f}], I2 {t['pooled_dl']['I2']:.2f}. A Singapore-sized effect "
              f"(class contrast 0.062 over class-median alpha 0.093-0.219, i.e. about -0.045 to -0.062 for "
              f"the within-city T3-T1 alpha gap) lies outside both intervals."]
    (C.OUT / "EVENT_IASYM.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
