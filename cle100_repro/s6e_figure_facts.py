"""Optional historical diagnostic; not a current-manuscript result.

S6e - event-level I_asym against local meshedness alpha: the descriptive
numbers of an earlier withdrawn meshedness analysis.

Population: the events with both values (city's selected K, alpha and I
defined, cities with rank_events <= NCITY). Everything is descriptive; the
within-city tests are in out/EVENT_IASYM.md.

  figure      counts, 99.5% alpha quantile, class counts, the 20 bins (alpha = 0
              plus 19 positive-alpha quantile bins) with I, baseline, J, J_nd,
              event length
  groups      alpha = 0 and positive-alpha fifths (equal event counts)
  length      I, baseline and J by event length (active-index span)
  endpoint    events whose recovery phase is the single dissolution step
  between     share of alpha variance between cities; Mundlak OLS (event
              level, city-clustered) of I, baseline, J on within-city and
              city-mean alpha, then adding city mean log length, then log resolution
              and provider; city-level OLS of mean log length on mean alpha
  within      alpha-eligible cities: per-city OLS on z(alpha) (site-clustered),
              no covariates and the S6 covariates (log length, log peak area,
              peak hour, weekend), DerSimonian-Laird pooling; log length on
              z(alpha); city-centred I and baseline by within-city alpha decile
  extra       population accounting; event duration in minutes (frame
              timestamps; provider sampling intervals differ, so frame
              counts are not durations); J by provider within alpha groups;
              J on the events where J_nd is defined; city-clustered SE of the
              bin means; most frequent event I values
Output: out/ALPHA_IASYM_FIGURE_FACTS.md, out/alpha_iasym_figure_facts.json
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, '.')
import config as C
from s6_aggregate import MIN_EV, covX, dl, rank_rt

warnings.filterwarnings("ignore")
YS = ["I", "base", "J", "J_nd"]


def load(full=False):
    E = pd.concat([pd.read_parquet(p) for p in sorted((C.OUT / "event_iasym").glob("*.parquet"))],
                  ignore_index=True)
    S = pd.read_csv(C.OUT / "cities_summary.csv")
    E = E[E.city.isin(S.loc[S.rank_events <= C.NCITY, "city"])]
    E = E.merge(S[["city", "alpha_elig"]], on="city", how="left")
    d = E.dropna(subset=["alpha", "I"]).copy()
    d["loglen"] = np.log(d.n_span.astype(float))
    d = d.merge(durations(d.city.unique()), on=["city", "day", "cles_id"], how="left")
    d["logdur"] = np.log(d.dur_min)
    return (d, E) if full else d


def durations(cities):
    """Minutes from the first to the last retained active frame (frame filter of
    s3_metrics.load_city)."""
    out = []
    for c in cities:
        f = pd.read_parquet(C.DATA / "frames" / f"{c}.parquet",
                            columns=["day", "cles_id", "minute", "area_km2", "n_active",
                                     "solidity", "elong", "branchy", "n_holes", "rmax"])
        f = f[(f.n_active >= C.MIN_ACTIVE_FRAMES) & (f.area_km2 > 0)]
        f = f.dropna(subset=["solidity", "elong", "branchy", "n_holes", "rmax"])
        g = f.groupby(["day", "cles_id"]).minute.agg(["min", "max"]).reset_index()
        g["dur_min"] = g["max"] - g["min"]
        g["city"] = c
        out.append(g[["city", "day", "cles_id", "dur_min"]])
    return pd.concat(out, ignore_index=True)


def bins(d):
    pos = d[d.alpha > 0]
    edges = np.unique(np.quantile(pos.alpha, np.linspace(0, 1, 20)))
    return np.where(d.alpha == 0, -1, np.clip(np.searchsorted(edges, d.alpha, "right") - 1, 0, len(edges) - 2))


def group_table(d, key):
    g = d.groupby(key)
    t = pd.DataFrame({"alpha_med": g.alpha.median(), "alpha_min": g.alpha.min(), "alpha_max": g.alpha.max(),
                      "n": g.size(), "cities": g.city.nunique(),
                      "I": g.I.mean(), "I_lo": g.I.mean() - 1.96 * g.I.std() / np.sqrt(g.size()),
                      "I_hi": g.I.mean() + 1.96 * g.I.std() / np.sqrt(g.size()),
                      "base": g.base.mean(), "J": g.J.mean(), "J_nd": g.J_nd.mean(),
                      "len_med": g.n_span.median(), "len_mean": g.n_span.mean(),
                      "nrec1": g.apply(lambda x: (x.n_rec == 1).mean())})
    t["I_minus_base"] = t.I - t.base
    return t


def ols_city(d, y, cov):
    d = d.dropna(subset=[y, "site"] + (["peak_km2", "peak_hour"] if cov else []))
    if len(d) < MIN_EV or d.alpha.std() == 0:
        return None
    z = ((d.alpha - d.alpha.mean()) / d.alpha.std()).to_numpy(float)
    if cov == "s6":
        X = covX(d, z)
    elif cov == "time":   # for log length: no length or size covariate
        X = np.column_stack([np.ones(len(d)), np.sin(2 * np.pi * d.peak_hour / 24),
                             np.cos(2 * np.pi * d.peak_hour / 24), d.weekend.to_numpy(float), z])
        X = X[:, np.r_[True, X[:, 1:].std(0) > 1e-9]]
    else:
        X = np.column_stack([np.ones(len(d)), z])
    try:
        m = sm.OLS(d[y].to_numpy(float), X).fit(cov_type="cluster",
                                                  cov_kwds={"groups": pd.factorize(d.site)[0]})
    except Exception:
        return None
    return float(m.params[-1]), float(m.bse[-1])


def within(d, elig, y, cov):
    r = [ols_city(d[d.city == c], y, cov) for c in elig]
    r = [x for x in r if x is not None]
    b = np.array([x[0] for x in r]); se = np.array([x[1] for x in r])
    return {"cities": len(r), "neg": int((b < 0).sum()), "pos": int((b > 0).sum()),
            "ci_below": int((b + 1.96 * se < 0).sum()), "ci_above": int((b - 1.96 * se > 0).sum()),
            "pooled": dl(b, se)}


def mundlak(d, y, extra):
    d = d.dropna(subset=[y]).copy()
    d["a_c"] = d.groupby("city").alpha.transform("mean")
    d["a_w"] = d.alpha - d.a_c
    cols = ["a_w", "a_c"]
    if "len" in extra:
        d["len_c"] = d.groupby("city").loglen.transform("mean"); cols.append("len_c")
    if "obs" in extra:
        d["lres"] = np.log(d.res_m.astype(float))
        d["amap"] = (d.provider == "amap").astype(float); d["korea"] = (d.provider == "korea").astype(float)
        cols += ["lres", "amap", "korea"]
    X = sm.add_constant(d[cols].astype(float))
    m = sm.OLS(d[y].astype(float), X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.city)[0]})
    f = lambda k: {"b_per_0.1": float(m.params[k] / 10), "lo": float(m.conf_int().loc[k, 0] / 10),
                   "hi": float(m.conf_int().loc[k, 1] / 10), "p": float(m.pvalues[k])}
    return {"within": f("a_w"), "between": f("a_c"), "n": int(len(d)), "cities": int(d.city.nunique())}


def main():
    d, E = load(full=True)
    elig = sorted(d.loc[d.alpha_elig == True, "city"].unique())   # noqa: E712
    xcut = float(np.nanquantile(d.alpha, 0.995))
    o = {"figure": {"events": int(len(d)), "cities": int(d.city.nunique()),
                    "alpha_zero_share": float((d.alpha == 0).mean()), "alpha_zero_n": int((d.alpha == 0).sum()),
                    "x_cut_q995": xcut, "beyond_x_cut": int((d.alpha > xcut).sum()),
                    "alpha_max": float(d.alpha.max()),
                    "classes": d.cls.fillna("unclassified").value_counts().astype(int).to_dict(),
                    "providers_cities": d.groupby("provider").city.nunique().astype(int).to_dict(),
                    "k_star_cities": d.groupby("k_star").city.nunique().astype(int).to_dict(),
                    "mean_I": float(d.I.mean()), "mean_base": float(d.base.mean()),
                    "mean_J": float(d.J.mean()), "median_J": float(d.J.median()),
                    "mean_J_nd": float(d.J_nd.mean()), "n_J_nd": int(d.J_nd.notna().sum()),
                    "len_median": float(d.n_span.median()), "len_min": int(d.n_span.min()),
                    "rows_dist": d.rows.value_counts().sort_index().astype(int).to_dict(),
                    "I_eq1_share": float((d.I == 1).mean()), "I_eq0_share": float((d.I == 0).mean())}}
    B = group_table(d, bins(d))
    B.index.name = "bin"
    o["figure"]["n_bins"] = int(len(B))
    o["bins"] = B.reset_index().to_dict("records")
    o["bins_range"] = {"I": [float(B.I.min()), float(B.I.max())], "base": [float(B.base.min()), float(B.base.max())],
                       "I_minus_base": [float(B.I_minus_base.min()), float(B.I_minus_base.max())],
                       "J_nd": [float(B.J_nd.min()), float(B.J_nd.max())]}
    pos = d.alpha > 0
    g5 = pd.Series(-1, index=d.index)
    g5[pos] = pd.qcut(rank_rt(d.alpha[pos]), 5, labels=False)
    G = group_table(d, g5)
    G.index.name = "group"
    o["fifths"] = G.reset_index().to_dict("records")
    # event length
    lb = pd.cut(d.n_span, [5, 8, 11, 15, 25, np.inf], labels=["6-8", "9-11", "12-15", "16-25", ">=26"])
    L = d.groupby(lb, observed=True).agg(n=("I", "size"), I=("I", "mean"), base=("base", "mean"),
                                         J=("J", "mean"), J_nd=("J_nd", "mean"),
                                         nrec1=("n_rec", lambda x: (x == 1).mean()))
    L["share"] = L.n / L.n.sum()
    o["length"] = L.reset_index().rename(columns={"n_span": "len"}).to_dict("records")
    # endpoint convention
    n1 = d.n_rec == 1
    o["endpoint"] = {"share_nrec1": float(n1.mean()), "I_values_nrec1": sorted(d.I[n1].round(6).unique().tolist()),
                     "share_sumJ": float(d.J[n1].sum() / d.J.sum()), "J_mean_without": float(d.J[~n1].mean()),
                     "I_mean_without": float(d.I[~n1].mean()), "base_mean_without": float(d.base[~n1].mean())}
    # between vs within cities
    cm = d.groupby("city").alpha.transform("mean")
    o["alpha_var_between_share"] = float(((cm - d.alpha.mean()) ** 2).sum() / ((d.alpha - d.alpha.mean()) ** 2).sum())
    de = d[d.city.isin(elig)]
    cme = de.groupby("city").alpha.transform("mean")
    o["alpha_var_between_share_elig"] = float(((cme - de.alpha.mean()) ** 2).sum() / ((de.alpha - de.alpha.mean()) ** 2).sum())
    o["mundlak"] = {y: {spec: mundlak(d, y, spec) for spec in ("", "len", "len+obs", "obs")}
                    for y in ("I", "base", "J", "J_nd")}
    o["mundlak"].update({y: {spec: mundlak(d, y, spec) for spec in ("", "obs")} for y in ("loglen", "logdur")})
    ct = d.groupby("city").agg(a=("alpha", "mean"), ll=("loglen", "mean"), lm=("n_span", "median"))
    m = sm.OLS(ct.ll, sm.add_constant(ct.a)).fit(cov_type="HC1")
    o["city_len_on_alpha"] = {"cities": int(len(ct)), "b_per_0.1": float(m.params["a"] / 10),
                              "lo": float(m.conf_int().loc["a", 0] / 10), "hi": float(m.conf_int().loc["a", 1] / 10),
                              "spearman": float(ct.a.rank().corr(ct.ll.rank()))}
    o["len_med_by_fifth"] = {int(k): float(v) for k, v in G.len_med.items()}
    # within cities
    o["within"] = {"cities_elig": len(elig)}
    for y in YS:
        o["within"][y] = {"raw": within(d, elig, y, None), "s6_covariates": within(d, elig, y, "s6")}
    o["within"]["loglen"] = {"raw": within(d, elig, "loglen", None), "time_covariates": within(d, elig, "loglen", "time")}
    dec = []
    for c in elig:
        x = d[d.city == c]
        q = pd.qcut(rank_rt(x.alpha), 10, labels=False)
        for y in ("I", "base", "J"):
            for k, v in (x.groupby(q)[y].mean() - x[y].mean()).items():
                dec.append({"city": c, "y": y, "decile": int(k) + 1, "dev": float(v)})
    D = pd.DataFrame(dec).groupby(["y", "decile"]).dev.agg(["mean", "std", "count"])
    D["se"] = D["std"] / np.sqrt(D["count"])
    o["within_deciles"] = {y: D.loc[y][["mean", "se"]].round(4).reset_index().to_dict("records") for y in ("I", "base", "J")}
    o["within_decile_range"] = {y: [float(D.loc[y]["mean"].min()), float(D.loc[y]["mean"].max())] for y in ("I", "base", "J")}
    o["extra"] = extra(d, E, g5)
    (C.OUT / "alpha_iasym_figure_facts.json").write_text(json.dumps(o, indent=1, default=float))
    write_md(o, B, G, L)


def extra(d, E, g5):
    st = E[E.k_star.notna()]
    x = {"population": {"events_all": int(len(E)), "events_state_cities": int(len(st)),
                        "state_cities": int(st.city.nunique()),
                        "alpha_undefined": int(st.alpha.isna().sum()),
                        "alpha_defined_I_undefined": int((st.alpha.notna() & st.I.isna()).sum()),
                        "plotted": int(len(d))}}
    lab = g5.map(lambda k: "alpha0" if k == -1 else f"Q{int(k) + 1}")
    x["duration_by_group"] = d.groupby(lab).agg(n=("dur_min", "size"), dur_med=("dur_min", "median"),
                                                len_med=("n_span", "median")).round(2).to_dict("index")
    x["by_provider"] = d.groupby("provider").agg(cities=("city", "nunique"), n=("I", "size"),
                                                 len_med=("n_span", "median"), dur_med=("dur_min", "median"),
                                                 min_per_frame=("dur_min", lambda s: float(np.nan))).drop(
        columns="min_per_frame").round(3).to_dict("index")
    mpf = (d.dur_min / (d.n_span - 1)).groupby(d.provider).median()
    x["median_minutes_per_frame"] = mpf.round(3).to_dict()
    x["provider_share_by_group"] = pd.crosstab(lab, d.provider, normalize="index").round(4).to_dict("index")
    x["J_by_provider_group"] = d.groupby([d.provider, lab]).J.agg(["mean", "size"]).round(4).reset_index().to_dict("records")
    x["I_base_by_provider_group"] = d.groupby([d.provider, lab])[["I", "base"]].mean().round(4).reset_index().to_dict("records")
    nd = d.J_nd.notna()
    x["same_events_J_nd"] = {"n": int(nd.sum()), "nrec1_in_subset": int((nd & (d.n_rec == 1)).sum()),
                             "nrec1_total": int((d.n_rec == 1).sum()),
                             "J_on_subset": float(d.J[nd].mean()), "J_nd_on_subset": float(d.J_nd[nd].mean()),
                             "by_group": d[nd].groupby(lab[nd])[["J", "J_nd"]].mean().round(4).to_dict("index")}
    tail = d.last_idx - d.peak_idx
    x["dissolution_only"] = {"n": int((d.n_rec == 1).sum()),
                             "peak_last": int(((d.n_rec == 1) & (tail == 0)).sum()),
                             "peak_second_last": int(((d.n_rec == 1) & (tail == 1)).sum()),
                             "tail_le1_equals_nrec1": bool(((tail <= 1) == (d.n_rec == 1)).all()),
                             "base_mean": float(d.base[d.n_rec == 1].mean()),
                             "I_eq1_not_dissolution_only_share": float(((d.I == 1) & (d.n_rec != 1)).mean())}
    v = d.I.round(4).value_counts()
    x["top_I_values"] = {f"{k:.4f}": int(n) for k, n in v.head(8).items()}
    b = bins(d)
    cl = []
    for k, g in d.groupby(b):
        r = g.I - g.I.mean()
        se_c = np.sqrt((r.groupby(g.city).sum() ** 2).sum()) / len(g)
        cl.append({"bin": int(k), "se_iid": float(g.I.std() / np.sqrt(len(g))), "se_city": float(se_c)})
    cl = pd.DataFrame(cl)
    x["bin_se_city_over_iid"] = [float((cl.se_city / cl.se_iid).min()), float((cl.se_city / cl.se_iid).max())]
    x["bin_n_range"] = [int(pd.Series(b).value_counts().drop(-1).min()), int(pd.Series(b).value_counts().drop(-1).max())]
    return x


def write_md(o, B, G, L):
    f = o["figure"]
    r = lambda t: "```\n" + t.round(4).to_string() + "\n```"
    p = lambda w: (f"{w['cities']} cities, {w['neg']} negative, CI<0 {w['ci_below']}, CI>0 {w['ci_above']}; "
                   f"pooled {w['pooled']['mean']:+.4f} [{w['pooled']['lo']:+.4f}, {w['pooled']['hi']:+.4f}]")
    M = []
    for y, s in o["mundlak"].items():
        for spec, v in s.items():
            b, w = v["between"], v["within"]
            M.append(f"| {y} | {spec or 'alpha only'} | {b['b_per_0.1']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}] p {b['p']:.3f} "
                     f"| {w['b_per_0.1']:+.4f} [{w['lo']:+.4f}, {w['hi']:+.4f}] p {w['p']:.3f} |")
    W = [f"- {y} ({spec}): {p(v)}" for y in YS + ["loglen"] for spec, v in o["within"][y].items()]
    L_ = ["# Historical diagnostic: event-level I_asym by local meshedness", "",
          "Generated by `s6e_figure_facts.py`. Descriptive; tests in EVENT_IASYM.md.", "",
          f"- events {f['events']}, cities {f['cities']}; alpha = 0: {f['alpha_zero_n']} ({f['alpha_zero_share']:.3f})",
          f"- 99.5% alpha quantile {f['x_cut_q995']:.3f}; {f['beyond_x_cut']} events beyond (max {f['alpha_max']:.3f}), included in the bins",
          f"- classes {f['classes']}", f"- providers (cities) {f['providers_cities']}; K* (cities) {f['k_star_cities']}",
          f"- mean I {f['mean_I']:.3f}, baseline {f['mean_base']:.3f}, J {f['mean_J']:.3f} (median {f['median_J']:.3f}); "
          f"J_nd mean {f['mean_J_nd']:.3f} (n {f['n_J_nd']}); I = 1 in {f['I_eq1_share']:.3f}, I = 0 in {f['I_eq0_share']:.3f}",
          f"- event length (active-index span) median {f['len_median']:.0f}, min {f['len_min']}; rows per event {f['rows_dist']}", "",
          f"## The {f['n_bins']} bins (bin -1 = alpha 0)", "", r(B), "",
          f"Ranges over bins: {json.dumps({k: [round(a, 4) for a in v] for k, v in o['bins_range'].items()})}", "",
          "## alpha = 0 and positive-alpha fifths (group -1 = alpha 0)", "", r(G), "",
          "## Event length (active-index span)", "", r(L), "",
          f"## Endpoint convention\n\n{json.dumps(o['endpoint'])}", "",
          "## Between vs within cities", "",
          f"- share of alpha variance between cities: {o['alpha_var_between_share']:.3f} (eligible cities {o['alpha_var_between_share_elig']:.3f})",
          f"- city mean log length on city mean alpha: {json.dumps(o['city_len_on_alpha'])}",
          "", "Mundlak OLS, event level, city-clustered; coefficients per +0.1 alpha:", "",
          "| y | adds | between (city-mean alpha) | within (alpha - city mean) |", "|---|---|---|---|", *M, "",
          "Within-city OLS per +1 within-city SD of alpha (site-clustered), DerSimonian-Laird pooled:", "", *W, "",
          f"City-centred deviation by within-city alpha decile, range over deciles: {json.dumps(o['within_decile_range'])}",
          "", "## Extra (population, duration, provider composition, same-event J_nd, bands)", "",
          *[f"- {k}: {json.dumps(v, default=float)}" for k, v in o["extra"].items()]]
    (C.OUT / "ALPHA_IASYM_FIGURE_FACTS.md").write_text("\n".join(L_) + "\n")


if __name__ == "__main__":
    main()
