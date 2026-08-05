"""v8: functional-form robustness for the two main outcome models.

The manuscript's headline contrasts are ordinary least squares with
cluster-robust standard errors. The dominance share is bounded on [0, 1]
and the repertoire is a small count, so this script refits the same
specifications as

* a fractional logit (Binomial family, logit link, quasi-maximum
  likelihood) for the dominance share, and
* a negative binomial (NB2, dispersion estimated; Poisson alongside) for
  the repertoire count,

both with the same covariates (log peak extent, time-of-day harmonics,
weekend) and the same 2 km cell-clustered standard errors as the OLS
models of v8_dynamics_contrasts. Class contrasts are reported on the link
scale and as average marginal effects (AME) on the response scale, the
counterfactual mean difference against the corridor reference over the
estimation sample, so they can be read against the OLS coefficients.

Writes <CLE_OUT>/dynamics/glm_robustness.json.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


from analysis.dynamics_contrasts import (  # noqa: E402
    CLASS_LABEL, CLASS_ORDER, COVARIATES, build_events)

from cle import paths

OUT = paths.DYNAMICS_DIR


def class_terms(result) -> dict:
    out = {}
    conf = result.conf_int()
    for name in result.params.index:
        if name.startswith("C(klass_c)"):
            key = CLASS_LABEL[name.split("T.")[1].rstrip("]")]
            out[key] = {"coef": round(float(result.params[name]), 4),
                        "ci": [round(float(conf.loc[name][0]), 4),
                               round(float(conf.loc[name][1]), 4)],
                        "p": float(result.pvalues[name])}
    return out


def ame_versus_corridor(result, data: pd.DataFrame) -> dict:
    """Counterfactual mean response difference against corridor."""
    base = data.copy()
    base["klass_c"] = pd.Categorical(["linear_corridor"] * len(base),
                                     categories=CLASS_ORDER)
    reference = result.predict(base)
    out = {}
    for klass in CLASS_ORDER[1:]:
        shifted = data.copy()
        shifted["klass_c"] = pd.Categorical([klass] * len(shifted),
                                            categories=CLASS_ORDER)
        out[CLASS_LABEL[klass]] = round(
            float((result.predict(shifted) - reference).mean()), 4)
    return out


def term(result, name: str) -> dict:
    conf = result.conf_int()
    return {"coef": round(float(result.params[name]), 4),
            "ci": [round(float(conf.loc[name][0]), 4),
                   round(float(conf.loc[name][1]), 4)],
            "p": float(result.pvalues[name])}


def main() -> None:
    events = build_events()
    data = events[events["dominant_substrate_type"].isin(CLASS_ORDER)].copy()
    data["klass_c"] = pd.Categorical(data["dominant_substrate_type"],
                                     categories=CLASS_ORDER)
    cluster = {"groups": data["cell"]}
    class_formula = f"~ C(klass_c) + {COVARIATES}"

    report = {"conventions": {
        "covariates": COVARIATES,
        "inference": "standard errors clustered on 2 km cells",
        "ame": "counterfactual mean response difference against the "
               "corridor reference over the estimation sample",
        "n_events": int(len(data)),
    }}

    # ---- dominance share: fractional logit ------------------------------
    frac = smf.glm(f"dominance_share {class_formula}", data=data,
                   family=sm.families.Binomial()).fit(
                       cov_type="cluster", cov_kwds=cluster)
    report["dominance_fractional_logit"] = {
        "link_scale_contrasts": class_terms(frac),
        "ame_vs_corridor": ame_versus_corridor(frac, data),
    }
    ols_dom = smf.ols(f"dominance_share {class_formula}", data=data).fit(
        cov_type="cluster", cov_kwds=cluster)
    report["dominance_ols_reference"] = class_terms(ols_dom)

    # ---- repertoire: negative binomial and Poisson ----------------------
    nb = smf.negativebinomial(f"repertoire {class_formula}",
                              data=data).fit(cov_type="cluster",
                                             cov_kwds=cluster, maxiter=200,
                                             disp=False)
    report["repertoire_negative_binomial"] = {
        "alpha": round(float(nb.params.get("alpha", np.nan)), 6),
        "link_scale_contrasts": class_terms(nb),
        "ame_vs_corridor": ame_versus_corridor(nb, data),
        "converged": bool(nb.mle_retvals.get("converged", False)),
    }
    poisson = smf.glm(f"repertoire {class_formula}", data=data,
                      family=sm.families.Poisson()).fit(
                          cov_type="cluster", cov_kwds=cluster)
    report["repertoire_poisson"] = {
        "link_scale_contrasts": class_terms(poisson),
        "ame_vs_corridor": ame_versus_corridor(poisson, data),
    }
    ols_rep = smf.ols(f"repertoire {class_formula}", data=data).fit(
        cov_type="cluster", cov_kwds=cluster)
    report["repertoire_ols_reference"] = class_terms(ols_rep)

    # ---- closedness (all events, continuous alpha) ----------------------
    alpha_cluster = {"groups": events["cell"]}
    frac_alpha = smf.glm(f"dominance_share ~ z_alpha + {COVARIATES}",
                         data=events, family=sm.families.Binomial()).fit(
                             cov_type="cluster", cov_kwds=alpha_cluster)
    mu = frac_alpha.predict(events)
    report["closedness"] = {
        "dominance_fractional_logit": {
            "z_alpha_link": term(frac_alpha, "z_alpha"),
            "ame_per_sd": round(
                float((mu * (1 - mu)).mean()
                      * frac_alpha.params["z_alpha"]), 6),
        },
    }
    nb_alpha = smf.negativebinomial(f"repertoire ~ z_alpha + {COVARIATES}",
                                    data=events).fit(
                                        cov_type="cluster",
                                        cov_kwds=alpha_cluster,
                                        maxiter=200, disp=False)
    lam = nb_alpha.predict(events)
    report["closedness"]["repertoire_negative_binomial"] = {
        "z_alpha_link": term(nb_alpha, "z_alpha"),
        "ame_per_sd": round(
            float(lam.mean() * nb_alpha.params["z_alpha"]), 6),
        "alpha": round(float(nb_alpha.params.get("alpha", np.nan)), 6),
        "converged": bool(nb_alpha.mle_retvals.get("converged", False)),
    }

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "glm_robustness.json"
    path.write_text(json.dumps(report, indent=1))

    print("dominance, gridded vs corridor:")
    print("  OLS   ", report["dominance_ols_reference"]["gridded"])
    print("  f-logit link", report["dominance_fractional_logit"][
        "link_scale_contrasts"]["gridded"])
    print("  f-logit AME ", report["dominance_fractional_logit"][
        "ame_vs_corridor"]["gridded"])
    print("repertoire, gridded vs corridor:")
    print("  OLS   ", report["repertoire_ols_reference"]["gridded"])
    print("  NB link", report["repertoire_negative_binomial"][
        "link_scale_contrasts"]["gridded"],
        "alpha", report["repertoire_negative_binomial"]["alpha"])
    print("  NB AME ", report["repertoire_negative_binomial"][
        "ame_vs_corridor"]["gridded"])
    print("closedness:", json.dumps(report["closedness"], indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
