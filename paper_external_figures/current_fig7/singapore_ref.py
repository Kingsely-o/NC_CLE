"""Singapore reference values, taken verbatim from the LTA-based paper
(Ou, Zhao & Zhu, "Road Network Morphology Shapes the Evolution of Urban
Congestion"; 8,947 events, 20 Apr - 31 Jul 2026, LTA DataMall speed bands).
Nothing here is recomputed from the 100-city traffic-reporting raster data
(Google, Amap, Kakao). Page references are
to the manuscript PDF (main__1_.pdf).
"""

SG = {
    "name": "Singapore", "lat": 1.3521, "lng": 103.8198,
    "n_events": 8947,                 # p.3 (8,941 with a class; 6 tributary set aside)
    "n_classified": 8941,
    # class shares of events, p.4: organic 57.7%, gridded 24.9%, corridor 7.1%,
    # mixed 6.0%, radial 4.2%
    "class_share": {"Corridor": 0.071, "Radial": 0.042, "Mixed": 0.060,
                    "Gridded": 0.249, "Organic": 0.577},
    "k_star": 5,                      # fallback rule, split-half ARI 0.680 (p.17)
    # local meshedness alpha: class medians, Fig. 1c (p.4)
    "alpha_class_median": {"Corridor": 0.093, "Radial": 0.107, "Mixed": 0.160,
                           "Organic": 0.184, "Gridded": 0.219},
    # alpha decile profile endpoints, Fig. 5b text (p.8): dominance falls from
    # 72.1% (most open tenth) to 52.5% (most closed), minimum 44.8% near 0.20
    "alpha_decile_endpoints": {"open": 0.721, "closed": 0.525,
                               "min": 0.448, "min_alpha": 0.20},
    # dominance share (fraction of active frames with one dominant cluster)
    # by class, p.5 / Fig. 4b
    "dominance_by_class": {"Corridor": 0.735, "Radial": 0.770, "Mixed": 0.614,
                           "Gridded": 0.569, "Organic": 0.492},
    # former Fig 8a (removed 2026-10-30; not plotted): fractional-logit continuous model (p.8): one SD of alpha lowers the
    # dominance share by 6.8 pp; link-scale coefficient -0.29 [-0.39, -0.19]
    "ame_per_sd_pp": -6.8,
    "link_coef": -0.29, "link_ci": (-0.39, -0.19),
    # former Fig 8b (removed 2026-10-30; not plotted): negative-binomial coefficient gridded vs corridor 0.381 (p.7)
    # -> adjusted diversity ratio exp(0.381)
    "nb_coef_gridded": 0.381,
    "diversity_ratio": 1.464,
    # former Fig 8c (removed 2026-10-30; not plotted): phase dependence (Table 2, p.11): common-row I_asym corridor 0.161,
    # gridded 0.077; excess over own permutation null +0.130 and +0.068;
    # corridor - gridded on common rows 0.085 [0.057, 0.128] (p.9)
    "iasym_common": {"Corridor": 0.161, "Gridded": 0.077},
    "iasym_excess": {"Corridor": 0.130, "Gridded": 0.068},
    "delta_baseline_adjusted": 0.062,      # 0.130 - 0.068
    "delta_common_rows": 0.085, "delta_common_rows_ci": (0.057, 0.128),
    "diversity_by_class": {"Corridor": 1.90, "Radial": 2.10, "Mixed": 2.39,
                           "Gridded": 2.57, "Organic": 2.80},
}


def ame_ci_scaled():
    """Approximate 95% interval for the -6.8 pp effect by scaling the reported
    link-scale interval proportionally (the AME interval is not reported)."""
    c, (lo, hi) = SG["link_coef"], SG["link_ci"]
    a = SG["ame_per_sd_pp"]
    return (a * lo / c, a * hi / c)   # (-9.14, -4.45)
