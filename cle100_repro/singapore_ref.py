"""Singapore reference values for Fig. 6 (manuscript Fig. 6 caption and
Supplementary Note 8). They come from the Singapore analysis, not from the
100-city data: 8,941 five-class events (8,947 events less six Tributary events),
selected K = 5, and the median and interquartile range of local meshedness over
those 8,941 events. Class shares are the five counts of Supplementary Table 1
divided by 8,941. singapore/check_reproduction.py recomputes these values from
the full Singapore tables.
"""

CLASS_COUNTS = {"Corridor": 631, "Radial": 380, "Mixed": 541,
                "Gridded": 2226, "Organic": 5163}
N_CLASSIFIED = sum(CLASS_COUNTS.values())          # 8,941

SG = {
    "name": "Singapore", "lat": 1.3521, "lng": 103.8198,
    "n_classified": N_CLASSIFIED,
    "class_share": {name: count / N_CLASSIFIED for name, count in CLASS_COUNTS.items()},
    "k_star": 5,
    "alpha_median": 0.182524, "alpha_iqr": (0.150522, 0.226277),
}
