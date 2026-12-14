"""config.py - frozen constants of the 100-city analysis (manuscript Fig. 6,
Supplementary Note 8 and Supplementary Table 6; 100 external cities,
2-8 February 2026; Singapore excluded).

The workflow starts from the processed congestion-event (CLE) frames and the
precomputed local-network tables in data/. Every city is processed
independently: per-frame descriptors, within-city 5th-95th percentile
normalisation, the K rule on K = 3..8, and the event-level phase index at the
selected K. Network classes come from a 1 km disc centred on the area-weighted
congestion centroid at the first active frame, and local meshedness from a 2 km
onset-centred disc (both precomputed in data/substrate).
"""

import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent
DATA = (
    pathlib.Path(os.environ.get("CLE100_DATA_ROOT", ROOT / "data"))
    .expanduser()
    .resolve()
)
BASEMAP = ROOT / "data" / "ne_110m_countries.geojson"
REGIONS_CSV = ROOT / "data" / "regions.csv"  # display groups of Supplementary Table 6
SUB_DIR = DATA / "substrate"
OUT = ROOT / "out"
FIGS = ROOT / "figs"

DAYS = [f"2026-02-0{d}" for d in range(2, 9)]  # 2-8 Feb 2026
CITIES_CSV = DATA / "cities100.csv"  # city_dir, city_name, provider, lat, lng, res_m
PROVIDER_LABEL = {"google": "Google", "amap": "Amap", "korea": "Kakao"}

# event inclusion (Supplementary Note 8: at least six active frames); data/frames
# holds only frames of events that passed the event quality screening
MIN_ACTIVE_FRAMES = 6

# the six congestion-shape descriptors
FEATS = ["size", "frag", "solidity", "elong", "branchy", "loops"]

# six network classes: five canonical templates plus Mixed (top-two margin < 0.03,
# assigned upstream; the template label "mixed_chaotic" denotes this Mixed class)
CLASS_ORDER = ["Corridor", "Radial", "Tributary", "Mixed", "Gridded", "Organic"]
CLASS_FROM_TEMPLATE = {
    "linear_corridor": "Corridor",
    "radial": "Radial",
    "tributary": "Tributary",
    "mixed_chaotic": "Mixed",
    "grid_like": "Gridded",
    "organic": "Organic",
}
# class palette of the manuscript figures
CLASS_COLOR = {
    "Corridor": "#da8042",
    "Radial": "#4869b3",
    "Tributary": "#c46e5e",
    "Mixed": "#7e5cb6",
    "Gridded": "#408a51",
    "Organic": "#37888b",
}

# state resolution: largest K with split-half ARI >= 0.75 and minimum cluster
# share >= 0.5%; fallback = highest split-half ARI
KRANGE = list(range(3, 9))
ARI_THRESH = 0.75
MIN_SHARE = 0.005
N_SPLITS = 5
MIN_FRAMES_FOR_STATES = 2000  # below this a city has no state model
SEED = 7

# group summaries in the Results text (city-equal weights)
HIGH_MESHEDNESS = 0.12  # cities with median alpha >= 0.12
