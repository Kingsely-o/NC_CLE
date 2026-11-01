"""config.py - frozen constants of the 100-city analysis (manuscript Figs 6-7,
Supplementary Note 9; 100 external cities, 2-8 February 2026; Singapore
reference values from the LTA paper). Reproduction package: starts from the
processed congestion-event (CLE) frames and local-network tables in data/.

Design (confirmed 2026-10-27): every city is processed independently with the
paper's procedure for additional cities (Methods, "Additional-city
implementation"): event reconstruction from the 500 m pipeline, per-frame
descriptors, within-city 5-95 normalization, the paper's K rule on K=3..8,
local network class (1 km disc) and planar meshedness (2 km disc) centred on the
event's first active frame. Singapore never enters the 100-city denominators.
"""
import os
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent
DATA = pathlib.Path(os.environ.get("CLE100_DATA_ROOT", ROOT / "data")).expanduser().resolve()
BASEMAP = ROOT / "data" / "ne_110m_countries.geojson"

# Variants:
#   FIG78_VARIANT=""     local network from the main road-network representation
#                        (data/substrate)
#   FIG78_VARIANT=skel   local network from an alternative graph
#                        representation of the same road network
#                        (data/substrate_skel); alpha from (E - V + c) / (2V - 5)
#   FIG78_NCITY=N        city set = the N cities with the most retained events
#                        (100 = all); S4 ranks, figures filter
# Event frames and states (S2) are shared by all variants.
VARIANT = os.environ.get("FIG78_VARIANT", "")
NCITY = int(os.environ.get("FIG78_NCITY", "100"))
_SFX = f"_{VARIANT}" if VARIANT else ""
SUB_DIR = DATA / f"substrate{_SFX}"
OUT = ROOT / f"out{_SFX}"
FIGS = (ROOT / "figs" if (not VARIANT and NCITY == 100)
        else ROOT / "figs" / f"{VARIANT or 'base'}_n{NCITY}")

DAYS = [f"2026-02-0{d}" for d in range(2, 9)]          # 2-8 Feb 2026
CITIES_CSV = DATA / "cities100.csv"                    # city_dir, city_name, provider, lat, lng, res_m

# event inclusion (paper: >= 6 active frames); data/frames holds only frames
# of events that passed the event quality control
MIN_ACTIVE_FRAMES = 6

# the paper's six congestion-shape descriptors
FEATS = ["size", "frag", "solidity", "elong", "branchy", "loops"]

# dominance: largest connected component holds >= 80% of congested extent
RMAX_THRESH = 0.8

# local network (precomputed in data/substrate*): class from a 1 km disc and
# planar meshedness alpha from a 2 km disc, both centred on the event's first
# active frame; alpha undefined with fewer than three junctions in the disc

# six classes used in the figures: the five Chen et al. templates + the
# margin-rule "mixed". The paper set tributary aside for Singapore; the
# 100-city analysis keeps it (decision 2026-10-27), so the Singapore
# reference bar in Fig 7c stays five-class and is labelled as such.
CLASS_ORDER = ["Corridor", "Radial", "Tributary", "Mixed", "Gridded", "Organic"]
CLASS_FROM_TEMPLATE = {"linear_corridor": "Corridor", "radial": "Radial",
                       "tributary": "Tributary", "mixed_chaotic": "Mixed",
                       "grid_like": "Gridded", "organic": "Organic"}
# colour-blind-safe class palette: Corridor blue, Radial teal, Tributary red,
# Mixed gold, Gridded lilac, Organic dark green.
# Minimum pairwise CIEDE2000 under simulated protan/deutan/tritan vision
# (Machado 2009) 10.7/11.4/11.9, was 3.1/5.0/14.3; Corridor vs Gridded >= 13.8.
CLASS_COLOR = {"Corridor": "#2a6fbd", "Radial": "#3aa99f", "Tributary": "#c96a5b",
               "Mixed": "#e8b730", "Gridded": "#c08ad0", "Organic": "#4f7d2e"}

# state resolution (paper rule: largest K with split-half ARI >= 0.75 and
# minimum cluster share >= 0.5%; fallback = highest split-half ARI)
KRANGE = list(range(3, 9))
ARI_THRESH = 0.75
MIN_SHARE = 0.005
N_SPLITS = 5
MIN_FRAMES_FOR_STATES = 2000     # below this a city has no state model (NA)
SEED = 7

# eligibility and support
MIN_CLASS_EVENTS = 30            # Corridor-Gridded comparison (Fig 7c/8b)
# alpha-gradient eligibility (Figs 7d, 8a): the road-network representation of
# coarse-resolution cities is sparse, so alpha is zero-inflated there; a city enters
# the alpha analyses only with >= 100 events carrying alpha, at most half of
# them zero, and a non-degenerate interquartile range
ALPHA_MIN_EVENTS = 100
ALPHA_MAX_ZERO = 0.5
MIN_ROW_TRANSITIONS = 50         # supported rows for I_asym (each phase)
N_PERM_PHASE = 200               # within-class phase-label permutations
N_BOOT = 500                     # bootstrap draws for intervals
SITE_M = 2000.0                  # 2 km cells: clustered SEs / block bootstrap
ALPHA_STEP = 0.05                # Fig 8a effect scale: pp per +0.05 alpha
N_DECILES = 10
