"""Settings of the stand-alone Fig 7-8 plotting bundle (the pipeline's
config.py reduced to what fig7.py and fig8.py read; paths point to the
bundled plotting data)."""

import pathlib

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = DATA  # cities_summary.csv, summary_sets.json
FIGS = ROOT / "output"  # figure files
VARIANT = "main"  # delivered version, six classes
NCITY = 100  # all 100 cities (rank_events <= NCITY)
CLASS_ORDER = ["Corridor", "Radial", "Tributary", "Mixed", "Gridded", "Organic"]
CLASS_COLOR = {
    "Corridor": "#e07b39",
    "Radial": "#3b6bb5",
    "Tributary": "#c96a5b",
    "Mixed": "#7b5cb8",
    "Gridded": "#3d8b4f",
    "Organic": "#2a8a8c",
}
KRANGE = [3, 4, 5, 6, 7, 8]
N_DECILES = 10
