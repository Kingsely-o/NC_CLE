"""Settings of the stand-alone Fig 7-8 plotting bundle (the pipeline's
config.py reduced to what fig7.py and fig8.py read; paths point to the
bundled aggregate plotting data; full events are external via PAPER_FIG7_EVENTS)."""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = DATA                      # cities_summary.csv
FIGS = ROOT / "output"          # figure files
VARIANT = "main"                # delivered version, six classes
NCITY = 100                     # all 100 cities (rank_events <= NCITY)
CLASS_ORDER = ['Corridor', 'Radial', 'Tributary', 'Mixed', 'Gridded', 'Organic']
CLASS_COLOR = {
    "Corridor": "#2a6fbd",
    "Radial": "#3aa99f",
    "Tributary": "#c96a5b",
    "Mixed": "#e8b730",
    "Gridded": "#c08ad0",
    "Organic": "#4f7d2e"
}
KRANGE = [3, 4, 5, 6, 7, 8]
