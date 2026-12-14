# Event reconstruction, local-network signatures and Figs. 1, 2 and S2

This directory packages the event reconstruction from raw speed-band snapshots, the local-network signatures (Supplementary Notes 4 and 5), the cycle-geometry check of Supplementary Note 3 and the drawing sources of Main Figs. 1 and 2 and Supplementary Fig. 2. It is separate from the general analysis/plotting examples elsewhere in the repository. Only the five fixed exemplars and small aggregate summaries are published. Complete event tables, raw speed snapshots, per-road observations, and full road GIS data remain external.

## What is reproduced

| Component | Included inputs | Reproduction boundary |
|---|---|---|
| Fig. 1c: five meshedness distributions | Original violin drawing code; the complete 8,947-event signature table is external | Set `PAPER_VISUALS_SIGNATURES` to the complete table. Missing inputs and reduced samples are rejected. The standalone panel export is not a replacement full Fig. 1. |
| Fig. 1a/b: map and five road-network examples | Original plotting, projection-fit, graph-loading and local-patch code | Requires the external complete signature table, road graph and its matching free-flow vector. The optional projected-segment NPZ cache is created by the preserved graph-loading code; no empty cache interface substitutes for that code. |
| Fig. 2 state sequences | The original state catalog and 203 event-level frame-summary rows for the five fixed exemplars | Sequence and phase-arrow inputs can be checked without geometry or raw speeds. These rows contain no road IDs or per-road speed observations. |
| Fig. 2 six individual cards | Original chronological card plotter, anatomy-card plotter, episode reconstruction and low-level raw-reading code | Regenerating map snapshots requires the external graph, free-flow vector and five complete original observation days. This full raw-data reconstruction has not been represented as a bundled-data result. |
| Fig. 2 montage | Montage source plus six frozen, rendered reference cards | Reassembly from reference cards is pixel-identical to the current figure. This verifies assembly only, not raw-to-card reconstruction. |
| Reference PNGs | Exact current Main Fig. 1 / Fig. 2 PNGs under `reference/` | Frozen artwork for comparison, not outputs claimed to have been rebuilt during packaging. |
| Local-network signatures (Supplementary Notes 4, 5) | `pipeline/state/substrate_signatures.py`: footprint-buffer and onset-disc descriptors and meshedness | Needs the raw snapshots and road graph. Its descriptor functions reproduce all 36 onset-disc columns of the 103-day table from the road graph (max abs diff 7e-15); classes then come from `python -m analysis.classify_substrate`. |
| Cycle geometry (Supplementary Note 3) | `pipeline/state/ring_geometry.py`; aggregate output `reference/ring_geometry.json` | Needs the raw snapshots, road graph and full frame-state table. The reference gives the S2 median cycle extent (14 m) and the share of looped frames closed only by paired carriageways (48.8%). |
| Supplementary Fig. 2 state gallery | Original gallery plotter, unchanged six-descriptor calculation, state catalog and normalization bounds | Source/schema validation only. Full-corpus frame table and the original raw days selected from that table are external; the five Main Fig. 2 exemplars are insufficient. No gallery output is regenerated or copied in this release. |

`PROVENANCE.json` records source and release hashes, selected columns/events, and reference-artwork hashes. Rebuilt with the external inputs, the Fig. 1 vector PDF renders pixel-identically to the frozen manuscript original (SHA256 `94ffc13d74edc0341d5c5a3ec936e2053a722171df343b3e4f9cfd8801da07ff`); the bytes differ only in the PDF creation date. The manuscript Fig. 1 PNG is a 300-dpi conversion of that vector; the plotter's native PNG is 600 dpi, so the PNG byte hashes are not expected to match. Fig. 2's native PNG matches the current manuscript byte-for-byte.

## Install and run from the repository root

Use Python 3.10 or later and install this directory's small dependency list:

```bash
python -m pip install -r paper_visuals/requirements.txt

# Runs from the bundled five-exemplar subset:
python paper_visuals/figures/fig2_lifecycle_cards.py --sequences-only

# The full Fig. 1 signature table is external, not a repository sample:
PAPER_VISUALS_SIGNATURES="$FULL_FIG1_SIGNATURES" \
  python paper_visuals/figures/fig1_study_area.py --distributions-only

# Reassemble already-rendered artwork; does not reconstruct observations:
PAPER_VISUALS_CARD_DIR=paper_visuals/reference/cards \
  python paper_visuals/figures/fig2_montage.py

python paper_visuals/verify_release.py

# Gallery interface/schema checks only; no raw maps are reconstructed:
python paper_visuals/figures/figS2_state_gallery.py --help
# Supply your full-corpus table for this check:
python paper_visuals/figures/figS2_state_gallery.py \
  --frame-table "$FULL_FRAME_TABLE" --check-inputs
```

Generated files go to `paper_visuals/generated/` and are ignored by Git. The defaults are based on each script's location, so scripts also work from another working directory when invoked with their full paths. The relative `PAPER_VISUALS_CARD_DIR` example is deliberately run from the repository root. `verify_release.py` verifies public inputs and reports **partial / external full signatures required** without `PAPER_VISUALS_SIGNATURES`; it checks the exact complete input hash and class statistics only when that file is supplied.

## Full-artwork reconstruction with external inputs

Set `PAPER_VISUALS_SIGNATURES` to the externally supplied complete CSV with
8,947 unique events and columns `event_id,centroid_x,centroid_y,alpha,dominant_substrate_type`.
The paper renderer rejects reduced samples. The complete table is not included
or replaced by a renamed sample, and its old in-repository filename is ignored
by Git. Set `LTA_CLE_ROOT` to a locally supplied upstream data directory with:

```text
<LTA_CLE_ROOT>/
  artifacts/base_full/graph.pkl
  artifacts/base_full/v_ff.npz
```

The graph must be the original matching graph, including link order, endpoints, segment geometry, node adjacency, lengths and link IDs. `v_ff.npz` contains the matching `v_ff` vector. Use only a locally generated or otherwise trusted `graph.pkl`: the preserved upstream loader uses Python pickle. The original `cle_upstream.road_graph.build()` and `cle_upstream.congestion.freeflow_from_samples()` implementations are retained, but the observed inputs and original full calibration sample are not distributed. Rebuilding an approximate graph/free-flow vector does not establish exact reproduction of the current event identities or artwork.

Set `LTA_TRAFFIC_SPEED_BANDS` to the externally supplied original JSON snapshot tree:

```text
traffic_speed_bands/
  2026-04-30/*.json
  2026-05-06/*.json
  2026-05-09/*.json
  2026-06-05/*.json
  2026-06-17/*.json
```

These must be the complete original days at the original sampling/order, not just the five event intervals: changing the day contents can change reconstructed event IDs. The source code also retains its original fallback to matching `cong_DATE.npz` caches under `LTA_CLE_ROOT/ideas/morph_loop/cache/` when raw snapshots are unavailable. Such per-road congestion caches are external inputs, not part of this release.

After setting the external signature, graph, and speed-input environment variables, run:

```bash
python paper_visuals/figures/fig1_study_area.py
python paper_visuals/figures/fig2_anatomy_card.py
python paper_visuals/figures/fig2_lifecycle_cards.py
python paper_visuals/figures/fig2_montage.py
```

`fig2_anatomy_card.py` renders card a and `fig2_lifecycle_cards.py` renders cards b-f, both into `generated/cards/`; `fig2_montage.py` assembles them. The original layout dimensions, five selected events, chronological runs, state labels, and phase-arrow rules are retained.

Supplementary Fig. 2 additionally needs the **full-corpus** `frame_state_table.csv.gz` to rank observation days for every state, rather than the released 203-row exemplar subset. Use `--frame-table` or point `CLE_STATE_OUT` at your full state-output directory. The provided `data/state_pipeline_summary.json` contains **only normalization_bounds**, extracted unchanged from the source summary; historical K-selection prose/metadata was deliberately not copied. The original gallery reads the actual states from `state_catalog.csv`; its stale `K=8` docstring has been removed. The gallery source's PDF matches the frozen manuscript Fig. S2 vector SHA256 `17fe9e3387e9957a475ddc1f73dfe28d12c5aaf9882c72c3b137e49fd47d0441`. Rebuilding it needs the external raw observations for the highest-count days determined by the full frame table, not merely the five Main Fig. 2 days. `--check-inputs` validates catalog/bounds and the full table's column schema, without reading its full contents or loading raw data/geometry; it intentionally fails on the bundled partial table because that table lacks `day`.

## Configuration

| Environment variable | Default / meaning |
|---|---|
| `PAPER_VISUALS_STATE_DIR` | `paper_visuals/data/`; small state catalog and five-exemplar frame-state table |
| `PAPER_VISUALS_SIGNATURES` | Required external complete 8,947-event signature CSV for Fig. 1; no repository default |
| `CLE_STATE_OUT` | Gallery-only override for the complete state-output directory; takes precedence over `PAPER_VISUALS_STATE_DIR` in that script |
| `PAPER_VISUALS_OUTPUT_DIR` | `paper_visuals/generated/`; output root (`fig1/`, `cards/`, `figS2/`) |
| `PAPER_VISUALS_EXPORT_DIR` | `paper_visuals/generated/export/`; secondary Fig. 1 export copy |
| `PAPER_VISUALS_CARD_DIR` | Output root's `cards/`; input cards for the montage |
| `LTA_CLE_ROOT` | `paper_visuals/external_data/`; folder holding `artifacts/base_full/{graph.pkl,v_ff.npz}` and optional caches |
| `LTA_TRAFFIC_SPEED_BANDS` | `LTA_CLE_ROOT/raw/traffic_speed_bands/`; external raw snapshot tree |
| `FIG1_SEGMENT_CACHE` | Unset; optional external projected road-segment NPZ. If absent, the original graph-loading/projection code runs; if configured, the first run creates this cache. |

`road_patches.py` is included because the plotters import its graph loader and `draw_panel()`. Its standalone entry point renders the candidate events from which the five exemplars were chosen and needs the full-corpus frame table, not the 203 bundled exemplar rows. Likewise, `run_state_pipeline.py` is preserved for its actual raw-to-episode call chain; this directory does not claim that rerunning its separate state-fitting entry point reproduces all manuscript analysis from the small plotting subset.

## Source/import map

```text
figures/fig1_study_area.py
  -> figures/road_patches.py::load_graph
     -> pipeline/state/run_state_pipeline.py
        -> _vendor/cle_upstream/{road_graph,detect,congestion,io_min}.py

figures/fig2_anatomy_card.py
figures/fig2_lifecycle_cards.py
  -> same graph loader + draw_panel
  -> run_state_pipeline::{reconstruct_episodes,substrate_for_footprint}

figures/fig2_montage.py
  -> Pillow + the six rendered cards

figures/figS2_state_gallery.py
  -> pipeline/state/six_descriptors.py::{DESC,six_descriptors}
  -> same raw episode reconstruction pipeline

pipeline/state/substrate_signatures.py
pipeline/state/ring_geometry.py
  -> run_state_pipeline::{reconstruct_episodes,substrate_for_footprint}
```

`cle_upstream` is isolated from the repository's separate `cle` analysis package to avoid import-name collisions. Original numerical/reconstruction functions are preserved; changes are limited to portable paths/import names, additional data-only entry points, common output locations, and correcting an old docstring typo from 6,947 to the actual 8,947 signature rows. Font availability and library versions can affect raster/vector rendering even with identical measurements; `VERIFICATION.json` records the environment used for the smoke checks.
