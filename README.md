# Congestion life-cycle events: code and data

Code for the manuscript “Road Network Morphology Shapes the Evolution of Urban
Congestion” (version of 13 November 2026). Starting from reconstructed
congestion life-cycle events, it describes each observation of an event with
six morphological descriptors,
groups the observations into morphological states (S0 to S5 for Singapore),
and compares formation and recovery transitions across five local road network
classes: corridor, radial, mixed, organic and gridded.

The repository contains:

- the analysis code for Singapore (`cle/`, `analysis/`, `figures/`) and for
  the 100 external cities (`cle100_repro/`), and the figure code
  (`paper_figures/`, `paper_visuals/`);
- a **synthetic Singapore corpus** generator (`simulation/`), so that the full
  analysis can be run and checked without the study data;
- small examples of the real input tables (10 Singapore events; 10 Chicago and
  10 Paris events) and aggregate references for the manuscript figures.

The full event and frame tables of the study, the raw traffic observations and
the map screenshots are not distributed ([data scope](docs/data_scope.md)).

## System requirements

- **Operating system.** Tested on macOS 15 (Apple M1 Pro, arm64). The code is
  pure Python; the shell runners also need Bash and `xargs`. Linux and Windows
  have not been tested.
- **Software.** Python 3.10 with the versions pinned in
  `cle100_repro/requirements.txt`: numpy 2.2.6, pandas 2.3.3, pyarrow 23.0.1,
  scipy 1.15.3, scikit-learn 1.7.2, matplotlib 3.10.8.
  Tested with Python 3.10.14 (14 December 2026) and 3.10.19 (14 November 2026).
- **Hardware.** A standard desktop or laptop; no GPU. The synthetic demo
  needs about 1.6 GB of memory.

## Installation

```bash
git clone https://github.com/Kingsely-o/NC_CLE.git
cd NC_CLE
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r cle100_repro/requirements.txt
```

Installation takes about 30 s (33 s on a MacBook Pro, M1 Pro, 16 GB, with the
pip cache disabled). The map figures (Figs. 1, 2 and S2) need the additional
packages in `paper_visuals/requirements.txt`.

## Demo: the Singapore analysis on a synthetic corpus

```bash
python -m simulation.run
```

The run takes about 1.5 minutes (90 s on the machine above) and writes
`simulation/output/`. It ends with
`matches docs/expected_output/simulation_demo.json`, or exits with status 1 and
lists every number that differs from the expected output by more than
floating-point noise.

**Synthetic corpus.** `simulation.generate` draws a corpus the size of the
study: 8,941 events on the same 103 days, with the study's event count in each
of the five network classes, written as the three input tables of the full
data with the same columns (`docs/input_schema.md`). Every row is drawn anew
from aggregate statistics of the Singapore corpus in
`simulation/parameters.json`: per class and event-length quartile, the
distributions of event length, start time and missing observations and the
formation and recovery transition matrices over S0 to S5; per state, the joint
distribution of the descriptors, occupancy and dominance; per class, the joint
distribution of the road network measurements. The file holds counts,
quantiles, transition probabilities and correlations, and no event or frame
of the study. It was written by `simulation.calibrate` from the full data.

**Analysis.** The demo then runs, unchanged, the modules that
`singapore/run_all.sh` runs on the study data:

| Step | Module | Manuscript item | Output in `simulation/output/` |
|---|---|---|---|
| 1 | `simulation.generate` | input tables | `data/state/frame_features.csv.gz`, `data/state/event_substrate_signatures.csv`, `data/onset_windows/onset_window_signatures.csv` |
| 2 | `simulation.state_layer` | states S0 to S5 (Methods; Supplementary Note 3) | `data/state/frame_state_table.csv.gz`, `state_catalog.csv`, `transition_probabilities.csv` |
| 3 | `figures.table_irreversibility` | Table 2 | `results/figures/table2_irreversibility.{csv,json}` |
| 4 | `analysis.current_manuscript` | descriptive comparisons (Results; Supplementary Notes 5 to 7) | `results/dynamics/current_manuscript.json`, `event_dynamics_table.csv` |
| 5 | `analysis.dwell_asymmetry` | Fig. 3: dwell, steps to S0, I_asym | `results/downstream/dwell_asymmetry.json` |
| 6 | `analysis.network_configuration` | Fig. 4 data | `results/figures/fig4/*.csv` |
| 7 | `analysis.k_sensitivity` | Supplementary Fig. 3b data | `results/model_order/k_sensitivity.csv` |
| 8 | `figures.fig_state_separation` | Supplementary Fig. 4 | `results/figures/state_separation*.png` |

The synthetic frames are generated state by state from the five-state model
adopted in the manuscript. Step 2 therefore labels them with that model, each
active frame taking the nearest of the five adopted centroids as the fitted
K-means model does, instead of refitting it. The states thus keep the
manuscript's definitions: S1 branched corridor, S2 branched fragment, S3
single corridor, S4 long corridor and S5 extensive fragmented. Learning the
states from scratch, including the model-order sweep, is
`analysis.learn_states` (Instructions for use), which also runs on the
synthetic tables.

**Expected output.** `simulation/output/simulation_summary.json` collects the
quantities the manuscript reports, each with the file it is read from. They
describe synthetic data and are close to, but not equal to, the manuscript's
values:

| Item | Quantity | Manuscript | Demo |
|---|---|---|---|
| Fig. 3a | mean dwell in S1 to S5 | 13.1 to 49.0 min | 12.1 to 51.2 min |
| Fig. 3c | pooled I_asym; distance to reversed formation | 0.068; 0.029 | 0.066; 0.021 |
| Fig. 4a | mean dominance share, corridor vs gridded | 73% vs 57% | 75% vs 54% |
| Fig. 4b | distinct states visited, corridor vs gridded | 1.90 vs 2.57 | 2.09 vs 3.10 |
| Table 2 | I_asym on class-supported rows: corridor, radial, mixed, organic, gridded | 0.147, 0.115, 0.099, 0.066, 0.063 | 0.142, 0.102, 0.074, 0.063, 0.062 |
| Table 2 | modal formation pathway, gridded | S0→S3→S4→S1→S2 | S0→S3→S4→S1→S2 |
| Table 2 | source states supported in every class | S0, S1, S3, S4 | S0, S1, S2, S3, S4 |

The ordering of the classes in dominance, state diversity and I_asym is the
same as in the manuscript, and the modal formation and recovery pathways agree
for four of the five classes; the radial pathways are shorter. The generator
draws each event's states from the transition matrices of its class and length
quartile, so it does not reproduce the differences in preferred states between
real events, and synthetic events visit more distinct states.

The manuscript's figure scripts (`paper_figures/fig3_*`, `fig4_*`, `fig5_*`)
are not part of the demo: they verify that their input is the study's state
table (SHA-256). The demo computes the numbers those figures plot.

### Example inputs

```bash
python -m singapore.demo > singapore_demo.json
diff singapore_demo.json docs/expected_output/singapore_demo.json
python cle100_repro/demo.py > cle100_demo.json
diff cle100_demo.json docs/expected_output/cle100_demo.json
```

These check the real example tables against their manifests and print their
structure (0.03 s and 1.3 s). `diff` prints nothing when the output matches.

## Instructions for use

**New data.** Put `frame_features.csv.gz` and `event_substrate_signatures.csv`
in one folder and prepare `onset_window_signatures.csv`, as described in
`docs/input_schema.md`; the synthetic tables in `simulation/output/data/` are
complete examples. Then:

```bash
export CLE_INPUT=/path/to/state CLE_STATE=/path/to/state
export CLE_OUT=/path/to/results CLE_FIGURES=/path/to/results/figures
export CLE_FRAME_MINUTES=5      # minutes between frames
mkdir -p "$CLE_OUT/onset_windows"
cp /path/to/onset_window_signatures.csv "$CLE_OUT/onset_windows/"

python -m analysis.learn_states             # model-order sweep, then states at the selected K
python -m figures.table_irreversibility     # Table 2
python -m analysis.current_manuscript       # descriptive comparisons
python -m analysis.dwell_asymmetry          # dwell, steps to S0, I_asym (Fig. 3)
python -m analysis.network_configuration    # Fig. 4 data
python -m analysis.k_sensitivity            # Supplementary Fig. 3b data
python -m analysis.model_order_battery      # model-order criteria (Supplementary Note 3)
```

`python -m analysis.learn_states --k 5` fixes the number of states instead of
applying the selection rule, and records the choice in
`state_layer_summary.json`. The table and comparison scripts expect six states
(S0 to S5) and the five network classes.

**Reproducing the manuscript** requires the full study data:

```bash
SINGAPORE_DATA_ROOT=/path/to/singapore-data bash singapore/run_all.sh
python -m singapore.check_reproduction --data-root /path/to/singapore-data \
  --event-reference /path/to/event_dynamics_table.csv

CLE100_DATA_ROOT=/path/to/cle100-data NJOBS=4 bash cle100_repro/run_all.sh
```

The Singapore runner first verifies the size and SHA-256 hash of every input
file against `singapore/data_manifest.json`. The 100-city data root contains
`cities100.csv`, `frames/` and `substrate/`. See
[Singapore](singapore/README.md), [100 cities](cle100_repro/README.md) and
[validation](REPRODUCTION.md).

**Regenerating the simulation parameters** also requires the full data:

```bash
python -m simulation.calibrate --data-root /path/to/singapore-data
```

### Figure and table map

| Item | Entry point | Inputs |
|---|---|---|
| Fig. 1 | `paper_visuals/figures/fig1_study_area.py` | full signatures (`PAPER_VISUALS_SIGNATURES`); road graph and free-flow data for the maps |
| Fig. 2 | `paper_visuals/figures/fig2_anatomy_card.py`, `fig2_lifecycle_cards.py`, `fig2_montage.py` | rendered cards are bundled; rebuilding them needs the raw observations |
| Fig. 3 | `paper_figures/fig3_state_dynamics.py` | full state table |
| Fig. 4 | `python -m analysis.network_configuration`, then `paper_figures/fig4_network_configuration.py` | full state table (bundled copies of the four plotted tables) |
| Fig. 5 | `paper_figures/fig5_regime_pathways.py` | full state table and the manuscript's arrow routes |
| Fig. 6 | `cle100_repro/fig6.py` | full 100-city outputs |
| Table 1 (descriptors) | `cle/descriptors.py`; `paper_visuals/pipeline/state/six_descriptors.py` from raw frames | a congested segment set and the road graph |
| Table 2 | `python -m figures.table_irreversibility` | full state table |
| Figs. S1, S3 to S5 | `python -m singapore.supplementary_figures` | full inputs; S3b reads `analysis.k_sensitivity` |
| Fig. S2 | `paper_visuals/figures/figS2_state_gallery.py` | geometry and raw observations |
| Supplementary Table 1 | `python -m analysis.classify_substrate` (class counts) | full signatures |
| Supplementary Tables 2 to 5 | `python -m analysis.current_manuscript`: `occupancy_quartiles` (2); `onset_windows`, `spatial_repetition`, `mean_active_frames` (3); `phase_contrasts`, `phase_contrast_bootstrap`, `phase_dependence_peak_quartiles` (4); `phase_dependence_by_regime` (5) | full state table, signatures and onset-disc table |
| Supplementary Table 6 | `cle100_repro/s4_aggregate.py` (`out/supplementary_table6.csv`) | full 100-city outputs |
| Local-network signatures (Supplementary Notes 4, 5) | `paper_visuals/pipeline/state/substrate_signatures.py`, then `python -m analysis.classify_substrate` | raw snapshots and road graph |
| Cycle geometry (Supplementary Note 3) | `paper_visuals/pipeline/state/ring_geometry.py` (`paper_visuals/reference/ring_geometry.json`) | raw snapshots, road graph, full state table |

## Layout

| Folder | Contents |
|---|---|
| `cle/` | library: descriptors, state learning, phases, transitions, network classes |
| `analysis/`, `figures/` | Singapore analyses and Table 2 |
| `singapore/` | runner, checks, example tables, references |
| `simulation/` | synthetic corpus: calibration, generator, demo runner, tests |
| `cle100_repro/` | 100-city workflow |
| `paper_figures/`, `paper_visuals/` | manuscript figure code |
| `docs/` | input schema, data scope, expected demo outputs |
| `validation/` | hashes of the manuscript sources and the latest reproduction record |

The software is released under the MIT license. The Natural Earth basemap is
in the public domain.
