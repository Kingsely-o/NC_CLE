# Congestion life-cycle events: code and example data

Analysis code aligned with the manuscript dated **13 November 2026**,
“Road Network Morphology Shapes the Evolution of Urban Congestion”. The current
Main contains Figs.1–6; the external-city analysis is in Supplementary Note 8
and its complete city inventory is Supplementary Table 6.

The repository distributes **small examples, aggregate references and code**.
Full event/frame inputs, raw traffic observations and provider screenshots
remain external. See [data scope](docs/data_scope.md). Examples illustrate
schemas and do not reproduce population estimates.

| Study | Bundled examples | Current outputs |
|---|---|---|
| Singapore | 10 events / 80 frames | Main Figs.1–5, Table 2, Figs.S1–S5 |
| 100 additional cities | Chicago and Paris, 10 events / 60 frames each | Main Fig.6, SI Note 8 / Table 6 |

States are learned independently within each external city. Singapore is a
separate reference and never enters the 100-city denominators. Its K=5 is a
fallback selection (ARI 0.680), an operational description of configurations.

## System requirements

- **Operating system.** Tested on macOS 15 (Apple M1 Pro, arm64). The code is
  pure Python; the shell runners also need Bash and `xargs` (Linux, macOS or
  WSL). Linux and Windows are not part of the recorded tests.
- **Software.** Python 3.10 with the versions pinned in
  `cle100_repro/requirements.txt`: numpy 2.2.6, pandas 2.3.3, pyarrow 23.0.1,
  scipy 1.15.3, scikit-learn 1.7.2, statsmodels 0.14.6 and matplotlib 3.10.8.
  Tested with Python 3.10.14 (14 December 2026) and 3.10.19 (14 November 2026).
  The root `requirements.txt` gives lower bounds for the historical entry points
  only.
- **Hardware.** No non-standard hardware and no GPU. The demos run on any
  desktop or laptop; the full 100-city workflow processes cities in parallel
  (`NJOBS`).

## Installation

```bash
git clone https://github.com/Kingsely-o/NC_CLE.git
cd NC_CLE
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r cle100_repro/requirements.txt
```

Installing the pinned packages into a new environment took 33 s on a MacBook
Pro (M1 Pro, 16 GB) with the pip cache disabled. The raw-geometry routes for
Figs.1–2 and S2 have additional requirements in `paper_visuals/requirements.txt`.

## Demo

```bash
python -m singapore.demo > singapore_demo.json
diff singapore_demo.json docs/expected_output/singapore_demo.json
python cle100_repro/demo.py > cle100_demo.json
diff cle100_demo.json docs/expected_output/cle100_demo.json
```

Each demo prints a JSON summary and writes no other file; `diff` prints nothing
when the output matches the expected output. On the test machine the Singapore
demo finished in 0.03 s and the external-city demo in 1.3 s.

- `singapore.demo` checks the ten example events against
  `singapore/examples/manifest.json` and reports, per event, its network class,
  frame and active-frame counts, meshedness, peak extent, dominance share and
  number of distinct active states.
- `cle100_repro/demo.py` reports, for the Chicago and Paris examples, the input
  schemas, the six descriptors and a preview of the frame-ordered descriptor
  rows that enter state learning.

These two demos check inputs and show the data structures. They do not fit
states or compute the paper's estimates. The method itself is exercised by the
simulated-data demo below; the paper's estimates come from the full analyses.

### Method test on simulated data

```bash
python -m simulation.demo > simulation_demo.json
echo $?    # 0 when every recovery check passes
```

The demo simulates 300 events (150 corridor, 150 grid; 10,205 frames) whose
descriptors come from four planted shape states, with class-specific
formation and recovery dynamics. It then runs the Singapore analysis code on
them: normalisation and the K = 3–11 split-half sweep (`cle.states`), states
at the adopted resolution, life-cycle phases (`cle.phases`), and the
phase-dependence index with its within-class permutation baseline and
day-blocked bootstrap (`cle.transitions`). The planted answer is used only for
scoring. It finished in 4.4 s on the test machine and exits with status 1 if a
check fails; `--out DIR` also writes the simulated input and the labelled
frame table.

Expected output (`docs/expected_output/simulation_demo.json`):

- At the planted K = 4 the fitted states agree with the planted states
  (ARI 1.000).
- The pre-registered rule selects K = 6 (K = 5–7 across five seeds tried). Its
  states subdivide the planted states rather than mixing them (minimum purity
  0.997).
- Recovered I_asym is 0.265 for corridor events (planted 0.276) and 0.143 for
  grid events (planted 0.131). Corridor minus grid is 0.122 (95% interval
  0.099–0.132; planted 0.145). The phase rule assigns post-peak plateau frames
  to formation (95% agreement with the planted phases), which slightly
  attenuates the contrast.

The output was identical with scikit-learn 1.7.2 and 1.8.0 on macOS. On other
platforms the last digits may differ, so judge a run by its `checks` block and
exit status.

## Instructions for use: full analyses

With separately supplied matching processed inputs:

```bash
SINGAPORE_DATA_ROOT=/path/to/singapore-data bash singapore/run_all.sh
python -m singapore.check_reproduction --data-root /path/to/singapore-data \
  --event-reference /path/to/event_dynamics_table.csv

CLE100_DATA_ROOT=/path/to/cle100-data NJOBS=4 bash cle100_repro/run_all.sh
```

Singapore requires `state/` and `onset_windows/` under its data root. The
100-city root contains `cities100.csv`, `frames/`, `substrate/` and
`substrate_skel/`. Both runners check the full input manifests before analysis;
neither substitutes examples. See [Singapore](singapore/README.md) and
[100-city instructions](cle100_repro/README.md) for options and schemas.

The external-city default produces four-panel `cle100_repro/figs/fig6.*`
and event-distribution statistics in `out/fig6d_class_summary.csv`.
The supplied reference contains 100,737 retained events, 100,727 classified
events, 97 state models and 98,011 classified events with a defined event-level
index. Event-level indices are descriptive and use a different support rule
from Singapore's pooled, class-level Table 2.

Old Fig.7, event matching and dedicated significance tests are outside the
current manuscript route. Optional external-city K comparisons and other
historical diagnostics are documented separately. Bootstrap intervals and
within-class phase-label baselines remain part of the current Singapore
analysis. [Validation](REPRODUCTION.md) distinguishes fresh checks from
historical numerical limitations and font-dependent image differences.

## Current figure and table map

| Item | Entry point | Inputs / scope |
|---|---|---|
| Fig.1 | `paper_visuals/figures/v9/make_fig1_v9.py` | Full signatures through `PAPER_VISUALS_SIGNATURES`; graph / free-flow data for maps. |
| Fig.2 | `paper_visuals/figures/v9/make_fig2_chrono_v9.py`, `make_fig2_montage_v9.py` | Frozen cards / sequences; raw-to-card reconstruction needs observations. |
| Fig.3 | `paper_figures/fig3_state_dynamics.py` | External full state table; Fig.3b is expected sampling steps to first reach S0. |
| Fig.4 | `paper_figures/fig4_network_configuration.py` | Four bundled aggregate plotting CSVs. |
| Fig.5 | `paper_figures/fig5_regime_pathways.py` | External state table and frozen manuscript arrow routes. |
| Fig.6 | `cle100_repro/fig6.py` | Full city / event outputs; maps, meshedness, class composition and event-level index distributions. |
| Table 2 | `python -m figures.table_irreversibility` | Class and common-source estimates, day bootstrap intervals and phase-label baseline adjustment. |
| Figs.S1, S3–S5 | `python -m singapore.supplementary_figures` | Full inputs or archived model-order summaries as documented. |
| Fig.S2 | `paper_visuals/figures/v5/make_state_gallery.py` | External geometry / observations. |

The November 1 external artwork is preserved in
[`paper_external_figures/legacy_20261101/`](paper_external_figures/legacy_20261101/).
Its old filenames and Fig.7 describe that historical version.

## Layout

`cle/` contains the portable library, `analysis/` Singapore analysis modules,
`singapore/` examples and references, `simulation/` the simulated-data method
test, and `cle100_repro/` the external-city workflow. `paper_figures/` and `paper_visuals/` supply manuscript artwork code.
Root `run_all.sh` and `replication/` are historical/general-purpose entries;
see [legacy usage](docs/legacy_usage.md).

The MIT license covers software. The Natural Earth basemap is public domain.
