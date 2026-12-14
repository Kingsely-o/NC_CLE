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

## Install and examples

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r cle100_repro/requirements.txt
python -m singapore.demo
python cle100_repro/demo.py
```

The raw-geometry routes for Figs.1–2 and S2 have additional requirements in
`paper_visuals/requirements.txt`.

## Full analyses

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
`singapore/` examples and references, and `cle100_repro/` the external-city
workflow. `paper_figures/` and `paper_visuals/` supply manuscript artwork code.
Root `run_all.sh` and `replication/` are historical/general-purpose entries;
see [legacy usage](docs/legacy_usage.md).

The MIT license covers software. The Natural Earth basemap is public domain.
