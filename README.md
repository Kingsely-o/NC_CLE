# Congestion life-cycle events: code and example data

Analysis code for the Singapore study and its application to 100 additional cities in the current manuscript. **Only small example datasets are included. Full event/frame datasets, raw traffic observations and provider screenshots are not distributed in this repository.** Selected aggregate results and reference artwork are retained for comparison.

| Study | Included example data | Current Main figures |
|---|---|---|
| Singapore | 10 complete events (two per network class), 80 frames | Figs.1–5 and Table 2 |
| External cities | Chicago and Paris: 10 complete events and 60 frames per city | Figs.6–7 and external-city SI analyses |

The examples demonstrate schemas and event trajectories. They do not reproduce the paper's population estimates or establish its scientific conclusions. See [data scope](docs/data_scope.md).

The two analyses have separate configurations. External-city states are learned **independently within each city**. This is not a shared-state-space or held-out-city experiment. Singapore is a separate reference, excluded from external-city denominators.

## Install

Python 3.10 is used for release validation. Install the pinned scientific dependencies in an isolated environment:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r cle100_repro/requirements.txt
```

Numerical analysis and Figs.3–7 use these packages. Raw-geometry routes for Figs.1–2 and Fig.S2 have additional dependencies in `paper_visuals/requirements.txt`.

## Try the examples

```bash
python -m singapore.demo
python cle100_repro/demo.py
```

These commands read only the bundled examples. Full-analysis commands below require separately supplied, matching full datasets; examples are never substituted for them automatically.

**Validation status:** full analyses were previously run locally with private inputs. Strict acceptance retained NB-fit drift and historical undefined correlations; PNGs can also differ with fonts. These earlier checks do not mean that full study data are included. See [REPRODUCTION.md](REPRODUCTION.md).

## Singapore

With the matching full processed data available separately, run from the repository root:

```bash
export SINGAPORE_DATA_ROOT=/path/to/full/singapore-data
bash singapore/run_all.sh
python -m singapore.check_reproduction
python paper_figures/verify_outputs.py
```

The external root must contain `state/` and `onset_windows/` with the original full inputs. The runner uses frozen K=5 state assignments, reruns downstream analyses and exports Table 2. `--analysis-only` and `--figures-only` select one part. Results go to `singapore/output/` and `paper_figures/output/`. See the module README for the separate full event-level reference required by its strict checker.

See [singapore/README.md](singapore/README.md) for schemas, conventions, optional refitting and the distinction between numerical analysis and frozen-summary redraws. The archived model-order sweep selects fallback K=5 (ARI 0.680); no K=3–11 reaches 0.75. Conflicting historical K=7 summary text is excluded.

## 100 additional cities

```bash
export CLE100_DATA_ROOT=/path/to/full/cle100-data
NJOBS=4 bash cle100_repro/run_all.sh
python cle100_repro/check_reproduction.py
```

With all matching external inputs, this runs the city analyses, main and skeleton-network variants, 100/90/80-city sensitivity summaries and both figures. The full input tables are absent from this repository. Schemas, input hashes, fixed seeds, eligibility rules and runtime options are in [cle100_repro/README.md](cle100_repro/README.md).

Historical script names are retained: **`fig7.py` draws manuscript Fig.6; `fig8.py` draws manuscript Fig.7**. The checker requires the numerical reference set and sensitivity outputs. `--numerical-only` explicitly omits PNG comparison; `--skip-sensitivity` explicitly omits sensitivity validation. Neither certifies skipped checks. Fonts can affect raster output across platforms.

The supplied ZIP's plotting revision differs from the current manuscript's palette/layout. Current Fig.6 can be redrawn from bundled city aggregates with `python paper_external_figures/render_current_artwork.py --figure 6`. Current Fig.7 additionally requires the external full event table through `PAPER_FIG7_EVENTS`. This entry does not rerun the city models; see [provenance and verification](paper_external_figures/CURRENT_ARTWORK_README.md).

## Current figure and table map

| Manuscript item | Entry point | Reproduction scope |
|---|---|---|
| Fig.1 | `paper_visuals/figures/v9/make_fig1_v9.py` | Full event signatures via `PAPER_VISUALS_SIGNATURES`; full map/examples also require the matching road graph and free-flow vector. |
| Fig.2 | `paper_visuals/figures/v9/make_fig2_chrono_v9.py`, `make_fig2_montage_v9.py` | Bundled sequence checks and assembly from frozen cards; raw-to-card reconstruction needs external observations. |
| Fig.3 | `paper_figures/fig3_state_dynamics.py` | Requires external Singapore full state table; observed dwell means retain the frozen manuscript reference. |
| Fig.4 | `paper_figures/fig4_network_configuration.py` | Five retained panels redrawn from four frozen plotting CSVs, with numeric QA. |
| Fig.5 | `paper_figures/fig5_regime_pathways.py` | Requires external Singapore full state table; regime/cell pathways and current arrow routing. |
| Fig.6 | `paper_external_figures/render_current_artwork.py --figure 6`; recomputation: `cle100_repro/fig7.py` | Current frozen artwork / supplied ZIP plotting revision, respectively. |
| Fig.7 | `paper_external_figures/render_current_artwork.py --figure 7`; recomputation: `cle100_repro/fig8.py` | External full events required for current artwork; full city inputs required for recomputation. |
| Table 2 | `python -m figures.table_irreversibility` | External Singapore full state table; all columns, common-source rows and permutation-adjusted estimates. |
| Figs.S1, S3–S5 | `python -m singapore.supplementary_figures` | Full-input plots require external tables; S3 uses archived model-order summaries. |
| Fig.S2 | `paper_visuals/figures/v5/make_state_gallery.py` | Source supplied; requires external geometry/observations. |

Provenance and validation: [paper_figures](paper_figures/README.md), [paper_visuals](paper_visuals/README.md), [REPRODUCTION.md](REPRODUCTION.md).

## Layout and boundaries

`cle/` is the portable library; `analysis/` contains Singapore downstream models. `singapore/` supplies small examples, input metadata and aggregate references. `paper_figures/`, `paper_visuals/` and `paper_external_figures/` preserve current artwork sources. `cle100_repro/` contains external-city code, examples and aggregate references. Existing `replication/` and root `run_all.sh` are historical/general-purpose entry points; see [legacy usage](docs/legacy_usage.md). Their working figure numbers are not the current manuscript map.

Full study datasets are not redistributed. Frozen artwork is labelled reference. The repository MIT license covers software; the Natural Earth basemap retains its public-domain attribution.
