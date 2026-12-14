# Validation

This release reproduces the manuscript of 13 November 2026 (Main Figs. 1 to 6,
Tables 1 and 2, Supplementary Figs. S1 to S5, Supplementary Notes 1 to 8 and
Supplementary Table 6). The SHA-256 hashes of the manuscript sources are in
[`validation/manuscript_sources_20261114.json`](validation/manuscript_sources_20261114.json);
the latest run is recorded in
[`validation/reproduction_20261214.json`](validation/reproduction_20261214.json).

The full processed inputs are not in the repository
([data scope](docs/data_scope.md)). A clean clone runs the synthetic demo and
both example demos; the full analyses need the separately supplied data.

## What is checked

| Part | Command | Compared with |
|---|---|---|
| Singapore analyses | `python -m singapore.check_reproduction` | `singapore/reference/` and `paper_figures/data/fig4/`, rtol 1e-6, atol 1e-9; Fig. 3 transition counts and the values 0.068 and 0.029; the Singapore values of `cle100_repro/singapore_ref.py`, recomputed from the full tables |
| Figs. 3 to 5 | `python paper_figures/verify_outputs.py` | corpus and transition totals, shuffle summary, every Fig. 4 value, the 103 Fig. 5 routes (atol 1e-12) and the 20 cell summaries |
| Figs. 1, 2 and S2 | `python paper_visuals/verify_release.py` | source and input hashes; with `PAPER_VISUALS_SIGNATURES`, the 8,947-event signature table and its class statistics |
| 100 cities | `python cle100_repro/check_reproduction.py` | `cle100_repro/reference/` (rtol 1e-6, atol 1e-9) and the Fig. 6 PNG |
| Synthetic demo | `python -m simulation.run` | `docs/expected_output/simulation_demo.json` |

## Results of 14 December 2026

Python 3.10.14 with the versions pinned in `cle100_repro/requirements.txt`, on
macOS 15 (Apple M1 Pro).

- **Singapore.** All seven input hashes verified. `singapore/run_all.sh` ran
  every analysis and figure step in 3 min. `check_reproduction` passed on the
  twelve outputs (current_manuscript.json, the event table, the dwell and
  transition summary, Table 2 JSON and CSV, the Fig. 3 summary, the four Fig. 4
  tables, the K-sensitivity table and the model-order battery) and on the
  Singapore values of Fig. 6. `verify_outputs.py` passed for Figs. 3 to 5.
- **Local-network signatures.** The descriptor functions of
  `paper_visuals/pipeline/state/substrate_signatures.py` reproduce all 36
  onset-disc columns of the 103-day table from the road graph (8,947 events,
  max abs diff 7e-15), and `cle.substrate.classify` reproduces every class
  label and template score. The event reconstruction that feeds the footprint
  buffer and the cycle-geometry script were not rerun, because the raw
  snapshots were not on the release machine; the cycle summary is bundled as
  `paper_visuals/reference/ring_geometry.json`.
- **Figs. 1 and 2.** Rebuilt with the external signatures, road graph and
  free-flow vector, the Fig. 1 PDF renders pixel-identically to the
  manuscript's original vector; only the PDF creation date differs. The Fig. 2
  montage reassembled from the bundled cards is pixel-identical to the
  manuscript figure. The Fig. 2 cards and the S2 gallery were not rebuilt from
  raw observations.
- **100 cities.** All 201 input hashes verified; the 100 city runs, the
  aggregation and Fig. 6 finished in 74 s with eight parallel jobs, and every
  table and JSON value equalled the previous reference. Supplementary Table 6
  as written by `s4_aggregate.py` equals all 100 rows of the manuscript table.
  The new Fig. 6 differs from the manuscript PNG in font rendering and in the
  Singapore bar of panel c, which now uses the five class counts divided by
  8,941, as Supplementary Note 8 states.
- **Synthetic demo.** Matched `docs/expected_output/simulation_demo.json`.
- **Tests.** 94 unit tests passed (Singapore 50, simulation 10, 100 cities 23,
  figures and data scope 11); the data-scope check found no violations.

## Commands

```bash
python -m unittest discover -s singapore/tests -v
python -m unittest discover -s simulation/tests -v
python -m unittest discover -s cle100_repro/tests -v
python -m unittest paper_figures.test_external_singapore_input scripts.test_data_scope -v
python scripts/check_data_scope.py
python -m simulation.run

SINGAPORE_DATA_ROOT=/path/to/singapore-data bash singapore/run_all.sh
python -m singapore.check_reproduction --data-root /path/to/singapore-data \
  --event-reference /path/to/event_dynamics_table.csv
python paper_figures/verify_outputs.py
CLE100_DATA_ROOT=/path/to/cle100-data bash cle100_repro/run_all.sh
```

These checks do not cover event reconstruction from raw observations or a
refit of the Singapore state model; `python -m analysis.learn_states` performs
the refit separately.
