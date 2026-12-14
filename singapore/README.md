# Singapore: ten-event example and full-data analysis code

The public repository includes **ten complete example events**, two from each of the five supported network classes. The examples contain 80 recorded frames, 47 active frames, matching local-network signatures and onset-window measurements. They are short events selected for a compact demonstration, not a representative statistical sample. Complete event rows, including their recorded S0 frames, are retained.

## Run the packaged example

From the repository root:

```bash
python -m singapore.demo
python -m unittest discover -s singapore/tests
```

The example uses only the Python standard library. It reports each event's frame counts, meshedness, peak extent, dominance share and number of distinct active states. It does not estimate population effects, bootstrap intervals, transition asymmetry, or the paper's pooled statistics. Example success does **not** establish full-paper reproduction.

`examples/manifest.json` records the selected event IDs, complete per-event frame counts and sample-file hashes. Full frame descriptors, all-event signatures, all onset-window measurements and the full event-level numerical reference are not distributed here. `data/state/` retains only the aggregate state catalog, K-selection table and historical transition table; `reference/` retains aggregate numerical summaries.

## Supply the full data separately

The full study covers 20 April–31 July 2026: 8,947 events, 619,197 frames and 337,899 active frames. Five supported classes contain 8,941 events; six tributary events are excluded from five-class comparisons. `data_manifest.json` describes this external corpus and the exact hashes of its seven required files. These counts refer to the full study, not the packaged example.

Set `SINGAPORE_DATA_ROOT` to an externally supplied folder with this layout:

```text
state/frame_state_table.csv.gz
state/frame_features.csv.gz
state/event_substrate_signatures.csv
state/state_catalog.csv
state/k_selection.csv
state/transition_probabilities.csv
onset_windows/onset_window_signatures.csv
```

Full numerical validation additionally requires the separately supplied `event_dynamics_table.csv` reference; set `SINGAPORE_EVENT_REFERENCE` to that file. Its hash is recorded in the full-data manifest. Do not substitute the ten-event examples for these inputs.

```bash
export SINGAPORE_DATA_ROOT=/path/to/full/singapore/data
export SINGAPORE_EVENT_REFERENCE=/path/to/full/event_dynamics_table.csv
bash singapore/run_all.sh
python -m singapore.check_reproduction
python paper_figures/verify_outputs.py
```

The checker also accepts `--data-root`, `--event-reference` and `--output-dir`. It verifies full-input hashes, requires every **current** reference/output pair, compares numerical values, and checks current transition conventions and every Table 2 JSON/CSV column. Missing full data or references produce an explicit failure. Before starting any analysis or copying inputs, the wrapper checks every full-data file against its manifest size and SHA256; replacing the seven paths with examples is rejected. `--verify-inputs-only` checks these input hashes without claiming output acceptance. Set `PYTHON=/path/to/python` to choose an interpreter; `--analysis-only` and `--figures-only` select a phase. Analysis results go under `singapore/output/`; Main figure builders write under `paper_figures/output/`.

The current default analysis computes Table 2, `analysis.current_manuscript` and dwell/transition summaries. The current descriptive JSON includes class means, size and timing strata, onset-window checks, occupancy quartiles, observation lengths and joint day-bootstrap phase contrasts. It computes no event pairing, class-label significance test or P values. The 200 within-class phase-label draws remain the finite-sample baseline of Table 2.

The earlier matching, regression, exposure-adjustment and class-label-test modules and their frozen JSON files remain historical analysis sources. They can be invoked individually and are excluded from the current runner and checker. The earlier negative-binomial fit drift and undefined historical correlation failures remain recorded in [the historical validation report](../REPRODUCTION.md); they are not silently relabelled as passing reruns.

See [input schema](../docs/input_schema.md). Centroid coordinates are projected kilometres; spatial inference uses 2-km cells. The observation interval is five minutes. No per-road speed records are included in the examples.

## Conventions

- Dominance share is the fraction of active frames with Rmax >= 0.8, independent of clustering. Stored `repertoire` is the count of distinct states visited.
- Current transition results include S0/self-transitions and strictly adjacent frame indices within an event. Source-frame phase defines formation/recovery; a source row requires >=50 transitions in each phase. Archived `transition_probabilities.csv` permits gaps and is not the current pooled/Table 2 estimator.
- Current pooled asymmetry is 0.068 and empirical time-reversal distance 0.029, as recorded in `reference/downstream/dwell_asymmetry.json` (refreshed 14 December 2026 with the current code; its dwell summaries are unchanged). The checker compares the dwell summaries with this reference and checks the transition fields against the Fig. 3 transition counts and these two values.
- Table 2 common rows are S0,S1,S3,S4. Raw estimates and paper-display strings are separate. Organic's adjusted display retains the historical four-decimal intermediate before the paper's three-decimal +0.068.
- K=5 is a fallback (mean ARI 0.680203); no K=3–11 reaches 0.75. The conflicting historical `state_pipeline_summary.json` is excluded. Default reproduction uses frozen assignments and does not independently refit the partition.

For optional refitting, follow `python -m analysis.learn_states --help`, supply external full frame features/event signatures, and write to a **new** state folder. Full model-order and algorithm-robustness refits are separate experiments.

## Figures

Figs.3/5 recompute transition/pathway data from frozen states. Fig.4 redraws frozen summaries, preserving non-monotonic curves. Fig.S1 uses frame descriptors; S3 uses frozen K-selection/sensitivity without P-value annotations; S4 uses current states; S5 uses all event-level raw meshedness values with the original 60 bins. The formal S1 and S5 entry points verify their respective full-input SHA256 values before creating outputs, including when invoked individually; the ten-event examples are rejected. S3 remains runnable from the packaged aggregate tables. Fig.S2 and Fig.2 raw footprint cards need external geometry/observations; see [paper_visuals](../paper_visuals/README.md).

See [the 14 November alignment record](REVISION_20261114.md) for the exact current scope, fresh validation and manuscript precision/support caveats.
