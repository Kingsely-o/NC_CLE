# Singapore: ten-event example and full-data analysis

The repository includes **ten complete example events**, two from each of the five network classes: 80 recorded frames, 47 active frames, with their local-network signatures and onset-window measurements. They are short events chosen for a compact demonstration, not a representative sample.

## Run the packaged example

From the repository root:

```bash
python -m singapore.demo
python -m unittest discover -s singapore/tests
```

The example uses only the Python standard library. It reports each event's frame counts, meshedness, peak extent, dominance share and number of distinct active states. It does not reproduce the paper's pooled statistics.

`examples/manifest.json` records the event IDs, per-event frame counts and file hashes. `data/state/` holds the aggregate state catalogue, model-order sweep and transition table of the full state layer; `reference/` holds the aggregate numerical results that the checker compares against.

## Full data

The study covers 20 April to 31 July 2026: 8,947 events, 619,197 frames and 337,899 active frames (frames with at least four congested segments). The five network classes contain 8,941 events; the six tributary events are excluded from class comparisons. `data_manifest.json` records the size and SHA-256 hash of the seven required files, which are supplied separately:

```text
state/frame_state_table.csv.gz
state/frame_features.csv.gz
state/event_substrate_signatures.csv
state/state_catalog.csv
state/k_selection.csv
state/transition_probabilities.csv
onset_windows/onset_window_signatures.csv
```

The strict check additionally needs the event-level reference `event_dynamics_table.csv`, also supplied separately (hash in the manifest).

```bash
export SINGAPORE_DATA_ROOT=/path/to/singapore/data
export SINGAPORE_EVENT_REFERENCE=/path/to/event_dynamics_table.csv
bash singapore/run_all.sh
python -m singapore.check_reproduction
python paper_figures/verify_outputs.py
```

`run_all.sh` first checks every input against the manifest, then runs:

| Module | Manuscript item | Output under `singapore/output/` |
|---|---|---|
| `figures.table_irreversibility` | Table 2 | `figures/table2_irreversibility.{json,csv}` |
| `analysis.current_manuscript` | descriptive comparisons in Results and Supplementary Notes 5 to 7: class means, size, timing and occupancy strata, onset-centred windows, state shares, meshedness summary, phase contrasts with whole-day bootstrap intervals | `dynamics/current_manuscript.json`, `dynamics/event_dynamics_table.csv` |
| `analysis.dwell_asymmetry` | Fig. 3: dwell times, steps to S0, I_asym | `downstream/dwell_asymmetry.json` |
| `analysis.network_configuration` | Fig. 4 data | `figures/fig4/*.csv` |
| `analysis.k_sensitivity` | Supplementary Fig. 3b | `model_order/k_sensitivity.csv` |
| `analysis.model_order_battery` | Supplementary Note 3, alternative model-order criteria | `model_order/model_order_battery.json` |

followed by the figure scripts of Figs. 3 to 5 (`paper_figures/`) and Supplementary Figs. S1 and S3 to S5 (`python -m singapore.supplementary_figures`). `--analysis-only` and `--figures-only` select a phase; `PYTHON=/path/to/python` selects the interpreter.

`check_reproduction` compares every output above with `reference/` (and the Fig. 4 tables with `paper_figures/data/fig4/`) at rtol 1e-6, atol 1e-9, checks the Fig. 3 transition counts and the values 0.068 and 0.029, and recomputes the Singapore values that Fig. 6 takes from `cle100_repro/singapore_ref.py`. Missing data, references or outputs fail explicitly. `--verify-inputs-only` checks the input hashes alone.

## Conventions

- Dominance share is the fraction of an event's active frames in which the largest connected cluster holds at least 80% of congested length (Rmax >= 0.8). Diversity is the number of distinct states among the event's active frames.
- Transitions are counted between strictly adjacent frames of an event, including S0 and self-transitions; the phase of the source frame decides formation or recovery. A source row needs at least 50 transitions in each phase. The state layer's `transition_probabilities.csv` is an input file only; Table 2 and Fig. 3 count transitions themselves.
- Pooled I_asym is 0.068 and the distance to reversed formation 0.029.
- Table 2's common rows are S0, S1, S3 and S4. Display strings round to four decimals and then print three.
- K = 5 is the fallback of the selection rule (ARI 0.680); no K in 3 to 11 reaches 0.75. The analyses use the state assignments of the supplied state layer. `python -m analysis.learn_states` refits the states from the frame features; write its output to a new folder.
- Event centroids are in projected kilometres; the spatial-repetition summary uses 2 km cells. Frames are five minutes apart.

## Figures

Figs. 3 and 5 compute transitions and pathways from the full state table. Fig. 4 draws the four tables written by `analysis.network_configuration`; copies of them are bundled in `paper_figures/data/fig4/`. Fig. S1 uses the frame descriptors, S3 the model-order sweep and the K-sensitivity table, S4 the current states, and S5 the event-level meshedness values. Figs. 1, 2 and S2 need road geometry and raw observations; see [paper_visuals](../paper_visuals/README.md).

See the [input schema](../docs/input_schema.md) for the table columns.
