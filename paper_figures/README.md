# Figure code and small aggregate plotting examples

This folder holds the plotting code of Main Figs. 3 to 5: calculations, panel
layouts, colors, labels, thresholds and pathway edge routing. It starts from the
Singapore state layer, not from traffic observations. The complete Singapore
frame table is **not distributed**; Figs. 3 and 5 need it from an external
source. Fig. 4 runs from four small bundled tables, which
`python -m analysis.network_configuration` regenerates from the full data.

## Run

Use Python 3.10 or later. From the repository root:

```bash
python -m pip install -r paper_figures/requirements.txt
python paper_figures/run_all.py --fig4-only
python paper_figures/verify_outputs.py --fig4-only
```

These commands need only the four small plotting CSVs in `data/fig4/`. They
validate the aggregate example and do not claim a full Singapore reproduction.

To reproduce Figs. 3 and 5, obtain the matching full Singapore input separately
and configure its data root:

```bash
export SINGAPORE_DATA_ROOT=/path/to/external/singapore/data
python paper_figures/run_all.py
python paper_figures/verify_outputs.py
```

The required file is `$SINGAPORE_DATA_ROOT/state/frame_state_table.csv.gz`.
Both full-data plotting scripts and the full verifier fail explicitly if the
variable/file is absent or its hash differs from the recorded full input. They
never fall back to the repository's small event examples or to an empty dataset.
Existing cached figure outputs cannot bypass this external-input check.

Each script also runs directly from any working directory. Bundled aggregate
paths are resolved from the script location; the full input uses the explicitly
configured external root. Outputs go to `paper_figures/output/`.
The pinned package versions record the environment used for release validation.
Arial is preferred, followed by Helvetica and DejaVu Sans; font substitution can
change text appearance on a different system.

## Inputs and scope

| Script | Derived inputs | What the script reproduces |
| --- | --- | --- |
| `fig3_state_dynamics.py` | External `$SINGAPORE_DATA_ROOT/state/frame_state_table.csv.gz`; small `data/dwell_asymmetry_reference.json` | With the full input supplied: observed mean dwell times (from the reference, written by `analysis.dwell_asymmetry`); 200 within-event shuffle draws, seed 42; full-sequence phase-specific transition matrices and expected sampling steps to S0. |
| `fig4_network_configuration.py` | Four small CSVs in `data/fig4/`, written by `analysis.network_configuration` | The five-panel descriptive figure: class means with error bars, state composition, size-binned curves and the meshedness-decile curves. |
| `fig5_regime_pathways.py` | External `$SINGAPORE_DATA_ROOT/state/frame_state_table.csv.gz`; small cell/routing references | With the full input supplied: active-frame state shares, event timing regimes, greedy modal pathways and the frozen edge routing in all 20 cells. |

The unpublished full Singapore input represents 8,947 events over 103 days, with 619,197 frames
and 337,899 active frames. Six tributary events are excluded from the five-class
comparisons. Five-minute sampling and the manuscript's timing windows are fixed
in the preserved figure calculations. These scripts do not recluster the table
or fit alternative state models.

The Fig. 3 reference JSON is the output of `analysis.dwell_asymmetry` on the
full data. Only its `dwell_by_state[*].mean_minutes` values enter the figure;
transition statistics and recovery steps are recomputed from the full frame
table.

Fig. 4 draws the four CSVs in `data/fig4/`. `analysis.network_configuration`
writes the same tables from the full Singapore data, and
`python -m singapore.check_reproduction` compares them. The figure's embedded
checks compare every plotted value and interval with these CSVs at an absolute
tolerance of 1e-12. Curves are drawn without smoothing.

For Fig. 5, `analysis/regime_pathways.py` holds the regime, cell-summary and
pathway-selection functions, shared with Table 2. The default uses the 103 frozen manuscript
edge routes, matched by cell and directed-edge identity, with missing, extra or
mismatched routes treated as errors. It keeps the mid-edge arrowheads, the S0
square and dotted outlines for displayed off-pathway states. The selection rule
starts recovery at the highest state reached in the fixed display order; this
order is not an assertion of monotonically increasing congestion magnitude.

The route search in `helpers/routing.py` differs slightly from the frozen
manuscript geometry: rerunning it changes three bow values and ten arrowhead
indices. The cell summaries and pathways are unchanged. The search can be run
with:

```bash
python paper_figures/fig5_regime_pathways.py --recompute-routes
```

This slower search writes separate `*_recomputed` candidate outputs; it does not
replace the default manuscript reproduction.

## Outputs and verification

The three figures are exported as PDF and PNG; Fig. 4 also exports SVG. PNGs
retain their original builder resolutions (600 dpi for Figs. 3–4; 200 dpi for
Fig. 5). The manuscript's display PNGs were rendered from vector PDFs, so their
pixel dimensions need not equal the builder PNGs. Use the PDFs for vector output.

Supporting JSON/CSV outputs expose the Fig. 3 transition counts and statistics,
Fig. 4 plotting checks, and Fig. 5 cell summaries and every routed edge.
The full `verify_outputs.py` invocation requires and checks the external full
input before accepting any cached results. It then checks bundled aggregate
input hashes, the Fig. 3 corpus/transition totals,
the frozen shuffle summary, Fig. 4's numeric QA, and the exact Fig. 5 routing
reference (numeric tolerance 1e-12). All 20 scientific cell summaries/pathways are
checked against an independently frozen upstream summary at its stored precision;
the two route modes also have identical full-precision cell summaries. Negative
checks reject missing/extra routes, changed edge identities, duplicates, unknown
cells and invalid arrowhead indices. The pathway functions and routing modules
are checked against recorded hashes.

`verify_outputs.py --fig4-only` checks only the independent aggregate example and
writes `output/fig4_verification.json`. It does not mark full-paper verification
as passed. The external-path tests can run without full data:

```bash
python paper_figures/test_external_singapore_input.py
```

`data/provenance.json` separates bundled aggregate hashes (`inputs`) from the
unpublished full-table hash and resolution rule (`external_inputs`), and
records the hashes of the original builders and of the retained functions. No
event or frame-level dataset is stored in this folder.

The current Table 2 analysis, including common-source rows and the permutation
baseline adjustment, is available from the repository root:

```bash
python -m figures.table_irreversibility
```

Table 2 reports the finite-sample phase-label baseline and whole-day bootstrap
intervals. The Singapore pipeline is documented in
[singapore/README.md](../singapore/README.md).
