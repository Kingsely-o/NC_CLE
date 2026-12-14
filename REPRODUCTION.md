# Validation: 14 November 2026

This release targets the **13 November manuscript**, with Main Figs.1–6,
Supplementary Figs.S1–S5, and external-city Note 8 / Table 6. Source-file and
delivery-archive hashes are recorded in
[`validation/manuscript_sources_20261114.json`](validation/manuscript_sources_20261114.json).

The complete processed inputs used for local checks remain outside Git.
The repository contains small examples and aggregate references. A clean clone
can run both example demos; full analyses require matching external inputs.
See [data scope](docs/data_scope.md), including the outstanding difference
between this distribution and the manuscript's data-availability wording.

## Current scope

The 100-city default fits the local states, calculates descriptive city
summaries and event-level phase indices, and renders four-panel Fig.6.
Old Fig.7, regression / scatter facts and optional cross-K comparisons are
outside that default. Missing full inputs, city outputs, reference baselines
or required sensitivity products fail explicitly.

Singapore's current route retains descriptive class / size / timing / occupancy
summaries, Table 2, bootstrap intervals, phase-label baselines and the adjacent
transition calculations. Event matching and dedicated significance tests are
excluded. Fig.S3 retains its frozen model-order curves without P-value labels.
Fig.3b remains the model-based expected sampling steps to first reach S0.

## Evidence

Current numerical and image results are recorded in the dated machine-readable
validation files below and in [Singapore's revision record](singapore/REVISION_20261114.md).
The external-city [module notes](cle100_repro/VALIDATION.md) distinguish the
new reference projection from the original supplied references.

- [Fresh 100-city results](validation/cle100_20261114.json): all 301 input hashes
  checked, all 100 city stages finished, all eight current numerical artifacts
  agree at the retained tolerances, including all six distributions and the
  98,011-event / 97-city total. Main and skeleton descriptions were both checked.
- [Singapore strict acceptance](singapore/validation/current_reproduction_20261114.json):
  seven input hashes and all six current outputs passed. Main Figs.3–5 passed
  the numerical / source / routing verifier.
- [Bootstrap preservation and source discrepancies](singapore/validation/phase_bootstrap_20261114.json):
  all six contrast intervals retain the historical bootstrap stream and agree
  at four decimal places. Table 2 retains its original random stream too.

All **87 targeted tests passed**: 34 external-city, 38 Singapore, seven
Singapore figure-input and eight data-scope/current-entrypoint tests. Both
example demos ran successfully. Compilation, shell syntax and staged-diff
checks passed; the tracked-data audit checked 32 tables with zero violations.
An independent Python review found no remaining blocking issues.

The fresh 100-city run used Python 3.10.19 and every version pinned in
`cle100_repro/requirements.txt`. The strict combined check exited 1 solely
because Fig.6 differed at 135,796 pixels from the ZIP PNG; the explicit
numerical-only check exited 0. The local figure uses Arial; the supplied
reference documents Nimbus Sans. Its layout passed visual inspection, but
pixel-identical reproduction is not certified. The generated image also
differs from the manuscript PNG at 299,070 pixels.

The ZIP Fig.6 reference and the November 13 manuscript PNG have identical
dimensions (4,322 × 3,687) but differ at 172,003 pixels. Neither is silently
substituted for the other. The strict checker compares a new render with the
ZIP reference; `--numerical-only` explicitly omits pixel certification.

Two source details require author review: the smallest peak-size quartile
contains 24 corridor events (below the historical 25-event reporting gate),
and the third occupancy-quartile difference rounds to 19.0 percentage points
directly from its raw value but to 19.1 after the historical intermediate
rounding. The code preserves the values and support counts; the manuscript
was not edited by this release.

## Commands

```bash
python -m unittest discover -s cle100_repro/tests -v
python -m unittest discover -s singapore/tests -v
python -m unittest discover -s simulation/tests -v
python -m simulation.run          # synthetic corpus, about 1.5 min
python -m unittest paper_figures.test_external_singapore_input \
  scripts.test_data_scope scripts.test_manuscript_entrypoints -v
python scripts/check_data_scope.py

python -m singapore.check_reproduction --data-root /path/to/singapore-data \
  --event-reference /path/to/event_dynamics_table.csv
python paper_figures/verify_outputs.py
python cle100_repro/check_reproduction.py --numerical-only
```

The numerical-only command still requires all current main and skeleton-network
references and outputs; it does not certify skipped image checks.

## Historical evidence

The [1 November record](docs/validation_20261101.md) retains its old numerical
limitations, including legacy negative-binomial fits and undefined
correlations. Those obsolete model outputs are not current acceptance targets.
The former external artwork and its provenance are preserved under
[`paper_external_figures/legacy_20261101/`](paper_external_figures/legacy_20261101/).

These checks do not certify raw-observation event reconstruction, a new
Singapore clustering fit, shared cross-city states or held-out-city prediction.
