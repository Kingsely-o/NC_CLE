# Validation record: 1 November 2026

**Distribution scope:** this repository now contains code and small example datasets only. Full study tables used in the earlier local runs below remain outside Git. A fresh clone can run the example demos and aggregate-only redraws; complete analysis and full event-level comparisons require separately supplied private inputs. This record distinguishes those earlier full-input checks from the distributed examples.

The code was assembled against the current manuscript and the supplied `cle100_repro_20261101.zip`; full derived inputs were used privately for validation. Scientific formulas and original reference values were preserved. **Full strict numerical/pixel reproduction did not pass on the local macOS arm64 environment.** The differences below are retained rather than hidden by wider tolerances or replaced references.

## Completed checks

### Example-only distribution checks

The revised distribution passed 63 targeted tests: 31 Singapore, 21 external-city,
7 Main-figure external-input tests and 4 release-scope tests. Both example demos
ran successfully (Singapore: 10 events / 80 frames; Chicago and Paris: 10 events /
60 frames each). Missing full inputs and reduced examples are rejected by the
full runner and formal full-data figure routes. Aggregate-only Fig.4 and Fig.6
remain usable with bundled summaries. The full-data-only figure verifiers report
an explicit partial scope when their external inputs are unavailable.

These checks establish example execution and input boundaries, not a new run of
the full statistical study. The full-data validation below predates the scope
change and retains its original numerical limitations.

### Earlier local checks with private full inputs

- Singapore downstream analysis completed from all 8,947 events / 619,197 frames. All current Table 2 columns agree with the manuscript, including support rows, strictly adjacent transitions, day-blocked intervals and common-row permutation adjustment.
- Independently recomputed pooled I_asym = 0.0683971545 and empirical time-reversal distance = 0.0294037006; these give the paper's 0.068 and 0.029.
- All 23 Singapore unit tests, 15 external-city acceptance/entry-point tests and 9 frozen-route identity/failure checks passed. Independent Python reviews found no remaining critical/high implementation issues.
- Main Figs.3–5 passed source/numeric/routing checks. Fig.4 retains all supplied curves without imposing monotonicity. Fig.5 uses the frozen manuscript arrow geometry by default, with a separate `--recompute-routes` candidate output: later local routing source differs from the frozen geometry at a few arrows, while all 20 cell statistics/pathways agree.
- Fig.1 was regenerated using the external matching local road graph and its native PNG matched exactly. Fig.2 montage assembly from frozen rendered cards matched exactly. Raw-speed-to-card reconstruction was not rerun or claimed. SI figures supported by the derived tables were generated; Fig.S2 remains a source/input-check delivery requiring external geometry/observations.
- The complete 100-city baseline and skeleton-network calculations ran, followed by aggregation and sensitivity analyses. All required outputs are present. City stages and aggregation were executed in two segments; combined measured runtime was about 10 min 47 s with four city jobs and one numerical-library thread per process.

## Differences that remain

| Area | Actual result | Interpretation / retained limit |
|---|---|---|
| Singapore numerical references | 7/9 downstream artifacts pass strict comparison. Eight finite fields differ in the categorical negative-binomial fit (e.g. radial p 0.0144643120 → 0.0144907326). | Old and new NB fits both report non-convergence at the zero-dispersion boundary. No global tolerance was relaxed. |
| Singapore 0.3-km occupancy correlation | Historical and regenerated Spearman rho/p are both NaN because three event window denominators are missing. | The new strict checker rejects undefined statistics. This is disclosed rather than silently accepted as matching finite results. |
| External-city diversity fits | Small NB Q/CI differences: maximum Q difference about 0.000969 for the main network and 0.004420 for the skeleton variant. | Strict numerical-only validation also fails. Direction and CI-coverage classifications are recorded in the detailed report. |
| External-city figures | Local Arial fallback differs from reference NimbusSans; one PNG also has different dimensions. | Pixel-identical reproduction is not certified. Numerical agreement and raster agreement are separate checks. |
| Current-artwork redraws | Current Fig.6 matches its native source PNG exactly; Fig.7 retains the supplied data/layout but has a small font-dependent raster-boundary difference. | `paper_external_figures/` is a frozen-data redraw, separate from the ZIP's scientific recomputation. |

The external-city event-level I_asym outputs, SI sensitivity comparison text and K-comparison counts match their references. See the detailed report for the full finite-value and image comparisons, including the tiny machine-precision text difference in the alpha-summary facts.

## Evidence and commands

- [Singapore machine-readable comparison](validation/singapore_20261101.json)
- [External-city machine-readable comparison](cle100_repro/validation/local_macos_arm64_20261101.json)
- [External-city validation notes](cle100_repro/VALIDATION.md)
- [Current-artwork provenance and boundaries](paper_external_figures/CURRENT_ARTWORK_README.md)
- [Main Figs.3–5 validation design](paper_figures/README.md)
- [Fig.1/2/S2 source and raw-input requirements](paper_visuals/README.md)

After configuring the external full input/reference locations and running the analysis, strict checks are:

```bash
python -m singapore.check_reproduction
python cle100_repro/check_reproduction.py
```

These checks intentionally return a nonzero status for the recorded differences. `python cle100_repro/check_reproduction.py --numerical-only` omits PNG comparison but still rejects the NB drift; it does not constitute a full numerical pass. Main-artwork/source checks are run separately:

```bash
python paper_figures/verify_outputs.py
python paper_visuals/verify_release.py
python paper_external_figures/verify_current_artwork.py
```

The release does not certify a fresh clustering fit, original-observation event reconstruction, shared cross-city states or held-out-city validation.
