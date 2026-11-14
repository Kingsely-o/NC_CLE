# Current update verification: 14 November 2026

The active module now targets the 13 November manuscript: four-panel Main Fig.6,
Supplementary Note 8 and the complete city inventory in Supplementary Table 6.
The earlier Fig.7, between-class regression endpoints and meshedness/index reports
are outside the default current-paper run. Optional diagnostics retain separate references.
The supplied source reference and the descriptive projection are recorded in
`reference/provenance_20261114.json`; importing/projecting a reference is not a fresh run.

Checks completed for this update:

- All 34 module regression tests passed with Python 3.10.19 and the pinned scientific
  dependency versions. This includes the strict checker's missing-input/reference/sensitivity
  failures, current Fig.6 naming and distribution table, explicit optional K validation,
  both actual optional K entry points, complete-city event population checks and the public
  example/external-input boundary.
- Three independent miniature-trajectory checks verify dense S0 gaps, birth/dissolution,
  self-transitions, peak-boundary phase assignment and the per-event one-transition-per-phase
  row rule. These do not substitute for the class-level Singapore convention.
- The new input manifest verified all 301 complete-input files delivered in the 14 November
  archive. Chicago completed state fitting, city descriptions, event indices and both network
  representations with exit code zero.
- The two-city demo, Python compilation, Bash syntax checks and `git diff --check` passed.
  Generated full intermediates remain ignored; the public-file test audits Git's tracked
  plus non-ignored candidate paths, rather than mistaking local run products for published data.

The fresh 100-city numerical/PNG comparison is reported separately in the dated current-update
section of the repository's [REPRODUCTION.md](../REPRODUCTION.md). The tests and single-city
smoke check above alone do not establish full-study numerical equality. The 1 November
results below are historical and must not be read as the outcome of the new run.

---

# Historical full-data reproduction validation: 1 November 2026

This records a run made with the complete derived inputs held locally, before the public
distribution was reduced to small examples. The full input tables and full event/state
intermediates are not included in the public repository. The included 20-event example
was not used for the full-data results below and cannot reproduce them.

The complete downstream 100-city analysis, including the alternative-network sensitivity,
was executed from those full processed data. **Strict reproduction has not passed on
this macOS arm64 environment.** Both the default check and `--numerical-only` return 1;
the original tolerance and reference results have been retained.

## Environment and execution

- Python 3.10.14, macOS 15.7.5, arm64.
- All eight packages match `requirements.txt`; the full recorded versions are in
  [the machine-readable validation record](validation/local_macos_arm64_20261101.json).
- `NJOBS=4`, `SKIP_SENS=0`; OMP, OpenBLAS, MKL, Accelerate, NumExpr, and BLIS thread limits
  were set to one. The two `FIG78_*` variant variables were cleared before execution.
- Per-city work: 575.89 s. Aggregation, plotting, sensitivity comparison, and the strict
  check: 71.46 s. Combined timed stages: **647.35 s (10 min 47 s)**.
- All 100 per-city jobs finished. The first wrapper invocation then stopped before
  aggregation because its header was edited while Bash was reading it. Aggregation was
  resumed directly from the completed intermediates; this was a resumed run, not a single
  uninterrupted successful invocation.
- Produced: 100 state-selection records, 97 state-model tables, 100 main metric files,
  100 alternative-network metric files, 100 event-index tables, and 68 eligible-city
  tercile-matrix records. Every required main and sensitivity comparison output exists.

At the time of that run, scientific calculation scripts, input data, and supplied reference
files were unchanged from the ZIP; changes affected wrappers, the checker, tests, and
documentation. Subsequent public-distribution changes add external-input routing and
preflight checks, keep the public basemap at its bundled location, and add a limited demo.
Scientific formulas, parameter values, support rules, and supplied references remain unchanged.
The historical intermediate counts above describe what was generated, not what is now public.

## Numerical comparison

The checker uses relative tolerance `1e-6` and absolute tolerance `1e-9`. Differences in
`cities_summary.csv` are confined to the negative-binomial diversity ratio `Q` and its
confidence limits:

| Output | Q rows outside tolerance | Max absolute Q difference | Max absolute CI endpoint difference |
|---|---:|---:|---:|
| Main network | 60 | 0.0009688662 | 0.0014338708 |
| Alternative network | 62 | 0.0044201316 | 0.0056322571 |

The corresponding median-Q summaries also differ. All reported median-Q summaries agree
when rounded to three decimal places. The main 100/90-city median differs at four decimal
places (new 1.0514, reference 1.0513); the main 80-city and all alternative-network medians
agree at four decimal places.

For the 62 main-network and 64 alternative-network cities with Q estimates, **no city changes
the direction Q > 1 or the classification of its CI as above, below, or including 1**. Main CI
counts remain 15 above, 2 below, and 45 including 1; alternative-network counts remain 14,
2, and 48. All city event counts, network-class counts, eligibility flags, selected K,
fallback flags, and supported-row counts match. The delivered per-K summary counts in
`FIG7B_FACTS.md`/`fig7b_facts.json` match, as does `COMPARISON.md` for Supplementary Table 8.

Event-level index CSV/JSON files and their explanatory `EVENT_IASYM.md` pass the check.
`ALPHA_IASYM_FIGURE_FACTS.md` differs only in a line containing unrounded JSON values at
approximately `1e-16`; the corresponding structured JSON passes the numerical tolerance.
The cause of the negative-binomial fitting differences has not been isolated. They are
retained as numerical discrepancies, not converted into a passing check.

## Figure comparison

| PNG | New size | Reference size | Strict result |
|---|---|---|---|
| fig7 (manuscript Fig. 6) | 4322 × 4263 | 4322 × 4263 | 121,461 differing pixels (0.6592%); maximum channel difference 255/255 |
| fig8 (manuscript Fig. 7) | 4402 × 2156 | 4400 × 2159 | Different dimensions; no direct pixel count reported |

The supplied PDF uses Nimbus Sans; the unchanged font fallback selects Arial on this
machine (FreeType 2.6.1). Fonts, images, and references were not changed to obtain a pass.
An independent review sampled the centers of all 744 heatmap cells in the two Fig. 8
grids, using each PNG's heatmap boundaries; all category colors matched the reference.
This supports unchanged plotted classifications, not pixel identity.
The checker does not compare PDF/SVG bytes or certify visual equivalence.

## Checker verification and evidence

Fifteen regression tests pass. These cover missing output files, missing/empty reference
directories, absent required baseline files, inherited variant variables, explicit sensitivity
exclusion, and a numerical-only mode that still rejects numerical discrepancies. Missing
sensitivity files no longer silently pass the full check. Shell syntax checks also pass.

- [Strict check and aggregation timing](validation/strict_check.txt): exit 1, 16 difference entries.
- [Numerical-only check](validation/numerical_check.txt): exit 1, 14 difference entries.
- [Checker tests](validation/checker_tests.txt).
- [Versions, counts, numeric and pixel differences](validation/local_macos_arm64_20261101.json).

## Public example and external-input verification

The public version retains two cities with ten complete events each: 120 frames in six
Parquet files (33,800 bytes). The demo prints schemas, six descriptors, and frame-ordered
state inputs; it does not fit states or estimate the paper's endpoints. Full-analysis input
tables, generated state tables, and full event-index tables were removed from the public tree
after verification of a separate local backup. Aggregated reference outputs were retained.

All 21 current regression tests pass, including the previous 15 checker/wrapper tests and
six checks covering the external input root, complete example events, the demo's limited
claim, and refusal to schedule a full analysis from a subset. The full-data preflight accepts
the 301 hash-matched privately held inputs; the default public checkout exits 2 before
scheduling because its 300 city input tables are intentionally absent.
See [the public-distribution test log](validation/public_examples_tests.txt).

The analysis starts from derived event descriptors and measured local networks. Event
reconstruction from the original traffic observations and construction of these local-network
tables are outside the reproduced portion of the workflow.

## Update plan: 14 November 2026

Align the active workflow with the 13 November manuscript: Fig. 6 and Supplementary
Note 8 / Table 6. Preserve external complete-input routing and small public examples.
Import the new four-panel artwork and event-index implementation, retain frozen source
references with explicit provenance, and keep withdrawn regression / K comparison outputs
behind explicit optional diagnostic switches. Strict validation must still reject absent
main, reference and sensitivity outputs. Run checker/input regression tests and examples;
a separate fresh full-data run will establish numerical validation independently.

Baseline before changes: all 21 existing module tests passed on 14 November 2026.
