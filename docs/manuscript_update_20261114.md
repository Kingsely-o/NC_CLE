# Manuscript alignment: 14 November 2026

Target: the clean manuscript dated 13 November 2026, Main Figs.1–6,
Supplementary Figs.S1–S5 and Supplementary Note 8 / Table 6.

Implementation plan:

1. Integrate the supplied `cle100_repro_20261114.zip` analysis code and aggregate
   references while retaining external full-input validation and small examples.
2. Make four-panel Fig.6 the external-city default. Retire the old Fig.7 and
   separate optional diagnostics from current manuscript reproduction.
3. Remove event matching and P-value presentation from the current Singapore
   route, preserving bootstrap intervals, phase-label baselines and the
   first-passage calculation used by Fig.3b.
4. Preserve historical artwork and validation records with explicit dates.
5. Run targeted regression tests, both example demos, data-scope checks and a
   fresh 100-city calculation with the pinned requirements. Record numerical
   agreement separately from image agreement and historical Singapore gaps.

Data boundary: the supplied full Parquet inputs are local validation inputs;
the repository continues to distribute examples and aggregate references.
The manuscript's broader data-availability wording therefore needs a separate
author decision. No manuscript text is changed by this code update.
