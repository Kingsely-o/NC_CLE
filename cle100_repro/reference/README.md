# Frozen references for the current manuscript

Source: `cle100_repro_20261114.zip`, delivered 14 November 2026. The source archive SHA-256,
individual supplied reference hashes, retained column list and current reference hashes are
in `provenance_20261114.json`.

- `figs/fig6.*` and `out/fig6d_class_summary.csv` are copied without numerical modification
  from the supplied reference set.
- `out/cities_summary.csv` and `out_skel/cities_summary.csv` retain the source's descriptive
  columns and omit withdrawn regression endpoints. Coordinates, counts, meshedness summaries,
  support flags and K diagnostics retain their source values.
- `summary.json`, `summary_sets.json` and `COMPARISON.md` are descriptive reductions of those
  frozen source tables. Their scope is coverage, classified-event composition, state-model
  availability and optional representation/city-set diagnostics. They are reference
  transformations, not fresh execution of the scientific models.
- `diagnostics/` preserves the new archive's optional K comparison and older regression /
  event-binning references. They are excluded from default current-paper validation.

Strict fresh-output comparison uses the named current set only; extra historical outputs in
an output folder cannot expand the paper's claims or satisfy a missing current result.
The main distribution reference is 98,011 classified events in 97 cities. The old 76,894-row
scatter population has a different selection rule and is not its substitute.
