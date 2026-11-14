# Current external-city figure

The 13 November manuscript has one external-city figure: **Main Fig.6**,
with coverage, meshedness / selected K, network-class composition and six
event-level index distributions. Its maintained source is
[`../cle100_repro/fig6.py`](../cle100_repro/fig6.py).

Run the full analysis first, supplying matching inputs outside the repository:

```bash
CLE100_DATA_ROOT=/path/to/cle100-data NJOBS=4 bash cle100_repro/run_all.sh
```

After that run, the compatibility command
`python paper_external_figures/render_current_artwork.py --figure 6` redraws
the same figure, using `CLE100_DATA_ROOT`. It requires full inputs and
generated outputs. The default and `--figure all` both select Fig.6. There is
no current Main Fig.7.

Reference artwork is supplied in `cle100_repro/reference/figs/fig6.*` and
aggregate distribution statistics in
`cle100_repro/reference/out/fig6d_class_summary.csv`. These came from the
14 November ZIP. They contain 98,011 classified events from 97 cities; the
old 76,894-event plotting table is a different historical filter.

The ZIP reference and manuscript PNG have the same dimensions but differ in
pixels. They are separate artwork references; numerical reproduction and
pixel identity are reported separately in [validation](../REPRODUCTION.md).

The previous layouts, inputs and provenance remain under
[`legacy_20261101/`](legacy_20261101/). Its `CURRENT_ARTWORK_*` names and
Fig.7 refer to the November 1 version only. It is excluded from the current
default workflow, and its complete plotting-event input remains external.
