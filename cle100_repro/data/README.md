# Full-analysis input requirements

The complete derived data are not bundled with the public code. This directory contains
100-city metadata, a public-domain Natural Earth basemap, and a SHA-256 manifest of the
required original inputs. It contains no complete event or frame tables.

To run the full downstream analysis, supply a directory with this layout and set
`CLE100_DATA_ROOT` to its absolute path:

```text
cle100-data/
  cities100.csv
  frames/<city>.parquet          # 100 city files
  substrate/<city>.parquet       # 100 city files
  substrate_skel/<city>.parquet  # 100 city files
```

The frozen data comprise 100,737 retained events and 2,192,454 active frames. Their schema
and definitions are documented in the [module README](../README.md). These are derived
descriptors and measured local networks; upstream observations and event reconstruction
are not included in this module.

`full_input_manifest.json` records SHA-256 hashes for the 301 required files. The entry
scripts check the supplied files against those hashes before running the scientific analysis.
The two-city examples are deliberately insufficient and cannot pass this full-data check.
The scientific parameters, seeds, and support thresholds remain those in `config.py`.

State tables are generated under the module's `work/states/`; frozen external inputs are not modified. Aggregated results and
event-index intermediates are generated under the module's `out/` and `out_skel/` directories.
Full input, state, and event-index tables are local analysis material, not public-release data.
The basemap is always read from this bundled `data/` directory, independent of the external
input location.
