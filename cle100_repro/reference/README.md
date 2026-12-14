# References for the 100-city check

These files are the outputs of a complete run of `run_all.sh` on 14 December 2026, with the
201 input files of `data/full_input_manifest.json` and the package versions in
`requirements.txt` (Python 3.10.14, macOS 15, Apple M1 Pro). `check_reproduction.py`
compares a fresh run with them.

| File | Manuscript item |
|---|---|
| `out/cities_summary.csv` | Fig. 6a–c, one row per city |
| `out/fig6d_class_summary.csv` | Fig. 6d class distributions |
| `out/summary.json` | Results counts and class shares, `results_text` city-level summaries, Supplementary Note 8 counts |
| `out/supplementary_table6.csv` | Supplementary Table 6 |
| `figs/fig6.{pdf,png,svg}` | Fig. 6 |

The numerical values are identical to those of the 14 November 2026 reference set, which was
produced by the earlier code from the same inputs. The PNG was rendered with Arial; another
installed font changes pixels without changing any number.
