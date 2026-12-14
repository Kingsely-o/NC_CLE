# Variant comparison

## City-level denominators and headline results

| variant | set | cities | min events | states | C–G elig | α elig | dominance effect: neg / CI<0 / pooled | diversity ratio: >1 / CI>1 / median | phase contrast: >0 / CI>0 |
|---|---|---|---|---|---|---|---|---|---|
| base | 100 | 100 | 7 | 97 | 62 | 68 | 41/68 / 9 / -0.11 [-0.33, 0.11] | 43/62 / 15 / 1.05 | 31/61 / 2 |
| base | 90 | 90 | 180 | 90 | 62 | 64 | 38/64 / 9 / -0.09 [-0.32, 0.13] | 43/62 / 15 / 1.05 | 31/61 / 2 |
| base | 80 | 80 | 302 | 80 | 61 | 54 | 34/54 / 8 / -0.11 [-0.33, 0.10] | 42/61 / 14 / 1.05 | 31/60 / 2 |
| skel | 100 | 100 | 7 | 97 | 64 | 52 | 27/52 / 5 / -0.01 [-0.29, 0.27] | 42/64 / 14 / 1.05 | 33/64 / 1 |
| skel | 90 | 90 | 180 | 90 | 64 | 48 | 24/48 / 5 / 0.03 [-0.25, 0.31] | 42/64 / 14 / 1.05 | 33/64 / 1 |
| skel | 80 | 80 | 302 | 80 | 63 | 39 | 19/39 / 5 / -0.02 [-0.32, 0.29] | 41/63 / 14 / 1.05 | 33/63 / 1 |

## Pooled class shares (all classified events in the set)

| variant | set | Corridor | Radial | Tributary | Mixed | Gridded | Organic |
|---|---|---|---|---|---|---|---|
| base | 100 | 15.9 | 1.2 | 15.7 | 11.6 | 37.7 | 17.9 |
| base | 90 | 16.1 | 1.2 | 15.8 | 11.6 | 37.5 | 17.9 |
| base | 80 | 16.4 | 1.2 | 16.1 | 11.7 | 36.9 | 17.7 |
| skel | 100 | 39.7 | 3.2 | 11.8 | 11.6 | 22.4 | 11.3 |
| skel | 90 | 40.0 | 3.2 | 11.8 | 11.6 | 22.1 | 11.3 |
| skel | 80 | 40.9 | 3.2 | 11.8 | 11.4 | 21.6 | 11.2 |

## Per-city α and class agreement, base vs skel (100 cities)

- fine (≤4 m): n=34; α-eligible 29 → 29; median-zero cities 0 → 0; mean α-defined share 0.98 → 0.98; mean zero share 0.02 → 0.00; C–G eligible 0 → 4; cities with Corridor = 0: 30 → 17
- coarse (>4 m): n=66; α-eligible 39 → 23; median-zero cities 26 → 2; mean α-defined share 0.70 → 0.13; mean zero share 0.40 → 0.35; C–G eligible 62 → 60; cities with Corridor = 0: 0 → 0
- all: n=100; α-eligible 68 → 52; median-zero cities 26 → 2; mean α-defined share 0.80 → 0.42; mean zero share 0.27 → 0.23; C–G eligible 62 → 64; cities with Corridor = 0: 30 → 17

- event-level class agreement (same template): median 0.48 (fine 0.66, coarse 0.41)
- event-level α Spearman-like Pearson corr where both defined: median 0.55 (fine 0.76, coarse 0.46)
