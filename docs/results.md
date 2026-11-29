# Results — Phase A smoke run

This file is filled by `make full` at the end of the campaign. The numbers
below are the **scaled smoke run** committed under `artifacts/smoke/`; they are
not the preregistered campaign and must not be quoted as final.

Machine: 12 logical cores, Python 3.12, numpy 2.5.5, one core for CFR. Smoke:
5 blocks x 10 deals x 2 seats = 100 games per cell, 12-play reduced cap, 250
CFR+ iterations, two checkpoints. Wall clock 110.0 s with 2 workers (the
three-minute smoke limit is met; the 1-core extrapolation is about 220 s and is
a recorded deviation).

## Reduced CFR+ arm (secondary, exploratory)

| quantity | value |
|---|---|
| information sets (12-play smoke) | 113,993 |
| nodes (12-play smoke) | 441,369 |
| CFR+ iterations achieved | 250 / 250 |
| value seat 0 / seat 1 | +0.9617 / -0.9617 |
| lambda_abs pooled | 0.6528 |
| lambda_realised_abs | 0.7428 |
| tau_abs (projected challenge frequency) | 0.5547 |
| G (feasible-deviation gain) | 4.98 mb/game |
| reported scalar G/2 | 2.49 mb/game, "exploitable by at least" |
| cap mass | 3.6% |
| play length mean / median / p90 / p99 / max | 5.03 / 5 / 9 / 12 / 12 |

The reported scalar is a lower bound, not a certificate. The 12-play smoke
counts differ from the frozen 16-play 673,857 / 177,060 checksums by design.

## Full-game grid (scaled smoke)

- 286 unique grid cells plus 5 H4 cells; 291 rows in `surface.csv`.
- Mean cap mass over cells: **0.984**. This is the critical finding of the
  smoke run: under the literal stated-pool challenge formula, threshold
  opponents call almost always, so O2-O6 cells stall at the 200-play cap and
  their EV is 0. Only O1 (never calls) produces non-degenerate rows.
- H1: pooled statistic 33.3 mb, 95% CI [0.0, 61.1]; **not supported** because
  the field lambda* is at a grid corner.
- H2: 0 of 6 interior; not supported.
- H3: rho 1.0, exact p 1.0; exploratory, no direction.
- H4: point gap 136.7 mb, 95% CI [80.0, 166.7]; dropped under R3.6 (>20 mb).
- H5: 2.8 mb, 95% CI [-8.3, 11.1]; not supported (null).
- Robustness: RB1 agree, RB2 disagree, RB3 agree, RB4 agree.

The H4 gap and the H1 corner are consequences of the same degeneracy: the
abstraction's projected profile and the full-game field are not comparable when
the field's threshold opponents cannot terminate games. See the Phase A report
for the blocker and `IMPROVEMENTS.md` item 1.

## Timings (smoke, 2 workers)

| phase | seconds |
|---|---|
| reduced build | 4.3 |
| CFR+ | 21.4 |
| best responses | 6.3 |
| main grid | 38.9 |
| O7 table | 23.9 |
| robustness | 7.1 |
| pilot | 0.6 |
| figures | 1.3 |
| report | 0.003 |
| total wall | 104.7 |

## What is not measured here

The preregistered 20,000-game cells, the 16-play reduced game, 2,500 CFR+
iterations and the full RB2 sample belong to `make full`. No final headline is
claimed from the smoke.
