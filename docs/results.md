# Results — Phase A smoke run

This file is filled by `make full` at the end of the campaign. The numbers
below are the **scaled smoke run** committed under `artifacts/smoke/`; they are
not the preregistered campaign and must not be quoted as final.

Machine: 12 logical cores, Python 3.12, numpy 2.5.5, one core for CFR. Smoke:
5 blocks x 10 deals x 2 seats = 100 games per cell, 12-play reduced cap, 250
CFR+ iterations, two checkpoints. Wall clock 206.5 s with 2 workers on a loaded
machine (the earlier revision-5 run on an idle machine measured 92.5 s). The
revision-5 challenge-belief run writes its full artifact chain and then exits
nonzero because the preregistered gate fails (below). This is not a result and
does not authorise `make full`.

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
- Pooled cap mass: **0.942**; 284 of 286 grid cells exceed the 5% cell cap.
  The gate fails G1.
- Challenge rate by tau (pooled over O3-O6): 0.337, 0.399, 1.000, 1.000,
  1.000, 1.000. The jump at tau = 0.50 is the formula: when the challenger's
  unknown pool equals the opponent's hand (`N = u`, the opening state),
  `p_ge = 1`, so `P(false) = lambda_hat`; with `tau_0 = 0.50` every belief at
  or above 0.50 calls every possible claim. The gate fails G4 (only two levels
  in the 20-80% band and the tau = 0.20 rate is 0.337).
- G2 fails for O2: its EV is exactly 0 in every cell, because an always-call
  opponent forces pile growth to the cap.
- G3 passes (interior at 6/6, field lambda* 0.9), G5 passes (56 distinct
  posterior values, monotone), G6 passes.
- H1: -18.5 mb, 95% CI [-31.5, 0.0]; not supported.
- H2: 6 of 6 interior; **not supported** because both paired lower bounds do
  not exceed 0 under the degenerate cap mass.
- H3: rho 1.0, exact p 1.0; exploratory, no direction.
- H4: point gap 166.7 mb, dropped under R3.6 (>20 mb).
- H5: 0.0 mb, 95% CI [0.0, 0.0]; not supported.
- Robustness: RB1 agree, RB2 agree, RB3 disagree, RB4 agree.

The gate failure is evidence against the design, not a measured result. The
three named defect predicates still fire: G1 (cap mass), G2 (zero-EV O2), and
G4 (flat/jumping challenge response). See `artifacts/smoke/gate.json` and the
Phase A2 report for the thresholds and the failing cells.

## Timings (smoke, 2 workers)

| phase | seconds |
|---|---|
| reduced build | 8.6 |
| CFR+ | 27.9 |
| best responses | 11.7 |
| main grid | 101.5 |
| O7 table | 32.8 |
| robustness | 19.1 |
| pilot | 0.6 |
| figures | 2.9 |
| report | 0.015 |
| total wall | 206.5 |

## What is not measured here

The preregistered 20,000-game cells, the 16-play reduced game, 2,500 CFR+
iterations and the full RB2 sample belong to `make full`. No final headline is
claimed from the smoke.
