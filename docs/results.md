# Results — Phase A smoke run and gate pilot

This file is filled by `make full` at the end of the campaign. The numbers below
are the **scaled smoke run** committed under `artifacts/smoke/` and the
**authoritative gate pilot** under `artifacts/gate.json`; they are not the
preregistered campaign and must not be quoted as final.

Machine: 12 logical cores, Python 3.12, numpy 2.5.5. Smoke: 10 blocks x 10 deals
x 2 seats = 200 games per cell, 12-play reduced cap, 250 CFR+ iterations, two
checkpoints. Wall clock **59.7 s** with 2 workers. The gate pilot is 121 cells x
10,000 games (1,210,000 games) and ran in 64 s with 2 workers.

## Degeneracy gate (authoritative, n = 10,000/cell)

| predicate | value | verdict |
|---|---|---|
| G1 no all-draw cell | 0 all-draw cells; decisive fraction 1.000; 0 interior c with < 3 significant lambda cells | pass |
| G2 >= 3 distinct orderings | 3 distinct signatures among the 9 interior c, deadband 10 mb | pass |
| G3 premium changes with c | 11 of 11 premium CIs exclude 0; range 1847.2 mb; sign flip false | pass |

The gate passes, so `make full` is not blocked by it. The G2 margin is one
signature: the three signatures differ only in the trailing deadbanded zeros
(the surface saturates at high c), not in a qualitative reversal. This is
recorded as a finding about the surface, not as a tuning opportunity.

## Pilot (sigma_d and interaction MDE)

`sigma_d = 0.9771` at 10,000 games/cell; the single-contrast MDE at n = 20,000
is 19.3 mb. The projected interaction MDE is **24.1 mb**, below the 30 mb
escalation threshold, so `n_recommended = 20,000`.

## Reduced CFR+ arm (secondary, exploratory)

| quantity | value |
|---|---|
| information sets (12-play smoke) | 113,993 |
| nodes (12-play smoke) | 441,369 |
| CFR+ iterations achieved | 250 / 250 |
| value seat 0 / seat 1 | +0.9617 / -0.9617 |
| lambda_abs pooled | 0.6528 |
| lambda_realised_abs | 0.7428 |
| c_abs (projected challenge frequency) | 0.5547 |
| G (feasible-deviation gain) | 4.98 mb/game |
| reported scalar G/2 | 2.49 mb/game, "exploitable by at least" |
| cap mass | 3.6% |
| play length mean / median / p90 / p99 / max | 5.03 / 5 / 9 / 12 / 12 |

The reported scalar is a lower bound, not a certificate. The 12-play smoke
counts differ from the frozen 16-play 673,857 / 177,060 checksums by design.

## Full-game grid (scaled smoke)

- 121 grid cells plus 1 H4 cell; 122 rows in `surface.csv`.
- Pooled cap mass **0.212**; 23 cells exceed 50% and are labelled
  `cap_dominated`. Cap mass rises with c (0.00 at c = 0.0 to 0.60 at c = 1.0);
  it is a property of the rule variant, reported per cell and never filtered.
- EV range: -1000.0 mb to +985.0 mb. The liar is best at low c and low lambda;
  the surface is monotone decreasing in lambda at every interior c at this n.
- H1: **I = 440.0 mb**, 95% CI [200.0, 679.3]; supported. The premium is
  negative at every c, but lying is much cheaper against a rare caller.
- H2: interior lambda* at 0 of 9 interior c; one + to - reversal at 1 c (noise
  at n = 200); **not supported**. The honest corner is the optimum everywhere.
- H3: all 9 interior c have a corner lambda* = 0; pooled D is therefore not
  defined and every interior c is dropped from the pooled mean. The per-c
  one-sided numbers are reported in `hypotheses.json`.
- H4: point gap 1790.0 mb, 95% CI [1690.0, 1870.0]; dropped under R3.6.
- Robustness: RB1 agree, RB2 disagree (penalty off / cap 30 flips the sign of
  I at this small n), RB3 agree, RB4 agree.

The monotone surface is the substantive Phase A finding: in this asymmetric
profile the liar never challenges and the challenger never elects to lie, so a
lie is pure downside and the optimal lie rate is the honest corner at every c.
That makes H2 and H3 null/degenerate by construction, which the spec accepts as
a result; it does not make the surface uninformative, because H1 is resolved and
the level of EV varies by more than 1800 mb across c.

## Timings (smoke, 2 workers)

| phase | seconds |
|---|---|
| reduced build | 4.1 |
| CFR+ | 19.3 |
| best responses | 6.4 |
| main grid | 16.6 |
| robustness | 5.5 |
| pilot | 5.5 |
| figures | 1.4 |
| report | 0.0 |
| total wall | 59.7 |

## What is not measured here

The preregistered 20,000-game cells, the 16-play reduced game, 2,500 CFR+
iterations and the full RB2 sample belong to `make full`. No final headline is
claimed from the smoke.
