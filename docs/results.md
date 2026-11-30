# Results - full campaign

Mode `full`, one campaign, one machine. All numbers below are read from
`artifacts/summaries/*` and are produced by the commands named in each section; the
traceability table at the end maps every headline value to its file and key.

## Run identity

| field | value | source |
|---|---|---|
| mode | `full` | `manifest.json` |
| started (UTC) | 2026-11-30T13:51:11Z | `manifest.json` |
| master seed | 20261129 | `manifest.json` |
| config digest | `f44af7638f1fb5c69d954c156aee364ccd97976a3319e004e49e144a8c7f4bf8` | `manifest.json` |
| code commit | `4dc317b` | `manifest.json` |
| preregistration commit | `4dc317b` (committed before the campaign) | `manifest.json` |
| Python / numpy | 3.12.14 / 2.5.5 | `manifest.json` |
| platform | Linux 12 logical cores | `manifest.json` |
| cells | 122 (121 grid + 1 H4) | `manifest.json` |
| games in the measured grid | 2,440,000 (2,420,000 grid + 20,000 H4) | `manifest.json` |
| all counted simulator games | 4,637,000 (sum of `timings.game_counts`) | `timings.json` |
| wall clock | 470.07 s (budget 900 s) | `manifest.json` |
| degeneracy gate | passed | `manifest.json`, `gate_pilot.json` |

The manifest fields `max_plays = 16` and `full_max_plays = 200` distinguish the
**reduced-game** cap used by the CFR arm from the full game's R11 cap. The full-game cap
also sits in the config digest as `full.max_plays = 200`; the digest is the authority for
the rule configuration.

Seeds flow from `numpy.random.SeedSequence`: deals use `[master_seed, 7101, block]`,
simulation decisions use `[master_seed, 5501, cell_id, block]`. RB1 uses
`master_seed = 771113`; the engine-validation sampler uses seed 777; bootstrap resamples
use seed `600 + cell_id`. No global RNG state is read.

Determinism: `surface.csv` and `cost_curve.csv` reproduce byte-identically from the seed
tree. `convergence.csv` carries a wall-clock `seconds` column and is **not deterministic**;
its gains, values and iteration counts reproduce, its timings do not.

## Commands

| command | what it runs | writes |
|---|---|---|
| `make full` | `python scripts/reproduce.py --full --workers 12 --out artifacts` | the whole campaign |
| `make gate` | `python scripts/gate.py --workers 2 --out artifacts` | the 10,000-game/cell gate pilot alone |
| `make smoke` | `python scripts/reproduce.py --smoke --workers 2 --out artifacts/smoke` | the scaled end-to-end run |
| `make test` | `python -m pytest -q` | test log |
| `make verify` | `python scripts/verify.py` | recomputed headline on stdout |
| `make report` | `python scripts/report_only.py` | figures, report, explorer from summaries |

## Measured stage timings

`make full`, 12 workers, this machine. Times are stage wall clocks from
`artifacts/summaries/timings.json`; the total is `manifest.json.wall_seconds`.

| stage | seconds | games | output |
|---|---|---|---|
| pilot (6 cells x 10,000) | 5.44 | 60,000 | `pilot.json` |
| reduced-game build | 6.24 | - | `reduced_profile.json` |
| CFR+ 2,500 iterations | 311.81 | 12 enumerated deals | `convergence.csv`, `reduced_strategy.csv` |
| best responses (6 checkpoints x 2 players) | 14.26 | - | `convergence.csv` |
| gate pilot (121 cells x 10,000) | 19.46 | 1,210,000 | `gate_pilot.json`, `gate.json` |
| main grid (121 cells x 20,000) + H4 cell | 94.14 | 2,420,000 + 20,000 | `surface.csv` |
| robustness RB1/RB2/RB3/RB4 | 11.58 | 80,000 + 605,000 + 0 + 242,000 | `hypotheses.json` |
| figures (8) | 1.57 | - | `artifacts/figures/*.png` |
| report + explorer | 0.00 | - | `reports/*` |
| **total wall** | **470.07** | **4,637,000 counted** | all artifacts |

The counted total omits 20,000 reduced-profile projection games and 15,000
engine-validation games (3 profiles x 5,000), which are not in `timings.game_counts`. The
CFR stage is 311.81 s for 2,500 iterations, 124.7 ms/iteration, inside the 330 s timeout;
the spec's estimate was 119-157 ms/iteration.

Smoke: `make smoke`, 2 workers, 63.42 s total (`artifacts/smoke/manifest.json`), 24,400
grid games, 200 games/cell, 12-play reduced cap, 250 CFR+ iterations. The `make test`
suite runs in about 20 s on this machine. The committed smoke artifacts are the archival
Phase-A run recorded in their manifest (`git_commit = 7565d29`, `prereg_commit = 09a1749`),
not a rerun under the current preregistration. A fresh smoke run reproduces
`surface.csv`, `cost_curve.csv`, `hypotheses.json` and `h1_blocks.csv` exactly;
`convergence.csv` differs in its wall-clock `seconds` column and is excluded from the
determinism claim.

## Experiment 1 - pilot (`sigma_d`, MDE, escalation check)

- Command: part of `make full`; writes `artifacts/summaries/pilot.json`.
- Cells: `lambda/c` = 0.0/0.1, 1.0/0.1, 0.0/0.9, 1.0/0.9, 0.4/0.5, 0.5/0.5.
- Seeds: master 20261129; 10 blocks x 500 deals x 2 seats = 10,000 games per cell, 60,000
  games total. Wall: 5.44 s.
- Results: `sigma_d = 0.9771`; single-contrast SE 6.909 mb; single-contrast MDE (80% power)
  19.345 mb; interaction SE 12.166 mb; projected interaction MDE **24.087 mb** at
  n = 20,000; `n_recommended = 20,000`; escalation to 40,000 **not** triggered.
- Achieved interaction precision (from `h1_blocks.csv`): the 50 evaluation blocks give
  `SE(I) = 11.13 mb` and an 80%-power MDE of **31.2 mb**. The preregistered projection
  scaled the pilot SE by `sqrt(10,000/20,000)` as if block size were fixed, but the pilot
  used 10 blocks x 500 deals and the campaign used 50 blocks x 100 deals, so 24.087 mb was
  optimistic. Escalation was evaluated against the projection as written and did not fire;
  the achieved MDE is above the 30 mb threshold.
- Note: `sigma_d` exceeds the spec's working value 0.75 but is below the 1.0 escalation
  threshold, so the preregistered rule keeps n = 20,000.

## Experiment 2 - degeneracy gate (authoritative)

- Command: `make gate`, and the same pilot inside `make full` before the grid; writes
  `artifacts/gate.json` and `artifacts/summaries/gate_pilot.json`.
- n: 121 cells x 10,000 games = 1,210,000; 10 blocks of 500 deals per cell; wall 19.46 s
  inside the full run (12 workers), 2 workers for `make gate`.
- Verdict: **passed**, no failures.
  - G1: 0 all-draw cells; decisive-game fraction 1.000; no interior `c` with fewer than 3
    significant `lambda` cells.
  - G2: 3 distinct EV-ordering signatures among the 9 interior `c` levels at a +/-10 mb
    deadband. The margin is exactly one signature: the later levels differ only in
    trailing deadbanded zeros as the surface saturates at high `c`, not in a qualitative
    reversal. This is disclosed, not tuned.
  - G3: the endpoint premium `EV(1.0,c) - EV(0.0,c)` has a 95% CI excluding 0 at 11 of 11
    `c` levels; range 1847.2 mb; no sign flip. A gate pass is a screen, not evidence for
    H1.

## Experiment 3 - main response surface (primary)

- Command: `make full`; writes `artifacts/summaries/surface.csv`,
  `cost_curve.csv`, `br.csv`, `hypotheses.json`.
- Design: 121 unique cells (11 `lambda_param` x 11 `c`), 100 blocks x 100 deals x 2 seat
  assignments = 20,000 games per cell on shared deals; 2,420,000 games; wall 94.14 s.
- Split: blocks 0-49 train, 50-99 evaluate. `lambda*(c)` is the training-block argmax;
  H1-H4 use the evaluation blocks with the training argmax fixed.
- Realised call frequency: `max |c_realised - c| = 0.00145` over the 121 cells, inside the
  preregistered 2 pp check. The challenger follows its parameter.
- EV range: -1000.0 to 975.0 mb/game. Exactly 2 grid cells have a 95% CI covering zero:
  `(lambda = 0.0, c = 0.0)` with EV 1.7 mb [-12.8, 15.9], and
  `(lambda = 0.5, c = 1.0)` with EV -0.2 mb [-0.9, 0.4]. All other cells' intervals exclude
  zero.
- Shape: at every `c` the EV is non-increasing in `lambda_param`, with the honest corner
  `lambda = 0` at the maximum. The premium over honesty is negative at all 110 cells with
  `lambda > 0`, and every 95% interval excludes zero.

### Headline: H1 interaction

`I = [EV(1.0,0.1) - EV(0.0,0.1)] - [EV(1.0,0.9) - EV(0.0,0.9)]`, mb/game.

| quantity | value | source |
|---|---|---|
| EV(0.0,0.1) | 546.8 | `hypotheses.json` H1.cells |
| EV(1.0,0.1) | -763.0 | `hypotheses.json` H1.cells |
| EV(0.0,0.9) | 861.2 | `hypotheses.json` H1.cells |
| EV(1.0,0.9) | -1000.0 | `hypotheses.json` H1.cells |
| **`I`** | **551.4** | `hypotheses.json` H1.statistic |
| 95% CI | 530.2 to 573.1 | `hypotheses.json` H1.ci_lo/ci_hi |
| n | 50 evaluation blocks = 10,000 games/cell | `hypotheses.json` H1.n |
| decision | supported (CI excludes 0) | `hypotheses.json` H1.decision |

All four H1 cells are re-read on each of 10,000 paired block-bootstrap resamples, so the
contrast stays paired within a deal; the per-block vectors are committed in `h1_blocks.csv`.
The pilot projected an interaction MDE of 24.087 mb, but the achieved H1 SE is 11.13 mb
and the achieved 80%-power MDE is 31.2 mb (the pilot's 500-deal blocks do not scale to the
campaign's 100-deal blocks by `sqrt(n)` alone). `I` is far above both. The direction is the
preregistered one: the value of maximal lying relative to honesty is higher when the
challenger calls rarely. That does not mean lying pays: both premiums are strongly negative
(-1309.8 mb at `c = 0.1` and -1861.2 mb at `c = 0.9` on the evaluation blocks).

The premium `P_lambda(c) = EV(lambda,c) - EV(0,c)` is in `hypotheses.json.H1.p_lambda`
for all 11 x 11 points with 95% intervals. Its magnitude is not monotone in `c`: at
`lambda = 1` it is -148.8 mb at `c = 0`, -1973.4 mb at `c = 0.5` and -1558.2 mb at `c = 1`.
The price of lying peaks at intermediate call rates.

### H2 - non-monotonicity (null)

| `c` | `lambda*(c)` training | interior? | sign changes | + to - reversals |
|---|---|---|---|---|
| 0.1 | 0.0 | no | 0 | 0 |
| 0.2 | 0.0 | no | 0 | 0 |
| 0.3 | 0.0 | no | 0 | 0 |
| 0.4 | 0.0 | no | 0 | 0 |
| 0.5 | 0.0 | no | 0 | 0 |
| 0.6 | 0.0 | no | 0 | 0 |
| 0.7 | 0.0 | no | 0 | 0 |
| 0.8 | 0.0 | no | 0 | 0 |
| 0.9 | 0.0 | no | 0 | 0 |

Interior count 0 of 9; reversal count 0 of 9; decision **not supported**. The corner cells
are named explicitly: `(lambda*, c) = (0.0, c)` for `c` in {0.0, 0.1, ..., 1.0}; all 11
`c` levels are corner optima. The adjacent differences are negative along `lambda` at
every `c`, developing trailing deadbanded zeros at high `c` as the surface saturates; there
is no sign reversal anywhere. H2 is reported as a null finding, not a design failure.

### H3 - asymmetry (corner-degenerate)

| `c` | `lambda*(c)` | `delta` | `D(c)` mb (0.2 rescaled) | one-step `C(0.1)` mb | 95% CI for `D` | one-sided |
|---|---|---|---|---|---|---|
| 0.0 | 0.0 | 0.0 | 102.0 | 51.0 | 56.4 to 150.0 | yes |
| 0.1 | 0.0 | 0.0 | 339.2 | 169.6 | 292.0 to 389.2 | yes |
| 0.2 | 0.0 | 0.0 | 364.2 | 182.1 | 321.2 to 405.8 | yes |
| 0.3 | 0.0 | 0.0 | 277.6 | 138.8 | 246.8 to 310.8 | yes |
| 0.4 | 0.0 | 0.0 | 169.6 | 84.8 | 153.2 to 184.4 | yes |
| 0.5 | 0.0 | 0.0 | 179.4 | 89.7 | 166.4 to 192.0 | yes |
| 0.6 | 0.0 | 0.0 | 208.4 | 104.2 | 195.4 to 222.0 | yes |
| 0.7 | 0.0 | 0.0 | 250.6 | 125.3 | 235.4 to 265.4 | yes |
| 0.8 | 0.0 | 0.0 | 339.0 | 169.5 | 316.2 to 361.4 | yes |
| 0.9 | 0.0 | 0.0 | 428.0 | 214.0 | 400.8 to 453.2 | yes |
| 1.0 | 0.0 | 0.0 | 467.0 | 233.5 | 445.6 to 487.6 | yes |

Every `c` is a corner, so `delta = 0` and the two-sided `D(c)` is undefined; all 9 interior
`c` levels are dropped from the pooled mean (`dropped_corners = 9`). The committed
`pooled_D_mb = 0.0` with CI [0.0, 0.0] is a **sentinel for "not estimated"**, not a
measured symmetry. Under the preregistered corner convention the table reports the corner
statistic `D = 2000 * C(0.1)`, rescaled to the 0.2 lie-rate reference change. The actual
one-step loss from `lambda = 0.0` to `0.1` is `C(0.1) = D/2`: 169.6 mb at `c = 0.1`
(95% CI 146.6 to 194.6) and 214.0 mb at `c = 0.9` (200.6 to 227.1). The rescaled `D` varies
from 102.0 mb at `c = 0` to 467.0 mb at `c = 1.0`, with one-step losses from 51.0 to 233.5
mb. `D` is not a one-step cost. The over/under asymmetry that H3 was written to test is
**not identified** by this design; no sentence here claims that over-lying costs more than
under-lying.

### H4 - abstraction point (descriptive, dropped)

| quantity | value |
|---|---|
| `lambda_abs` (pooled CFR average) | 0.6623 |
| `c_abs` (projected call frequency) | 0.5778 |
| `c_g` (nearest grid `c`) | 0.6 |
| `|c_g - c_abs|` | 0.0222 |
| EV at `(lambda*(c_g), c_g)` | 966.8 mb |
| EV at `(lambda_abs, c_g)` (measured cell) | -850.7 mb |
| point gap | 1817.5 mb, 95% CI 1810.4 to 1824.7 |
| decision | dropped under R3.6 (gap > 20 mb) |

The reduced profile's lie rate is far from the full-game policy optimum at the profile's
own call frequency. The moment projection fails as a predictor, as the spec anticipated;
the full-game surface stands on its own. No support is declared from this interval, and
the H4 cell row in `surface.csv` (`lambda_source = "abs"`) is descriptive only.

## Experiment 4 - robustness battery

All four checks are preregistered; the agree rule is in `docs/preregistration.md`.

| check | manipulation | n | result | verdict |
|---|---|---|---|---|
| RB1 independent seed split | H1 cells rerun with `master_seed = 771113` | 4 cells x 20,000 = 80,000 | `I` = 558.55 vs 551.4; two original CI half-widths = 42.86 | **agree** |
| RB2 alternative rule variant | penalty off, cap 30, all 121 cells | 121 x 5,000 = 605,000 | `I` = -796.4; pooled one-sided `D` = 271.8 | **disagree** (sign of `I` flips) |
| RB3 alternative metric | median-of-blocks EV and win rate at `c = 0.5` | 0 new games | `I_median` = 540.0; `lambda*` at 0.5 = 0.0 under mean, median and win rate | **agree** |
| RB4 alternative behavioural assumption | uniform claim size over k in {1,2,3,4} | 121 x 2,000 = 242,000 | `I` = 943.5; `lambda*` at 0.5 = 0.0 | **agree** |

RB2 is the substantive failure. Without the penalty card, the interaction changes sign:
maximal lying is relatively less bad against a frequent caller, the opposite of the frozen
variant. The headline is therefore a statement about the frozen R7 penalty-card variant,
not about Pagat Cheat without it. RB4 agrees on the preregistered rule (sign and argmax
within one grid step) while the magnitude of `I` grows from 551.4 to 943.5 mb; the
direction is unchanged, the size is not.

RB1's check is directional, not a 95% agreement test; under a null it can disagree by
construction. The committed values are in `hypotheses.json.robustness`.

## Experiment 5 - CFR+ arm (exploratory, secondary)

- Command: part of `make full`; writes `reduced_profile.json`, `convergence.csv`,
  `reduced_strategy.csv`, `decisive.csv`. Wall: 311.81 s for the solver plus 14.26 s for
  the six best-response replays.
- Object: 3 ranks x 3 suits, seat 0 = 4 cards / seat 1 = 5, 16-play cap; 673,857 nodes and
  177,060 information sets. Chance is enumerated (12 deals), so there is no solver
  sampling variance.
- 2,500 / 2,500 iterations achieved; `avg_start = 100`; reported strategy is the average.

| strategy | checkpoint | `G` (mb) | `G/2` (mb) | value seat 0 |
|---|---|---|---|---|
| avg | 625 | 11.118 | 5.559 | 0.9638 |
| current | 625 | 17.938 | 8.969 | 0.9619 |
| avg | 1250 | 6.175 | 3.087 | 0.9624 |
| current | 1250 | 24.926 | 12.463 | 0.9637 |
| avg | 2500 | 1.948 | 0.974 | 0.9619 |
| current | 2500 | 13.821 | 6.910 | 0.9626 |

The reported scalar is `G/2 = 0.974 mb/game`, printed as **exploitable by at least 0.97
mb/game**. The preregistered stopping rule is met: `G_avg(2500) = 1.948 <= 10` and
`1.948 <= 0.75 * 6.175 = 4.631`. The rule is an operating threshold, not a convergence
claim. `G` is the replayed gain of a constructed feasible deviation, so it is a lower
bound on true exploitability in the abstraction; it is not a certificate, not an
equilibrium, and it says nothing about the 52-card game. The seat asymmetry is the
documented one: seat 0 (4 cards) +0.9619, seat 1 -0.9619.

Profile descriptors: `lambda_abs` seat 0 0.6164, seat 1 0.7042, pooled 0.6623;
`lambda_realised_abs` 0.7479; `c_abs` 0.5778. Decisive information sets: 406 of 1,017
reached at threshold 1e-3 (0.399) and 422 of 1,017 at 1e-5 (0.415). The profile's sampled
cap mass is 0.0293 at the 16-play cap; play length mean 5.52, median 5, p90 11, p99 16.

## Experiment 6 - in-class best responses

- Read off the measured grid with no extra games; writes `br.csv`.
- Liar's best response to a named `c`: `max_lambda EV(lambda,c)`.
- Challenger's best response to a named `lambda`: `min_c EV(lambda,c)`.
- These are best responses **within the 121-policy class P**, hence lower bounds on true
  exploitability. The selected cell's own interval is reported; no interval is claimed for
  the argmax, which is selection-biased upward in magnitude.

Examples: at `c = 0` the liar's best `lambda` is 0.0 with EV 1.7 mb; at `c = 0.5` it is
0.0 with EV 975.0 mb; at `c = 1` it is 0.0 with EV 563.2 mb. Against `lambda = 0` the
challenger holds the liar to 1.7 mb by never calling; against `lambda = 0.5` it holds the
liar to -493.1 mb at `c = 0.3`; against `lambda = 1` it holds the liar to -1000.0 mb at
`c = 0.7`.

## Experiment 7 - engine validation and diagnostics

- `validation.csv`: exact tree values versus 5,000 sampled games per profile on the
  reduced game. Uniform 349.87 exact vs 367.2 sampled (SE 11.76); CFR average 961.92 vs
  961.2 (SE 3.06); CFR current 962.61 vs 963.0 (SE 3.10). The full-game engine and the
  reduced solver agree on the shared fixture.
- `decisive.csv`: as in Experiment 5.
- `play_length.csv`: the CFR average-profile histogram sums to 20,000. The `full_grid`
  histogram in this file is **incomplete**: it bins only lengths 0-16, so games beyond the
  reduced cap are dropped and it contains 3 games in total. No figure uses it: f8 plots the
  authoritative per-cell statistics from `surface.csv` instead. No headline number uses the
  grid histogram. The defect and its deferred pipeline fix are recorded in `IMPROVEMENTS.md`.

## Play length and cap mass

Per-cell values are in `surface.csv`. The table below is the unweighted mean of the 11
`lambda_param` rows at each `c` (the only derived aggregate in this file; a documented
one-liner over the committed CSV).

| `c` | mean play length (plays) | mean cap mass |
|---|---|---|
| 0.0 | 26.9 | 0.000 |
| 0.1 | 32.3 | 0.000 |
| 0.2 | 43.2 | 0.002 |
| 0.3 | 59.7 | 0.024 |
| 0.4 | 78.3 | 0.090 |
| 0.5 | 95.2 | 0.176 |
| 0.6 | 108.7 | 0.253 |
| 0.7 | 120.5 | 0.324 |
| 0.8 | 131.6 | 0.392 |
| 0.9 | 143.4 | 0.470 |
| 1.0 | 160.0 | 0.602 |

The pooled mean over all 121 cells is 90.9 plays and 0.212 cap mass. The `c`-level means are
unweighted across `lambda`; the per-cell values they average are the committed ones.

Cap mass rises with `c`; 23 cells are labelled `cap_dominated` (mass > 0.5), distributed as
1 at `c = 0.5`, 3 at 0.6, 3 at 0.7, 4 at 0.8, 5 at 0.9 and 7 at 1.0. The maximum is 0.9981
at `(lambda = 0.5, c = 1.0)`, where EV is -0.2 mb [-0.9, 0.4] and mean play length is
199.9. That cell is a near-all-draw cell of the capped rule variant; it stays in the
surface and is reported as such. No cap-mass threshold gates the campaign.

## Deviations from the spec and their effect on the claim

1. **H4 dropped.** The spec's R3.6 drop rule (gap > 20 mb) fired at 1817.5 mb. Effect: the
   abstraction is reported as a reference and a lower bound only; the full-game section is
   descriptive where H4 would have been. This narrows no confirmed claim, because H4 was
   descriptive by design.
2. **H3 is corner-degenerate rather than supported or null.** All 11 `c` levels have
   `lambda* = 0`, so the two-sided estimand is undefined and the pooled `0.0` is a
   sentinel. Effect: the asymmetry claim is withdrawn; only the one-sided over-lying cost
   is reported. This is the preregistered corner convention working as written.
3. **RB2 disagrees.** The preregistered penalty-off variant flips the sign of `I`.
   Effect: the interaction is a property of the frozen penalty-card variant, and the
   article says so in the results and threats sections.
4. **`manifest.max_plays = 16` is the reduced-game cap.** The full-game 200-play cap is
   explicit in `manifest.full_max_plays` and in the config digest. Effect: reporting-only;
   no number changes. The results file states both caps explicitly.
5. **`play_length.csv` grid histogram is incomplete** (0-16 bins, 3 games). Effect: f8 no
   longer uses it and plots the `surface.csv` per-cell statistics instead; no EV, interaction,
   H2, H3, H4 or CFR number uses this histogram. **Figure fixed in the docs pass; the CSV
   binning code is fixed to use the full-game cap, but the committed CSV remains the stale
   Phase-C file until the next full run regenerates it** (`IMPROVEMENTS.md`).
6. **Report prose and f6 title are regenerated.** The report's "Phase A artifact run"
   sentence now names the actual `mode`, and f6 is titled and captioned as the one-sided
   corner cost it plots. Both generator strings were corrected and `make report` rerun; the
   numeric content is unchanged.
7. **Gate G2 passes with exactly 3 distinct signatures**, one more than the threshold, and
   the signatures differ only in trailing deadbanded zeros. Effect: disclosed as a narrow
   margin; the gate was not tuned. G3's power is limited by design and its pass is not
   evidence for H1.
8. **Smoke sample size.** The committed smoke is 200 games/cell, not the spec's 100; the
   full campaign is spec-conformant at 20,000/cell. Effect: none on the campaign.
9. **`sigma_d = 0.9771`** exceeds the spec's working 0.75 but is below the 1.0 escalation
   threshold. Effect: n stays 20,000; the single-contrast MDE is 19.3 mb, the projected
   interaction MDE is 24.1 mb, and the **achieved** interaction MDE is 31.2 mb. Effects
   below about 31 mb are "not resolved by this design", never nulls.

## What is not measured or claimed

- No equilibrium, ε-Nash certificate, perfect-recall property or convergence guarantee is
  claimed for the abstraction or the full game.
- No claim about a rational, Bayesian, counting or adaptive challenger, or about an
  optimal call probability. The challenger is fixed-`c` and behavioural.
- No human play data; no claim about human behaviour.
- No solution of the 52-card game and no upper bound on its exploitability, value or lie
  rate.
- No claim that lying pays: the measured premium over honesty is negative everywhere in
  the grid.

## Traceability

| number as written | value | file | key / row |
|---|---|---|---|
| H1 interaction | 551.4 | `hypotheses.json` | `H1.statistic` |
| H1 CI | 530.2 to 573.1 | `hypotheses.json` | `H1.ci_lo`, `H1.ci_hi` |
| H1 n | 50 | `hypotheses.json` | `H1.n` |
| H1 block vectors | 50 rows x 4 cells | `h1_blocks.csv` | all rows |
| H1 achieved SE / MDE | 11.13 / 31.16 | `h1_blocks.csv` | derived: `sd(diff)/sqrt(50)`, `2.80 * SE` |
| H1 cells | 546.8 / -763.0 / 861.2 / -1000.0 | `hypotheses.json` | `H1.cells` |
| H2 interior / reversals | 0 / 0 | `hypotheses.json` | `H2.interior_count`, `H2.reversal_count` |
| H3 per-c `D` (0.2 rescaled) | e.g. 339.2, 428.0 | `hypotheses.json` | `H3.per_c[*].D_mb` |
| H3 one-step `C(0.1)` | e.g. 169.6, 214.0 | `cost_curve.csv` | rows `c=0.1/0.9`, `lambda_param=0.1` |
| H3 dropped corners | 9 | `hypotheses.json` | `H3.dropped_corners` |
| H4 gap | 1817.5 | `hypotheses.json` | `H4.statistic` |
| H4 CI | 1810.4 to 1824.7 | `hypotheses.json` | `H4.ci_lo`, `H4.ci_hi` |
| CFR `G` at 2,500 | 1.948 | `reduced_profile.json` | `nashconv_mb` |
| CFR lower bound | 0.974 | `reduced_profile.json` | `exploitability_lower_bound_mb` |
| iterations | 2,500 | `manifest.json` | `cfr_iterations_achieved` |
| nodes / infosets | 673,857 / 177,060 | `reduced_profile.json` | `node_count`, `infoset_count` |
| `sigma_d` | 0.9771 | `pilot.json` | `sigma_d` |
| MDE single / projected / achieved interaction | 19.345 / 24.087 / 31.164 | `pilot.json`; `h1_blocks.csv` | `mde_mb`, `interaction_mde_mb`; derived SE |
| total wall | 470.07 | `manifest.json` | `wall_seconds` |
| stage timings | see table | `timings.json` | each key |
| robustness | see table | `hypotheses.json` | `robustness.RB1..RB4` |
| cap mass / play length | per cell | `surface.csv` | `cap_mass`, `play_length_*` |

Every value in README.md and ARTICLE.md appears in this table or in a row of the tables
above, and every table row names its committed file. `make verify` recomputes the H1
interaction and its bootstrap interval from the committed `h1_blocks.csv`, reruns all four
H1 cells from the committed seeds, recomputes every H3 `D(c)`, the H2 counts and the H4 gap
from the summaries, and checks the committed surface SHA-256.
