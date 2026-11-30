# Preregistration — cheat-price-of-lying

Frozen before the campaign. Date: 2026-11-30. This document matches SPEC revision 6
and rulings R3, R6, R7, R8.1, R9, R10 and R11. If code and this document disagree,
the code is wrong.

## Primary object

The ruled two-player 52-card game of Cheat (R1-R14) and the fully crossed
simulation of **121 unique policy cells**: the liar's conditional lie rate
`lambda_param` in {0.0, 0.1, ..., 1.0} crossed with the challenger's fixed call
probability `c` in {0.0, 0.1, ..., 1.0}. Every cell is played twice on the same
100 deals per block (seat 0 and the role swap), 100 blocks of 100 deals:
20,000 games per cell. `c = 0` and `c = 1` are boundary cells.

One additional **H4 cell** is measured at `(lambda_param = lambda_abs,
c = c_g)`, where `lambda_abs` is the run-time pooled conditional lie rate of the
CFR+ average profile and `c_g` is the grid call probability nearest the
profile's projected call frequency `c_abs`. It is not one of the 121.

## Measured challenge rule (R11)

The challenger is a **behavioural opponent**, not a Bayesian or rational one.
At every respond node it calls with probability `c`, drawn independently from
the seeded RNG and independent of the claim size, the pile, its hand and the
history. It has no belief, no posterior, no threshold and no learning. The liar
never challenges; the challenger never electively lies. The forced bluff when a
player holds no card of the claimed rank applies to both roles because R5 gives
no other legal action. Two lie-rate objects are distinct: `lambda_param` is the
liar's conditional parameter; `lambda_realised` is the unconditional,
reach-weighted fraction of plays containing a non-matching card.

The revision-5 posterior-threshold challenger is **rejected, not measured**.
At the opening the posterior collapses to `lambda_hat`, so any threshold at or
below 0.50 calls every possible claim; Phase A2 measured challenge rate 1.0 at
four of six suspicion levels and cap mass 0.942. The formula is retained only
as documentation of why it was rejected; no measured path uses it.

## Degeneracy gate (three predicates, R11.3)

The gate asks whether the surface carries signal, not whether it matches an
expected answer. It is evaluated authoritatively on a 10,000-game/cell gate
pilot (121 x 10,000 = 1,210,000 games) before `make full`, and echoed on the
smoke surface. A failure blocks `make full`; it is not a result and cannot be
tuned away.

| ID | Predicate | Smoke (advisory) | Gate pilot (authoritative) |
|---|---|---|---|
| G1 | no all-draw cell | no cell is 100% draws; at least one lambda cell at each interior c has non-zero point EV | no all-draw cell; >= 95% of the 99 interior cells have >= 1% decisive games; at each interior c >= 3 lambda cells have a 95% CI excluding 0 |
| G2 | distinct EV orderings | >= 3 distinct adjacent-difference sign tuples among the 9 interior c, deadband +/-5 mb | same with deadband +/-10 mb |
| G3 | lie premium changes with c | `EV(1.0,c) - EV(0.0,c)` changes sign across c, or its range is >= 40 mb | the premium's 95% CI excludes 0 at >= 5 of 11 c, and either its point sign differs or its range is >= 40 mb |

An **ordering signature** is the 10-tuple of deadbanded signs of the adjacent
differences `Delta_j(c) = EV(lambda_{j+1},c) - EV(lambda_j,c)`, j = 0..9.
Cap mass and play length are reported per cell as diagnostics of the rule
variant; they are never gate inputs, filters or exclusion criteria. A cell with
cap mass above 50% is labelled `cap_dominated` and stays in every table and
figure. G3's power is limited by design: a gate pass is not evidence for H1.

## Hypotheses, estimands and tests

Payoff unit: one game = one unit; 1000 mb = 1 game. All tests are two-sided at
alpha = 0.05 unless stated. `EV(lambda,c)` is the liar's mean payoff per game at
lie rate `lambda` against a challenger calling with probability `c`, both seat
assignments on shared deals.

- **H1 (confirmatory, family A).**
  `I = [EV(1.0,0.1) - EV(0.0,0.1)] - [EV(1.0,0.9) - EV(0.0,0.9)]` in mb: the
  value of maximal lying relative to never electively lying, at a rarely-calling
  minus a usually-calling challenger. Two-sided. Paired block bootstrap over the
  50 evaluation blocks, 10,000 resamples; all four cells are re-read on each
  resampled block set so the contrast stays paired within a deal. Supported iff
  the 95% CI for `I` excludes 0. The predicted direction is `I > 0`; the full
  descriptive profile `P_lambda(c) = EV(lambda,c) - EV(0,c)` is reported for all
  11 lambda with per-point CIs.
- **H2 (non-monotonicity, counts).** `lambda*(c)` is the training-block argmax
  over the 11-point lambda grid at fixed c. With a +/-5 mb deadband on the
  adjacent differences, supported iff `0.1 <= lambda*(c) <= 0.9` at >= 4 of the
  9 interior c and at least one + to - reversal occurs at >= 3 interior c. A
  corner lambda* is reported as a corner, not as a design failure. Paired
  differences `EV(lambda*,c) - EV(0,c)` and `EV(lambda*,c) - EV(1,c)` carry
  97.5% bootstrap intervals (Bonferroni over the two comparisons within a c).
- **H3 (exploratory asymmetry).**
  `D(c) = 1000 * (0.2/(2*delta)) * [C(lambda*+delta,c) - C(lambda*-delta,c)]`
  with `C(lambda,c) = EV(lambda*,c) - EV(lambda,c)` and
  `delta = floor_to_0.1(min(0.2, lambda*, 1-lambda*))`. Pooled `D` is the
  equal-weight mean over c in {0.1,...,0.9}. Direction is consistent iff the
  pooled `D > 0` and its 95% CI excludes 0.
- **H3 corner convention.** If `lambda* = 0`, `D = 2000 * C(0.1)` and
  `one_sided = true`; if `lambda* = 1`, `D = -2000 * C(0.9)` and
  `one_sided = true`. A one-sided c is dropped from the pooled mean and the
  dropped count is reported. `lambda_abs` is never fed to this rule: only the
  grid argmax is.
- **H4 (descriptive).** `EV(lambda*(c_g), c_g) - EV(lambda_abs, c_g)` on the
  evaluation blocks, with `lambda*` the training argmax at `c_g`, `lambda_abs`
  the run-time pooled CFR value, and `c_g` the grid c nearest `c_abs`. One
  measured cell, 20,000 games; paired 95% CI; `|c_g - c_abs|` reported. No
  support is declared from an interval covering 0. H4 is dropped with disclosure
  if the point gap exceeds 20 mb (R3.6).

Holm: family A contains exactly one confirmatory test (H1), so the correction is
vacuous. H2 is a count, H3 is exploratory and H4 is descriptive; none enters a
Holm family. A null H1, H2 or H3 is reported as a result, not a failure.

## Design, split and selection

- `master_seed = 20261129`. Deals flow from `SeedSequence` keys per
  (experiment, block); no global RNG state.
- 100 blocks of 100 deals; every block is played in both seat assignments.
- Blocks 0-49 train and 50-99 evaluate. `lambda*(c)` is estimated on training
  only. The cost curve, H1, H2, H3 and H4 use evaluation blocks with the
  training `lambda*` fixed. The winner's-curse check is reported.
- No post-hoc argmax, no variant selection, no threshold tuning. The grid is
  fixed before the campaign.

## Sample size, interaction MDE and stopping

The 10,000-game/cell pilot estimates `sigma_d` from the paired (0.4,0.5) vs
(0.5,0.5) cells and the block SE of `I` from the four H1 corners. With
`sigma_d = 0.75` and `n = 20,000`, the single-contrast SE is 5.30 mb and the MDE
at 80% power is 14.8 mb. The interaction is a difference of two four-cell
contrasts, so its SE is `sqrt(2)` to 2 times the single-contrast SE; the campaign
SE follows from the pilot by `sqrt(n_pilot / n_campaign)`, and the interaction
MDE is `(1.96 + 0.84) * SE_campaign(I)`. If `sigma_d > 1.0` or the projected
interaction MDE exceeds 30 mb, the preregistered escalation is `n = 40,000` for
all cells; the achieved values are recorded in `pilot.json` and the manifest.
No post-hoc change of the c or lambda endpoints is permitted to buy power.

CFR+ runs 2,500 iterations subject to a 330 s timeout. Checkpoints are 625,
1,250 and 2,500 for the average and current strategies; the reported strategy is
the average at the highest achieved checkpoint. The exploratory stopping rule is
`G_avg(2500) <= 10 mb` AND `G_avg(2500) <= 0.75 * G_avg(1250)`. It is an
operating threshold, not a convergence claim.

## Robustness (all four mandatory)

- **RB1 independent seed split.** Rerun the four H1 cells with
  `master_seed = 771113`; agree if the sign of `I` is unchanged and the new
  estimate lies within two original 95% CI half-widths (directional check, not
  a 95% agreement test).
- **RB2 alternative rule variant.** Penalty off, cap 30, 5,000 games per cell;
  agree if the signs of `I` and of the pooled `D` are unchanged.
- **RB3 alternative metric.** Median-of-blocks EV and win rate; agree if
  `lambda*` at `c = 0.5` is unchanged within one grid step and the sign of `I`
  is unchanged.
- **RB4 alternative behavioural assumption.** Uniform claim size over k in
  {1,2,3,4} instead of 0.5/0.3/0.15/0.05, on 2,000-game subsamples per cell;
  agree if the sign of `I` is unchanged and the argmax lambda at `c = 0.5` moves
  by at most one grid step.

## Exclusions and fallbacks

Games reaching the cap are draws and their mass is reported per cell. A
cap-dominated cell stays in the surface. If the H4 point gap exceeds 20 mb, H4
is dropped with disclosure. If `sigma_d > 1.0`, the preregistered escalation is
n = 40,000; if the budget then fails, the c grid is coarsened to 6 points and the
coarsening is disclosed. A failed gate stops the campaign and returns the
evidence to the controller. At most two redesign cycles are allowed; the
permitted knobs are the grid resolution, the claim-size distribution, the lie
composition and the seat-role assignment. The cap, the penalty rule and the cell
set are not knobs.

## Phase A note

The committed smoke artifacts are a scaled run (200 games per cell, 12-play
reduced cap, 250 CFR+ iterations) used to exercise the full code path. They are
not the preregistered campaign and are labelled `mode: smoke` in the manifest.

## Post-campaign note (not part of the preregistration)

Added 2026-11-30 after the campaign, for the record. The projection above scales the
pilot interaction SE by `sqrt(n_pilot / n_campaign)` as if the block size were fixed.
The pilot used 10 blocks x 500 deals; the campaign used 50 blocks x 100 deals, so the
projection was optimistic. The achieved evaluation-block SE of `I` is 11.13 mb and the
achieved 80%-power interaction MDE is 31.2 mb, above the 30 mb escalation threshold. The
escalation rule was applied to the projected 24.087 mb as written and did not fire; the
frozen decision stands. This note corrects the reported precision, not the rule.
