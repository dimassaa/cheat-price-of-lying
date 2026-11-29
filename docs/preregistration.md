# Preregistration — cheat-price-of-lying

Frozen before the campaign. Date: 2026-11-29. This document matches SPEC
revision 4 and rulings R3, R6, R7, R8.1 and R9. If code and this document
disagree, the code is wrong.

## Primary object

The ruled two-player 52-card game of Cheat (R1-R14) and the fully crossed
simulation of 286 unique policy cells: `lambda_param` in
{0.0, 0.1, ..., 1.0} x `tau` in {0.20, 0.35, 0.50, 0.65, 0.80, 0.95} x
opponents O1-O6, with O1/O2 tau-independent (11 cells each) and O3-O6 fully
crossed (264 cells). Every cell is played twice on the same 100 deals per block
(seat 0 and the role swap), 100 blocks of 100 deals: 20,000 games per cell.
O1 and O2 are expanded to six display rows each for figures but count once in
the 286.

Five additional H4 cells are measured at
`(lambda_param = lambda_abs, tau = tau_g)` against O1, O2, O3, O4 and O6.
O5 is excluded as a mirror match. `lambda_abs` is the run-time pooled
conditional lie rate of the CFR+ average profile; `tau_g` is the grid tau
nearest the projected challenge frequency `tau_abs`.

The CFR+ arm is secondary and exploratory: the 3 ranks x 3 suits, 4/5 deal,
16-play-cap abstraction with 177,060 information sets. Its reported number is
`G/2`, printed as "exploitable by at least G/2 mb/game", where `G` is the
replayed feasible-deviation gain of an information-set-consistent behavioural
deviation, measured in mb/game with 1000 mb = 1 game. No ε-Nash certificate, no equilibrium, no perfect-recall claim and
no convergence guarantee is made.

## Hypotheses, estimands and tests

Payoff unit: one game = one unit; 1000 mb = 1 game. All tests two-sided at
alpha = 0.05 unless stated. `EV(lambda,tau)` is the equal-weight mean over the
six fixed opponents. `lambda*(tau)` is the argmax over the 11-point grid on the
50 training blocks.

- **H1 (confirmatory, family A).** Over-lying costs more than under-lying.
  `D(tau) = 1000 * (0.2/(2*delta)) * [C(lambda*+delta,tau) -
  C(lambda*-delta,tau)]`, `C(lambda,tau) = EV(lambda*,tau) - EV(lambda,tau)`,
  `delta = floor_to_0.1(min(0.2, lambda*, 1-lambda*))`. Headline `D` is the
  equal-weight mean over the six tau. Paired block bootstrap over the 50
  evaluation blocks, 10,000 resamples, bias-corrected percentile 95% CI,
  recomputing all six D(tau) and their mean in each resample. Supported iff no
  tau is at a corner and the pooled CI lower bound is > 0.
- **H1 corner convention.** If lambda* = 0, `D = 2000 * C(0.1)` and
  `one_sided = true`; if lambda* = 1, `D = -2000 * C(0.9)` and
  `one_sided = true`. H1 is not supported in either case; the one-sided number
  is reported descriptively. The corner branch fires only at grid corners;
  `lambda_abs` (pilot 0.072) is never fed to it.
- **H2.** The EV-maximising lie rate is interior. For each tau, paired
  differences `EV(lambda*) - EV(0)` and `EV(lambda*) - EV(1)` on evaluation
  blocks, each with a 97.5% paired bootstrap interval (Bonferroni over two
  comparisons). Supported iff at least 4 of 6 tau levels have an interior
  lambda* and both lower bounds exceed 0 at those levels.
- **H3 (exploratory).** Higher suspicion shifts the optimal lie rate down.
  Spearman rho between lambda*(tau) and tau; exact permutation over the 720
  orderings. Direction is consistent if rho <= -0.6; no confirmatory claim.
- **H4 (descriptive).** The abstraction's lie rate predicts the full-game
  optimum. `EV_field(lambda*_field, tau_g) - EV_field(lambda_abs, tau_g)` on
  evaluation blocks, `EV_field` over {O1,O2,O3,O4,O6}, `lambda*_field` the
  five-opponent training argmax at tau_g. Paired 95% CI; `|tau_g - tau_abs|`
  reported; no support declared from an interval covering 0. Dropped with
  disclosure if the point gap exceeds 20 mb.
- **H5 (confirmatory, family C).** Card counting reduces the value of lying.
  `EV(lambda*(tau),tau,O4) - EV(lambda*(tau),tau,O3)`, equal-weight mean over
  tau, paired block bootstrap 95% CI. Supported iff the CI excludes 0 and is
  negative. A null is reported as a result.

Holm: families A and C each contain one confirmatory test, so the correction
is vacuous. H2 is a count, H3 is exploratory and H4 is descriptive; none is in
a Holm family.

## Design, split and selection

- `master_seed = 20261129`. Deals flow from `SeedSequence` keys per
  (experiment, block); no global RNG state.
- 100 blocks of 100 deals; every block is played in both seat assignments.
- Blocks 0-49 are training and 50-99 evaluation. Lambda* and lambda*_field are
  estimated on training only. The cost curve, H1, H2, H4 and H5 use evaluation
  blocks. The winner's-curse check (training lambda*, evaluation EV at that
  lambda, full-sample argmax) is reported.
- No post-hoc argmax, no variant selection, no threshold tuning. Exploratory
  analyses are labelled exploratory.

## Sample size, MDE and stopping

Working `sigma_d = 0.75` from the pilot; `n = 20,000` per cell gives
SE = 5.30 mb, 95% CI half-width 10.4 mb, MDE at 80% power = 14.8 mb. If the
pilot gives `sigma_d > 1.0`, n rises to 40,000. The achieved sigma_d and n are
recorded in `pilot.json` and the manifest.

CFR+ runs 2,500 iterations, subject to a 330 s solver timeout. Checkpoints are
625, 1,250 and 2,500 for the average and current strategies; the reported
strategy is the average at the highest achieved checkpoint. The exploratory
stopping rule is `G_avg(2500) <= 10 mb` AND `G_avg(2500) <= 0.75 *
G_avg(1250)`; it is an operating threshold, not a convergence claim. A missed
checkpoint is reported as missed and the number remains a lower bound at its
measured value.

## Robustness (all four mandatory)

- RB1 independent seed split: rerun the headline cell with `master_seed =
  771113`; agree if the sign is unchanged and the new estimate is within two
  original 95% CI half-widths (directional check, not a 95% agreement test).
- RB2 alternative rule variant: penalty off, cap 30, 5,000 games per cell;
  agree if the sign of D is unchanged.
- RB3 alternative metric: median-of-blocks EV and win rate; agree if lambda*
  is unchanged within one grid step.
- RB4 alternative model assumption: Beta(2,2) prior for O6 and the no-counting
  variant, 2,000-game subsample; agree if the challenge rate is within 3
  percentage points.

## Exclusions and fallbacks

Games reaching the cap are draws and their mass is reported. If the CFR
profile's cap mass exceeds 5%, the affected cells are reported and the CFR
claim is restricted to non-cap games; the headline surfaces stand. If the H4
point gap exceeds 20 mb, H4 is dropped with disclosure. If no interior optimum
exists, the corner solution and its cost curve are reported as the result.

## Phase A note

The committed smoke artifacts are a scaled run (100 games per cell, 12-play
cap on the reduced game) used to exercise the full code path. They are not the
preregistered campaign and are labelled `mode: smoke` in the manifest.
