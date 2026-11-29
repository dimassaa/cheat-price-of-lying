# What does lying cost in the ruled 52-card game of Cheat?

*Phase A skeleton. Numbers are placeholders until the owner runs `make full`;
the committed smoke artifacts are scaled and are not the final campaign.*

## Abstract

In the ruled two-player 52-card game of Cheat we measure what lying costs. We
simulate **{{K}}** policy cells: an 11-point conditional lie rate
(`lambda_param`) crossed with six suspicion levels (`tau`, the belief about
the opponent's lie rate, with the decision threshold fixed at `tau_0 = 0.50`)
and six opponent policies (O1 and O2 are tau-independent), **{{N_GAMES}}** games per cell on
shared deals, with 95% confidence intervals. Moving the lie rate by a
normalised 0.2 away from the grid optimum costs **{{C_OVER}} mb**/game when
over-lying and **{{C_UNDER}} mb**/game when under-lying; the pooled asymmetry
is **{{D}} mb** (95% CI {{D_LO}} to {{D_HI}}). Games last a mean of
**{{PLAY_MEAN}}** plays (median {{PLAY_MEDIAN}}, p90 {{PLAY_P90}}) and
**{{CAP_MASS}}%** reach the cap. Secondary: a CFR+ average profile of a
177,060-information-set 9-card abstraction uses a conditional lie rate of
**{{LAMBDA_ABS}}** and is **exploitable by at least X mb/game** (1000 mb = 1 game), where X is the
measured lower bound. That figure is one number in mb/game (1000 mb = 1 game), a feasible-deviation gain;
it is not a certificate of equilibrium and says nothing about the 52-card game.

## 1. Introduction

The question is what a lie costs in Cheat, not what an equilibrium of Cheat is.
The bluff is a claim about card identity; the challenge is a bet on that claim;
the penalty is a pile of cards. We measure response surfaces over a constructed
policy family in the ruled game and report the abstraction separately.

## 2. Related work

Pagat's rules page; Kuhn (1950); Metzner and Zwillinger (2020); Zaciragic,
Plaat and Batenburg (2025); Zinkevich et al. (2007); Tammelin (2014);
OpenSpiel (2019). Seven verified references, each used in the argument; the
absence of a Cheat study is a search result, not a proof of non-existence.
See `docs/references.md`.

## 3. Rules and model

The frozen rules are R1-R14 in `docs/method.md`. Two deviations from Pagat are
kept and disclosed: the R7 penalty card and the R11 play cap. The reduced game
is 3 ranks x 3 suits with a 4/5 deal, a 16-play cap and the same rules. The
rank-count quotient is exact; the forgotten public-reveal ledger is a stated
coarsening. No perfect-recall claim and no convergence guarantee is made.

## 4. Method

Design, blocking, the 286-cell grid, the five H4 cells, the train/evaluation
split, the MDE, the H1 delta rule and the stopping rule are frozen in
`docs/preregistration.md`. CIs are paired block-bootstrap intervals; challenge
rates use Wilson intervals. No bare p-value is a headline.

## 5. Results

Response surfaces and cost curves first; then H1-H5 with intervals; then the
play-length distribution and the secondary "exploitable by at least X mb/game"
figure. All numbers go in `docs/results.md` after the full run.

## 6. Robustness

RB1 (independent seed split), RB2 (penalty off, cap 30), RB3 (median-of-blocks
and win rate), RB4 (Beta(2,2) prior and the no-counting O6 variant). Each is
reported with agree/disagree.

## 7. Threats to validity

The abstraction (9 cards and forgotten public reveals); the one-sided gap; the
penalty card; the cap (measured mass and play length); the restricted
best-response class; the one-line belief posterior for the challenge (a
hypergeometric availability model, not an exact belief over hand shapes); no
human data; and the fact that a lower bound is not a closeness result.

## 8. Reproducibility

Commands, artifact map and the byte-identical reproduction claim are in
`docs/method.md` and `README.md`.

## 9. Conclusion

What is established: measured full-game cost surfaces, an over/under
asymmetry (or a reported null), a play-length finding, and a lower bound on the
abstraction profile's exploitability. What is not: any certificate or
equilibrium claim, any claim about humans, any solution of the 52-card game,
and any upper bound on the gap.
