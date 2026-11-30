# What does lying cost in the ruled 52-card game of Cheat?

*Phase A skeleton. Numbers are from the scaled smoke run and the gate pilot;
they are placeholders until the owner runs `make full`, and the committed smoke
artifacts are not the final campaign.*

## Abstract

In the ruled two-player 52-card game of Cheat we measure what lying costs. We
simulate **121** policy cells: an 11-point conditional lie rate
(`lambda_param`) crossed with an 11-point **fixed call probability** (`c`) for
the challenger, **20,000** games per cell on shared deals, with 95% confidence
intervals. The challenger is a behavioural opponent that calls with probability
`c` and is not a rational or Bayesian one. The value of maximal lying relative
to honesty changes by **440 mb** (95% CI 200 to 679) between a challenger that
calls 10% and one that calls 90% of the time. In the smoke, the lie-rate
response is monotone decreasing at every interior call probability, so the best
lie rate is the honest corner and the interior-optimum hypothesis is not
supported; the over/under asymmetry is corner-degenerate and is reported as
such. Games last a mean of **5.03** plays (median 5, p90 9) and **21.2%** reach
the cap; cap mass and play length are properties of the rule variant. Secondary:
a CFR+ average profile of a 177,060-information-set 9-card abstraction uses a
conditional lie rate of **0.6528** and a call frequency of **0.5547**, and is
**exploitable by at least 2.49 mb/game** (1000 mb = 1 game), where that figure
is a lower bound derived from a feasible-deviation gain. It is not a certificate
of equilibrium and says nothing about the 52-card game.

## 1. Introduction

The question is what a lie costs in Cheat, not what an equilibrium of Cheat is.
The bluff is a claim about card identity; the challenge is a bet on that claim;
the penalty is a pile of cards. We measure response surfaces over a constructed
two-role policy family in the ruled game and report the abstraction separately.
The challenger is a behavioural caller with one parameter; no claim is made
about a rational or optimal challenge decision.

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

The measured challenger is not a belief: it calls with a fixed probability `c`
at every respond node, independent of the claim, the pile, its hand and the
history. The revision-5 posterior threshold is documented only as a rejected
alternative; it is not on any measured path.

## 4. Method

Design, blocking, the 11 x 11 grid (121 cells plus one H4 cell), the
train/evaluation split, the interaction MDE, the H3 delta rule and corner
convention, and the stopping rule are frozen in `docs/preregistration.md`. CIs
are paired block-bootstrap intervals; challenge rates use Wilson intervals. No
bare p-value is a headline. The three-predicate gate (no all-draw cell, at least
three distinct EV orderings, and a lie premium that changes sign or magnitude
across c) runs on a 10,000-game/cell pilot before `make full`.

## 5. Results

Response surface first; then H1's interaction and the descriptive `P_lambda(c)`
profile; then H2-H4 with intervals; then the play-length and cap-mass
distribution and the secondary "exploitable by at least 2.49 mb/game" figure.
All numbers go in `docs/results.md` after the full run. The smoke's monotone
surface makes H2 null and H3 corner-degenerate; both are reported as results.

## 6. Robustness

RB1 (independent seed split), RB2 (penalty off, cap 30), RB3 (median-of-blocks
and win rate), RB4 (uniform claim size). Each is reported with agree/disagree.

## 7. Threats to validity

The abstraction (9 cards and forgotten public reveals); the one-sided gap; the
penalty card; the cap (measured mass and play length, reported per cell); the
restricted best-response class; the behavioural fixed-c challenger that ignores
the visible state and cannot count; no human data; and the fact that a lower
bound is not a closeness result. The study says nothing about a rational or
optimal challenger, and no equilibrium of the challenge decision is computed.

## 8. Reproducibility

Commands, artifact map and the byte-identical reproduction claim are in
`docs/method.md` and `README.md`.

## 9. Conclusion

What is established: a measured 121-cell response surface, a resolved
lie-rate x call-probability interaction, a reported (null) interior-optimum
result, a play-length finding, and a lower bound on the abstraction profile's
exploitability. What is not: any certificate or equilibrium claim, any claim
about humans or about rational challengers, any solution of the 52-card game,
and any upper bound on the gap.
