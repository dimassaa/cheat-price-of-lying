# The price of lying in ruled Cheat: a measured lie-rate x call-probability surface

## Abstract

Lying is never beneficial in the measured policy family of the ruled two-player 52-card game of Cheat (penalty card,
200-play cap): the premium over honesty is negative at all 110 policy cells
with `lambda > 0`, every 95% interval excluding zero. We measure that premium over 121 cells:
an 11-point conditional lie rate crossed with an 11-point fixed call probability `c`,
20,000 games per cell on shared deals, with 95% confidence intervals. The
challenger is a behavioural opponent that calls with probability `c`; it is not rational or
Bayesian. The interaction is a magnitude comparison, not evidence that lying helps at a
low `c`: the value of maximal lying relative to honesty is 551.4 mb/game higher against a
challenger that calls 10% of the time than against one that calls 90% (`I` = 551.4 mb, 95% CI
530.2 to 573.1; n = 50 evaluation blocks, 10,000 games per cell; 1000 mb = 1 game). The
EV-maximising lie rate is the honest corner 0.0 at all 11 call probabilities, so the
interior-optimum hypothesis is a null and the asymmetry corner-degenerate. Secondary: a
CFR+ profile of a 177,060-information-set abstraction is exploitable by at least 0.97 mb/game,
a lower bound, not a certificate.

## 1. Introduction

Cheat, also called Bullshit or I Doubt It, is a shedding game in which the bluff is a claim
about card identity rather than a bet: a player places cards face down, announces a rank, and
the opponent may call; the cards are exposed; whoever is wrong takes the pile.

We ask how the liar's expected value varies over the plane of its conditional lie rate
`lambda_param` and the challenger's fixed call probability `c`, and whether the lie-rate effect
depends on `c`, that is, whether there is an interaction. Secondarily, we ask how exploitable
a CFR+ average profile of a tractable abstraction is, at least.

The question is not already answered: Pagat documents the rules but offers no strategic
analysis [1]; Kuhn's poker gives the value of bluffing in a betting game, but Cheat is not one
[2]; Metzner and Zwillinger add cheating and exogenous detection to Kuhn poker [3]; the
bluffing measurement literature studies poker variants [4]. None treats Cheat, and our
searches on 2026-11-29 returned no computational study of it.

The contribution is a measured response surface: 121 cells, each 20,000 games on shared deals
in both seat assignments, with 95% intervals and a preregistered interaction contrast. Two
negative findings are
reported as findings: no interior optimum (H2 is a null) and a corner-degenerate asymmetry
(H3). No claim is made about a rational challenger, an optimal call probability, or an
equilibrium of the challenge decision, and no claim generalises to the 52-card game's
equilibrium or to human play.

## 2. Related work

Pagat's page is the source of the frozen rules: all cards dealt, a rank cycle from Aces upward,
a face-down play with a claimed rank, the forced play when the rank is absent, the challenge
and the win condition [1]. We add a penalty card and a play cap because the base alone admits a
zero-cost one-card probe loop.

Kuhn shows that bluffing has value in a simplified betting poker [2]: a reference point, not a
prediction for Cheat, where the bluff is a claim about the table rather than a bet size.
Metzner and Zwillinger model cheating with an exogenous detection probability [3], not an
endogenous challenge in a shedding game. Zaciragic, Plaat and Batenburg measure bluff rates of
DQN and CFR in Leduc Hold'em [4]. The methodological debt is to CFR [5], CFR+ [6] and
OpenSpiel's exploitability metric [7]; we use the solver but not its guarantees, and our
scalar is half of a feasible-deviation gain (1.95 mb/game), a lower bound.

## 3. Rules and model

Two players, one 52-card deck, 26 cards each. The first claim is Aces; each play advances the
required rank by one, wrapping Kings to Aces. A turn places `k` cards face down claiming `k`
cards of the required rank, `1 <= k <= min(4, hand size)`; passing is illegal. After a play and
before the opponent's next play, the opponent may call cheat. The cards are exposed: if all
match, the challenger takes the pile; if any differs, the challenged player takes the pile and
gives the challenger their highest-rank card (K highest, A lowest). An empty hand wins if its
final play was unchallenged or was challenged and found true; a false final play does not win.
At 200 plays the game is a draw; payoffs are +1, -1 or 0.

The penalty card is a disclosed addition. Without it, both players can play one card as a false
claim and always call, and the state repeats after 26 plays. The penalty removes that
zero-cost loop but does not guarantee termination for larger lies, so the 200-play cap is the
termination guarantee; games reaching it are draws whose mass is reported per cell.

The liar lies with probability `lambda_param` when its hand holds at least one card of the
required rank. A lie plays `k` cards with exactly one non-matching card when available,
filling the rest with matching cards; if fewer than `k-1` matching cards exist the number of
non-matching cards is `max(1, k - a_r)`, where `a_r` is the count of required-rank cards. `k`
is drawn from {1, 2, 3, 4} with probabilities {0.5, 0.3, 0.15, 0.05}, truncated to the hand.
With no card of the required rank the play is necessarily false. The liar never challenges.

The challenger never electively lies, and at every respond node it calls with probability `c`,
independently of the claim size, the pile, its hand and the history. It has no belief, no
posterior, no threshold and no learning. `c = 0` is NeverCall and `c = 1` is AlwaysCall. The
maximum absolute deviation of the realised call rate from the target over the 121 cells is
0.00145.

The secondary arm is a reduced game: 3 ranks x 3 suits, 9 cards, seat 0 receives 4 cards and
seat 1 receives 5, `k` in {1, 2, 3}, and a 16-play cap. The rank-count quotient is exact. The
enumerated game has 673,857 decision nodes and 177,060 information sets. It is an acknowledged
abstraction: 9 cards instead of 52, and no conditioning on the public-reveal ledger. Its gap
to the finer game is one-sided: every deviation available in the coarse abstraction is
available in the finer game with the same gain, so the computed gain is a lower bound on the
finer game's exploitability. No perfect-recall claim, no convergence rate and no equilibrium
claim is made for it.

## 4. Method

The design is a fully crossed 11 x 11 grid: lie rates and call probabilities in
{0.0, 0.1, ..., 1.0}, 121 unique cells. Each cell plays the liar in seat 0 and then in seat 1
on the same deals, 100 blocks of 100 deals, giving 20,000 games per cell and 2,420,000 games in
the grid. One descriptive H4 cell is measured at the profile's run-time lie rate and nearest
grid call probability. Blocks 0-49 are training and 50-99 evaluation; `lambda*(c)` is the
training-block EV maximum, and H1-H4 use the evaluation blocks with that argmax fixed.

The confirmatory estimand is
`I = [EV(1.0,0.1) - EV(0.0,0.1)] - [EV(1.0,0.9) - EV(0.0,0.9)]`, the value of maximal lying
relative to never electively lying at a rarely-calling minus a usually-calling challenger. Its
interval is a paired block bootstrap over the 50 evaluation blocks with 10,000 resamples. H1 is
supported if the 95% interval excludes zero. H2 counts interior optima and + to - reversals of
adjacent differences with a +/-5 mb deadband; it is a count, not a p-value. H3 uses
`delta = floor_to_0.1(min(0.2, lambda*, 1-lambda*))`; a corner `lambda*` is one-sided and
dropped from the pooled mean. H4 is descriptive and is dropped if its gap exceeds 20 mb.

The pilot gives `sigma_d = 0.9771` and a minimum detectable effect of 19.345 mb at 80% power.
The interaction's pilot standard error is 12.166 mb, so its projected MDE at n = 20,000 is
24.087 mb. That projection is optimistic: it scales the pilot SE by `sqrt(games)` as if the
block size were unchanged, while the pilot used 10 blocks x 500 deals and the campaign used
50 blocks x 100 deals. The achieved interaction SE on the evaluation blocks is 11.13 mb, an
80%-power MDE of **31.2 mb**. Escalation was applied to the projected 24.087 mb and was not
triggered; effects below about 31 mb are "not resolved by this design", not nulls.

A three-predicate gate on 1,210,000 games passed before the campaign: no all-draw cell, three
distinct EV orderings at a +/-10 mb deadband (the narrowest pass), and an endpoint premium
excluding zero at 11 of 11 levels with a 1847.2 mb range and no sign flip. A gate pass is a
screen, not H1 evidence.

The exploratory arm runs CFR+ for 2,500 iterations, with linear average weighting from
iteration 100. Information-set-consistent feasible deviations are replayed by tree
traversal at iterations 625, 1,250 and 2,500. The reported scalar is `G/2`, where
`G = g_0 + g_1` is the sum of the two replayed gains, printed as "exploitable by at least
`G/2` mb/game". The stopping rule is `G_avg(2500) <= 10` mb and
`G_avg(2500) <= 0.75 * G_avg(1250)`.

## 5. Results

The campaign ran in 470.07 s on 12 cores and produced 2,440,000 measured games
(2,420,000 in the grid and 20,000 in the H4 cell).

### 5.1 The surface

The EV range is -1000.0 to 975.0 mb/game. Exactly two cells
have an interval covering zero: `(lambda = 0.0, c = 0.0)` at 1.7 mb [-12.8, 15.9], and
`(lambda = 0.5, c = 1.0)` at -0.2 mb [-0.9, 0.4]. All other cells' intervals exclude zero. At
nine interior call probabilities the EV is non-increasing within the +/-5 mb deadband.

![Figure 1](artifacts/figures/f3_surface.png)

*Figure 1. Liar's EV in mb/game over the 11 x 11 grid; 20,000 games per cell on shared deals.
Hatched cells have a 95% paired block-bootstrap interval covering zero; the cross marks the
CFR projection.*

### 5.2 H1: the interaction is resolved

On the evaluation blocks the four cells are EV(0.0,0.1) = 546.8, EV(1.0,0.1) = -763.0,
EV(0.0,0.9) = 861.2 and EV(1.0,0.9) = -1000.0 mb/game. The interaction is `I = 551.4` mb/game
with 95% CI 530.2 to 573.1, n = 50 evaluation blocks (10,000 games per cell), far above the
achieved interaction MDE of about 31.2 mb. The direction is preregistered: the value of maximal lying
relative to honesty is higher when the challenger calls rarely.

The result is not that lying pays. The premium of maximal lying over honesty is -1309.8 mb at
`c = 0.1` and -1861.2 mb at `c = 0.9`; the interaction says it is 551.4 mb smaller at the rare
caller. Every point of `P_lambda(c) = EV(lambda,c) - EV(0,c)` at `lambda > 0` is negative and
every 95% interval excludes zero. The magnitude is not monotone in `c`: at `lambda = 1` the
premium is -148.8 mb at `c = 0`, -1973.4 mb at `c = 0.5` and -1558.2 mb at `c = 1`. The price
of lying is a hump, largest at intermediate call rates.

### 5.3 H2: the interior optimum is a null

On the training blocks `lambda*(c) = 0.0` at all 11 call probabilities. The corner cells are
named: `(lambda*, c) = (0.0, c)` for `c` in {0.0, 0.1, ..., 1.0}. Consequently 0 of the 9
interior call probabilities have an interior optimum, and 0 of the 9 show a + to - reversal
with the +/-5 mb deadband. H2 is not supported. The profile makes a lie pure downside: the
liar never challenges and the penalty card gives a caught liar a direct cost.

### 5.4 H3: the asymmetry is corner-degenerate

Because `lambda*(c) = 0` at every `c`, `delta = 0`, the two-sided contrast is undefined, and
all 9 interior call probabilities are dropped from the pooled mean. The committed
`pooled_D_mb = 0.0` with interval [0.0, 0.0] is a sentinel for "not estimated", not evidence of
symmetry. The corner convention reports the one-sided cost of raising the lie rate from 0.0
to 0.1: **169.6 mb/game** at `c = 0.1` (95% CI 146.6 to 194.6) and **214.0 mb/game** at
`c = 0.9` (200.6 to 227.1). The committed statistic `D = 2000 * C(0.1)`, positive at every
`c`, rescales that one-step loss to the 0.2 reference change: 339.2 mb/game at `c = 0.1`
(292.0 to 389.2) and 428.0 mb/game at `c = 0.9` (400.8 to 453.2). `D` is not a one-step cost.
The over/under asymmetry is not identified by this design, and no claim is made that
over-lying costs more than under-lying.

### 5.5 H4 and the exploratory CFR+ arm

The CFR average profile has `lambda_abs = 0.6623` and `c_abs = 0.5778`, nearest grid
`c_g = 0.6`. Its measured cell at the profile's own lie rate has EV -850.7 mb against 966.8 mb
at the full-game optimum `lambda*(0.6) = 0.0`: a gap of 1817.5 mb (95% CI 1810.4 to 1824.7),
so H4 is dropped under the preregistered 20 mb rule.

The solver ran all 2,500 iterations in 311.81 s, inside the 330 s timeout. The average
strategy's feasible-deviation gain falls from 11.118 mb at 625 iterations to 6.175 mb at 1,250
and 1.948 mb at 2,500, so the profile is **exploitable by at least 0.97 mb/game**. The
stopping rule is met: 1.948 <= 10 and 1.948 <= 0.75 x 6.175 = 4.631. The current strategy is
noisier, so the average is reported and never substituted for.

The number is a lower bound for two reasons: each replayed deviation is feasible, so its gain
is at most the true best-response gain, and the abstraction is coarser than the finer 9-card
game. It is not an ε-Nash certificate, an equilibrium, or an upper bound, and it says
nothing about the 52-card game.

### 5.6 Best responses and the cap

Both in-class best-response directions are read off the same grid.
Against a named `c`, the liar's best `lambda` is 0.0 everywhere; against `lambda = 0` the
challenger holds the liar to 1.7 mb by never calling, against `lambda = 0.5` to -493.1 mb by
calling 30% of the time, and against `lambda = 1` to -1000.0 mb by calling 70% of the time.
These are class-P lower bounds, biased upward.

Mean play length rises monotonically with `c`, from 26.9 plays at `c = 0` to 160.0 at `c = 1`
(unweighted means of the 11 lie rates at fixed `c`; per-cell values are in `surface.csv`), and
mean cap mass rises from 0.000 to 0.602. Twenty-three cells exceed 50% cap mass, the maximum
being 0.9981 at `(lambda = 0.5, c = 1.0)`, where EV is -0.2 mb [-0.9, 0.4] and mean play
length is 199.9; that near-all-draw cell stays in every table and figure.

## 6. Robustness

RB1 reruns the four H1 cells with `master_seed = 771113` (80,000 fresh games): `I` = 558.55
against 551.4, within two original 95% half-widths (42.86 mb), so RB1 agrees; the check is
directional, not a 95% agreement test.

RB2 removes the penalty card and raises the cap to 30 (605,000 games): `I` = -796.4 mb and
the pooled one-sided `D` = 271.8 mb, so the sign of `I` flips. RB2 **disagrees**. The
interaction is a property of the frozen penalty-card rule, not of Pagat Cheat without it; this
is the most important robustness result.

RB3's median-of-blocks interaction is 540.0 mb and `lambda*` at `c = 0.5` is 0.0 under mean,
median and win rate, so RB3 agrees. RB4's uniform claim size gives `I` = 943.5 mb and keeps
`lambda*` at `c = 0.5` at 0.0, so it agrees on its rule. The magnitude nearly doubles, so
direction agrees while size does not.

## 7. Threats to validity

The challenger is the strongest limitation: it calls with a fixed probability and ignores the
claim size, the pile, its hand and the history. It cannot count, learn, bluff or adapt and is
not a rational or Bayesian agent, so the interaction is a property of a one-parameter family
and says nothing about a belief-based, rational or optimal caller.

The rule variant is the second limitation. The penalty and the cap are additions to Pagat. RB2
shows that removing the penalty flips the interaction's sign, so the sign is not a property of
Cheat in general. The cap binds heavily: mean cap mass is 0.602 at `c = 1`, 23 of 121 cells are
cap-dominated, and `(0.5, 1.0)` is 99.81% cap; their EVs are capped-game quantities.

The third limitation is the restricted best-response class and the abstraction. The in-class
best responses are maxima and minima over 121 noisy cells: lower bounds on true exploitability.
The CFR number is a feasible-deviation gain on a 9-card abstraction that forgets the
public-reveal ledger; it is a lower bound, not a closeness result. H4's 1817.5 mb gap shows that
the moment projection does not predict the full-game optimum.

The confirmatory test has an achieved interaction MDE of about 31.2 mb (the pilot
projection was 24.1 mb); smaller interactions are unresolved, not null. Only the four H1 cells
and the two H2 counts carry a decision rule; there is no human play data.

## 8. Reproducibility

`make full` runs `python scripts/reproduce.py --full --workers 12 --out artifacts` and took
470.07 s on the reference 12-core machine, inside the 900 s budget. Stage timings are 5.44 s
for the pilot, 6.24 s for the reduced build, 311.81 s for CFR+, 14.26 s for the six
best-response replays, 19.46 s for the gate pilot, 94.14 s for the grid and 11.58 s for the
robustness battery. `make test` runs in about 20 s and `make verify` in about 6.3 s.

`artifacts/manifest.json` records master seed 20261129, the config digest, versions, commands,
timings, preregistration commit `4dc317b` and the SHA-256 of `surface.csv`. `surface.csv` holds
the 121 grid rows plus the H4 row; `h1_blocks.csv` holds the 50 per-block evaluation vectors
for the four H1 cells; `hypotheses.json` holds H1-H4 and the robustness results; the other
summaries and the eight figures are generated only from these inputs.
Determinism rests on the seed tree: deals use `SeedSequence([master_seed, 7101, block])`,
decisions use `SeedSequence([master_seed, 5501, cell_id, block])`, and blocks are merged by
cell id regardless of worker count. `surface.csv` and `cost_curve.csv` reproduce
byte-identically. `convergence.csv` is **not deterministic**: it carries a wall-clock `seconds`
column, so only its gains, values and iteration counts reproduce. `make verify` recomputes the
H1 interaction and its bootstrap interval from `h1_blocks.csv`, reruns all four H1 cells from
the committed seeds, checks the surface hash, and recomputes every H3 `D(c)`, the H2 counts and
the H4 gap. The committed smoke artifacts are an archival Phase-A run (manifest
`git_commit = 7565d29`, `prereg_commit = 09a1749`), not a run under the current
preregistration. `make report` regenerates the figures from the committed summaries; the only
remaining defect is the mis-binned `play_length.csv` grid histogram, which no figure uses
(`IMPROVEMENTS.md`).

## 9. Conclusion

What is established: a 121-cell response surface for the ruled 52-card game, with a resolved
interaction of 551.4 mb/game (95% CI 530.2 to 573.1) at n = 50 evaluation blocks; a shape in
which lying is pure downside, the premium over honesty is negative at all 110 cells with
`lambda > 0`, and its price peaks at intermediate call probabilities; a null interior-optimum
finding; a corner-degenerate asymmetry reported as untested rather than symmetric; a
play-length and cap-mass characterization; and a lower bound of 0.97 mb/game on the abstraction
profile's exploitability.

What is not established: any equilibrium, ε-Nash certificate, perfect-recall property or
convergence guarantee; any statement about human play or rational, counting or adaptive
challengers; any solution of the 52-card game or upper bound on its gap; and any claim that
lying pays. The interaction is a property of the frozen penalty-card variant. Within those
bounds, lying is a pure cost whose size depends on how often the opponent calls, and the
dependence is a hump.

## Reference list

1. McLeod, John. "Cheat / Bullshit / I Doubt It." Pagat.com, last updated 2020-05-20.
   https://www.pagat.com/beating/cheat.html (fetched 2026-11-30).
2. Kuhn, H. W. "A Simplified Two-Person Poker." In H. W. Kuhn and A. W. Tucker (eds.),
   *Contributions to the Theory of Games I*, Annals of Mathematics Studies 24, Princeton
   University Press, 1950. No DOI.
   https://sites.math.rutgers.edu/~zeilberg/akherim/PokerPapers/Kuhn1951.pdf (fetched
   2026-11-30).
3. Metzner, Amanda; Zwillinger, Daniel. "Kuhn Poker with Cheating and Its Detection."
   arXiv:2011.04450, 2020. DOI 10.48550/arXiv.2011.04450 (fetched 2026-11-30).
4. Zaciragic, Tarik; Plaat, Aske; Batenburg, K. Joost. "Analysis of Bluffing by DQN and CFR in
   Leduc Hold'em Poker." arXiv:2509.04125, 2025. DOI 10.48550/arXiv.2509.04125 (fetched
   2026-11-30).
5. Zinkevich, Martin; Johanson, Michael; Bowling, Michael; Piccione, Carmelo. "Regret
   Minimization in Games with Incomplete Information." *Advances in Neural Information
   Processing Systems 20* (NIPS 2007). No DOI (fetched 2026-11-30).
6. Tammelin, Oskari. "Solving Large Imperfect Information Games Using CFR+." arXiv:1407.5042,
   2014. DOI 10.48550/arXiv.1407.5042 (fetched 2026-11-30).
7. Lanctot, Marc; Lockhart, Edward; Lespiau, Jean-Baptiste; Zambaldi, Vinicius; et al.
   "OpenSpiel: A Framework for Reinforcement Learning in Games." arXiv:1908.09453, v6
   2020-09-26. DOI 10.48550/arXiv.1908.09453 (fetched 2026-11-30).
