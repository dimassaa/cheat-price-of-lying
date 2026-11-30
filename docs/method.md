# Method — rules, model, and every modeling choice

This file records the implementation choices behind SPEC revision 6. Each
choice that the spec fixes is stated with the cost if it is wrong.

## 1. Rule engine (R1-R14)

The engine is `src/cheat/rules.py`. A state is
`(hands, piles, rank, to_move, claims, plays, ledger, phase, pending)`.
`phase` and `pending` are representation fields: a respond node must know which
cards are being challenged, and a play node does not. Neither is part of the
section 3.3 information-set key. The ledger `L` is recorded and used by the
full-game diagnostics; it is not an infoset separator in the reduced game.

The R7 penalty card is taken from the liar's hand **after** taking the pile,
highest rank first. The R9 win is checked after the challenge window closes:
an empty hand wins on an unchallenged or truthful final play; a false final
play does not win. R9a (empty hand at the start of a turn) is a safety rule
that does not fire in the frozen tree (`empty_wins = 0` at build time). The
R11 cap is checked at play nodes; the response to the last allowed play is
still resolved.

**Penalty/cap necessity.** Without the penalty, both players can play one card
as a false claim and always challenge. The liar takes their own card back, the
rank advances, and after `lcm(ranks, 2)` plays the board repeats: 26 plays in
the full game, 6 in the reduced game. `test_no_penalty_loop` asserts this. With
the penalty, the liar gives one card per cycle, so the one-card loop cannot
repeat; the cap terminates all remaining paths (`test_cap_terminates_all_paths`).

**Deal.** Reduced: 3 ranks x 3 suits, seat 0 = 4, seat 1 = 5, 12 rank-count
deals with hypergeometric weights. The first mover is short by one card; this
is the deal that reproduces the frozen counts. `test_deal_is_4_5` fails if the
deal is changed to 5/4. Full: 26/26.

## 2. Reduced-game enumeration

`src/cheat/reduced.py` enumerates the rank-count DAG with the key
`(kind, H0, H1, C0, C1, r, n, s, extra)`. Nodes are PLAY/RESP decision states;
win-terminal leaves are not nodes; cap-terminal PLAY nodes are. The measured
counts are 673,857 nodes at the 16-play cap, 177,060 information sets with `n`,
95,524 without `n`, and 15,153 cap-terminal play nodes. These are structural
checksums, not results.

The information-set key is
`(kind, player, Hp, Cp, s, r, |H0|, |H1|, n)`. The abstraction deliberately
does not condition on the public-reveal ledger; that is the acknowledged
coarsening and it is asserted in `test_ledger_coarsening_is_documented`. The
gap to the finer ledger game is one-sided; the computed number is a lower
bound, never an upper bound.

## 3. CFR+ and the reported bound

`src/cheat/cfr.py` runs simultaneous-update CFR+ over the node DAG. Regrets and
average strategies live on information sets and are aggregated over all nodes
in the set. Chance is the 12 weighted deal roots, so the solver has no
sampling variance. The average uses linear weights from `avg_start`:
`w_t = max(0, t - avg_start + 1)`.

`src/cheat/br.py` constructs one information-set-consistent behavioural
deviation by a reverse-topological argmax and **replays** it. The reported
`G = g_0 + g_1` is therefore the gain of a feasible strategy, hence a lower
bound on true exploitability. It is not a certificate and not an upper bound.
`test_lower_bound_below_true_exploitability_on_imperfect_recall_fixture` builds
a forgetful game in which a per-node clairvoyant deviation gains 0.25 while the
feasible behavioural deviation gains 0; this is the direction test.

No perfect-recall property is claimed and no CFR convergence rate is invoked.
No perfect-recall property is needed for the "at least" phrasing to remain
valid and conservative.

## 4. Full-game policy family

The measured family is the revision-6 **asymmetric two-role profile** of
SPEC 3.4. Each role carries one parameter:

- The **liar** is the focal player. On its own plays it lies with probability
  `lambda_param`; at its respond nodes it always passes.
- The **challenger** is the opponent. On its own plays it is honest (it never
  electively lies); at its respond nodes it calls with probability `c`.

Both roles carry the forced bluff when they hold no card of the claimed rank,
because R5 gives no other legal action. `make_policy(role, lambda_param, c,
seed)` enforces exactly one parameter per role. The tournament applies the same
roles directly in vectorised form; `Policy.act` is the reference path used by
the tests and the engine-validation fixture.

The lie rule is `one_nonmatching_min`: if the hand has at least one card of the
claimed rank, a lie plays `k` cards with exactly one non-matching card when
available, filling the rest with matching cards; if `a_r < k-1`, the number of
non-matching cards is `max(1, k-a_r)`. Matching cards are taken from rank `r`;
non-matching cards are shed lowest rank first. A truthful branch plays `k`
matching cards. `k` is drawn from {1,2,3,4} with probabilities {.5,.3,.15,.05},
truncated to the hand and, on the truthful branch, to `a_r`. This is in the
config digest as `lie_composition = "one_nonmatching_min"`.

**The frontier was considered and rejected.** Neither role uses a belief, a
posterior, a suspicion level or a decision threshold. The revision-5
posterior-threshold rule is documented in SPEC 3.4 only as a rejected
alternative: at the opening the unknown pool equals the opponent's hand, the
posterior collapses to `lambda_hat`, and any threshold at or below 0.50 calls
every possible claim. Phase A2 measured challenge rate 1.0 at four of six
suspicion levels and cap mass 0.942. No test asserts the posterior and no
manifest field carries it. Cost of the behavioural restriction: the study says
nothing about counting, adaptive, Bayesian or rational challengers, and no
equilibrium of the challenge decision is computed.

The realised challenger call frequency is reported per cell as `c_realised`
(and `challenge_rate`); `test_call_rate_matches_target_within_2pct` asserts it
tracks `c` at 0.1, 0.5 and 0.9 within 2 pp and is exactly 0 and 1 at the
boundary cells. This is the direct behavioural check that replaces the
posterior-monotonicity proof of revision 5.

## 5. Projection

`src/cheat/mapping.py` computes the reach-weighted conditional lie rate per
seat and pooled, the realised lie rate, the challenge frequency and the forced
bluff check. `c_abs` is the projected call frequency. The H4 cell evaluates the
run-time pooled `lambda_abs` at `c_g`, the grid c nearest `c_abs`, and reports
`|c_g - c_abs|`. There is no bisection and no inverse mapping: the projected
call frequency is already on the same scale as `c`. Cost if wrong: the H4
reference point is a moment projection, not a strategy isomorphism; it is
labelled a reference in every figure and table.

## 6. Design and statistics

The full grid is 121 cells plus one H4 cell. Each block is a fixed set of dealt
hands; every cell plays both seat assignments on the same blocks. Blocks 0-49
train and 50-99 evaluate. `lambda*(c)` is the training argmax; no post-hoc
argmax is used for the headline.

- Means: block means, then the equal-weight mean of the blocks used.
- CIs: paired block bootstrap, 10,000 resamples, bias-corrected percentile;
  Wilson intervals for challenge rates.
- H1: the four-cell interaction `I`, with all four cells re-read in every
  bootstrap replicate.
- H2: adjacent-difference sign counts with a +/-5 mb deadband; 97.5% intervals
  within a c.
- H3: `delta = floor_to_0.1(min(0.2, lambda*, 1-lambda*))`; a corner is
  one-sided and dropped from the pooled mean. `h3_delta` rejects a non-grid
  value such as 0.072.
- H4: descriptive; dropped if the point gap exceeds 20 mb.

**McNemar.** The spec's fixture fixes the helper at 1/32 for b=0, c=5, which
is the one-sided exact tail. The helper returns that tail; the analysis doubles
it for the two-sided test. This is a documented discrepancy with a textbook
two-sided McNemar, not a silent change.

## 7. Smoke and full modes

- Full: 100 blocks x 100 deals x 2 seats = 20,000 games per cell, 16-play
  reduced cap, 2,500 CFR+ iterations with a 330 s timeout, 121 cells plus the
  H4 cell, the 10,000-game/cell gate pilot, all eight figures.
- Smoke: 10 blocks x 10 deals x 2 seats = 200 games per cell, 12-play reduced
  cap, 250 iterations, two checkpoints (125 and 250), all eight figures and the
  full report path. The spec's smoke n is 100 games/cell; Phase A uses 200 so
  the advisory three-predicate gate is not pure noise. The same code path,
  seeds and estimators are used; only n, the cap and the iteration count differ.
  This is recorded in `IMPROVEMENTS.md`.

The smoke prints no special claim; the report states its mode and n. The gate
pilot writes `artifacts/gate.json`; the smoke writes `artifacts/smoke/gate.json`.

## 8. Determinism

Deals use `SeedSequence([master_seed, 7101, block])`; simulation decisions use
`SeedSequence([master_seed, 5501, cell_id, block])`. Each cell/block is
independent, and results are merged by cell id regardless of worker count.
`test_worker_count_invariance` compares 1 and 4 workers on a fixed cell set.
The manifest records the config digest (SHA-256 over the sorted JSON config),
versions, timings and the surface SHA-256.
