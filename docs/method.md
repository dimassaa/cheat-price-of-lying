# Method — rules, model, and every modeling choice

This file records the implementation choices behind SPEC revision 4. Each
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

The lie rule is `one_nonmatching_min`: if the hand has at least one card of the
claimed rank, a lie plays `k` cards with exactly one non-matching card when
available, filling the rest with matching cards; if `a_r < k-1`, the number of
non-matching cards is `max(1, k-a_r)`. Matching cards are taken from rank `r`;
non-matching cards are shed lowest rank first. A truthful branch plays `k`
matching cards. `k` is drawn from {1,2,3,4} with probabilities
{.5,.3,.15,.05}, truncated to the hand and, on the truthful branch, to `a_r`.
This is in the config digest as `lie_composition = "one_nonmatching_min"`.

The challenge rule is the belief posterior of SPEC 3.4:

```
p_ge(k) = sum_{j=k}^{min(m_r,u)} C(m_r,j) C(N-m_r,u-j) / C(N,u)
p_0     = C(N-m_r,u) / C(N,u)
P(false | k) = [lambda_hat (1-p_0) + p_0]
               / [(1-lambda_hat) p_ge(k) + lambda_hat (1-p_0) + p_0]
```

with `u` the opponent's pre-play hand size (after-play hand size `h` plus the
claimed `k`), `N = deck - |challenger hand| - |challenger own pile|`, and
`m_r` the claimed-rank copies not known to the challenger. Publicly revealed
opponent cards are not subtracted: they remain candidates for the claim. The
value is precomputed into an `(N, m_r, u, k)` table; a decision is one index and
a few arithmetic operations. The policy challenges iff `P(false | k) >= tau_0`,
with `tau_0 = 0.50` fixed. `tau` is the suspicion level `lambda_hat`, not a
threshold.

Two boundaries are exact: `p_ge = 0` gives `P(false) = 1`, and
`lambda_hat = 1` gives `P(false) = 1`. The posterior is strictly increasing in
`lambda_hat` for `p_ge > 0`; `posterior_diagnostics()` and
`test_challenge_posterior_is_nondegenerate` assert the range and monotonicity.
O3 and O4 fix `lambda_hat` to the cell's lambda and differ only in counting; O6
uses a Beta posterior updated when it challenges and sees the cards; O1 never
calls and O2 always calls. O5 uses the projected `lambda_abs`/`tau_abs` and is
excluded from H4 as a mirror.

**Challenge accounting defects fixed in revision 5.** Phase A used the actor's
challenge parameters instead of the responder's (masked because every fixed
opponent had threshold 0.5), and computed `u` as the challenger's hand size
plus `k` rather than the opponent's pre-play hand size. Both are fixed here;
`test_cell_is_seat_symmetric` and `test_lie_rate_matches_target_within_2pct`
cover the responder path. The degeneracy gate of SPEC 4.5 is the guard that a
remaining surface defect cannot reach the campaign.

## 5. Projection

`src/cheat/mapping.py` computes the reach-weighted conditional lie rate per
seat and pooled, the realised lie rate, the challenge frequency and the forced
bluff check. `tau_abs` is the projected challenge frequency. The spec's
8-step bisection that maps a full-game challenge frequency to a threshold is
**not** implemented in Phase A; `tau_g` is the grid tau nearest the frequency.
Cost if wrong: the H4 marker and `|tau_g - tau_abs|` are approximate; the H4
gap itself is still measured at the grid tau. This is deferred in
`IMPROVEMENTS.md`.

## 6. Design and statistics

The full grid is 286 cells plus five H4 cells. Each block is a fixed set of
dealt hands; every cell plays both seat assignments on the same blocks. Blocks
0-49 train and 50-99 evaluate. `lambda*` is the training argmax; no post-hoc
argmax is used for the headline.

- Means: block means, then the equal-weight mean of the blocks used.
- CIs: paired block bootstrap, 10,000 resamples, bias-corrected percentile;
  Wilson intervals for challenge rates.
- H1: delta = floor_to_0.1(min(0.2, lambda*, 1-lambda*)); a corner is
  one-sided and no pooled confirmatory D is declared. `h1_delta` rejects a
  non-grid value such as 0.072.
- H2: paired 97.5% intervals within tau.
- H3: exact Spearman permutation over 720 orderings, exploratory.
- H4: descriptive; dropped if the point gap exceeds 20 mb.
- H5: paired bootstrap; a null is reported as a result.

**McNemar.** The spec's fixture fixes the helper at 1/32 for b=0, c=5, which
is the one-sided exact tail. The helper returns that tail; the analysis doubles
it for the two-sided test. This is a documented discrepancy with a textbook
two-sided McNemar, not a silent change.

## 7. Smoke and full modes

- Full: 100 blocks x 100 deals x 2 seats = 20,000 games per cell, 16-play
  reduced cap, 2,500 CFR+ iterations with a 330 s timeout, all eight figures.
- Smoke: 5 blocks x 10 deals x 2 seats = 100 games per cell, 12-play reduced
  cap, 250 iterations, two checkpoints (125 and 250), all eight figures and the
  full report path. The spec's 300-game smoke is not used because the
  full-game cells stall near the 200-play cap and the run would exceed three
  minutes on one core. This is a Phase A deviation recorded in the report; the
  smoke uses the same code path, seeds and estimators, only smaller n and cap.

The smoke prints no special claim; the report states its mode and n.

## 8. Determinism

Deals use `SeedSequence([master_seed, 7101, block])`; simulation decisions use
`SeedSequence([master_seed, 5501, cell_id, block])`. Each cell/block is
independent, and results are merged by cell id regardless of worker count.
`test_worker_count_invariance` compares 1 and 4 workers on a fixed cell set.
The manifest records the config digest (SHA-256 over the sorted JSON config),
versions, timings and the surface SHA-256.
