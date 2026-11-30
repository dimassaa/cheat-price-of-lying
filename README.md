# cheat-price-of-lying

**What does lying cost in the ruled 52-card game of Cheat, as a function of the liar's
lie rate and the challenger's call probability?**

*Measured price of lying in ruled two-player Cheat: a 121-cell lie-rate x call-probability
response surface with 95% CIs, and a lower bound on an abstraction's exploitability.*

## Headline

Lying is **never beneficial** in this design: the premium over honesty is negative at every
one of the 110 cells with `lambda_param > 0`, and every 95% interval excludes zero (n = 50
evaluation blocks, 10,000 games per cell; 1000 mb = 1 game). The interaction below is a
magnitude comparison, not evidence that lying pays at a low call probability: maximal lying
is 551.4 mb/game less costly against a challenger that calls 10% of the time than against
one that calls 90% (`I` = 551.4 mb/game, 95% CI 530.2 to 573.1).

The shape is the result. The cost of maximal lying is not monotone in the call probability:
it rises from 148.8 mb/game at `c = 0` to 1973.4 mb/game at `c = 0.5` and falls back to
1558.2 mb/game at `c = 1`.

The interior-optimum hypothesis (H2) is a **null**: the EV-maximising lie rate on the
training blocks is the honest corner `lambda*(c) = 0.0` at all 11 call probabilities, so
0 of 9 interior `c` levels have an interior optimum and 0 show a + to - reversal. The
over/under asymmetry (H3) is **corner-degenerate by construction**: every interior `c`
has `lambda* = 0`, `delta = 0`, and the two-sided contrast is undefined. The pooled
asymmetry is therefore not estimated; the committed `0.0` with CI [0, 0] is a sentinel,
not a measurement of symmetry. The one-sided convention is reported instead: over-lying
by one grid step costs 339.2 mb/game at `c = 0.1` (95% CI 292.0 to 389.2) and 428.0
mb/game at `c = 0.9` (95% CI 400.8 to 453.2).

No sentence in this repository claims that lying pays.

## What this is / what it is not

This is a **measurement over a constructed policy family** in one frozen rule variant:
two players, one 52-card deck, 26 cards each, the A-to-K rank cycle, 1-4 cards claimed per
turn, an endogenous challenge, the R7 penalty card and the 200-play R11 cap. The primary
object is a fully crossed 11 x 11 grid of policy cells: the liar's conditional lie rate
`lambda_param` crossed with the challenger's **fixed call probability** `c`. Each cell is
20,000 games (100 blocks x 100 deals x both seat assignments on shared deals) with 95%
confidence intervals. One off-grid H4 cell is measured at the CFR profile's own lie rate.

The challenger is a **behavioural opponent**, not a rational or Bayesian one. At every
respond node it calls with probability `c`, independent of the claim size, the pile, its
hand and the history. It has no belief, no posterior, no threshold and no learning. The
liar never challenges; the challenger never electively lies. A reader must not infer that
the surface describes optimal, equilibrium, or human play: it does not. No claim is made
about a rational challenger, an optimal call probability, or an equilibrium of the
challenge decision, and no number generalises to the 52-card game's equilibrium or to
human play.

The secondary CFR+ arm is **exploratory**. It solves an acknowledged 177,060-information-set 9-card
abstraction (3 ranks x 3 suits, 4/5 deal, 16-play cap) that also forgets the public-reveal
ledger. Its 2,500-iteration average profile is **exploitable by at least 0.97 mb/game**
(feasible-deviation gain `G` = 1.95 mb/game, reported as `G/2`). That number is a lower
bound on true exploitability: it exhibits one feasible deviation and replays its gain. It
is not an ε-Nash certificate, not an equilibrium, and not an upper bound; no perfect-recall claim
and no convergence guarantee is made. No number here bounds the 52-card game's
exploitability, value or lie rate from above.

Cap mass and play length are properties of the rule variant, reported per cell and never
used as a filter or gate. Mean cap mass over the 121 cells is 0.212; it rises from 0.000 at
`c = 0` to 0.602 at `c = 1`, and 23 cells exceed 50% (labelled `cap_dominated`, maximum
0.9981 at `lambda_param = 0.5, c = 1`). Those cells stay in every table and figure.

## Results

Primary estimand: `I = [EV(1.0,0.1) - EV(0.0,0.1)] - [EV(1.0,0.9) - EV(0.0,0.9)]`, the
excess value of maximal lying over never electively lying at a rare caller minus a
frequent caller, in mb/game. `n` is the number of paired evaluation blocks; each block is
100 deals played in both seat assignments.

| quantity | estimate | 95% CI | n | source |
|---|---|---|---|---|
| H1 interaction `I` | 551.4 mb/game | 530.2 to 573.1 | 50 blocks = 10,000 games/cell | `hypotheses.json` |
| H2 interior optima | 0 of 9 interior `c` | - | 50 blocks | `hypotheses.json` |
| H2 + to - reversals | 0 of 9 interior `c` | - | 50 blocks | `hypotheses.json` |
| H3 pooled asymmetry | not estimable (9 of 9 interior `c` dropped as corners) | - | 50 blocks | `hypotheses.json` |
| H3 one-sided over-lying cost at `c = 0.1` | 339.2 mb/game | 292.0 to 389.2 | 50 blocks | `hypotheses.json` |
| H3 one-sided over-lying cost at `c = 0.9` | 428.0 mb/game | 400.8 to 453.2 | 50 blocks | `hypotheses.json` |
| H4 point gap | 1817.5 mb/game, dropped under R3.6 | 1810.4 to 1824.7 | 50 blocks | `hypotheses.json` |
| CFR average-profile exploitability | at least 0.97 mb/game | deterministic | 2,500 iterations | `reduced_profile.json` |

The four H1 cells on the evaluation blocks are EV(0.0,0.1) = 546.8, EV(1.0,0.1) = -763.0,
EV(0.0,0.9) = 861.2 and EV(1.0,0.9) = -1000.0 mb/game. The single-contrast MDE at
n = 20,000 is 19.3 mb and the interaction MDE is 24.1 mb (pilot `sigma_d` = 0.9771); the
escalation to n = 40,000 was not triggered.

Robustness verdicts (all four preregistered): RB1 independent seed split **agrees**
(`I` = 558.6 vs 551.4); RB2 penalty off / 30-play cap **disagrees** (`I` = -796.4, sign
flip); RB3 median-of-blocks metric **agrees** (`I` = 540.0, argmax unchanged); RB4 uniform
claim size **agrees** (`I` = 943.5, argmax unchanged). The RB2 disagreement is the
strongest limitation and is not hidden: the sign of the interaction is a property of the
frozen penalty-card variant.

Figures: [`artifacts/figures/f3_surface.png`](artifacts/figures/f3_surface.png) is the
response surface; [`artifacts/figures/f4_interaction.png`](artifacts/figures/f4_interaction.png)
is the lie premium by call probability. Both are generated from the committed summaries.

## Reproduce

Reference machine: 12 logical cores, Linux, Python 3.12.14, numpy 2.5.5. Measured wall
times from the committed run: full **470.1 s** (12 workers, budget 900 s), smoke **63.4 s**
(2 workers, budget 180 s), `make verify` **0.7 s**, `make test` about **20 s**.

```bash
make setup      # uv venv --python 3.12 and install runtime/dev dependencies
make test       # pytest: rules, solver, statistics, determinism, headline, docs
make smoke      # scaled end-to-end run -> artifacts/smoke/, < 3 min
make gate       # authoritative 10,000-game/cell degeneracy pilot -> artifacts/gate.json
make full       # the campaign -> artifacts/, < 15 min on 12 cores
make verify     # recompute the headline, H3 numbers, H4 gap and surface hash
make report     # regenerate figures, report and explorer from committed summaries
```

Everything runs offline after setup. The packed artifact map:

- `artifacts/manifest.json` - seeds, config digest, versions, commands, timings,
  preregistration commit `4dc317b`, surface SHA-256.
- `artifacts/summaries/surface.csv` - 121 grid rows plus the H4 row; EV with CIs,
  realised lie and call rates, pile size, play length, cap mass.
- `artifacts/summaries/hypotheses.json` - H1-H4, the `P_lambda(c)` profile, robustness.
- `artifacts/summaries/cost_curve.csv`, `br.csv`, `convergence.csv`,
  `reduced_profile.json`, `pilot.json`, `timings.json`, `decisive.csv`,
  `validation.csv`, `play_length.csv`, `reduced_strategy.csv`.
- `artifacts/figures/` - 300 dpi figures generated only from the summaries:
  [`f1_convergence.png`](artifacts/figures/f1_convergence.png),
  [`f2_reduced_strategy.png`](artifacts/figures/f2_reduced_strategy.png),
  [`f3_surface.png`](artifacts/figures/f3_surface.png),
  [`f4_interaction.png`](artifacts/figures/f4_interaction.png),
  [`f5_exploitability.png`](artifacts/figures/f5_exploitability.png),
  [`f6_asymmetry.png`](artifacts/figures/f6_asymmetry.png),
  [`f7_engine_validation.png`](artifacts/figures/f7_engine_validation.png),
  [`f8_play_length.png`](artifacts/figures/f8_play_length.png).
- `reports/index.html` - self-contained static report; `reports/explorer.html` - the
  interactive surface explorer, with `reports/explorer_fallback.png`.

Byte-identical reproduction is the claim for `surface.csv`, `cost_curve.csv` and
`convergence.csv`; `make verify` re-runs one headline cell from the committed seed tree
and checks the committed surface SHA-256.

## Limitations

1. **The challenger is behavioural and cannot learn or count.** It calls with a fixed
   probability and ignores the claim, the pile, its hand and the history. The interaction
   is a property of this one-parameter family; it makes no claim about adaptive,
   Bayesian, counting or rational challengers.
2. **The rule variant carries the result.** The penalty card and the 200-play cap are
   disclosed additions. With the penalty off and a 30-play cap the sign of `I` flips
   (RB2), and at high `c` the cap binds heavily: mean cap mass is 0.602 at `c = 1` and
   23 of 121 cells are cap-dominated. Part of the surface is therefore a statement about
   a capped game.
3. **The best-response and abstraction numbers are lower bounds.** The in-class best
   responses are restricted to the 121-policy class P, and the selected cell is
   selection-biased; the CFR number is a feasible-deviation gain on a 9-card abstraction,
   not a certificate and not a solve. The H4 projection fails descriptively by
   1817.5 mb/game and is dropped; no claim here generalises to the 52-card game's
   equilibrium or to human play.

## Links

- [ARTICLE.md](ARTICLE.md) - the mini-paper.
- [docs/preregistration.md](docs/preregistration.md) - hypotheses, estimands, split and
  stopping rules, frozen before the campaign.
- [docs/results.md](docs/results.md) - every experiment, command, seed, n, timing and
  output file, with the traceability table.
- [docs/method.md](docs/method.md) - rules and every modelling choice with its cost.
- [docs/references.md](docs/references.md) - seven verified references with fetch dates.
- [LICENSE](LICENSE) - MIT, copyright DimAss, 2026.
