# References

Seven sources, all used in the argument. Every entry was fetched and checked on
2026-11-29 and re-checked on 2026-11-30 (HTTP 200); the date and status are recorded per
entry. No citation is from memory and every listed source is confirmed.

1. **[verified 2026-11-29; re-checked 2026-11-30, HTTP 200, text/html]** McLeod, John.
   "Cheat / Bullshit / I Doubt It." Pagat.com, last updated 2020-05-20.
   https://www.pagat.com/beating/cheat.html
   Used for: the deal ("all the cards are dealt out"), the A-to-K rank cycle, the
   forced play when a player holds no card of the claimed rank, the challenge resolution,
   and the win condition. The frozen R1-R14 variant and its two disclosed deviations are
   ours, not Pagat's.

2. **[verified 2026-11-29; re-checked 2026-11-30, HTTP 200, application/pdf]** Kuhn,
   H. W. "A Simplified Two-Person Poker." In H. W. Kuhn and A. W. Tucker (eds.),
   *Contributions to the Theory of Games I*, Annals of Mathematics Studies 24, Princeton
   University Press, 1950. No DOI.
   https://sites.math.rutgers.edu/~zeilberg/akherim/PokerPapers/Kuhn1951.pdf
   Used for: the canonical result that bluffing has value in a betting game with at most
   two decisions per player. It gives no prediction for Cheat, where the bluff is a claim
   about card identity and the penalty is a pile of cards.

3. **[verified 2026-11-29; re-checked 2026-11-30, HTTP 200, text/html]** Metzner,
   Amanda; Zwillinger, Daniel. "Kuhn Poker with Cheating and Its Detection."
   arXiv:2011.04450 [cs.GT], submitted 2020-11-09. DOI 10.48550/arXiv.2011.04450.
   https://arxiv.org/abs/2011.04450
   Used for: cheating plus an exogenous, probabilistic detection mechanism in Kuhn poker.
   The challenge there is not an endogenous decision on the visible state, and the game is
   not Cheat's shedding game.

4. **[verified 2026-11-29; re-checked 2026-11-30, HTTP 200, text/html]** Zaciragic,
   Tarik; Plaat, Aske; Batenburg, K. Joost. "Analysis of Bluffing by DQN and CFR in Leduc
   Hold'em Poker." arXiv:2509.04125 [cs.AI], submitted 2025-09-04.
   DOI 10.48550/arXiv.2509.04125. https://arxiv.org/abs/2509.04125
   Used for: measuring bluffing behaviour of DQN and CFR in a simplified poker. It
   measures bluff rates in Leduc, not in Cheat, and does not model a challenge decision.

5. **[verified 2026-11-29; re-checked 2026-11-30, HTTP 200, text/html]** Zinkevich,
   Martin; Johanson, Michael; Bowling, Michael; Piccione, Carmelo. "Regret Minimization in
   Games with Incomplete Information." *Advances in Neural Information Processing
   Systems 20* (NIPS 2007). No DOI.
   https://proceedings.neurips.cc/paper/2007/hash/08d98638c6fcd194a4b1e6992063e944-Abstract.html
   Used for: counterfactual regret minimization. Its average-strategy regret bound is not
   invoked here; the exploratory arm makes no rate or convergence claim.

6. **[verified 2026-11-29; re-checked 2026-11-30, HTTP 200, text/html]** Tammelin,
   Oskari. "Solving Large Imperfect Information Games Using CFR+." arXiv:1407.5042
   [cs.GT], submitted 2014-07-18. DOI 10.48550/arXiv.1407.5042.
   https://arxiv.org/abs/1407.5042
   Used for: the CFR+ update used in the exploratory arm. No convergence guarantee is
   claimed for the 177,060-information-set abstraction.

7. **[verified 2026-11-29; re-checked 2026-11-30, HTTP 200, text/html]** Lanctot, Marc;
   Lockhart, Edward; Lespiau, Jean-Baptiste; Zambaldi, Vinicius; et al. "OpenSpiel: A
   Framework for Reinforcement Learning in Games." arXiv:1908.09453 [cs.LG], v6
   2020-09-26. DOI 10.48550/arXiv.1908.09453. https://arxiv.org/abs/1908.09453
   Used for: the exploitability metric and the algorithmic baseline. Our reported scalar
   is `G/2` from a feasible-deviation gain, not OpenSpiel's exact best-response
   exploitability.

## Search note

On 2026-11-29, searches over arXiv, Google Scholar and the web for "Cheat card game
equilibrium", "Bullshit card game game theory", "I doubt it card game analysis" and
"bluffing shedding game equilibrium" returned no paper that solves or simulates Cheat.
The article states this as a result of that search, not as a proof of non-existence.
