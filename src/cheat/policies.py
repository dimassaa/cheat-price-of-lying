"""The constructed policy family for the ruled 52-card game.

A policy is a lie rule plus a challenge rule (SPEC 3.4).  The lie rule is
deterministic in its card choice once ``k`` and the lie/truth branch are drawn:
non-matching cards are shed first, lowest rank first, and a lie contains
exactly one non-matching card when the hand has one to spare.

The challenge rule is the stated-pool heuristic of SPEC 3.4, not an exact
posterior.  Its error against brute force on the 9-card game is measured in
``tests/test_policies.py`` rather than assumed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import comb
from typing import Sequence

import numpy as np

from .rules import CHALLENGE, PASS, PLAY, RESP, State, _highest_rank

K_PROBS = (0.5, 0.3, 0.15, 0.05)
OPPONENTS = ("O1", "O2", "O3", "O4", "O5", "O6")


def k_cdf(max_k: int) -> np.ndarray:
    """CDF of the truncated claim-size distribution over 1..max_k."""
    probs = np.asarray(K_PROBS[:max_k], dtype=np.float64)
    probs = probs / probs.sum()
    return np.cumsum(probs)


def choose_k(rng, kmax: int, max_k: int) -> int:
    if kmax < 1:
        raise ValueError("no legal claim size")
    cdf = k_cdf(min(kmax, max_k))
    u = rng.random()
    return int(np.searchsorted(cdf, u, side="right")) + 1


def compose_play(hand: Sequence[int], rank: int, k: int, lie: bool) -> tuple[int, ...]:
    """Deterministic card choice for a claim of ``k`` cards at ``rank``."""
    ranks = len(hand)
    a_r = hand[rank]
    if lie:
        need_m = max(1, k - a_r)
        need_match = k - need_m
    else:
        need_m = 0
        need_match = k
    played = [0] * ranks
    played[rank] = min(need_match, hand[rank])
    remaining = need_m
    for j in range(ranks):
        if j == rank:
            continue
        take = min(remaining, hand[j])
        played[j] = take
        remaining -= take
        if remaining == 0:
            break
    assert sum(played) == k, (hand, rank, k, lie, played)
    return tuple(played)


def posterior_false(
    *,
    own_hand_r: int,
    own_pile_r: int,
    opponent_hand_after: int,
    k: int,
    deck_copies: int,
    lambda_hat: float,
    counting: bool = True,
) -> float:
    """P(claim false) under the stated-pool heuristic."""
    m_r = deck_copies - own_hand_r - own_pile_r if counting else deck_copies
    u = opponent_hand_after + k
    m_r = min(m_r, u)
    if u < k or m_r < k:
        ratio = 0.0
    else:
        ratio = comb(m_r, k) / comb(u, k)
    p_true = (1.0 - lambda_hat) * ratio
    return float(min(1.0, max(0.0, 1.0 - p_true)))


@dataclass
class Policy:
    kind: str
    lambda_param: float
    tau: float
    seed: int = 0
    counting: bool = True
    beta_a: float = 1.0
    beta_b: float = 1.0
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self):
        self._rng = np.random.default_rng(self.seed)

    @property
    def lambda_hat(self) -> float:
        return self.beta_a / (self.beta_a + self.beta_b)

    def observe_claim(self, was_false: bool) -> None:
        """O6 updates its Beta posterior only when it sees the cards."""
        if self.kind != "O6":
            return
        if was_false:
            self.beta_a += 1.0
        else:
            self.beta_b += 1.0

    def act(self, state: State, observation=None, rng=None) -> object:
        """Reference-engine action selection (used by tests and validation)."""
        rng = rng or self._rng
        if state.phase == RESP:
            actor, cards = state.pending
            r = state.rank
            challenger = state.to_move
            own = state.hands[challenger]
            own_pile = state.piles[challenger]
            opp_after = sum(state.hands[actor])
            lam_hat = self.lambda_hat if self.kind == "O6" else self.lambda_param
            p_false = posterior_false(
                own_hand_r=own[r],
                own_pile_r=own_pile[r],
                opponent_hand_after=opp_after,
                k=sum(cards),
                deck_copies=_deck_copies(state),
                lambda_hat=lam_hat,
                counting=self.counting,
            )
            return CHALLENGE if p_false >= self.tau else PASS

        r = state.rank
        hand = state.hands[state.to_move]
        a_r = hand[r]
        hsize = sum(hand)
        can_lie = a_r > 0 and hsize > a_r
        lie = bool(rng.random() < self.lambda_param) and can_lie
        if a_r == 0:
            lie = True
        kmax = min(hsize, a_r, _max_k(state)) if (a_r > 0 and not lie) else min(hsize, _max_k(state))
        if kmax < 1:
            # The engine represents R9a before asking for an action; this
            # branch is unreachable in the frozen tree.
            raise ValueError("no play action")
        k = choose_k(rng, kmax, _max_k(state))
        return compose_play(hand, r, k, lie)


def make_policy(kind: str, lambda_param: float, tau: float, seed: int = 0,
                *, counting: bool | None = None, beta_prior: float = 1.0) -> Policy:
    if kind not in ("focal",) + OPPONENTS:
        raise ValueError(kind)
    if kind == "O1":
        tau = 2.0
    elif kind == "O2":
        tau = 0.0
    elif kind in ("O3", "O4", "O6"):
        tau = 0.5
    if counting is None:
        counting = kind != "O3"
    return Policy(
        kind=kind,
        lambda_param=float(lambda_param),
        tau=float(tau),
        seed=seed,
        counting=counting,
        beta_a=beta_prior,
        beta_b=beta_prior,
    )


def _deck_copies(state: State) -> int:
    # The full game has four copies of each rank; the reduced game three.
    return 4 if len(state.hands[0]) >= 13 else 3


def _max_k(state: State) -> int:
    return 4 if len(state.hands[0]) >= 13 else 3


def exact_posterior_false(
    *,
    own_hand: Sequence[int],
    own_pile: Sequence[int],
    opponent_hand_after: int,
    rank: int,
    k: int,
    deck_copies: int,
    lambda_hat: float,
    total_cards: int,
) -> float:
    """Exact posterior under the same uniform-k-subset model.

    Enumerates every opponent pre-play hand of size ``u = after + k`` from the
    cards the challenger cannot see.  The heuristic replaces
    ``E[C(a_r, k)]`` by ``C(E[a_r], k)``; this function measures that
    Jensen-gap on a clean fixture (the opponent's face-down pile is empty, so
    the pool is exactly the opponent's pre-play hand).
    """
    pool = [deck_copies - own_hand[j] - own_pile[j] for j in range(len(own_hand))]
    u = opponent_hand_after + k
    weights = []

    def rec(j, left, ways, match):
        if j == len(pool):
            if left == 0:
                weights.append((ways, match))
            return
        for c in range(min(pool[j], left) + 1):
            rec(j + 1, left - c, ways * comb(pool[j], c),
                match + (c if j == rank else 0))

    rec(0, u, 1, 0)
    total = sum(w for w, _ in weights)
    if total == 0:
        return 1.0
    p_true = 0.0
    for ways, match in weights:
        if match >= k:
            p_true += (ways / total) * (1.0 - lambda_hat) * (
                comb(match, k) / comb(u, k)
            )
    return float(1.0 - p_true)
