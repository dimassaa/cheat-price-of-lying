"""The constructed policy family for the ruled 52-card game.

Revision 6 replaces the belief-posterior challenger with a fixed call
probability ``c`` (SPEC 3.4, R11).  The measured family is asymmetric and each
role carries exactly one parameter:

* the **liar** is the focal player.  It lies with probability ``lambda_param``
  on its own plays and never challenges;
* the **challenger** is the opponent.  It never electively lies and calls with
  probability ``c`` at each respond node.

The forced bluff (no card of the claimed rank) applies to both roles because
R5 leaves no other legal action.  The lie rule is deterministic in its card
choice once ``k`` and the lie/truth branch are drawn: non-matching cards are
shed first, lowest rank first, and an elective lie contains exactly one
non-matching card when the hand has one to spare.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .rules import CHALLENGE, PASS, RESP, State

K_PROBS = (0.5, 0.3, 0.15, 0.05)
UNIFORM_K_PROBS = (0.25, 0.25, 0.25, 0.25)
ROLES = ("liar", "challenger")


def k_cdf(max_k: int, probs: tuple[float, ...] = K_PROBS) -> np.ndarray:
    """CDF of the truncated claim-size distribution over 1..max_k."""
    p = np.asarray(probs[:max_k], dtype=np.float64)
    p = p / p.sum()
    return np.cumsum(p)


def choose_k(rng, kmax: int, max_k: int, probs: tuple[float, ...] = K_PROBS) -> int:
    if kmax < 1:
        raise ValueError("no legal claim size")
    cdf = k_cdf(min(kmax, max_k), probs)
    u = rng.random()
    return int(np.searchsorted(cdf, u, side="right")) + 1


def compose_play(hand, rank: int, k: int, lie: bool) -> tuple[int, ...]:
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


@dataclass
class Policy:
    """A single role's behavioural policy.

    Exactly one of ``lambda_param`` (liar) and ``c`` (challenger) is set.  The
    other role's decision is fixed: the liar passes at every respond node, and
    the challenger is honest on its own plays.  That is what "each role has one
    free parameter" means in SPEC 3.4.
    """

    role: str
    lambda_param: float | None = None
    c: float | None = None
    seed: int = 0
    _rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self):
        if self.role not in ROLES:
            raise ValueError(self.role)
        if (self.lambda_param is None) == (self.c is None):
            raise ValueError("exactly one of lambda_param and c must be set")
        if self.role == "liar" and self.lambda_param is None:
            raise ValueError("the liar carries lambda_param")
        if self.role == "challenger" and self.c is None:
            raise ValueError("the challenger carries c")
        self._rng = np.random.default_rng(self.seed)

    @property
    def call_probability(self) -> float:
        return 0.0 if self.c is None else float(self.c)

    @property
    def lie_probability(self) -> float:
        return 0.0 if self.lambda_param is None else float(self.lambda_param)

    def act(self, state: State, observation=None, rng=None) -> object:
        """Reference-engine action selection (tests and validation)."""
        rng = rng or self._rng
        if state.phase == RESP:
            # Only the challenger ever calls; the liar passes by construction.
            return CHALLENGE if rng.random() < self.call_probability else PASS

        r = state.rank
        hand = state.hands[state.to_move]
        a_r = hand[r]
        hsize = sum(hand)
        can_lie = a_r > 0 and hsize > a_r
        lie = bool(rng.random() < self.lie_probability) and can_lie
        if a_r == 0:
            lie = True
        max_k = _max_k(state)
        if a_r > 0 and not lie:
            kmax = min(hsize, a_r, max_k)
        else:
            kmax = min(hsize, max_k)
        if kmax < 1:
            # The engine represents R9a before asking for an action; this
            # branch is unreachable in the frozen tree.
            raise ValueError("no play action")
        k = choose_k(rng, kmax, max_k)
        return compose_play(hand, r, k, lie)


def make_policy(role: str, lambda_param: float | None = None,
                c: float | None = None, seed: int = 0) -> Policy:
    """Build a liar or challenger policy with exactly one free parameter."""
    if role == "liar":
        if lambda_param is None or c is not None:
            raise ValueError("the liar takes lambda_param only")
        return Policy(role="liar", lambda_param=float(lambda_param), seed=seed)
    if role == "challenger":
        if c is None or lambda_param is not None:
            raise ValueError("the challenger takes c only")
        return Policy(role="challenger", c=float(c), seed=seed)
    raise ValueError(role)


def _max_k(state: State) -> int:
    return 4 if len(state.hands[0]) >= 13 else 3
