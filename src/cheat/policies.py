"""The constructed policy family for the ruled 52-card game.

A policy is a lie rule plus a challenge rule (SPEC 3.4).  The lie rule is
deterministic in its card choice once ``k`` and the lie/truth branch are drawn:
non-matching cards are shed first, lowest rank first, and a lie contains
exactly one non-matching card when the hand has one to spare.

The challenge rule is a belief about the opponent's conditional lie rate
``lambda_hat``, not the combinatorial prior alone.  Conditioning on the
observed claim size, the posterior that the claim is false is

    P(false | k) = [lambda_hat (1-p_0) + p_0]
                   / [(1-lambda_hat) p_ge(k) + lambda_hat (1-p_0) + p_0],

where ``p_ge(k)`` is the hypergeometric tail ``P(a_r >= k)`` over the unknown
pool of ``N`` cards and ``p_0 = P(a_r = 0)``.  ``p_ge`` and ``p_0`` are
precomputed at import into a ``(N, m_r, u, k)`` table, so a decision is one
array index and a few arithmetic operations; ``math.comb`` never runs on the
decision path.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import comb
from typing import Sequence

import numpy as np

from .rules import CHALLENGE, PASS, PLAY, RESP, State, _highest_rank

K_PROBS = (0.5, 0.3, 0.15, 0.05)
OPPONENTS = ("O1", "O2", "O3", "O4", "O5", "O6")
TAU_0 = 0.50

# Bounds cover the 52-card game (N <= 52, four copies, u <= 26, k <= 4) and
# the 9-card reduced game.  The table holds 53 * 5 * 27 * 5 = 35,775 cells.
_TABLE_N = 52
_TABLE_M = 4
_TABLE_U = 26
_TABLE_K = 4


def _build_posterior_table():
    """Precompute the hypergeometric tail and the zero-count probability."""
    p_ge = np.zeros((_TABLE_N + 1, _TABLE_M + 1, _TABLE_U + 1, _TABLE_K + 1),
                    dtype=np.float64)
    p_0 = np.zeros((_TABLE_N + 1, _TABLE_M + 1, _TABLE_U + 1),
                   dtype=np.float64)
    for n_pool in range(1, _TABLE_N + 1):
        for m_r in range(_TABLE_M + 1):
            if m_r > n_pool:
                continue
            for u in range(_TABLE_U + 1):
                if u > n_pool:
                    continue
                total = comb(n_pool, u)
                if total == 0:
                    continue
                p_0[n_pool, m_r, u] = (
                    comb(n_pool - m_r, u) / total if n_pool - m_r >= u else 0.0
                )
                for k in range(1, _TABLE_K + 1):
                    tail = 0.0
                    for j in range(k, min(m_r, u) + 1):
                        tail += comb(m_r, j) * comb(n_pool - m_r, u - j)
                    p_ge[n_pool, m_r, u, k] = tail / total
    return p_ge, p_0


_P_GE, _P_0 = _build_posterior_table()


def posterior_from_terms(p_ge, p_0, lambda_hat):
    """Apply the section 3.4 posterior to precomputed likelihoods."""
    false_likelihood = lambda_hat * (1.0 - p_0) + p_0
    denom = (1.0 - lambda_hat) * p_ge + false_likelihood
    if np.isscalar(denom):
        return 1.0 if denom <= 0.0 else float(false_likelihood / denom)
    safe = np.where(denom > 0.0, denom, 1.0)
    return np.where(denom > 0.0, false_likelihood / safe, 1.0)


def _clip_index(value: int, upper: int) -> int:
    return int(min(max(value, 0), upper))


def challenge_posterior(k: int, m_r: int, u: int, n_pool: int,
                        lambda_hat: float) -> float:
    """P(the claim is false | k, m_r, u, N, lambda_hat), SPEC 3.4.

    ``m_r`` is the count of claimed-rank copies not known to the challenger,
    ``u`` the opponent's pre-play hand size, ``n_pool`` the unknown pool size
    ``deck - |own hand| - |own pile contribution|``.  Invalid combinations
    (``k > m_r`` or ``k > u``) are impossible claims and return 1.
    """
    lam = float(min(max(lambda_hat, 0.0), 1.0))
    kk = _clip_index(k, _TABLE_K)
    if k > m_r or k > u:
        return 1.0
    mm = _clip_index(m_r, _TABLE_M)
    uu = _clip_index(u, _TABLE_U)
    nn = _clip_index(n_pool, _TABLE_N)
    return posterior_from_terms(_P_GE[nn, mm, uu, kk], _P_0[nn, mm, uu], lam)


def challenge_posterior_array(k, m_r, u, n_pool, lambda_hat):
    """Vectorised lookup used by the tournament; no combination sums."""
    kk = np.clip(k, 0, _TABLE_K)
    mm = np.clip(m_r, 0, _TABLE_M)
    uu = np.clip(u, 0, _TABLE_U)
    nn = np.clip(n_pool, 0, _TABLE_N)
    p_ge = _P_GE[nn, mm, uu, kk]
    p_0 = _P_0[nn, mm, uu]
    lam = np.clip(lambda_hat, 0.0, 1.0)
    return posterior_from_terms(p_ge, p_0, lam)


def posterior_diagnostics() -> dict:
    """Posterior range and monotonicity over a fixture grid.

    This is the quantity the degeneracy gate reads for G5 and the one
    ``test_challenge_posterior_is_nondegenerate`` asserts.
    """
    fixtures = ((1, 4, 26, 52), (2, 4, 26, 52), (1, 3, 5, 9))
    lams = [i / 20.0 for i in range(21)]
    values = []
    monotone = True
    for k, m_r, u, n_pool in fixtures:
        row = [challenge_posterior(k, m_r, u, n_pool, lam) for lam in lams]
        values.append(row)
        monotone = monotone and all(row[i] < row[i + 1] for i in range(len(row) - 1))
    flat = [v for row in values for v in row]
    in_range = [v for v in flat if 0.05 <= v <= 0.95]
    return {
        "distinct": len({round(v, 6) for v in in_range}),
        "min": float(min(flat)),
        "max": float(max(flat)),
        "monotone": bool(monotone),
        "values": [[round(v, 6) for v in row] for row in values],
        "lambda_grid": lams,
    }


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


@dataclass
class Policy:
    kind: str
    lambda_param: float
    tau: float
    tau_0: float = TAU_0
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

    def _belief(self) -> float:
        if self.kind == "O6":
            return self.lambda_hat
        if self.kind == "O5":
            return self.tau
        return self.lambda_param

    def act(self, state: State, observation=None, rng=None) -> object:
        """Reference-engine action selection (used by tests and validation)."""
        rng = rng or self._rng
        if state.phase == RESP:
            if self.kind == "O1":
                return PASS
            if self.kind == "O2":
                return CHALLENGE
            actor, cards = state.pending
            r = state.rank
            challenger = state.to_move
            own = state.hands[challenger]
            own_pile = state.piles[challenger]
            k = sum(cards)
            u = sum(state.hands[actor]) + k
            n_pool = _total_cards(state) - sum(own) - sum(own_pile)
            m_r = _deck_copies(state) - own[r] - own_pile[r]
            if not self.counting:
                m_r = _deck_copies(state)
            m_r = min(m_r, n_pool)
            p_false = challenge_posterior(k, m_r, u, n_pool, self._belief())
            return CHALLENGE if p_false >= self.tau_0 else PASS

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


def make_policy(kind: str, lambda_param: float, tau: float, tau_0: float = TAU_0,
                seed: int = 0, *, counting: bool | None = None,
                beta_prior: float = 1.0) -> Policy:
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
        tau_0=float(tau_0),
        seed=seed,
        counting=counting,
        beta_a=beta_prior,
        beta_b=beta_prior,
    )


def _deck_copies(state: State) -> int:
    # The full game has four copies of each rank; the reduced game three.
    return 4 if len(state.hands[0]) >= 13 else 3


def _total_cards(state: State) -> int:
    return 52 if len(state.hands[0]) >= 13 else 9


def _max_k(state: State) -> int:
    return 4 if len(state.hands[0]) >= 13 else 3
