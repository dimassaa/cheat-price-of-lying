"""Policy-family and projection checks (Task 4)."""
from __future__ import annotations

import numpy as np
import pytest

from cheat.design import grid_cells, h1_delta, h4_cells
from cheat.mapping import project_profile
from math import comb

import cheat.policies as policies
from cheat.policies import (
    CHALLENGE,
    PASS,
    Policy,
    challenge_posterior,
    compose_play,
    make_policy,
)
from cheat.reduced import build_reduced
from cheat.rules import FULL, REDUCED, Game
from cheat.cfr import uniform_strategy
from cheat.tournament import CellSpec, make_deals, simulate_block


def _playout(policy_a: Policy, policy_b: Policy, game: Game, seed: int):
    rng = np.random.default_rng(seed)
    state = game.initial_states()[0]
    seen = 0
    while not game.is_terminal(state):
        policy = policy_a if state.to_move == 0 else policy_b
        action = policy.act(state, None, rng)
        assert action in game.legal_actions(state)
        state = game.step(state, action)
        seen += 1
        assert seen < 500
    return state


def test_policy_never_plays_illegal_card():
    game = Game(REDUCED)
    a = make_policy("focal", 0.5, 0.4, seed=1)
    b = make_policy("O4", 0.5, 0.5, seed=2)
    for seed in range(5):
        _playout(a, b, game, seed)


def test_lie_rate_matches_target_within_2pct():
    deals = make_deals(REDUCED, 20261129, 1, 2000)
    for lam in (0.2, 0.8):
        cell = CellSpec(1, "O1", lam, 2.0)  # neither side ever calls
        r = simulate_block(REDUCED, cell, *deals[0], block_id=0, master_seed=20261129)
        assert abs(r["lambda_conditional"] - lam) <= 0.02, (lam, r["lambda_conditional"])


def test_lie_composition_is_one_nonmatching_when_available():
    hand = (2, 2, 1)
    played = compose_play(hand, 0, 2, True)
    assert sum(played) == 2
    assert played[0] == 1
    assert sum(played[1:]) == 1
    truth = compose_play(hand, 0, 2, False)
    assert truth == (2, 0, 0)


def test_adaptive_policy_converges_to_opponent_lie_rate():
    p = make_policy("O6", 0.5, 0.5, seed=3)
    rng = np.random.default_rng(4)
    for _ in range(4000):
        p.observe_claim(bool(rng.random() < 0.3))
    assert abs(p.lambda_hat - 0.3) <= 0.04


def test_cell_is_seat_symmetric():
    # With identical policies on both sides (the focal belief tau equals O4's
    # lambda_hat = lambda_param), swapping the dealt hands must mirror the
    # cell: the two runs together have mean focal payoff 0.
    deals = make_deals(REDUCED, 20261129, 1, 4000)
    h0, h1 = deals[0]
    cell = CellSpec(1, "O4", 0.4, 0.4)
    a = simulate_block(REDUCED, cell, h0, h1, block_id=0, master_seed=20261129)
    b = simulate_block(REDUCED, cell, h1, h0, block_id=0, master_seed=20261130)
    assert abs(a["ev"] + b["ev"]) <= 0.04, (a["ev"], b["ev"])
    assert a["ev"] == pytest.approx((a["ev_seat0"] + a["ev_seat1"]) / 2.0)


def test_projection_in_unit_interval():
    game = build_reduced()
    sigma = uniform_strategy(game.tree)
    p = project_profile(game, sigma)
    for key in ("lambda_abs_seat0", "lambda_abs_seat1", "lambda_abs_pooled",
                "lambda_realised_abs", "tau_abs", "forced_bluff_rate"):
        assert 0.0 <= p[key] <= 1.0, (key, p[key])
    assert p["forced_bluff_rate"] == pytest.approx(1.0)


def _bruteforce_posterior(k, m_r, u, n_pool, lam):
    """Enumerate every rank-r count in the opponent's u-card hand.

    Independent of the closed form: the hand has ``j`` copies of the claimed
    rank with hypergeometric weight; a truthful branch can make the observed
    claim of ``k`` cards only when ``j >= k`` (the claim-size draw cancels
    between the true and false branches).
    """
    total = comb(n_pool, u)
    p_ge = 0.0
    p_0 = 0.0
    for j in range(max(0, u - (n_pool - m_r)), min(m_r, u) + 1):
        weight = comb(m_r, j) * comb(n_pool - m_r, u - j) / total
        if j == 0:
            p_0 = weight
        if j >= k:
            p_ge += weight
    false_likelihood = lam * (1.0 - p_0) + p_0
    return false_likelihood / ((1.0 - lam) * p_ge + false_likelihood)


def test_challenge_posterior_matches_bruteforce(capsys):
    fixtures = [
        (1, 4, 26, 52),
        (2, 4, 26, 52),
        (1, 3, 5, 9),
        (2, 2, 4, 9),
    ]
    max_err = 0.0
    for k, m_r, u, n_pool in fixtures:
        for lam in (0.0, 0.3, 0.5, 0.9, 1.0):
            exact = _bruteforce_posterior(k, m_r, u, n_pool, lam)
            got = challenge_posterior(k, m_r, u, n_pool, lam)
            err = got - exact
            max_err = max(max_err, abs(err))
            assert abs(err) < 1e-12, (k, m_r, u, n_pool, lam, got, exact)
    with capsys.disabled():
        print(f"posterior lookup-vs-bruteforce max abs error {max_err:.3e}")


def test_challenge_posterior_is_nondegenerate():
    fixtures = [(1, 4, 26, 52), (2, 4, 26, 52), (1, 3, 5, 9)]
    lams = [i / 20.0 for i in range(21)]
    for k, m_r, u, n_pool in fixtures:
        values = [challenge_posterior(k, m_r, u, n_pool, lam) for lam in lams]
        assert all(values[i] < values[i + 1] for i in range(len(values) - 1))
        distinct = {round(v, 6) for v in values if 0.05 <= v <= 0.95}
        assert len(distinct) >= 5, (k, m_r, u, n_pool, values)
        assert values[0] < values[-1] == pytest.approx(1.0)


def test_posterior_is_one_at_impossible_claim():
    # More claimed copies than the unknown pool can hold.
    assert challenge_posterior(k=5, m_r=4, u=26, n_pool=52, lambda_hat=0.0) == 1.0
    # A claim larger than the observed pre-play hand is likewise impossible.
    assert challenge_posterior(k=3, m_r=3, u=2, n_pool=9, lambda_hat=0.0) == 1.0


def test_challenge_posterior_lookup_is_precomputed(monkeypatch):
    assert policies._P_GE.ndim == 4

    def _boom(*args, **kwargs):
        raise AssertionError("math.comb called on the decision path")

    monkeypatch.setattr(policies, "comb", _boom)
    value = challenge_posterior(k=2, m_r=4, u=26, n_pool=52, lambda_hat=0.4)
    assert 0.0 <= value <= 1.0


def test_lambda_abs_is_not_substituted_for_lambda_star():
    assert h1_delta(0.0) == 0.0
    assert h1_delta(0.1) == pytest.approx(0.1)
    assert h1_delta(0.3) == pytest.approx(0.2)
    assert h1_delta(0.9) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        h1_delta(0.072)


def test_design_cell_counts():
    assert len(grid_cells()) == 286
    h4 = h4_cells(0.072, 0.53)
    assert len(h4) == 5
    assert all(c["lambda_source"] == "abs" for c in h4)
    assert all(c["lambda_param"] == pytest.approx(0.072) for c in h4)
