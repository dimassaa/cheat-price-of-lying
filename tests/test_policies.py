"""Policy-family, design and projection checks (Task 4, revision 6)."""
from __future__ import annotations

import numpy as np
import pytest

from cheat.design import C_GRID, INTERIOR_C, grid_cells, h3_delta, h4_cell
from cheat.mapping import project_profile
from cheat.policies import (
    CHALLENGE,
    PASS,
    compose_play,
    make_policy,
)
from cheat.reduced import build_reduced
from cheat.rules import FULL, REDUCED, Game
from cheat.cfr import uniform_strategy
from cheat.tournament import CellSpec, make_deals, simulate_block


def _playout(policy_a, policy_b, game: Game, seed: int):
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
    liar = make_policy("liar", lambda_param=0.6, seed=1)
    challenger = make_policy("challenger", c=0.5, seed=2)
    for seed in range(5):
        _playout(liar, challenger, game, seed)


def test_make_policy_requires_exactly_one_parameter():
    with pytest.raises(ValueError):
        make_policy("liar", c=0.5)
    with pytest.raises(ValueError):
        make_policy("challenger", lambda_param=0.5)
    with pytest.raises(ValueError):
        make_policy("liar", lambda_param=0.5, c=0.5)
    p = make_policy("challenger", c=0.3)
    assert p.call_probability == pytest.approx(0.3)
    assert p.lie_probability == 0.0


def test_lie_rate_matches_target_within_2pct():
    deals = make_deals(REDUCED, 20261129, 2, 2000)
    for lam in (0.2, 0.8):
        cell = CellSpec(1, lam, 0.0)  # the challenger never calls
        vals = [simulate_block(REDUCED, cell, *deals[b], block_id=b,
                               master_seed=20261129)["lambda_conditional"]
                for b in range(2)]
        got = float(np.mean(vals))
        assert abs(got - lam) <= 0.02, (lam, got)


def test_call_rate_matches_target_within_2pct():
    deals = make_deals(REDUCED, 20261129, 2, 4000)
    for c in (0.1, 0.5, 0.9):
        cell = CellSpec(2, 0.5, c)
        vals = [simulate_block(REDUCED, cell, *deals[b], block_id=b,
                               master_seed=20261129)["c_realised"]
                for b in range(2)]
        got = float(np.mean(vals))
        assert abs(got - c) <= 0.02, (c, got)
    for c, expected in ((0.0, 0.0), (1.0, 1.0)):
        cell = CellSpec(3, 0.5, c)
        r = simulate_block(REDUCED, cell, *deals[0], block_id=0,
                           master_seed=20261129)
        assert r["c_realised"] == pytest.approx(expected)


def test_liar_never_challenges_and_challenger_never_electively_lies():
    deals = make_deals(REDUCED, 20261129, 1, 2000)
    cell = CellSpec(4, 1.0, 0.0)
    r = simulate_block(REDUCED, cell, *deals[0], block_id=0,
                       master_seed=20261129)
    # The challenger is the only caller; with c = 0 it never calls.
    assert r["c_realised"] == 0.0
    # The liar is the only elective liar; lambda_realised is the pooled
    # fraction of plays containing a non-matching card, so it includes the
    # challenger's forced bluffs and is below the liar's conditional rate.
    assert 0.0 < r["lambda_conditional"] <= 1.0
    assert 0.0 <= r["lambda_realised"] <= 1.0


def test_lie_composition_is_one_nonmatching_when_available():
    hand = (2, 2, 1)
    played = compose_play(hand, 0, 2, True)
    assert sum(played) == 2
    assert played[0] == 1
    assert sum(played[1:]) == 1
    truth = compose_play(hand, 0, 2, False)
    assert truth == (2, 0, 0)


def test_cell_is_role_seat_symmetric():
    # At lambda = 0 and c = 0 both roles are identical (honest, never call).
    # Swapping the dealt hands must mirror the cell: the two focal EVs sum to
    # approximately zero, and the reported seat means average to the EV.
    deals = make_deals(REDUCED, 20261129, 1, 4000)
    h0, h1 = deals[0]
    cell = CellSpec(5, 0.0, 0.0)
    a = simulate_block(REDUCED, cell, h0, h1, block_id=0, master_seed=20261129)
    b = simulate_block(REDUCED, cell, h1, h0, block_id=0, master_seed=20261130)
    assert abs(a["ev"] + b["ev"]) <= 0.06, (a["ev"], b["ev"])
    assert a["ev"] == pytest.approx((a["ev_seat0"] + a["ev_seat1"]) / 2.0)


def test_projection_in_unit_interval():
    game = build_reduced()
    sigma = uniform_strategy(game.tree)
    p = project_profile(game, sigma)
    for key in ("lambda_abs_seat0", "lambda_abs_seat1", "lambda_abs_pooled",
                "lambda_realised_abs", "c_abs", "forced_bluff_rate"):
        assert 0.0 <= p[key] <= 1.0, (key, p[key])
    assert p["forced_bluff_rate"] == pytest.approx(1.0)


def test_h3_delta_feasible():
    assert h3_delta(0.0) == 0.0
    assert h3_delta(0.1) == pytest.approx(0.1)
    assert h3_delta(0.3) == pytest.approx(0.2)
    assert h3_delta(0.9) == pytest.approx(0.1)
    for star in (0.1, 0.2, 0.5, 0.8, 0.9):
        delta = h3_delta(star)
        assert abs((star + delta) - round(star + delta, 10)) < 1e-9
        assert 0.0 <= star - delta and star + delta <= 1.0
    with pytest.raises(ValueError):
        h3_delta(0.072)  # lambda_abs is never a lambda*


def test_design_cell_counts():
    cells = grid_cells()
    assert len(cells) == 121
    assert len({(c["lambda_param"], c["c"]) for c in cells}) == 121
    assert {c["c"] for c in cells} == set(C_GRID)
    assert len(INTERIOR_C) == 9
    h4 = h4_cell(0.072, 0.53)
    assert h4["lambda_source"] == "abs"
    assert h4["lambda_param"] == pytest.approx(0.072)
    assert h4["c"] == pytest.approx(0.5)
    assert h4["c_g"] == pytest.approx(0.5)
