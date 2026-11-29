"""Feasible-deviation / lower-bound direction checks (Task 3)."""
from __future__ import annotations

import numpy as np
import pytest

from cheat.br import (
    BOUND_SCOPE,
    best_response_strategy,
    best_response_value,
    exploitability,
    nashconv,
)
from cheat.cfr import cfr_plus, profile_value, uniform_strategy
from _games import (
    clairvoyant_gain_forgetful,
    matching_pennies,
    single_infoset_forgetful,
)


def test_br_is_infoset_consistent():
    tree = single_infoset_forgetful()
    sigma = uniform_strategy(tree)
    br = best_response_value(tree, sigma, player=1)
    # A consistent behavioural choice gets 0; a per-node (clairvoyant) choice
    # would get 0.25.  The reported value is the consistent one.
    assert br == pytest.approx(0.0, abs=1e-12)
    assert clairvoyant_gain_forgetful(tree, sigma) == pytest.approx(0.25)


def test_lower_bound_below_true_exploitability_on_imperfect_recall_fixture():
    tree = single_infoset_forgetful()
    sigma = uniform_strategy(tree)
    feasible_gain = best_response_value(tree, sigma, 1) - profile_value(tree, sigma, 1)
    clairvoyant = clairvoyant_gain_forgetful(tree, sigma)
    assert feasible_gain == pytest.approx(0.0)
    assert feasible_gain < clairvoyant
    # The implementation names the direction explicitly.
    assert "lower" in BOUND_SCOPE
    assert "feasible" in BOUND_SCOPE


def test_nashconv_is_a_feasible_deviation_gain():
    tree = matching_pennies()
    sigma = uniform_strategy(tree)
    u0 = profile_value(tree, sigma, 0)
    br0 = best_response_value(tree, sigma, 0)
    br1 = best_response_value(tree, sigma, 1)
    g = (br0 - u0) + (br1 + u0)
    assert nashconv(tree, sigma) == pytest.approx(g)

    # Replaying the constructed deviation must reproduce its value.
    dev0 = best_response_strategy(tree, sigma, 0)
    replay0 = profile_value(tree, dev0, 0)
    assert replay0 == pytest.approx(br0)
    dev1 = best_response_strategy(tree, sigma, 1)
    replay1 = profile_value(tree, dev1, 1)
    assert replay1 == pytest.approx(br1)


def test_bound_scope_is_abstraction():
    assert "177060" in BOUND_SCOPE or "177,060" in BOUND_SCOPE
    assert "abstraction" in BOUND_SCOPE
    assert "not" in BOUND_SCOPE
