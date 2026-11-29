"""CFR+ fixture checks (Task 3)."""
from __future__ import annotations

import numpy as np
import pytest

from cheat.cfr import cfr_plus, profile_value, uniform_strategy
from _games import kuhn_tree, matching_pennies


@pytest.fixture(scope="module")
def kuhn():
    return kuhn_tree()


def test_kuhn_value_is_minus_one_eighteenth(kuhn):
    avg, current, history = cfr_plus(kuhn, iterations=5000, avg_start=100)
    value = profile_value(kuhn, avg, player=0)
    assert abs(value - (-1.0 / 18.0)) <= 0.002, value


def test_matching_pennies_exploitability_zero():
    from cheat.br import exploitability

    tree = matching_pennies()
    avg, current, history = cfr_plus(tree, iterations=4000, avg_start=100)
    assert exploitability(tree, avg) <= 0.01


def test_exploitability_bounded_by_one():
    from cheat.br import exploitability

    tree = matching_pennies()
    avg, current, history = cfr_plus(tree, iterations=50, avg_start=10)
    e = exploitability(tree, avg)
    assert 0.0 <= e <= 1.0


def test_nashconv_is_twice_exploitability():
    from cheat.br import exploitability, nashconv

    tree = matching_pennies()
    avg, current, history = cfr_plus(tree, iterations=100, avg_start=10)
    assert nashconv(tree, avg) == pytest.approx(2.0 * exploitability(tree, avg))


def test_cfr_logs_avg_and_current(kuhn):
    avg, current, history = cfr_plus(kuhn, iterations=50, avg_start=10, checkpoints=(10, 50))
    iters = [h["iteration"] for h in history if "avg" in h]
    assert 10 in iters and 50 in iters
    for h in history:
        assert h["avg"].shape == current.shape
        assert h["seconds"] >= 0


def test_timeout_records_achieved_iterations(kuhn):
    avg, current, history = cfr_plus(kuhn, iterations=100000, timeout_s=0.01)
    last = history[-1]
    assert last["iteration"] < 100000
    assert last["iteration"] >= 0
    assert "avg" in last and "current" in last
