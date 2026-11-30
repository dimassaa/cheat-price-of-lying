"""Pilot: sigma_d, the interaction MDE and its preregistered escalation."""
from __future__ import annotations

import math

import pytest

from cheat.pilot import run_pilot


def test_pilot_reports_sigma_and_interaction_mde():
    p = run_pilot(games=2_000, blocks=4)
    for key in ("sigma_d", "mde_mb", "interaction_mde_mb",
                "interaction_mde_at_20000_mb", "n_recommended",
                "interaction_mde_ok"):
        assert key in p
    assert p["sigma_d"] >= 0.0
    assert p["interaction_mde_at_20000_mb"] > 0.0
    if p["sigma_d"] > 1.0 or p["interaction_mde_at_20000_mb"] > 30.0:
        assert p["n_recommended"] == 40_000
        assert p["interaction_mde_mb"] == pytest.approx(
            p["interaction_mde_at_20000_mb"] / math.sqrt(2.0))
    else:
        assert p["n_recommended"] == 20_000
        assert p["interaction_mde_mb"] == pytest.approx(
            p["interaction_mde_at_20000_mb"])
    assert p["interaction_mde_ok"] == (p["interaction_mde_mb"] <= 30.0)
