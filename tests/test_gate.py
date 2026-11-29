"""The preregistered degeneracy gate (SPEC 4.5)."""
from __future__ import annotations

import pytest

from cheat.design import TAUS
from cheat.gate import degeneracy_gate

OPPS = ("O1", "O2", "O3", "O4", "O5", "O6")
LAMBDAS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
CHALLENGE = {0.20: 0.10, 0.35: 0.30, 0.50: 0.50, 0.65: 0.68, 0.80: 0.85, 0.95: 0.90}


def _row(opp, lam, tau):
    return {
        "lambda_param": lam,
        "tau": tau,
        "opponent": opp,
        "n_games": 100,
        "ev_mb": 10.0 + 20.0 * lam,
        "ev_lo": 5.0 + 20.0 * lam,
        "ev_hi": 15.0 + 20.0 * lam,
        "cap_mass": 0.01,
        "challenge_rate": CHALLENGE[tau],
        "lambda_source": "grid",
    }


def _surface():
    rows = []
    for lam in LAMBDAS:
        for tau in TAUS:
            for opp in ("O3", "O4", "O5", "O6"):
                rows.append(_row(opp, lam, tau))
        for opp in ("O1", "O2"):
            rows.append(_row(opp, lam, 0.50))
    return rows


def _pilot():
    return {
        "mode": "smoke",
        "field_star": {tau: 0.50 for tau in TAUS},
        "posterior": {
            "distinct": 7,
            "min": 0.10,
            "max": 1.0,
            "monotone": True,
            "values": [[0.10, 0.30, 0.60, 0.90, 1.0]],
        },
    }


def _failures(surface, pilot):
    return "\n".join(degeneracy_gate(surface, pilot))


def test_degeneracy_gate_accepts_a_nondegenerate_surface():
    assert degeneracy_gate(_surface(), _pilot()) == []


def test_degeneracy_gate_rejects_high_cap_mass():
    surface = _surface()
    for row in surface:
        row["cap_mass"] = 0.984
    text = _failures(surface, _pilot())
    assert "G1" in text
    assert "cap" in text.lower()


def test_degeneracy_gate_rejects_zero_ev_opponent():
    surface = _surface()
    for row in surface:
        if row["opponent"] == "O2":
            row.update(ev_mb=0.0, ev_lo=0.0, ev_hi=0.0)
    text = _failures(surface, _pilot())
    assert "G2" in text
    assert "O2" in text


def test_degeneracy_gate_rejects_corner_argmax():
    pilot = _pilot()
    pilot["field_star"] = {tau: 0.0 for tau in TAUS}
    text = _failures(_surface(), pilot)
    assert "G3" in text
    assert "G6" in text


def test_degeneracy_gate_rejects_flat_challenge_response():
    surface = _surface()
    for row in surface:
        row["challenge_rate"] = 0.50
    text = _failures(surface, _pilot())
    assert "G4" in text
    assert "span" in text.lower()


def test_degeneracy_gate_rejects_degenerate_posterior():
    pilot = _pilot()
    pilot["posterior"] = {"distinct": 1, "min": 1.0, "max": 1.0,
                          "monotone": True, "values": [[1.0] * 5]}
    text = _failures(_surface(), pilot)
    assert "G5" in text
