"""The preregistered three-predicate degeneracy gate (SPEC 4.5)."""
from __future__ import annotations

from cheat.design import C_GRID, LAMBDAS
from cheat.gate import degeneracy_gate, endpoint_premium, ordering_signatures


def _surface(fn, cap_mass=0.01, ci=10.0):
    rows = []
    for lam in LAMBDAS:
        for c in C_GRID:
            ev = fn(lam, c)
            rows.append({
                "lambda_param": lam, "c": c, "n_games": 200,
                "ev_mb": ev, "ev_lo": ev - ci, "ev_hi": ev + ci,
                "cap_mass": cap_mass, "c_realised": c,
                "lambda_source": "grid",
            })
    return rows


def _interaction_surface(ci=10.0):
    # The c-dependent slope flips: three distinct orderings and a sign flip.
    # The additive lambda tilt keeps the c = 0.5 column away from all-zero.
    return _surface(lambda lam, c: 300.0 * (lam - 0.5) * (1.0 - 2.0 * c) + 10.0 * lam,
                    ci=ci)


def _pilot(mode="smoke"):
    return {"mode": mode}


def test_degeneracy_gate_accepts_a_nondegenerate_surface():
    assert degeneracy_gate(_interaction_surface(), _pilot()) == []


def test_ordering_signatures_count_distinct_levels():
    sigs = ordering_signatures(_interaction_surface(), 5.0)
    assert len(set(sigs.values())) >= 3


def test_degeneracy_gate_rejects_all_draw_cell():
    surface = _interaction_surface()
    # The cell at lambda=0.5, c=0.5 is 100% draws and is named.
    for row in surface:
        if abs(row["lambda_param"] - 0.5) < 1e-9 and abs(row["c"] - 0.5) < 1e-9:
            row["cap_mass"] = 1.0
    text = "\n".join(degeneracy_gate(surface, _pilot()))
    assert "G1" in text
    assert "c=0.5" in text


def test_degeneracy_gate_rejects_identical_orderings():
    surface = _surface(lambda lam, c: 10.0 * lam)  # c-independent
    text = "\n".join(degeneracy_gate(surface, _pilot()))
    assert "G2" in text
    assert "signature" in text.lower()


def test_degeneracy_gate_rejects_c_flat_premium():
    # The endpoint premium is exactly 10 mb at every c: no sign flip, range 0.
    surface = _surface(lambda lam, c: 10.0 * lam + 100.0 * (lam - 0.5) ** 2 * (c - 0.5))
    prem = endpoint_premium(surface)
    assert max(prem.values()) - min(prem.values()) < 1e-9
    text = "\n".join(degeneracy_gate(surface, _pilot()))
    assert "G3" in text
    assert "premium" in text.lower()


def test_cap_mass_is_not_a_gate_input():
    surface = _interaction_surface()
    for row in surface:
        row["cap_mass"] = 0.98
    # High cap mass is a rule-variant diagnostic, not a predicate.
    assert degeneracy_gate(surface, _pilot()) == []


def test_authoritative_gate_needs_endpoint_ci():
    surface = _interaction_surface()
    text = "\n".join(degeneracy_gate(surface, {"mode": "full"}))
    assert "G3" in text
    assert "endpoint_premium_ci" in text


def test_authoritative_gate_accepts_with_premium_ci():
    surface = _interaction_surface(ci=2.0)
    prem = endpoint_premium(surface)
    cis = {f"{c:.1f}": [v - 5.0, v + 5.0] for c, v in prem.items()}
    gate = degeneracy_gate(surface, {"mode": "full", "endpoint_premium_ci": cis})
    assert gate == []


def test_degeneracy_gate():
    # The three synthetic failures the spec names, each with the offending
    # cell named, plus one accepted surface.
    assert degeneracy_gate(_interaction_surface(), _pilot()) == []

    all_draw = _interaction_surface()
    for row in all_draw:
        if abs(row["lambda_param"] - 0.5) < 1e-9 and abs(row["c"] - 0.5) < 1e-9:
            row["cap_mass"] = 1.0
    text = "\n".join(degeneracy_gate(all_draw, _pilot()))
    assert "G1" in text and "c=0.5" in text

    same_order = _surface(lambda lam, c: 10.0 * lam)
    text = "\n".join(degeneracy_gate(same_order, _pilot()))
    assert "G2" in text

    flat = _surface(lambda lam, c: 10.0 * lam + 100.0 * (lam - 0.5) ** 2 * (c - 0.5))
    text = "\n".join(degeneracy_gate(flat, _pilot()))
    assert "G3" in text
