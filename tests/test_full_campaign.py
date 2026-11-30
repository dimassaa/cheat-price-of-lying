"""Regression tests on the committed full-campaign artifacts (Phase C).

These assert the final published values with explicit tolerances.  They are the
traceability gate for README.md and ARTICLE.md: if a rule, policy, seed, split,
bootstrap or estimator changes, the recomputed summary moves and the relevant
test below fails.  The failing test names the affected claim in its docstring.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import pytest

from cheat.stats import interaction_contrast

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
SUMM = ART / "summaries"


def _load(name: str) -> dict:
    return json.loads((SUMM / name).read_text())


def _surface() -> list[dict]:
    with (SUMM / "surface.csv").open() as fh:
        return list(csv.DictReader(fh))


def test_h1_blocks_recompute_headline():
    """Catches a hand-edited hypotheses.json: the four H1 cells, the
    interaction and its bootstrap interval must all fall out of the committed
    per-block eval vectors."""
    with (SUMM / "h1_blocks.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    manifest = json.loads((ART / "manifest.json").read_text())
    assert [int(r["block"]) for r in rows] == manifest["eval_blocks"]
    columns = {
        (1.0, 0.1): "ev_mb_1.0_0.1", (0.0, 0.1): "ev_mb_0.0_0.1",
        (1.0, 0.9): "ev_mb_1.0_0.9", (0.0, 0.9): "ev_mb_0.0_0.9",
    }
    blocks = {k: [float(r[c]) / 1000.0 for r in rows] for k, c in columns.items()}
    stat, lo, hi = interaction_contrast(blocks, resamples=10000, seed=101)
    h1 = _load("hypotheses.json")["H1"]
    assert 1000.0 * stat == pytest.approx(h1["statistic"], abs=1e-6)
    assert 1000.0 * lo == pytest.approx(h1["ci_lo"], abs=1e-6)
    assert 1000.0 * hi == pytest.approx(h1["ci_hi"], abs=1e-6)
    assert h1["achieved_se_mb"] == pytest.approx(11.130065918355506, abs=1e-9)
    assert h1["achieved_mde_mb"] == pytest.approx(31.164184571395413, abs=1e-9)


def test_h1_interaction_headline():
    """Catches a change to R1-R14, the liar/challenger policies, the deal seeds,
    the train/eval split or the block bootstrap: any of them moves the four H1
    cells and this interaction out of its committed interval."""
    h1 = _load("hypotheses.json")["H1"]
    assert h1["statistic"] == pytest.approx(551.4, abs=0.05)
    assert h1["ci_lo"] == pytest.approx(530.2389824224782, abs=0.01)
    assert h1["ci_hi"] == pytest.approx(573.1, abs=0.05)
    assert h1["n"] == 50
    assert h1["decision"] == "supported"
    assert h1["interaction_mde_mb"] == pytest.approx(24.086962817627672, abs=1e-6)
    cells = h1["cells"]
    assert cells["EV(0.0,0.1)"] == pytest.approx(546.8, abs=0.05)
    assert cells["EV(1.0,0.1)"] == pytest.approx(-763.0, abs=0.05)
    assert cells["EV(0.0,0.9)"] == pytest.approx(861.2, abs=0.05)
    assert cells["EV(1.0,0.9)"] == pytest.approx(-1000.0, abs=1e-9)


def test_lying_never_pays():
    """Catches a change that would make some lie profitable: every one of the
    110 non-zero lie rates must keep a negative premium with a 95% interval that
    excludes zero."""
    profile = _load("hypotheses.json")["H1"]["p_lambda"]
    tested = 0
    for c, points in profile.items():
        for point in points:
            if point["lambda_param"] == 0.0:
                continue
            tested += 1
            assert point["premium_mb"] < 0.0, (c, point)
            assert point["hi"] < 0.0, (c, point)
    assert tested == 110


def test_h2_is_a_null():
    """Catches a change to the lie-rate response: the committed campaign has the
    honest corner at every c, so any interior optimum or + to - reversal must
    fail this test."""
    h2 = _load("hypotheses.json")["H2"]
    assert h2["decision"] == "not supported"
    assert h2["interior_count"] == 0
    assert h2["reversal_count"] == 0
    assert len(h2["per_c"]) == 9
    for row in h2["per_c"]:
        assert row["interior"] is False
        assert row["lambda_star"] == pytest.approx(0.0, abs=1e-12)
        assert row["plus_to_minus"] == 0
        assert row["sign_changes"] == 0


def test_h3_is_corner_degenerate():
    """Catches a change to the corner convention or the H3 delta rule: all 9
    interior c are corners, so the pooled estimate must stay undefined (the
    0.0 sentinel) and every per-c number must stay one-sided and positive."""
    h3 = _load("hypotheses.json")["H3"]
    assert h3["dropped_corners"] == 9
    assert h3["pooled_D_mb"] == pytest.approx(0.0, abs=1e-12)
    assert h3["ci_lo"] == pytest.approx(0.0, abs=1e-12)
    assert h3["ci_hi"] == pytest.approx(0.0, abs=1e-12)
    assert h3["decision"].startswith("exploratory")
    assert len(h3["per_c"]) == 11
    by_c = {row["c"]: row for row in h3["per_c"]}
    for row in h3["per_c"]:
        assert row["lambda_star"] == pytest.approx(0.0, abs=1e-12)
        assert row["delta"] == pytest.approx(0.0, abs=1e-12)
        assert row["one_sided"] is True
        assert row["D_mb"] > 0.0
    assert by_c[0.1]["D_mb"] == pytest.approx(339.2, abs=0.05)
    assert by_c[0.9]["D_mb"] == pytest.approx(428.0, abs=0.05)
    # D is rescaled to a 0.2 lie-rate change; the actual one-step cost is D/2.
    with (SUMM / "cost_curve.csv").open() as fh:
        cost = {(float(r["c"]), float(r["lambda_param"])): float(r["cost_mb"])
                for r in csv.DictReader(fh)}
    assert cost[(0.1, 0.1)] == pytest.approx(169.6, abs=0.05)
    assert cost[(0.9, 0.1)] == pytest.approx(214.0, abs=0.05)
    assert cost[(0.1, 0.1)] == pytest.approx(by_c[0.1]["D_mb"] / 2.0, abs=1e-9)
    assert cost[(0.9, 0.1)] == pytest.approx(by_c[0.9]["D_mb"] / 2.0, abs=1e-9)


def test_h4_is_dropped():
    """Catches a change to the reduced-to-full projection or the H4 drop rule."""
    h4 = _load("hypotheses.json")["H4"]
    assert h4["lambda_object"] == "lambda_abs"
    assert h4["statistic"] == pytest.approx(1817.5, abs=0.1)
    assert h4["ci_lo"] == pytest.approx(1810.4, abs=0.1)
    assert h4["ci_hi"] == pytest.approx(1824.7, abs=0.1)
    assert h4["decision"].startswith("dropped")
    assert h4["c_g"] == pytest.approx(0.6, abs=1e-12)
    assert h4["abs_c_gap"] == pytest.approx(0.022193550867123713, abs=1e-12)
    assert h4["lambda_abs"] == pytest.approx(0.6622994022531342, abs=1e-12)


def test_cfr_lower_bound():
    """Catches a change to the abstraction, the CFR+ schedule or the
    feasible-deviation replay.  The reported scalar is G/2, a lower bound, never
    a certificate; the bound scope must stay the 177,060-information-set game."""
    p = _load("reduced_profile.json")
    assert p["bound_scope"] == "177060_infoset_abstraction"
    assert p["infoset_count"] == 177060
    assert p["node_count"] == 673857
    assert p["iterations_requested"] == 2500
    assert p["iterations_achieved"] == 2500
    assert p["strategy"] == "avg"
    assert p["stopping_rule_met"] is True
    assert p["nashconv_mb"] == pytest.approx(1.9478580851428617, rel=1e-9)
    assert p["exploitability_lower_bound_mb"] == pytest.approx(0.9739290425714309, rel=1e-9)
    assert p["value_seat0"] > p["value_seat1"]
    assert p["lambda_abs_pooled"] == pytest.approx(0.6622994022531342, rel=1e-12)
    assert p["c_abs"] == pytest.approx(0.5778064491328763, rel=1e-12)
    assert p["cap_mass"] == pytest.approx(0.02925, abs=1e-12)
    assert sum(p["play_length"]["histogram"]) == 20000


def test_surface_and_manifest_provenance():
    """Catches a hand-edited surface, a missing cell, a worker-count merge bug,
    or a manifest that no longer describes the committed run."""
    manifest = json.loads((ART / "manifest.json").read_text())
    surface_path = SUMM / "surface.csv"
    assert hashlib.sha256(surface_path.read_bytes()).hexdigest() == manifest["surface_sha256"]
    assert manifest["mode"] == "full"
    assert manifest["master_seed"] == 20261129
    assert manifest["n_cells"] == 122
    assert manifest["n_games"] == 2_440_000
    assert manifest["cfr_iterations_achieved"] == 2500
    assert manifest["degeneracy_gate"]["passed"] is True
    assert 0.0 < manifest["wall_seconds"] <= 900.0

    rows = _surface()
    grid = [r for r in rows if r["lambda_source"] == "grid"]
    h4 = [r for r in rows if r["lambda_source"] == "abs"]
    assert len(grid) == 121
    assert len(h4) == 1
    for r in grid:
        assert abs(float(r["c_realised"]) - float(r["c"])) <= 0.005
        assert (r["cap_dominated"] == "True") == (float(r["cap_mass"]) > 0.5)
    by_c: dict[float, list[dict]] = {}
    for r in grid:
        by_c.setdefault(float(r["c"]), []).append(r)
    for c, cells in by_c.items():
        if c not in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            continue  # c = 0 and c = 1 are boundary cells; c = 0 is not strictly monotone
        evs = [float(r["ev_mb"]) for r in sorted(cells, key=lambda r: float(r["lambda_param"]))]
        for lower, higher in zip(evs, evs[1:]):
            # H2's committed +/-5 mb deadband: no adjacent rise may exceed it.
            assert higher - lower <= 5.0, c


def test_robustness_verdicts():
    """Catches a silent flip of any robustness verdict, including a change to the
    penalty rule or the RB2 sample that would make the sign disagreement vanish."""
    rob = _load("hypotheses.json")["robustness"]
    assert rob["RB1"]["agree"] is True
    assert rob["RB2"]["agree"] is False
    assert rob["RB2"]["detail"]["I_mb"] == pytest.approx(-796.4, abs=0.05)
    assert rob["RB3"]["agree"] is True
    assert rob["RB4"]["agree"] is True
    assert rob["RB4"]["detail"]["I_mb"] == pytest.approx(943.5, abs=0.05)
