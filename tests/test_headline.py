"""Committed-artifact regressions and the prose lint (Task 6)."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from cheat.design import C_GRID, LAMBDAS

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts" / "smoke"
SUMM = ART / "summaries"


def _load(name):
    return json.loads((SUMM / name).read_text())


def test_reduced_profile_seat_asymmetry():
    p = _load("reduced_profile.json")
    assert p["value_seat0"] > p["value_seat1"]


def test_feasible_deviation_gain_below_20mb():
    p = _load("reduced_profile.json")
    assert p["nashconv_mb"] is not None
    assert p["nashconv_mb"] <= 20.0


def test_play_length_is_reported():
    p = _load("reduced_profile.json")
    pl = p["play_length"]
    for key in ("mean", "median", "p90", "p99", "max", "histogram"):
        assert key in pl
    assert sum(pl["histogram"]) > 0


def test_surface_has_121_cells():
    import csv
    with (SUMM / "surface.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    grid = [r for r in rows if r["lambda_source"] == "grid"]
    h4 = [r for r in rows if r["lambda_source"] == "abs"]
    keys = {(round(float(r["lambda_param"]), 6), round(float(r["c"]), 6)) for r in grid}
    assert len(grid) == 121
    assert len(keys) == 121
    assert len(h4) == 1
    assert {float(r["c"]) for r in grid} == set(C_GRID)
    assert {float(r["lambda_param"]) for r in grid} == set(LAMBDAS)


def test_h1_interaction_recomputed():
    import csv
    with (SUMM / "h1_blocks.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    h1 = _load("hypotheses.json")["H1"]
    assert len(rows) == h1["n"]
    interactions = [float(r["interaction_mb"]) for r in rows]
    recomputed = sum(interactions) / len(interactions)
    assert recomputed == pytest.approx(h1["statistic"], abs=1e-6)
    for key, col in (
        ("EV(0.0,0.1)", "ev_mb_0.0_0.1"), ("EV(1.0,0.1)", "ev_mb_1.0_0.1"),
        ("EV(0.0,0.9)", "ev_mb_0.0_0.9"), ("EV(1.0,0.9)", "ev_mb_1.0_0.9"),
    ):
        mean = sum(float(r[col]) for r in rows) / len(rows)
        assert mean == pytest.approx(h1["cells"][key], abs=1e-6)
    assert h1["ci_lo"] <= h1["statistic"] <= h1["ci_hi"]
    assert h1["decision"].startswith("supported") or "not supported" in h1["decision"]
    assert h1["achieved_se_mb"] > 0.0
    assert h1["achieved_mde_mb"] == pytest.approx(2.80 * h1["achieved_se_mb"], abs=1e-9)


def test_banned_claims_lint_has_a_negative_case():
    """Catches a lint that only needs a negation anywhere in the sentence: a
    trailing 'not a draw' must not excuse a positive equilibrium claim."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import check_prose  # type: ignore

    assert check_prose.check_text("The profile is an equilibrium.", "fixture")
    assert check_prose.check_text("The profile is an equilibrium, not a draw.", "fixture")
    assert not check_prose.check_text("The profile is not an equilibrium.", "fixture")
    assert not check_prose.check_text("No equilibrium is computed.", "fixture")


def test_cap_mass_is_reported_per_cell():
    import csv
    with (SUMM / "surface.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert rows
    for r in rows:
        assert "cap_mass" in r and r["cap_mass"] != ""
        assert r["cap_dominated"] in ("True", "False")
        assert (r["cap_dominated"] == "True") == (float(r["cap_mass"]) > 0.5)
    # High cap mass is never filtered out of the surface.
    assert all(0.0 <= float(r["cap_mass"]) <= 1.0 for r in rows)


def test_c_realised_matches_target():
    import csv
    with (SUMM / "surface.csv").open() as fh:
        rows = [r for r in csv.DictReader(fh) if r["lambda_source"] == "grid"]
    for r in rows:
        assert abs(float(r["c_realised"]) - float(r["c"])) <= 0.05, r


def test_interaction_mde_is_reported():
    p = _load("pilot.json")
    assert p["interaction_mde_mb"] > 0.0
    assert p["interaction_mde_at_20000_mb"] > 0.0
    assert p["n_recommended"] in (20_000, 40_000)


def test_report_states_bound_scope():
    text = (ART / "reports" / "index.html").read_text()
    assert "177,060-information-set" in text
    assert "acknowledged abstraction" in text
    assert "lower bound" in text
    assert "No ε-Nash certificate" in text
    assert "behavioural opponent" in text
    assert "rational challenger" in text


def test_article_lower_bound_has_number():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "check_prose.py"),
         "--artifacts", str(ART)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_summaries_are_recomputed_by_verify(tmp_path):
    shutil.copytree(ART, tmp_path / "art")
    sys.path.insert(0, str(ROOT / "scripts"))
    import verify  # type: ignore

    verify.verify(tmp_path / "art")
    hyp_path = tmp_path / "art" / "summaries" / "hypotheses.json"
    hyp = json.loads(hyp_path.read_text())
    hyp["H3"]["per_c"][0]["D_mb"] = float(hyp["H3"]["per_c"][0]["D_mb"]) + 10.0
    hyp_path.write_text(json.dumps(hyp))
    with pytest.raises(SystemExit):
        verify.verify(tmp_path / "art")
