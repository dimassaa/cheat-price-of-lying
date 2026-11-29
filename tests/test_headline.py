"""Committed-artifact regressions and the prose lint (Task 6)."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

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


def test_cap_mass_below_five_percent():
    p = _load("reduced_profile.json")
    assert p["cap_mass"] < 0.05


def test_play_length_is_reported():
    p = _load("reduced_profile.json")
    pl = p["play_length"]
    for key in ("mean", "median", "p90", "p99", "max", "histogram"):
        assert key in pl
    assert sum(pl["histogram"]) > 0


def test_headline_cost_asymmetry_sign():
    h = _load("hypotheses.json")
    h1 = h["H1"]
    assert len(h1["per_tau"]) == 6
    assert "statistic" in h1 and "ci_lo" in h1 and "ci_hi" in h1
    # A positive D is the predicted direction; a null or corner is reported
    # honestly rather than forced.
    assert h1["decision"].startswith("supported") or "not supported" in h1["decision"]


def test_report_states_bound_scope():
    text = (ART / "reports" / "index.html").read_text()
    assert "177,060-information-set" in text
    assert "acknowledged abstraction" in text
    assert "lower bound" in text
    assert "No ε-Nash certificate" in text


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
    hyp["H1"]["per_tau"][0]["D_mb"] = float(hyp["H1"]["per_tau"][0]["D_mb"]) + 10.0
    hyp_path.write_text(json.dumps(hyp))
    with pytest.raises(SystemExit):
        verify.verify(tmp_path / "art")
