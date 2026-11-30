#!/usr/bin/env python3
"""Recompute the headline from committed summaries and check provenance."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cheat.design import h3_delta, is_corner  # noqa: E402
from cheat.rules import FULL  # noqa: E402
from cheat.tournament import CellSpec, make_deals, run_cell  # noqa: E402


def _read_csv(path: Path):
    with path.open() as fh:
        return list(csv.DictReader(fh))


def _fail(msg):
    raise SystemExit(f"verify: {msg}")


def verify(artifacts: Path) -> dict:
    manifest = json.loads((artifacts / "manifest.json").read_text())
    summ = artifacts / "summaries"
    surface_path = summ / "surface.csv"
    sha = hashlib.sha256(surface_path.read_bytes()).hexdigest()
    if manifest.get("surface_sha256") and sha != manifest["surface_sha256"]:
        _fail("surface.csv SHA-256 differs from the manifest")
    hyp = json.loads((summ / "hypotheses.json").read_text())
    cost = _read_csv(summ / "cost_curve.csv")
    surface = _read_csv(surface_path)
    profile = json.loads((summ / "reduced_profile.json").read_text())

    grid_rows = [r for r in surface if r["lambda_source"] == "grid"]
    h4_rows = [r for r in surface if r["lambda_source"] == "abs"]
    if len(grid_rows) != 121:
        _fail(f"expected 121 grid rows, found {len(grid_rows)}")
    if len(h4_rows) != 1:
        _fail(f"expected one H4 row, found {len(h4_rows)}")

    # H1: recompute the four-cell interaction from the committed eval-block cells.
    h1 = hyp["H1"]
    cells = h1.get("cells", {})
    required = ("EV(1.0,0.1)", "EV(0.0,0.1)", "EV(1.0,0.9)", "EV(0.0,0.9)")
    if any(k not in cells for k in required):
        _fail("H1 cells missing from hypotheses.json")
    recomputed_i = ((float(cells["EV(1.0,0.1)"]) - float(cells["EV(0.0,0.1)"]))
                    - (float(cells["EV(1.0,0.9)"]) - float(cells["EV(0.0,0.9)"])))
    if abs(recomputed_i - float(h1["statistic"])) > 1e-5:
        _fail(f"H1 interaction {recomputed_i} != committed {h1['statistic']}")
    for lam, c in ((1.0, 0.1), (0.0, 0.1), (1.0, 0.9), (0.0, 0.9)):
        row = next((r for r in grid_rows
                    if abs(float(r["lambda_param"]) - lam) < 1e-9
                    and abs(float(r["c"]) - c) < 1e-9), None)
        if row is None:
            _fail(f"surface is missing the H1 cell lambda={lam}, c={c}")

    # H3: recompute every per-c D from cost_curve.csv.
    h3 = hyp["H3"]
    for row in h3.get("per_c", []):
        c = float(row["c"])
        star = float(row["lambda_star"])
        rows = [r for r in cost if abs(float(r["c"]) - c) < 1e-9]
        by_lam = {round(float(r["lambda_param"]), 6): float(r["cost_mb"]) for r in rows}
        if is_corner(star):
            d = 2.0 * by_lam[0.1] if star == 0.0 else -2.0 * by_lam[0.9]
        else:
            delta = h3_delta(star)
            over = by_lam[round(star + delta, 6)]
            under = by_lam[round(star - delta, 6)]
            d = (0.2 / (2.0 * delta)) * (over - under)
        if abs(d - float(row["D_mb"])) > 1e-4:
            _fail(f"H3 c={c} D recomputation {d} != committed {row['D_mb']}")

    # H2: the two counts must be internally consistent.
    h2 = hyp["H2"]
    per_c = h2.get("per_c", [])
    interior = sum(1 for r in per_c if r.get("interior"))
    reversals = sum(1 for r in per_c if int(r.get("plus_to_minus", 0)) >= 1)
    if interior != int(h2.get("interior_count", -1)):
        _fail("H2 interior count does not match per_c")
    if reversals != int(h2.get("reversal_count", -1)):
        _fail("H2 reversal count does not match per_c")

    # H4: the point gap must be the difference of the two committed cells.
    h4 = hyp["H4"]
    if h4.get("lambda_object") != "lambda_abs":
        _fail("H4 lambda_object must be lambda_abs")
    if h4.get("statistic") is not None:
        gap = (float(h4["opt_ev_mb"]) - float(h4["cell_ev_mb"]))
        if abs(gap - float(h4["statistic"])) > 1e-5:
            _fail(f"H4 gap {gap} != committed {h4['statistic']}")

    # Rerun one grid cell from the manifest seeds; it must reproduce exactly.
    n_blocks = int(manifest.get("n_blocks", 0))
    per_block = int(manifest.get("deals_per_block", 0))
    if n_blocks and per_block:
        deals = make_deals(FULL, int(manifest["master_seed"]), n_blocks, per_block)
        row = next((r for r in grid_rows
                    if abs(float(r["lambda_param"])) < 1e-9
                    and abs(float(r["c"])) < 1e-9), grid_rows[0])
        cell = CellSpec(0, float(row["lambda_param"]), float(row["c"]))
        res = run_cell(FULL, cell, deals, master_seed=int(manifest["master_seed"]))
        ev = 1000.0 * float(res["block_ev"].mean())
        if abs(ev - float(row["ev_mb"])) > 1e-6:
            _fail(f"headline cell rerun {ev} != committed {row['ev_mb']}")

    if not (0.0 <= float(profile.get("cap_mass", 0.0)) <= 1.0):
        _fail("cap_mass outside [0,1]")
    hist = profile.get("play_length", {}).get("histogram", [])
    if not hist or sum(hist) <= 0:
        _fail("play-length histogram missing or empty")
    report = (artifacts / "reports" / "index.html")
    if not report.exists() and Path("reports/index.html").exists():
        report = Path("reports/index.html")
    if not report.exists():
        _fail("reports/index.html missing")
    text = report.read_text()
    for phrase in ("177,060-information-set", "exploitable by at least", "lower bound",
                   "No ε-Nash certificate", "behavioural opponent"):
        if phrase not in text:
            _fail(f"report is missing {phrase!r}")
    explorer = artifacts / "reports" / "explorer.html"
    if not explorer.exists() and Path("reports/explorer.html").exists():
        explorer = Path("reports/explorer.html")
    if not explorer.exists():
        _fail("reports/explorer.html missing")
    gate = json.loads((artifacts / "gate.json").read_text()) if (artifacts / "gate.json").exists() else {}
    if not gate.get("passed", False):
        _fail("committed degeneracy gate did not pass")
    return {"status": "ok", "surface_sha256": sha, "H1_recomputed": recomputed_i,
            "gate": gate.get("passed")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default=None)
    args = ap.parse_args(argv)
    if args.artifacts:
        art = Path(args.artifacts)
    elif (Path("artifacts") / "manifest.json").exists():
        art = Path("artifacts")
    else:
        art = Path("artifacts/smoke")
    result = verify(art)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
