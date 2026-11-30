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

from cheat.design import h3_delta, is_corner, grid_cells  # noqa: E402
from cheat.rules import FULL  # noqa: E402
from cheat.stats import interaction_contrast  # noqa: E402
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

    # H1: recompute the interaction and its bootstrap interval from the
    # committed per-block evaluation vectors, then rerun the four cells from
    # the manifest seeds.  Reading the cell means out of hypotheses.json would
    # only repeat the committed arithmetic, not check an independent estimate.
    h1 = hyp["H1"]
    h1_rows = _read_csv(summ / "h1_blocks.csv")
    eval_ids = [int(b) for b in manifest.get("eval_blocks", [])]
    if not eval_ids:
        _fail("manifest is missing eval_blocks")
    if [int(r["block"]) for r in h1_rows] != eval_ids:
        _fail("h1_blocks.csv block ids do not match manifest eval_blocks")
    if len(h1_rows) != int(h1["n"]):
        _fail(f"h1_blocks.csv has {len(h1_rows)} rows, hypotheses says {h1['n']}")
    col_for = {
        (1.0, 0.1): "ev_mb_1.0_0.1",
        (0.0, 0.1): "ev_mb_0.0_0.1",
        (1.0, 0.9): "ev_mb_1.0_0.9",
        (0.0, 0.9): "ev_mb_0.0_0.9",
    }
    blocks = {
        key: np.asarray([float(r[col]) for r in h1_rows], dtype=np.float64) / 1000.0
        for key, col in col_for.items()
    }
    stat, lo, hi = interaction_contrast(
        blocks, resamples=int(manifest.get("bootstrap_resamples", 10000)), seed=101)
    if abs(1000.0 * stat - float(h1["statistic"])) > 1e-6:
        _fail(f"H1 block recomputation {1000.0 * stat} != committed {h1['statistic']}")
    if abs(1000.0 * lo - float(h1["ci_lo"])) > 1e-6:
        _fail(f"H1 bootstrap low {1000.0 * lo} != committed {h1['ci_lo']}")
    if abs(1000.0 * hi - float(h1["ci_hi"])) > 1e-6:
        _fail(f"H1 bootstrap high {1000.0 * hi} != committed {h1['ci_hi']}")
    row_inter = np.asarray([float(r["interaction_mb"]) for r in h1_rows], dtype=np.float64)
    if abs(float(row_inter.mean()) - float(h1["statistic"])) > 1e-6:
        _fail("h1_blocks.csv interaction column does not average to the statistic")
    diff = ((blocks[(1.0, 0.1)] - blocks[(0.0, 0.1)])
            - (blocks[(1.0, 0.9)] - blocks[(0.0, 0.9)]))
    achieved_se = 1000.0 * float(diff.std(ddof=1) / np.sqrt(diff.size))
    if "achieved_se_mb" in h1 and abs(achieved_se - float(h1["achieved_se_mb"])) > 1e-6:
        _fail("H1 achieved SE differs from the committed block vectors")

    n_blocks = int(manifest.get("n_blocks", 0))
    per_block = int(manifest.get("deals_per_block", 0))
    if not n_blocks or not per_block:
        _fail("manifest is missing n_blocks/deals_per_block")
    deals = make_deals(FULL, int(manifest["master_seed"]), n_blocks, per_block)
    cell_ids = {(c["lambda_param"], c["c"]): c["cell_id"] for c in grid_cells()}
    for key, col in col_for.items():
        spec = CellSpec(cell_ids[key], key[0], key[1])
        res = run_cell(FULL, spec, deals, block_ids=eval_ids,
                       master_seed=int(manifest["master_seed"]))
        rerun = 1000.0 * np.asarray(res["block_ev"], dtype=np.float64)
        committed = np.asarray([float(r[col]) for r in h1_rows], dtype=np.float64)
        if rerun.shape != committed.shape or float(np.max(np.abs(rerun - committed))) > 1e-6:
            _fail(f"H1 cell {key} rerun does not match h1_blocks.csv")

    for lam, c in col_for:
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

    # Rerunning the four H1 cells above is the seed-level check; the committed
    # surface hash still guards the descriptive grid.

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
    return {"status": "ok", "surface_sha256": sha, "H1_recomputed": 1000.0 * stat,
            "H1_se_mb": achieved_se, "H1_mde_mb": 2.80 * achieved_se,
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
