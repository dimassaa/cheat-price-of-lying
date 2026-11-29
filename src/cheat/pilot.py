"""Pilot estimate of the per-game paired-difference SD and the MDE."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .policies import TAU_0, posterior_diagnostics
from .rules import FULL, DeckSpec
from .tournament import CellSpec, make_deals, simulate_block


def run_pilot(deck: DeckSpec = FULL, master_seed: int = 20261129,
              games: int = 20_000, blocks: int = 10) -> dict:
    per_block = max(2, games // (2 * blocks))
    deals = make_deals(deck, master_seed, blocks, per_block)
    cells = [
        CellSpec(9001, "O4", 0.4, 0.5),
        CellSpec(9002, "O4", 0.5, 0.5),
    ]
    diffs = []
    for b in range(blocks):
        h0, h1 = deals[b]
        pay = []
        for cell in cells:
            r = simulate_block(
                deck, cell, h0, h1, block_id=b, master_seed=master_seed,
                return_payoffs=True,
            )
            pay.append(r["focal_payoffs"].astype(np.float64))
        diffs.append(pay[0] - pay[1])
    d = np.concatenate(diffs)
    sigma_d = float(d.std(ddof=1))
    n = 20_000 if sigma_d <= 1.0 else 40_000
    se_mb = 1000.0 * sigma_d / np.sqrt(n)
    mde_mb = (1.96 + 0.84) * se_mb
    return {
        "sigma_d": sigma_d,
        "n_recommended": n,
        "se_mb": float(se_mb),
        "ci_half_width_mb": float(1.96 * se_mb),
        "mde_mb": float(mde_mb),
        "games": int(d.size),
        "blocks": blocks,
        "cells": [c.label for c in cells],
        "label": "pilot; 0.4 vs 0.5 conditional lie rate against O4",
        "tau_0": TAU_0,
        "posterior": posterior_diagnostics(),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=20_000)
    ap.add_argument("--out", default="artifacts/summaries/pilot.json")
    args = ap.parse_args(argv)
    result = run_pilot(games=args.games)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
