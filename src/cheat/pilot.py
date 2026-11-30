"""Pilot estimate of the paired-difference SD and the interaction MDE.

The pilot is six cells on shared deals: the four H1 corners
``(lambda, c)`` in {0, 1} x {0.1, 0.9} and two adjacent cells at ``c = 0.5``
for the single-contrast ``sigma_d``.  The campaign SE of ``I`` follows from
the pilot's block SE by the ``sqrt(n_pilot / n_campaign)`` scaling (SPEC 4.2).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .design import INTERACTION_MDE_MAX_MB
from .rules import FULL, DeckSpec
from .stats import interaction_se
from .tournament import CellSpec, make_deals, simulate_block

PILOT_CELLS = (
    (0.0, 0.1), (1.0, 0.1), (0.0, 0.9), (1.0, 0.9),  # H1 corners
    (0.4, 0.5), (0.5, 0.5),                          # sigma_d pair
)
Z_POWER = 1.96 + 0.84


def run_pilot(deck: DeckSpec = FULL, master_seed: int = 20261129,
              games: int = 10_000, blocks: int = 10) -> dict:
    per_block = max(2, games // (2 * blocks))
    deals = make_deals(deck, master_seed, blocks, per_block)
    specs = [CellSpec(9001 + i, lam, c) for i, (lam, c) in enumerate(PILOT_CELLS)]

    block_ev: dict[tuple[float, float], list[float]] = {}
    payoffs: dict[tuple[float, float], list[np.ndarray]] = {}
    for spec in specs:
        ev = []
        pay = []
        for b in range(blocks):
            r = simulate_block(
                deck, spec, *deals[b], block_id=b, master_seed=master_seed,
                return_payoffs=True,
            )
            ev.append(r["sum_focal"] / r["n_games"])
            pay.append(r["focal_payoffs"].astype(np.float64))
        block_ev[(spec.lambda_param, spec.c)] = ev
        payoffs[(spec.lambda_param, spec.c)] = pay

    arrays = {k: np.asarray(v, dtype=np.float64) for k, v in block_ev.items()}
    inter = interaction_se(arrays)
    i_point = float(
        ((arrays[(1.0, 0.1)] - arrays[(0.0, 0.1)])
         - (arrays[(1.0, 0.9)] - arrays[(0.0, 0.9)])).mean()
    )

    d = np.concatenate([
        payoffs[(0.4, 0.5)][b] - payoffs[(0.5, 0.5)][b] for b in range(blocks)
    ])
    sigma_d = float(d.std(ddof=1))
    games_per_cell = 2 * blocks * per_block

    def single_mde(n: int) -> float:
        return float(Z_POWER * 1000.0 * sigma_d / np.sqrt(n))

    def projected_interaction_mde(n: int) -> float:
        return float(Z_POWER * 1000.0 * inter * np.sqrt(games_per_cell / n))

    mde_at_20000 = projected_interaction_mde(20_000)
    n_recommended = 20_000
    if sigma_d > 1.0 or mde_at_20000 > INTERACTION_MDE_MAX_MB:
        n_recommended = 40_000
    interaction_mde = projected_interaction_mde(n_recommended)

    return {
        "sigma_d": sigma_d,
        "n_recommended": n_recommended,
        "se_mb": float(1000.0 * sigma_d / np.sqrt(n_recommended)),
        "ci_half_width_mb": float(1.96 * 1000.0 * sigma_d / np.sqrt(n_recommended)),
        "mde_mb": single_mde(n_recommended),
        "interaction_mb": i_point * 1000.0,
        "interaction_se_pilot_mb": float(1000.0 * inter),
        "interaction_mde_at_20000_mb": mde_at_20000,
        "interaction_mde_mb": interaction_mde,
        "interaction_mde_ok": bool(interaction_mde <= INTERACTION_MDE_MAX_MB),
        "games": int(games_per_cell),
        "blocks": blocks,
        "deals_per_block": per_block,
        "cells": [f"lambda={lam:.1f}/c={c:.1f}" for lam, c in PILOT_CELLS],
        "label": "pilot; H1 corners plus the c=0.5 adjacent pair",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=10_000)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--out", default="artifacts/summaries/pilot.json")
    args = ap.parse_args(argv)
    result = run_pilot(games=args.games, blocks=args.blocks)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
