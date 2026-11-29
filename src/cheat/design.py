"""Frozen design constants: grid, H1 delta rule and train/evaluation split."""
from __future__ import annotations

import math

import numpy as np

LAMBDAS = tuple(i / 10.0 for i in range(11))
TAUS = (0.20, 0.35, 0.50, 0.65, 0.80, 0.95)
OPPONENTS = ("O1", "O2", "O3", "O4", "O5", "O6")
H4_OPPONENTS = ("O1", "O2", "O3", "O4", "O6")
GRID_STEP = 0.1
N_UNIQUE_CELLS = 286


def h1_delta(lambda_star: float) -> float:
    """The H1 normalisation delta, defined only on the 0.1 grid.

    ``delta = floor_to_grid(min(0.2, lambda*, 1-lambda*))``.  A non-grid value
    such as the abstraction's lambda_abs (0.072) is rejected: feeding it would
    round delta to zero and fire a spurious one-sided branch.
    """
    if not any(abs(lambda_star - g) <= 1e-9 for g in LAMBDAS):
        raise ValueError(
            f"lambda*={lambda_star!r} is not a member of the 0.1 grid; "
            "lambda_abs is not a substitute"
        )
    raw = min(0.2, lambda_star, 1.0 - lambda_star)
    return math.floor(raw / GRID_STEP + 1e-9) * GRID_STEP


def is_corner(lambda_star: float) -> bool:
    return abs(lambda_star) <= 1e-9 or abs(lambda_star - 1.0) <= 1e-9


def nearest_tau(tau: float) -> float:
    return min(TAUS, key=lambda t: abs(t - tau))


def train_eval_split(master_seed: int, n_blocks: int = 100) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Frozen 50/50 split; first half of the block ids trains, second half tests."""
    if n_blocks < 2:
        raise ValueError("need at least two blocks")
    half = n_blocks // 2
    return tuple(range(half)), tuple(range(half, n_blocks))


def grid_cells() -> list[dict]:
    """The 286 unique cells: 11x2 tau-independent plus 11x6x4."""
    cells = []
    cid = 0
    for lam in LAMBDAS:
        for opp in ("O1", "O2"):
            cells.append(
                dict(cell_id=cid, lambda_param=lam, tau=0.5, opponent=opp,
                     lambda_source="grid")
            )
            cid += 1
    for lam in LAMBDAS:
        for tau in TAUS:
            for opp in ("O3", "O4", "O5", "O6"):
                cells.append(
                    dict(cell_id=cid, lambda_param=lam, tau=tau, opponent=opp,
                         lambda_source="grid")
                )
                cid += 1
    assert len(cells) == N_UNIQUE_CELLS
    return cells


def h4_cells(lambda_abs: float, tau_abs: float) -> list[dict]:
    tg = nearest_tau(tau_abs)
    out = []
    base = N_UNIQUE_CELLS
    for i, opp in enumerate(H4_OPPONENTS):
        out.append(
            dict(
                cell_id=base + i,
                lambda_param=lambda_abs,
                tau=tg,
                opponent=opp,
                lambda_source="abs",
                lambda_abs=lambda_abs,
                tau_abs=tau_abs,
                opponent_lambda=lambda_abs,
            )
        )
    return out
