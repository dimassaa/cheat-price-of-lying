"""Frozen design constants for revision 6.

Two orthogonal 11-point grids define the measured family: the liar's
conditional lie rate ``lambda_param`` and the challenger's fixed call
probability ``c`` (SPEC 3.4, R11).  The H1 interaction is read off the four
cells at the grid corners ``lambda`` in {0, 1} and ``c`` in {0.1, 0.9}.
"""
from __future__ import annotations

import math

LAMBDAS = tuple(i / 10.0 for i in range(11))
C_GRID = tuple(i / 10.0 for i in range(11))
GRID_STEP = 0.1
N_UNIQUE_CELLS = len(LAMBDAS) * len(C_GRID)  # 121
INTERIOR_C = C_GRID[1:-1]  # 0.1 .. 0.9, nine levels
H1_CELLS = ((1.0, 0.1), (0.0, 0.1), (1.0, 0.9), (0.0, 0.9))
H3_POOL_C = INTERIOR_C
H2_DEADBAND_MB = 5.0
GATE_DEADBAND_MB = {"smoke": 5.0, "full": 10.0}
GATE_PREMIUM_RANGE_MB = 40.0
GATE_PREMIUM_MIN_SIGNIFICANT = 5  # of 11 c levels, authoritative pilot only
INTERACTION_MDE_MAX_MB = 30.0
H4_DROP_MB = 20.0
CAP_DOMINATED_MASS = 0.5


def h3_delta(lambda_star: float) -> float:
    """The H3 normalisation delta, defined only on the 0.1 grid.

    ``delta = floor_to_grid(min(0.2, lambda*, 1-lambda*))``.  A non-grid value
    such as the abstraction's ``lambda_abs`` (pilot 0.072) is rejected: feeding
    it would round delta to zero and fire a spurious one-sided branch.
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


def nearest_c(c: float) -> float:
    """The grid call probability nearest a projected call frequency."""
    return min(C_GRID, key=lambda x: abs(x - c))


def train_eval_split(n_blocks: int = 100) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Frozen 50/50 split; first half of the block ids trains, second half tests."""
    if n_blocks < 2:
        raise ValueError("need at least two blocks")
    half = n_blocks // 2
    return tuple(range(half)), tuple(range(half, n_blocks))


def grid_cells() -> list[dict]:
    """The 121 unique cells: 11 lie rates x 11 call probabilities."""
    cells = []
    cid = 0
    for lam in LAMBDAS:
        for c in C_GRID:
            cells.append(
                dict(cell_id=cid, lambda_param=lam, c=c, lambda_source="grid")
            )
            cid += 1
    assert len(cells) == N_UNIQUE_CELLS
    return cells


def h4_cell(lambda_abs: float, c_abs: float) -> dict:
    """The single off-grid H4 cell at ``(lambda_abs, nearest_c(c_abs))``.

    It is not one of the 121; it evaluates the run-time pooled CFR lie rate at
    its own value rather than inverting a grid-defined confidence set.
    """
    c_g = nearest_c(c_abs)
    return dict(
        cell_id=N_UNIQUE_CELLS,
        lambda_param=float(lambda_abs),
        c=float(c_g),
        lambda_source="abs",
        lambda_abs=float(lambda_abs),
        c_abs=float(c_abs),
        c_g=float(c_g),
    )
