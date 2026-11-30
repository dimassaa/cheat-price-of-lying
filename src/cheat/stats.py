"""Statistics primitives used by the experiment driver.

All intervals are two-sided at 95% unless a caller passes another level.
Proportions use Wilson score intervals; paired deltas use a block bootstrap
with a bias-corrected percentile adjustment.  No bare p-value is reported as a
headline: effect sizes always carry an interval.
"""
from __future__ import annotations

from itertools import permutations
from math import comb
from statistics import NormalDist

import numpy as np

Z95 = NormalDist().inv_cdf(0.975)


def wilson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 1.0)
    if not 0 <= k <= n:
        raise ValueError("k must be in [0, n]")
    z = NormalDist().inv_cdf(1.0 - (1.0 - level) / 2.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return (float(lo), float(hi))


def paired_bootstrap(
    blocks_a: np.ndarray,
    blocks_b: np.ndarray,
    resamples: int = 10_000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Bias-corrected percentile interval for mean(a - b) over paired blocks."""
    a = np.asarray(blocks_a, dtype=np.float64)
    b = np.asarray(blocks_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("paired bootstrap needs two equal-length block vectors")
    diff = a - b
    observed = float(diff.mean())
    rng = np.random.default_rng(seed)
    n = diff.size
    idx = rng.integers(0, n, size=(resamples, n))
    means = diff[idx].mean(axis=1)
    # Bias correction: z0 = Phi^-1(fraction of bootstrap means below observed).
    below = float(np.mean(means < observed))
    below = min(max(below, 1.0 / (resamples + 1)), 1.0 - 1.0 / (resamples + 1))
    z0 = NormalDist().inv_cdf(below)
    alpha = 1.0 - level
    zl = NormalDist().inv_cdf(alpha / 2.0)
    zh = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    lo_q = NormalDist().cdf(2.0 * z0 + zl)
    hi_q = NormalDist().cdf(2.0 * z0 + zh)
    lo = float(np.quantile(means, lo_q))
    hi = float(np.quantile(means, hi_q))
    return observed, lo, hi


def bootstrap_mean(values: np.ndarray, resamples: int = 10_000, seed: int = 0,
                   level: float = 0.95) -> tuple[float, float, float]:
    a = np.asarray(values, dtype=np.float64)
    zeros = np.zeros_like(a)
    return paired_bootstrap(a, zeros, resamples=resamples, seed=seed, level=level)


def _bc_interval(observed: float, means: np.ndarray, level: float) -> tuple[float, float]:
    """Bias-corrected percentile interval from bootstrap replicate means."""
    below = float(np.mean(means < observed))
    denom = len(means) + 1
    below = min(max(below, 1.0 / denom), 1.0 - 1.0 / denom)
    z0 = NormalDist().inv_cdf(below)
    alpha = 1.0 - level
    zl = NormalDist().inv_cdf(alpha / 2.0)
    zh = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    lo_q = NormalDist().cdf(2.0 * z0 + zl)
    hi_q = NormalDist().cdf(2.0 * z0 + zh)
    return float(np.quantile(means, lo_q)), float(np.quantile(means, hi_q))


def interaction_contrast(blocks: dict[tuple[float, float], np.ndarray],
                         resamples: int = 10_000, seed: int = 0,
                         level: float = 0.95) -> tuple[float, float, float]:
    """H1 interaction ``[EV(1,0.1)-EV(0,0.1)] - [EV(1,0.9)-EV(0,0.9)]``.

    ``blocks`` maps the four ``(lambda, c)`` cells to paired block vectors.
    Every replicate re-reads all four cells on the same resampled blocks, so
    the contrast stays paired within a deal block (SPEC 4.2, 5).
    """
    hi_lo = np.asarray(blocks[(1.0, 0.1)], dtype=np.float64)
    zero_lo = np.asarray(blocks[(0.0, 0.1)], dtype=np.float64)
    hi_hi = np.asarray(blocks[(1.0, 0.9)], dtype=np.float64)
    zero_hi = np.asarray(blocks[(0.0, 0.9)], dtype=np.float64)
    if not (hi_lo.shape == zero_lo.shape == hi_hi.shape == zero_hi.shape):
        raise ValueError("the four interaction cells need equal-length block vectors")
    if hi_lo.ndim != 1:
        raise ValueError("interaction contrast needs one scalar per block")
    diff = (hi_lo - zero_lo) - (hi_hi - zero_hi)
    observed = float(diff.mean())
    rng = np.random.default_rng(seed)
    n = diff.size
    idx = rng.integers(0, n, size=(resamples, n))
    reps = ((hi_lo[idx] - zero_lo[idx]) - (hi_hi[idx] - zero_hi[idx])).mean(axis=1)
    lo, hi = _bc_interval(observed, reps, level)
    return observed, lo, hi


def interaction_se(blocks: dict[tuple[float, float], np.ndarray]) -> float:
    """Paired-block standard error of the H1 interaction at the pilot size."""
    vecs = [np.asarray(blocks[k], dtype=np.float64) for k in
            ((1.0, 0.1), (0.0, 0.1), (1.0, 0.9), (0.0, 0.9))]
    diff = (vecs[0] - vecs[1]) - (vecs[2] - vecs[3])
    if diff.size < 2:
        return float("inf")
    return float(diff.std(ddof=1) / np.sqrt(diff.size))


def mcnemar_exact(b: int, c: int) -> float:
    """Exact one-sided binomial tail for McNemar's discordant pairs.

    The SPEC 9 fixture fixes the small-table value at ``b=0, c=5 -> 1/32``,
    which is the one-sided tail ``sum_{i<=min(b,c)} C(n,i)/2^n``.  The
    experiment doubles this value for the two-sided test; the helper itself is
    the tail so the fixture is reproducible.
    """
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / (2 ** n)
    return min(1.0, tail)


def mcnemar_two_sided(b: int, c: int) -> float:
    return min(1.0, 2.0 * mcnemar_exact(b, c))


def holm(pvalues: list[float], alpha: float = 0.05) -> list[bool]:
    """Holm step-down rejections, returned in the input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    reject = [False] * m
    still = True
    for rank, i in enumerate(order):
        if still and pvalues[i] <= alpha / (m - rank):
            reject[i] = True
        else:
            still = False
    return reject


def _ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(1, len(x) + 1, dtype=np.float64)
    return ranks


def spearman_rho(x, y) -> float:
    rx = _ranks(np.asarray(x, dtype=np.float64))
    ry = _ranks(np.asarray(y, dtype=np.float64))
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / denom) if denom > 0 else 0.0


def spearman_permutation(x, y) -> tuple[float, float]:
    """Exact two-sided permutation p for Spearman rho over all n! orders.

    With n=6 this enumerates 720 permutations, as the preregistration states.
    """
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    if len(xv) != len(yv):
        raise ValueError("x and y must have the same length")
    if len(xv) > 8:
        raise ValueError("exact permutation is limited to n <= 8")
    rho = spearman_rho(xv, yv)
    hits = 0
    total = 0
    for perm in permutations(range(len(yv))):
        total += 1
        if abs(spearman_rho(xv, yv[list(perm)])) >= abs(rho) - 1e-12:
            hits += 1
    return rho, hits / total
