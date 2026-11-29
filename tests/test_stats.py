"""Statistics fixtures (Task 5)."""
from __future__ import annotations

from math import comb
from statistics import NormalDist

import numpy as np
import pytest

from cheat.stats import (
    holm,
    mcnemar_exact,
    paired_bootstrap,
    spearman_permutation,
    spearman_rho,
    wilson,
)


def test_wilson_matches_closed_form():
    k, n, level = 5, 20, 0.95
    z = NormalDist().inv_cdf(1 - (1 - level) / 2)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo, hi = wilson(k, n, level)
    assert lo == pytest.approx(center - half, abs=1e-12)
    assert hi == pytest.approx(center + half, abs=1e-12)


def test_wilson_zero_denominator_is_full_interval():
    assert wilson(0, 0) == (0.0, 1.0)
    lo, hi = wilson(0, 10)
    assert lo == 0.0 and hi > 0.0


def test_mcnemar_exact_small_table():
    # SPEC 9 fixture: the helper is the exact one-sided tail.
    assert mcnemar_exact(0, 5) == pytest.approx(1.0 / 32.0)
    assert mcnemar_exact(0, 0) == 1.0


def test_mcnemar_two_sided_doubles_the_tail():
    from cheat.stats import mcnemar_two_sided

    assert mcnemar_two_sided(0, 5) == pytest.approx(1.0 / 16.0)


def test_holm_is_monotone_in_sorted_p():
    reject = holm([0.01, 0.03, 0.04, 0.001], alpha=0.05)
    # Sorted: .001 <= .0125, .01 <= .0167, .03 <= .025 fails, .04 also fails.
    assert reject == [True, False, False, True]

    reject2 = holm([0.001, 0.02, 0.04], alpha=0.05)
    assert reject2 == [True, True, True]


def test_bootstrap_recovers_known_mean():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    delta, lo, hi = paired_bootstrap(a, np.zeros_like(a), resamples=2000, seed=3)
    assert delta == pytest.approx(3.0)
    assert lo <= delta <= hi


def test_permutation_exact_enumerates_720():
    x = np.arange(6, dtype=float)
    rho, p = spearman_permutation(x, x)
    assert rho == pytest.approx(1.0)
    assert p == pytest.approx(2.0 / 720.0)
    # The p-value is a multiple of 1/720 by construction.
    assert abs(p * 720 - round(p * 720)) < 1e-9


def test_spearman_negative_direction():
    x = np.arange(6, dtype=float)
    y = -x
    rho, p = spearman_permutation(x, y)
    assert rho == pytest.approx(-1.0)
    assert p == pytest.approx(2.0 / 720.0)
