"""poisson_sf against hand-computed values and structural properties."""

import math

import pytest

from omnifulfill.stats import poisson_sf


def test_boundaries():
    assert poisson_sf(0, 5.0) == 1.0
    assert poisson_sf(-1, 5.0) == 1.0
    assert poisson_sf(3, 0.0) == 0.0


def test_hand_computed_small_mu():
    # P(D >= 1) = 1 - e^-2
    assert poisson_sf(1, 2.0) == pytest.approx(1 - math.exp(-2), abs=1e-12)
    # P(D >= 3) = 1 - e^-2 (1 + 2 + 2)
    assert poisson_sf(3, 2.0) == pytest.approx(1 - 5 * math.exp(-2), abs=1e-12)


def test_monotone_in_s_and_mu():
    values_s = [poisson_sf(s, 10.0) for s in range(0, 30)]
    assert all(a >= b for a, b in zip(values_s, values_s[1:]))
    values_mu = [poisson_sf(10, mu) for mu in (1.0, 5.0, 10.0, 20.0, 60.0)]
    assert all(a <= b for a, b in zip(values_mu, values_mu[1:]))


def test_deep_tail_is_zero():
    assert poisson_sf(500, 2.0) == 0.0


def test_normal_approx_regime():
    # Median of Poisson(100) is ~100: sf(100) should be near 0.5.
    assert poisson_sf(100, 100.0) == pytest.approx(0.5, abs=0.03)
    # Continuity across the mu=50 switch between exact and approximate.
    assert poisson_sf(55, 49.9) == pytest.approx(poisson_sf(55, 50.1), abs=0.02)
    assert 0.0 < poisson_sf(130, 100.0) < 0.01
