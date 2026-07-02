"""Small statistical utilities (no scipy dependency)."""

from __future__ import annotations

import math


def poisson_sf(s: int, mu: float) -> float:
    """Survival function P(D >= s) for D ~ Poisson(mu).

    Exact iterative CDF for small mu; normal approximation with continuity
    correction for mu > 50, where the exact sum is long and the approximation
    error is far below the forecast noise this feeds on.
    """
    if s <= 0:
        return 1.0
    if mu <= 0.0:
        return 0.0
    if mu > 50.0:
        z = (s - 0.5 - mu) / math.sqrt(mu)
        return 0.5 * math.erfc(z / math.sqrt(2.0))
    if s - 1 > mu + 12.0 * math.sqrt(mu):
        return 0.0  # tail beyond ~12 sigma
    pmf = math.exp(-mu)
    cdf = pmf
    for k in range(1, s):
        pmf *= mu / k
        cdf += pmf
    return max(1.0 - cdf, 0.0)
