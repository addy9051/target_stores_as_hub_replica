"""Small statistical utilities (no scipy dependency)."""

from __future__ import annotations

import math

# Two-sided 95% Student-t critical values for df = 1..30; beyond that the
# normal value 1.96 is used (error < 0.5% at df > 30).
_T_CRIT_95 = (
    12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
    2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
    2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042,
)


def t_crit_95(df: int) -> float:
    """Two-sided 95% t critical value for df degrees of freedom."""
    if df < 1:
        raise ValueError("degrees of freedom must be >= 1")
    return _T_CRIT_95[df - 1] if df <= len(_T_CRIT_95) else 1.96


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
