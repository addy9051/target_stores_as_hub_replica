"""Demand generation: online orders, walk-in demand, forecasts, record errors.

PROJECT_PLAN.md §3.3. Policies may see the Forecast but never the trace itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .network import Network

# Relative online-order intensity by hour of day (peaks lunch and evening).
HOUR_WEIGHTS = np.array(
    [0.2, 0.1, 0.1, 0.1, 0.2, 0.4, 0.7, 1.0, 1.3, 1.5, 1.6, 1.7,
     1.8, 1.7, 1.6, 1.5, 1.6, 1.8, 2.0, 2.1, 1.9, 1.5, 1.0, 0.5]
)


@dataclass(frozen=True)
class OrderLine:
    sku: int
    qty: int


@dataclass(frozen=True)
class Order:
    order_id: int
    t: float  # arrival time in days (fractional)
    day: int
    xy: np.ndarray  # customer location
    lines: tuple[OrderLine, ...]

    @property
    def total_units(self) -> int:
        return sum(line.qty for line in self.lines)


@dataclass(frozen=True)
class Forecast:
    """Noisy walk-in demand rate visible to policies (never the realized trace)."""

    walkin_rate_hat: np.ndarray  # (n_stores, n_skus) expected units/day
    horizon_days: int

    def expected_remaining_walkin(self, t: float) -> np.ndarray:
        remaining = max(self.horizon_days - t, 0.0)
        return self.walkin_rate_hat * remaining


@dataclass(frozen=True)
class DemandTrace:
    orders: tuple[Order, ...]  # sorted by t
    walkin_demand: np.ndarray  # (horizon, n_stores, n_skus) int64, realized
    walkin_rate: np.ndarray  # (n_stores, n_skus) true daily rate
    phantom: np.ndarray  # (n_nodes, n_skus) int64 record overstatement at t=0
    forecast: Forecast


def _basket_line_probs(dcfg: dict) -> np.ndarray:
    p = float(dcfg["basket_geom_p"])
    max_lines = int(dcfg["max_basket_lines"])
    probs = (1.0 - p) ** np.arange(max_lines)
    return probs / probs.sum()


def expected_daily_online_units(cfg: dict) -> float:
    """E[orders/day] x E[lines/order] x E[qty/line]; used for inventory sizing."""
    dcfg = cfg["demand"]
    line_probs = _basket_line_probs(dcfg)
    e_lines = float((line_probs * np.arange(1, len(line_probs) + 1)).sum())
    qty_probs = np.asarray(dcfg["line_qty_probs"], dtype=float)
    e_qty = float((qty_probs * np.arange(1, len(qty_probs) + 1)).sum())
    return float(dcfg["online_orders_per_day"]) * e_lines * e_qty


def _normalized_dow(dcfg: dict) -> np.ndarray:
    dow = np.asarray(dcfg["dow_factors"], dtype=float)
    return dow / dow.mean()


def generate_demand(cfg: dict, network: "Network", rng: np.random.Generator) -> DemandTrace:
    dcfg = cfg["demand"]
    horizon = int(dcfg["horizon_days"])
    # One independent stream per component so toggling one factor (e.g.
    # record_inaccuracy_prob) cannot shift the draws of the others — cells
    # stay paired across factor levels at the same seed (PROJECT_PLAN.md §3.6).
    order_rng, walkin_rng, phantom_rng, forecast_rng = rng.spawn(4)
    dow = _normalized_dow(dcfg)
    line_probs = _basket_line_probs(dcfg)
    qty_probs = np.asarray(dcfg["line_qty_probs"], dtype=float)
    qty_probs = qty_probs / qty_probs.sum()
    hour_probs = HOUR_WEIGHTS / HOUR_WEIGHTS.sum()
    pop = network.sku_popularity
    orders_per_day = float(dcfg["online_orders_per_day"])

    orders: list[Order] = []
    order_id = 0
    for day in range(horizon):
        n_orders = order_rng.poisson(orders_per_day * dow[day % 7])
        if n_orders == 0:
            continue
        hours = order_rng.choice(24, size=n_orders, p=hour_probs) + order_rng.random(n_orders)
        times = np.sort(day + hours / 24.0)
        locations = network.geography.sample_points(order_rng, n_orders)
        n_lines_all = order_rng.choice(np.arange(1, len(line_probs) + 1), size=n_orders, p=line_probs)
        for i in range(n_orders):
            n_lines = int(n_lines_all[i])
            skus = order_rng.choice(network.n_skus, size=min(n_lines, network.n_skus), replace=False, p=pop)
            qtys = order_rng.choice(np.arange(1, len(qty_probs) + 1), size=len(skus), p=qty_probs)
            lines = tuple(OrderLine(int(s), int(q)) for s, q in zip(skus, qtys))
            orders.append(Order(order_id, float(times[i]), day, locations[i], lines))
            order_id += 1

    # Walk-in demand: per store per SKU per day, Poisson around a rate that is
    # proportional to local density and SKU popularity, with the same weekly cycle.
    walkin_rate = (
        float(dcfg["walkin_units_per_day"])
        * network.store_walkin_weight[:, None]
        * pop[None, :]
    )
    walkin_demand = np.empty((horizon, network.n_stores, network.n_skus), dtype=np.int64)
    for day in range(horizon):
        walkin_demand[day] = walkin_rng.poisson(walkin_rate * dow[day % 7])

    # Inventory-record inaccuracy: store records overstate truth by 1..max units.
    p_err = float(dcfg["record_inaccuracy_prob"])
    phantom = np.zeros((network.n_nodes, network.n_skus), dtype=np.int64)
    if p_err > 0:
        hit = phantom_rng.random((network.n_stores, network.n_skus)) < p_err
        units = phantom_rng.integers(1, int(dcfg["phantom_units_max"]) + 1, hit.shape)
        phantom[: network.n_stores] = np.where(hit, units, 0)

    # Forecast: true rate with mean-one multiplicative lognormal noise of the
    # configured coefficient of variation (0 -> perfect forecast).
    err = float(dcfg["forecast_error"])
    sigma = float(np.sqrt(np.log(1.0 + err**2)))
    noise = forecast_rng.lognormal(-0.5 * sigma**2, sigma, walkin_rate.shape)
    forecast = Forecast(walkin_rate_hat=walkin_rate * noise, horizon_days=horizon)

    return DemandTrace(
        orders=tuple(orders),
        walkin_demand=walkin_demand,
        walkin_rate=walkin_rate,
        phantom=phantom,
        forecast=forecast,
    )
