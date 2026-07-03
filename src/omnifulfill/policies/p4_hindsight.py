"""P4 — hindsight benchmarks (PROJECT_PLAN.md §3.5): a bracket on true OPT.

The full-horizon hindsight MILP is intractable at experiment scale (~5M
binaries), so P4 provides two tractable objects that bracket it — see
docs/p4_hindsight_bounds.md for the validity argument:

* `hindsight_lower_bound` (P4a): a *provable* lower bound on any policy's
  measured cost, from two independent relaxations: (i) drop inventory and
  capacity coupling so every order is fulfilled at its unconstrained minimum
  cost (single best store vs single best DC vs per-line rejection mix; splits
  across node classes are dominated), and (ii) walk-in lost sales are at least
  demand minus *initial* true stock, per store and SKU.

* `P4DayClairvoyant` (P4b): an *achievable* benchmark — a cheating policy that
  batches each whole day and co-optimizes order assignment against that day's
  realized walk-in demand (sell variables s share stock with picks). It is
  clairvoyant within the day, myopic across days.

True hindsight OPT lies in [P4a, realized P4b cost]. Report both.
"""

from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
import pulp

from .. import costs as C
from ..costs import CostParams
from ..demand import DemandTrace, Forecast, Order
from ..network import Network
from ..state import NetworkState
from .base import Assignment, LineAssignment
from .p2_milp import P2BatchMILP

# --------------------------------------------------------------------- P4a


def _ship_fixed_all_nodes(network: Network, xy: np.ndarray, p: CostParams) -> np.ndarray:
    """Fixed + distance shipping cost (weight-0) per node, best route.

    Vectorized twin of costs.best_package_shipping at weight 0; equality is
    pinned by a test. The route choice is weight-independent because both
    routes charge the same per-kg rate.
    """
    d = network.distances_to(xy)
    fixed = p.ship_base + p.ship_per_km * d
    if network.has_sortation:
        sc_xy = network.sortation_xy[network.store_sortation]
        sc_d = np.hypot(*(sc_xy - xy).T) * network.circuity
        via_sc = p.sortation_injection_fee + p.sortation_base + p.sortation_per_km * sc_d
        fixed[: network.n_stores] = np.minimum(fixed[: network.n_stores], via_sc)
    return fixed


def order_min_cost(order: Order, network: Network, p: CostParams) -> float:
    """Unconstrained minimum fulfillment cost of one order.

    Line costs differ across nodes only through the labor rate (two classes),
    so any assignment using both a store and a DC is dominated by moving all
    fulfilled lines to the DC and dropping the store package. The optimum is
    therefore: all fulfilled lines at the cheapest store, or at the cheapest
    DC, or full rejection — with the per-line fulfill/reject choice made
    independently within each candidate.
    """
    ship_fixed = _ship_fixed_all_nodes(network, order.xy, p)
    best_store = int(np.argmin(ship_fixed[: network.n_stores]))
    best_dc = network.n_stores + int(np.argmin(ship_fixed[network.n_stores :]))

    reject = [
        C.online_lost_sale_cost(float(network.sku_margin[line.sku]), line.qty, p)
        for line in order.lines
    ]
    best = sum(reject)  # full rejection
    for node in (best_store, best_dc):
        is_store = network.is_store(node)
        cost, fulfilled_any = 0.0, False
        for line, rej in zip(order.lines, reject):
            line_cost = (
                C.pick_labor_cost(is_store, line.qty, p)
                + p.ship_per_kg * line.qty * float(network.sku_weight_kg[line.sku])
            )
            if line_cost < rej:
                cost += line_cost
                fulfilled_any = True
            else:
                cost += rej
        if fulfilled_any:
            cost += float(ship_fixed[node]) + p.package_fixed
        best = min(best, cost)
    return best


def hindsight_lower_bound(
    network: Network, trace: DemandTrace, p: CostParams, warmup_days: int
) -> dict:
    """Provable lower bound on any policy's measured total cost (P4a)."""
    lb_fulfillment = sum(
        order_min_cost(order, network, p)
        for order in trace.orders
        if order.day >= warmup_days
    )
    n_stores = network.n_stores
    demand = trace.walkin_demand[warmup_days:].sum(axis=0)
    stock0 = np.maximum(
        network.initial_inventory[:n_stores] - trace.phantom[:n_stores], 0
    )
    unavoidable = np.maximum(demand - stock0, 0)
    lb_walkin = p.walkin_lost_sale_margin_factor * float(
        (unavoidable * network.sku_margin[None, :]).sum()
    )
    return {
        "lb_fulfillment": round(lb_fulfillment, 6),
        "lb_walkin_lost": round(lb_walkin, 6),
        "lb_total": round(lb_fulfillment + lb_walkin, 6),
    }


# --------------------------------------------------------------------- P4b


class P4DayClairvoyant(P2BatchMILP):
    """Cheating benchmark: whole-day batches, sees the day's realized walk-in
    demand and true (phantom-corrected) stock. Not a real policy — its cost is
    an achievable reference point above the true hindsight optimum."""

    name = "p4_day_clairvoyant"
    needs_trace = True

    def __init__(self, network: Network, cost_params: CostParams, policy_cfg: dict,
                 trace: DemandTrace):
        super().__init__(network, cost_params, policy_cfg)
        self.batch_minutes = 24.0 * 60.0  # one batch per day
        self.time_limit_s = float(policy_cfg["hindsight_time_limit_s"])
        self._trace = trace

    def assign(
        self, orders: list[Order], state: NetworkState, forecast: Forecast
    ) -> list[Assignment]:
        day = orders[0].day
        walkin_today = self._trace.walkin_demand[day]
        candidates, dists = self._candidates(orders, state)
        if not any(c for per_order in candidates for c in per_order):
            return [
                Assignment(o, tuple(LineAssignment(i, None) for i in range(len(o.lines))))
                for o in orders
            ]

        p = self.cost_params
        model = pulp.LpProblem("p4_day", pulp.LpMinimize)
        x: dict[tuple[int, int, int], pulp.LpVariable] = {}
        objective = []
        inventory_terms: dict[tuple[int, int], list] = defaultdict(list)
        capacity_terms: dict[int, list] = defaultdict(list)

        for oi, order in enumerate(orders):
            order_nodes = sorted({n for line_cands in candidates[oi] for n in line_cands})
            y = {}
            for n in order_nodes:
                y[n] = pulp.LpVariable(f"y_{oi}_{n}", 0, 1)
                ship_fixed, _, _ = C.best_package_shipping(
                    float(dists[oi][n]), self._sc_km(n, order), 0.0, p
                )
                objective.append((ship_fixed + p.package_fixed) * y[n])
            for i, line in enumerate(order.lines):
                if not candidates[oi][i]:
                    continue
                r = pulp.LpVariable(f"r_{oi}_{i}", 0, 1)
                objective.append(
                    C.online_lost_sale_cost(self.network.sku_margin[line.sku], line.qty, p) * r
                )
                line_vars = []
                for n in candidates[oi][i]:
                    v = pulp.LpVariable(f"x_{oi}_{i}_{n}", cat="Binary")
                    x[oi, i, n] = v
                    line_vars.append(v)
                    objective.append(self._line_cost(order, line, n, state, forecast) * v)
                    model += v <= y[n]
                    inventory_terms[n, line.sku].append(line.qty * v)
                    capacity_terms[n].append(line.qty * v)
                model += pulp.lpSum(line_vars) + r == 1

        # Walk-in co-optimization: today's realized demand competes for the
        # same stock. Selling s units avoids s * margin of walk-in loss. Only
        # cells touched by candidate picks need modeling; untouched cells sell
        # greedily in the simulator regardless of this batch's decisions.
        for (n, sku), terms in inventory_terms.items():
            stock = int(state.true[n, sku])  # clairvoyant: true, not record
            if self.network.is_store(n) and walkin_today[n, sku] > 0:
                s = pulp.LpVariable(f"s_{n}_{sku}", 0, int(walkin_today[n, sku]))
                objective.append(
                    -p.walkin_lost_sale_margin_factor * float(self.network.sku_margin[sku]) * s
                )
                model += pulp.lpSum(terms) + s <= stock
            else:
                model += pulp.lpSum(terms) <= stock
        for n, terms in capacity_terms.items():
            model += pulp.lpSum(terms) <= int(state.capacity_left[n])
        model += pulp.lpSum(objective)

        start = time.perf_counter()
        model.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=self.time_limit_s))
        self.solve_seconds.append(time.perf_counter() - start)

        if pulp.LpStatus[model.status] != "Optimal" or any(
            v.varValue is None for v in x.values()
        ):
            self.n_fallback_batches += 1
            return self._fallback.assign(orders, state, forecast)
        return self._extract(orders, candidates, dists, x, state)
