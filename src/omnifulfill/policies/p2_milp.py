"""P2 — batch cost-minimizing MILP (PROJECT_PLAN.md §3.5).

Orders are buffered for `batch_minutes` and assigned by solving a MILP whose
objective is exactly the fulfillment cost the simulator will charge: the
fixed + distance part of shipping and the per-package fee via node-usage
variables y, and pick labor, per-kg shipping, and lost-sale costs via line
variables x / r. Consolidation is rewarded because a second node for the same
order incurs its own y cost. See docs/p2_milp_formulation.md for the
formulation and its exactness argument.

Robustness: if CBC returns anything other than a proven-optimal solution the
whole batch falls back to the myopic P1 rule (counted in n_fallback_batches);
individual extracted picks are additionally re-checked against a BatchLedger
and patched myopically if ever infeasible (counted in n_patches).
"""

from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
import pulp

from .. import costs as C
from ..costs import CostParams
from ..demand import Forecast, Order
from ..network import Network
from ..state import NetworkState
from .base import Assignment, BatchLedger, LineAssignment, SourcingPolicy
from .p1_myopic import P1Myopic


class P2BatchMILP(SourcingPolicy):
    name = "p2_batch_milp"

    def __init__(self, network: Network, cost_params: CostParams, policy_cfg: dict):
        super().__init__(network, cost_params, policy_cfg)
        self.batch_minutes = float(policy_cfg["batch_minutes"])
        self.n_candidate_stores = int(policy_cfg["candidate_stores"])
        self.time_limit_s = float(policy_cfg["milp_time_limit_s"])
        self._fallback = P1Myopic(network, cost_params, policy_cfg)
        self.solve_seconds: list[float] = []
        self.n_fallback_batches = 0
        self.n_patches = 0

    # ------------------------------------------------------------------ build

    def _candidates(
        self, orders: list[Order], state: NetworkState
    ) -> tuple[list[list[list[int]]], list[np.ndarray]]:
        """Per order: distances to all nodes and per-line feasible candidate nodes.

        Candidates are the nearest `candidate_stores` stores plus all DCs; if
        none of those has stock+capacity for a line, the nearest 3 feasible
        nodes anywhere are added so pruning never rejects a fillable line.
        """
        net = self.network
        record, cap = state.record, state.capacity_left
        per_order: list[list[list[int]]] = []
        dists_per_order: list[np.ndarray] = []
        for order in orders:
            dists = net.distances_to(order.xy)
            k = min(self.n_candidate_stores, net.n_stores)
            near_stores = np.argpartition(dists[: net.n_stores], k - 1)[:k]
            base_nodes = [int(n) for n in near_stores] + list(range(net.n_stores, net.n_nodes))
            per_line: list[list[int]] = []
            for line in order.lines:
                feasible = [
                    n for n in base_nodes
                    if record[n, line.sku] >= line.qty and cap[n] >= line.qty
                ]
                if not feasible:
                    anywhere = np.nonzero(
                        (record[:, line.sku] >= line.qty) & (cap >= line.qty)
                    )[0]
                    if len(anywhere):
                        feasible = [int(n) for n in anywhere[np.argsort(dists[anywhere])][:3]]
                per_line.append(feasible)
            per_order.append(per_line)
            dists_per_order.append(dists)
        return per_order, dists_per_order

    def _line_cost(
        self, order: Order, line, node: int, state: NetworkState, forecast: Forecast | None
    ) -> float:
        """Objective coefficient for assigning this line to this node.

        P2 charges the real per-line costs (labor + per-kg shipping). P3
        overrides this to add the walk-in opportunity-cost penalty.
        """
        p = self.cost_params
        return (
            C.pick_labor_cost(self.network.is_store(node), line.qty, p)
            + p.ship_per_kg * line.qty * float(self.network.sku_weight_kg[line.sku])
        )

    def _sc_km(self, node: int, order: Order) -> float | None:
        net = self.network
        if net.is_store(node) and net.has_sortation:
            sc = net.store_sortation[node]
            return net.distance(net.sortation_xy[sc], order.xy)
        return None

    # ----------------------------------------------------------------- assign

    def assign(
        self, orders: list[Order], state: NetworkState, forecast: Forecast
    ) -> list[Assignment]:
        candidates, dists = self._candidates(orders, state)
        if not any(c for per_order in candidates for c in per_order):
            return [
                Assignment(o, tuple(LineAssignment(i, None) for i in range(len(o.lines))))
                for o in orders
            ]

        p = self.cost_params
        model = pulp.LpProblem("p2_batch", pulp.LpMinimize)
        x: dict[tuple[int, int, int], pulp.LpVariable] = {}
        objective = []
        inventory_terms: dict[tuple[int, int], list] = defaultdict(list)
        capacity_terms: dict[int, list] = defaultdict(list)

        for oi, order in enumerate(orders):
            # y[oi, n]: node n ships a package for this order. Continuous is
            # exact here: with x binary and a positive y coefficient, the
            # optimum sets y = max_i x[oi, i, n] which is 0/1.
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
                    continue  # forced reject; constant cost, no variables
                # r: rejection. Continuous is exact: sum(x) + r == 1 with x binary.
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

        for (n, sku), terms in inventory_terms.items():
            model += pulp.lpSum(terms) <= int(state.record[n, sku])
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

    # ---------------------------------------------------------------- extract

    def _extract(self, orders, candidates, dists, x, state) -> list[Assignment]:
        ledger = BatchLedger(state)
        out = []
        for oi, order in enumerate(orders):
            lines = []
            for i, line in enumerate(order.lines):
                chosen = None
                for n in candidates[oi][i]:
                    if x[oi, i, n].varValue > 0.5:
                        chosen = n
                        break
                if chosen is None:
                    lines.append(LineAssignment(i, None))
                    continue
                mask = ledger.feasible_mask(line.sku, line.qty)
                if not mask[chosen]:
                    # Should not happen with a proven-optimal solution; patch
                    # myopically rather than emit an illegal assignment.
                    self.n_patches += 1
                    masked = np.where(mask, dists[oi], np.inf)
                    chosen = int(np.argmin(masked)) if mask.any() else None
                    if chosen is None:
                        lines.append(LineAssignment(i, None))
                        continue
                ledger.commit(chosen, line.sku, line.qty)
                lines.append(LineAssignment(i, int(chosen)))
            out.append(Assignment(order, tuple(lines)))
        return out
