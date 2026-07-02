"""P3 — inventory-aware batch MILP (PROJECT_PLAN.md §3.5).

Identical to P2 except for one term: assigning a line to a *store* adds the
expected walk-in margin displaced by taking those units,

    pi[n,k] = walkin_lost_factor * margin_k * sum_{j=0}^{q-1} P(D >= s - j)

where s is the store's record stock, and D ~ Poisson(mu) is the remaining
walk-in demand with mu taken from the noisy Forecast (never realized demand).
The identity behind it: E[min(D, s)] - E[min(D, s-1)] = P(D >= s), i.e. the
marginal unit is sold to a walk-in customer exactly when demand reaches the
current stock level. Derivation and approximation notes:
docs/p3_penalty_derivation.md. This is the Acimovic-Graves (2015) opportunity
-cost idea in simple form; DCs face no walk-in demand, so their penalty is 0.
"""

from __future__ import annotations

from ..demand import Forecast, Order
from ..state import NetworkState
from ..stats import poisson_sf
from .p2_milp import P2BatchMILP


class P3InventoryAware(P2BatchMILP):
    name = "p3_inventory_aware"

    def _line_cost(
        self, order: Order, line, node: int, state: NetworkState, forecast: Forecast | None
    ) -> float:
        cost = super()._line_cost(order, line, node, state, forecast)
        if forecast is not None and self.network.is_store(node):
            cost += self._protection_penalty(order, line, node, state, forecast)
        return cost

    def _protection_penalty(
        self, order: Order, line, node: int, state: NetworkState, forecast: Forecast
    ) -> float:
        remaining_days = max(forecast.horizon_days - order.t, 0.0)
        mu = float(forecast.walkin_rate_hat[node, line.sku]) * remaining_days
        stock = int(state.record[node, line.sku])
        expected_displaced = sum(poisson_sf(stock - j, mu) for j in range(line.qty))
        return (
            self.cost_params.walkin_lost_sale_margin_factor
            * float(self.network.sku_margin[line.sku])
            * expected_displaced
        )
