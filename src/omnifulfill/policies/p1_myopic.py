"""P1 — myopic nearest-node baseline.

Each line goes independently to the nearest in-stock node with capacity,
preferring a store within the configured radius (the original POC's if-else
logic, serving as the baseline per PROJECT_PLAN.md §3.5).
"""

from __future__ import annotations

import numpy as np

from ..demand import Forecast, Order
from ..state import NetworkState
from .base import Assignment, BatchLedger, LineAssignment, SourcingPolicy


class P1Myopic(SourcingPolicy):
    name = "p1_myopic"

    def assign(
        self, orders: list[Order], state: NetworkState, forecast: Forecast
    ) -> list[Assignment]:
        ledger = BatchLedger(state)
        n_stores = self.network.n_stores
        radius = float(self.policy_cfg["store_preference_radius_km"])
        out = []
        for order in orders:
            distances = self.network.distances_to(order.xy)
            lines = []
            for i, line in enumerate(order.lines):
                mask = ledger.feasible_mask(line.sku, line.qty)
                if not mask.any():
                    lines.append(LineAssignment(i, None))
                    continue
                masked = np.where(mask, distances, np.inf)
                store_d = masked[:n_stores]
                in_radius = store_d <= radius
                if in_radius.any():
                    node = int(np.argmin(np.where(in_radius, store_d, np.inf)))
                else:
                    node = int(np.argmin(masked))
                ledger.commit(node, line.sku, line.qty)
                lines.append(LineAssignment(i, node))
            out.append(Assignment(order, tuple(lines)))
        return out
