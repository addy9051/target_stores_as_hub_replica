"""P0 — DC-only control policy: the "no stores-as-hubs" counterfactual (RQ1)."""

from __future__ import annotations

import numpy as np

from ..demand import Forecast, Order
from ..state import NetworkState
from .base import Assignment, BatchLedger, LineAssignment, SourcingPolicy


class P0DCOnly(SourcingPolicy):
    name = "p0_dc_only"

    def assign(
        self, orders: list[Order], state: NetworkState, forecast: Forecast
    ) -> list[Assignment]:
        ledger = BatchLedger(state)
        n_stores = self.network.n_stores
        out = []
        for order in orders:
            distances = self.network.distances_to(order.xy)
            lines = []
            for i, line in enumerate(order.lines):
                mask = ledger.feasible_mask(line.sku, line.qty)
                mask[:n_stores] = False  # DCs only
                if not mask.any():
                    lines.append(LineAssignment(i, None))
                    continue
                node = int(np.argmin(np.where(mask, distances, np.inf)))
                ledger.commit(node, line.sku, line.qty)
                lines.append(LineAssignment(i, node))
            out.append(Assignment(order, tuple(lines)))
        return out
