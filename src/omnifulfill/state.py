"""NetworkState: the inventory and capacity ledger owned by the simulator.

Policies read `record` (what the OMS believes) and `capacity_left`; only the
simulator mutates state by applying picks and end-of-day walk-in sales.
The invariant checked by tests:  initial_true = true + picked + walkin_sold.
"""

from __future__ import annotations

from enum import Enum

import numpy as np

from .network import Network


class PickResult(Enum):
    OK = "ok"
    PHANTOM = "phantom"  # record said in stock, truth says otherwise
    NO_STOCK = "no_stock"
    NO_CAPACITY = "no_capacity"


class NetworkState:
    def __init__(self, network: Network, phantom: np.ndarray, cfg: dict):
        net_cfg = cfg["network"]
        self.network = network
        self.record = network.initial_inventory.astype(np.int64).copy()
        self.true = np.maximum(self.record - phantom.astype(np.int64), 0)
        self._initial_true_total = int(self.true.sum())

        capacity = np.empty(network.n_nodes, dtype=np.int64)
        capacity[: network.n_stores] = int(net_cfg["store_daily_pick_capacity"])
        capacity[network.n_stores :] = int(net_cfg["dc_daily_pick_capacity"])
        self.daily_capacity = capacity
        self.capacity_left = capacity.copy()

        self.total_picked = 0
        self.total_walkin_sold = 0
        self.units_picked_by_node = np.zeros(network.n_nodes, dtype=np.int64)

    def try_pick(self, node: int, sku: int, qty: int) -> PickResult:
        """Attempt an all-or-nothing pick of qty units of sku at node."""
        if self.capacity_left[node] < qty:
            return PickResult.NO_CAPACITY
        on_hand = self.true[node, sku]
        if on_hand >= qty:
            self.true[node, sku] = on_hand - qty
            self.record[node, sku] -= qty
            self.capacity_left[node] -= qty
            self.total_picked += qty
            self.units_picked_by_node[node] += qty
            return PickResult.OK
        if self.record[node, sku] >= qty:
            # Phantom stock discovered: cycle-count corrects the record.
            self.record[node, sku] = on_hand
            return PickResult.PHANTOM
        return PickResult.NO_STOCK

    def end_of_day(self, walkin_demand_day: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Realize walk-in sales against store stock; reset pick capacity.

        Returns (sold_per_sku, lost_per_sku) summed over stores.
        """
        n_stores = self.network.n_stores
        demand = walkin_demand_day.astype(np.int64)
        sold = np.minimum(self.true[:n_stores], demand)
        lost = demand - sold
        self.true[:n_stores] -= sold
        self.record[:n_stores] -= sold  # POS scans keep the record in sync
        self.total_walkin_sold += int(sold.sum())
        self.capacity_left = self.daily_capacity.copy()
        return sold.sum(axis=0), lost.sum(axis=0)

    def conservation_ok(self) -> bool:
        return self._initial_true_total == int(self.true.sum()) + self.total_picked + self.total_walkin_sold
