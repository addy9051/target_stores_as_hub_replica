"""Policy interface (PROJECT_PLAN.md §3.5).

Policies see only decision-time information: the record inventory, remaining
pick capacity, the order batch, and the Forecast. They never read realized
future demand or true (phantom-corrected) inventory, and they never mutate
state — the simulator applies assignments.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass

import numpy as np

from ..costs import CostParams
from ..demand import Forecast, Order
from ..network import Network
from ..state import NetworkState


@dataclass(frozen=True)
class LineAssignment:
    line_idx: int
    node: int | None  # None = reject (online lost sale)


@dataclass(frozen=True)
class Assignment:
    order: Order
    lines: tuple[LineAssignment, ...]


class IllegalAssignmentError(RuntimeError):
    """Raised by the simulator when a policy assigns beyond stock or capacity."""


class BatchLedger:
    """Tracks tentative commitments within one assign() call so a policy never
    promises the same unit or pick capacity twice before the simulator applies
    the batch."""

    def __init__(self, state: NetworkState):
        self._state = state
        self._inv: dict[tuple[int, int], int] = {}
        self._cap: dict[int, int] = {}

    def feasible_mask(self, sku: int, qty: int) -> np.ndarray:
        stock = self._state.record[:, sku].copy()
        for (node, s), q in self._inv.items():
            if s == sku:
                stock[node] -= q
        capacity = self._state.capacity_left.copy()
        for node, q in self._cap.items():
            capacity[node] -= q
        return (stock >= qty) & (capacity >= qty)

    def commit(self, node: int, sku: int, qty: int) -> None:
        self._inv[(node, sku)] = self._inv.get((node, sku), 0) + qty
        self._cap[node] = self._cap.get(node, 0) + qty


class SourcingPolicy(abc.ABC):
    name: str = "base"
    batch_minutes: float = 0.0  # 0 = decide order-by-order at arrival
    # Only the clairvoyant P4 benchmark may see the realized trace; real
    # policies must never set this.
    needs_trace: bool = False

    def __init__(self, network: Network, cost_params: CostParams, policy_cfg: dict):
        self.network = network
        self.cost_params = cost_params
        self.policy_cfg = policy_cfg

    @abc.abstractmethod
    def assign(
        self, orders: list[Order], state: NetworkState, forecast: Forecast
    ) -> list[Assignment]:
        """Return one Assignment per order, in order."""
