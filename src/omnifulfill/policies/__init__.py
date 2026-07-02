"""Sourcing-policy registry."""

from ..costs import CostParams
from ..network import Network
from .base import Assignment, IllegalAssignmentError, LineAssignment, SourcingPolicy
from .p0_dc_only import P0DCOnly
from .p1_myopic import P1Myopic
from .p2_milp import P2BatchMILP
from .p3_inventory_aware import P3InventoryAware

POLICIES: dict[str, type[SourcingPolicy]] = {
    "p0": P0DCOnly,
    "p1": P1Myopic,
    "p2": P2BatchMILP,
    "p3": P3InventoryAware,
}


def build_policy(name: str, network: Network, cost_params: CostParams, cfg: dict) -> SourcingPolicy:
    if name not in POLICIES:
        raise KeyError(f"Unknown policy '{name}'. Available: {sorted(POLICIES)}")
    return POLICIES[name](network, cost_params, cfg["policy"])


__all__ = [
    "Assignment",
    "IllegalAssignmentError",
    "LineAssignment",
    "SourcingPolicy",
    "POLICIES",
    "build_policy",
]
