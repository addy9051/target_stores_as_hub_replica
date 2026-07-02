"""P2 batch MILP: handcrafted economics checks and paired comparison vs P1.

The handcrafted network makes the optimization decisions verifiable by hand:
stores A(0,0) and B(1,0) each stock one of two SKUs, a DC(5,0) stocks both,
customer at (0.5, 0). Costs per tests/test_costs.py parameters.
"""

import numpy as np
import pytest

from omnifulfill.config import with_overrides
from omnifulfill.costs import CostParams
from omnifulfill.demand import Order, OrderLine
from omnifulfill.network import Geography, Network
from omnifulfill.policies.p1_myopic import P1Myopic
from omnifulfill.policies.p2_milp import P2BatchMILP
from omnifulfill.run import run_once
from omnifulfill.state import NetworkState

COST_PARAMS = CostParams(
    ship_base=4.5,
    ship_per_km=0.015,
    ship_per_kg=0.35,
    sortation_injection_fee=0.9,
    sortation_base=3.9,
    sortation_per_km=0.005,
    store_pick_per_unit=1.25,
    dc_pick_per_unit=0.45,
    package_fixed=1.8,
    online_lost_sale_margin_factor=1.5,
    walkin_lost_sale_margin_factor=1.0,
    reroute_fee=1.0,
)

POLICY_CFG = {
    "store_preference_radius_km": 25.0,
    "batch_minutes": 30,
    "candidate_stores": 10,
    "milp_time_limit_s": 10,
}

STATE_CFG = {"network": {"store_daily_pick_capacity": 100, "dc_daily_pick_capacity": 1000}}


def tiny_network(margin: float = 8.0) -> Network:
    geo = Geography(
        size_km=10.0,
        city_centers=np.array([[5.0, 5.0]]),
        city_sigmas=np.array([2.0]),
        city_weights=np.array([1.0]),
        urban_share=0.5,
    )
    store_xy = np.array([[0.0, 0.0], [1.0, 0.0]])
    dc_xy = np.array([[5.0, 0.0]])
    inventory = np.array(
        [
            [10, 0],  # store A: SKU 0 only
            [0, 10],  # store B: SKU 1 only
            [10, 10],  # DC: both
        ],
        dtype=np.int64,
    )
    return Network(
        geography=geo,
        store_xy=store_xy,
        dc_xy=dc_xy,
        sortation_xy=np.empty((0, 2)),
        store_sortation=np.array([-1, -1], dtype=np.int64),
        node_xy=np.vstack([store_xy, dc_xy]),
        sku_weight_kg=np.array([1.0, 1.0]),
        sku_margin=np.array([margin, margin]),
        sku_popularity=np.array([0.5, 0.5]),
        initial_inventory=inventory,
        store_walkin_weight=np.array([0.5, 0.5]),
        circuity=1.3,
    )


def two_line_order() -> Order:
    return Order(0, 0.5, 0, np.array([0.5, 0.0]),
                 (OrderLine(sku=0, qty=1), OrderLine(sku=1, qty=1)))


def fresh_state(network: Network) -> NetworkState:
    phantom = np.zeros_like(network.initial_inventory)
    return NetworkState(network, phantom, STATE_CFG)


def test_p2_consolidates_where_p1_splits():
    """P1 splits across the two nearby stores; P2 sees that one DC package
    (≈$7.29 fixed+labor) beats two store packages (≈$15.1) and consolidates."""
    network = tiny_network()
    order = two_line_order()

    p1 = P1Myopic(network, COST_PARAMS, POLICY_CFG)
    [a1] = p1.assign([order], fresh_state(network), None)
    assert {la.node for la in a1.lines} == {0, 1}  # split across stores A and B

    p2 = P2BatchMILP(network, COST_PARAMS, POLICY_CFG)
    [a2] = p2.assign([order], fresh_state(network), None)
    assert {la.node for la in a2.lines} == {2}  # consolidated at the DC
    assert p2.n_fallback_batches == 0 and p2.n_patches == 0


def test_p2_rejects_uneconomic_lines():
    """With margin 0.1, the lost-sale cost (0.15) is far below any fulfillment
    cost (>4.5), so P2 rejects; P1 fulfills regardless of economics."""
    network = tiny_network(margin=0.1)
    order = two_line_order()

    p1 = P1Myopic(network, COST_PARAMS, POLICY_CFG)
    [a1] = p1.assign([order], fresh_state(network), None)
    assert all(la.node is not None for la in a1.lines)

    p2 = P2BatchMILP(network, COST_PARAMS, POLICY_CFG)
    [a2] = p2.assign([order], fresh_state(network), None)
    assert all(la.node is None for la in a2.lines)


def test_p2_respects_inventory_across_orders_in_batch():
    """Two orders competing for 1 remaining unit: exactly one gets it."""
    network = tiny_network()
    network.initial_inventory[:, 0] = np.array([1, 0, 0])  # single unit at store A
    orders = [
        Order(0, 0.5, 0, np.array([0.5, 0.0]), (OrderLine(sku=0, qty=1),)),
        Order(1, 0.5, 0, np.array([0.6, 0.0]), (OrderLine(sku=0, qty=1),)),
    ]
    p2 = P2BatchMILP(network, COST_PARAMS, POLICY_CFG)
    assignments = p2.assign(orders, fresh_state(network), None)
    nodes = [a.lines[0].node for a in assignments]
    assert sorted(n is None for n in nodes) == [False, True]  # one filled, one not


@pytest.fixture()
def p2_cfg(small_cfg):
    # Fewer, larger batches keep CBC process-spawn overhead out of the suite.
    return with_overrides(small_cfg, {"demand.horizon_days": 3, "policy.batch_minutes": 120})


def test_p2_end_to_end_and_beats_p1_on_fulfillment_cost(p2_cfg):
    """Milestone check (plan §5): P2 <= P1 on the cost it optimizes, same seed."""
    fulfillment = ("cost_shipping", "cost_labor", "cost_package",
                   "cost_lost_online", "cost_reroute")
    out1 = run_once(p2_cfg, "p1", seed=0)
    out2 = run_once(p2_cfg, "p2", seed=0)
    assert out2.state.conservation_ok()
    assert out2.policy.n_fallback_batches == 0
    assert out2.policy.n_patches == 0
    cost1 = sum(out1.metrics[k] for k in fulfillment)
    cost2 = sum(out2.metrics[k] for k in fulfillment)
    assert cost2 <= cost1 + 1e-6
    assert out2.metrics["split_shipment_rate"] <= out1.metrics["split_shipment_rate"] + 1e-9


def test_p2_determinism(p2_cfg):
    a = run_once(p2_cfg, "p2", seed=42).metrics
    b = run_once(p2_cfg, "p2", seed=42).metrics
    assert a == b
