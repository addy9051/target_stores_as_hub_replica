"""End-to-end simulation checks (PROJECT_PLAN.md §3.8 items 2-3)."""

import numpy as np
import pytest

from omnifulfill.config import with_overrides
from omnifulfill.costs import CostParams
from omnifulfill.demand import DemandTrace, Forecast, Order, OrderLine
from omnifulfill.policies.p2_milp import P2BatchMILP
from omnifulfill.run import run_once
from omnifulfill.simulate import run_simulation


def test_end_to_end_and_conservation(small_cfg):
    for policy in ("p0", "p1"):
        out = run_once(small_cfg, policy, seed=0)
        assert out.state.conservation_ok()
        assert out.metrics["cost_total"] > 0
        assert 0 < out.metrics["online_fill_rate"] <= 1
        # Units accounting closes: shipped + lost = ordered.
        m = out.metrics
        assert m["units_shipped"] + m["units_lost_online"] == m["units_ordered"]


def test_determinism_same_seed(small_cfg):
    a = run_once(small_cfg, "p1", seed=123).metrics
    b = run_once(small_cfg, "p1", seed=123).metrics
    assert a == b


def test_zero_demand_zero_cost(small_cfg):
    cfg = with_overrides(small_cfg, {
        "demand.online_orders_per_day": 0,
        "demand.walkin_units_per_day": 0,
    })
    out = run_once(cfg, "p1", seed=0)
    assert out.metrics["cost_total"] == 0
    assert out.metrics["n_orders"] == 0
    assert out.state.conservation_ok()


def test_p0_equals_p1_without_store_inventory(small_cfg):
    """Degenerate check: with no stock at stores, P1 must reduce to P0."""
    cfg = with_overrides(small_cfg, {"inventory.store_share": 0.0})
    m0 = run_once(cfg, "p0", seed=5).metrics
    m1 = run_once(cfg, "p1", seed=5).metrics
    m0.pop("policy"), m1.pop("policy")
    assert m0 == m1


def test_p1_uses_stores_p0_does_not(small_cfg):
    m0 = run_once(small_cfg, "p0", seed=0).metrics
    m1 = run_once(small_cfg, "p1", seed=0).metrics
    assert m0["store_unit_share"] == 0.0
    assert m1["store_unit_share"] > 0.5  # 80% of stock sits at stores
    # Stores-as-hubs shortens the last mile.
    assert m1["avg_delivery_km"] < m0["avg_delivery_km"]


def test_tight_capacity_respected(small_cfg):
    """Policies must respect capacity; the simulator raises if they do not."""
    cfg = with_overrides(small_cfg, {
        "network.store_daily_pick_capacity": 2,
        "network.dc_daily_pick_capacity": 5,
    })
    out = run_once(cfg, "p1", seed=0)  # IllegalAssignmentError would fail this
    assert out.metrics["online_fill_rate"] < 1.0
    assert out.state.conservation_ok()


def test_phantom_stock_reroutes(small_cfg):
    cfg = with_overrides(small_cfg, {"demand.record_inaccuracy_prob": 0.3})
    out = run_once(cfg, "p1", seed=0)
    assert out.metrics["n_phantom_reroutes"] > 0
    assert out.metrics["cost_reroute"] > 0
    assert out.state.conservation_ok()


def test_phantom_race_within_batch_rerouted_not_raised():
    """Two orders in one batch both reserve the same phantom record cell.

    The first pick discovers the phantom (record corrected); that correction
    invalidates the second order's legally made reservation. The simulator
    must treat the second failure as a race (reroute + fee), not raise
    IllegalAssignmentError — the regression behind the RQ4 grid failures.
    """
    from test_p2_milp import COST_PARAMS, POLICY_CFG, STATE_CFG
    from test_p3_inventory_aware import protection_network

    network = protection_network()  # store(2 units of sku 0) + DC(10 units)
    phantom = np.array([[2], [0]], dtype=np.int64)  # store stock is all phantom
    orders = (
        Order(0, 0.25, 0, np.array([0.0, 0.0]), (OrderLine(sku=0, qty=1),)),
        Order(1, 0.26, 0, np.array([0.0, 0.0]), (OrderLine(sku=0, qty=1),)),
    )
    trace = DemandTrace(
        orders=orders,
        walkin_demand=np.zeros((1, 1, 1), dtype=np.int64),
        walkin_rate=np.zeros((1, 1)),
        phantom=phantom,
        forecast=Forecast(np.zeros((1, 1)), 1),
    )
    cfg = {
        "demand": {"horizon_days": 1},
        "simulation": {"warmup_days": 0},
        "network": STATE_CFG["network"],
    }
    policy = P2BatchMILP(network, COST_PARAMS, POLICY_CFG)  # 30-min batches

    out = run_simulation(network, trace, policy, COST_PARAMS, cfg)

    # Both orders end up fulfilled from the DC after one phantom + one race.
    assert out.metrics["n_phantom_reroutes"] == 1
    assert out.metrics["n_race_reroutes"] == 1
    assert out.metrics["units_shipped"] == 2
    assert out.metrics["store_unit_share"] == 0.0
    assert out.state.conservation_ok()


def test_warmup_excluded(small_cfg):
    """More warm-up days -> fewer measured orders, all else equal."""
    full = run_once(small_cfg, "p1", seed=0).metrics
    cfg = with_overrides(small_cfg, {"simulation.warmup_days": 3})
    trimmed = run_once(cfg, "p1", seed=0).metrics
    assert trimmed["n_orders"] < full["n_orders"]
