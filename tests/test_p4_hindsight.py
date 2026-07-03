"""P4: lower-bound correctness (hand-computed + validity across policies)
and the day-clairvoyant benchmark.

Hand computations use the protection_network geometry from the P3 tests:
store at the customer (road distance 0), DC 50 km away (road 65 km), 1 kg
SKU with margin 8, no sortation, COST_PARAMS from the P2 tests.
"""

import numpy as np
import pytest

from omnifulfill.config import with_overrides
from omnifulfill.costs import best_package_shipping
from omnifulfill.demand import DemandTrace, Forecast, Order, OrderLine
from omnifulfill.policies.p4_hindsight import (
    _ship_fixed_all_nodes,
    hindsight_lower_bound,
    order_min_cost,
)
from omnifulfill.network import generate_network
from omnifulfill.run import run_once

from test_p2_milp import COST_PARAMS, tiny_network
from test_p3_inventory_aware import one_line_order, protection_network


def test_order_min_cost_hand_computed():
    """Store: 4.5 ship + 1.8 pkg + 1.25 labor + 0.35 kg = 7.9 beats
    DC (5.475 + 1.8 + 0.45 + 0.35 = 8.075) and rejection (12)."""
    network = protection_network()
    assert order_min_cost(one_line_order(), network, COST_PARAMS) == pytest.approx(7.9)


def test_order_min_cost_rejection_mix():
    """Two lines, margins 8 and 0.5: optimal is DC-fulfill line 1, reject
    line 2 -> 4.58775 + 1.8 + 0.8 + 0.75 = 7.93775 (hand-computed)."""
    network = tiny_network()
    network.sku_margin = np.array([8.0, 0.5])
    order = Order(0, 0.5, 0, np.array([0.5, 0.0]),
                  (OrderLine(sku=0, qty=1), OrderLine(sku=1, qty=1)))
    assert order_min_cost(order, network, COST_PARAMS) == pytest.approx(7.93775)


def test_ship_fixed_vectorization_matches_costs_module(small_cfg):
    """The vectorized twin must agree with best_package_shipping exactly."""
    network = generate_network(small_cfg, np.random.default_rng(11))
    xy = np.array([37.0, 122.0])
    fixed = _ship_fixed_all_nodes(network, xy, COST_PARAMS)
    dists = network.distances_to(xy)
    for n in range(network.n_nodes):
        sc_km = None
        if network.is_store(n) and network.has_sortation:
            sc = network.store_sortation[n]
            sc_km = network.distance(network.sortation_xy[sc], xy)
        expected, _, _ = best_package_shipping(float(dists[n]), sc_km, 0.0, COST_PARAMS)
        assert fixed[n] == pytest.approx(expected, abs=1e-12)


def test_lower_bound_hand_computed():
    """One order (min cost 7.9) + walk-in demand 5 against 2 units of store
    stock -> 3 unavoidable lost units x margin 8 = 24. LB total = 31.9."""
    network = protection_network()
    trace = DemandTrace(
        orders=(one_line_order(),),
        walkin_demand=np.array([[[3]], [[2]]], dtype=np.int64),  # 2 days, 1 store, 1 sku
        walkin_rate=np.array([[2.5]]),
        phantom=np.zeros((2, 1), dtype=np.int64),
        forecast=Forecast(np.array([[2.5]]), 2),
    )
    bound = hindsight_lower_bound(network, trace, COST_PARAMS, warmup_days=0)
    assert bound["lb_fulfillment"] == pytest.approx(7.9)
    assert bound["lb_walkin_lost"] == pytest.approx(24.0)
    assert bound["lb_total"] == pytest.approx(31.9)


def test_bound_below_every_policy(small_cfg):
    """The core validity property: measured cost >= LB for all real policies,
    and the LB itself is policy-independent."""
    cfg = with_overrides(small_cfg, {
        "demand.horizon_days": 3,
        "policy.batch_minutes": 120,
    })
    lbs = set()
    for policy in ("p0", "p1", "p2", "p3"):
        m = run_once(cfg, policy, seed=0, compute_bound=True).metrics
        assert m["cost_total"] >= m["lb_total"] - 1e-6, policy
        lbs.add(m["lb_total"])
    assert len(lbs) == 1  # same seed -> same bound regardless of policy


def test_day_clairvoyant_runs_and_sits_in_bracket(small_cfg):
    cfg = with_overrides(small_cfg, {"demand.horizon_days": 3})
    out = run_once(cfg, "p4", seed=0, compute_bound=True)
    assert out.state.conservation_ok()
    assert out.policy.n_fallback_batches == 0
    assert out.policy.n_patches == 0
    assert out.metrics["cost_total"] >= out.metrics["lb_total"] - 1e-6


def test_day_clairvoyant_beats_myopic_policies(small_cfg):
    """Within-day clairvoyance + full-day batching should dominate P1/P2,
    which have strictly less information and smaller batches."""
    cfg = with_overrides(small_cfg, {
        "demand.horizon_days": 3,
        "policy.batch_minutes": 120,
    })
    m4 = run_once(cfg, "p4", seed=0).metrics
    m1 = run_once(cfg, "p1", seed=0).metrics
    m2 = run_once(cfg, "p2", seed=0).metrics
    assert m4["cost_total"] <= m1["cost_total"] + 1e-6
    assert m4["cost_total"] <= m2["cost_total"] + 1e-6


def test_day_clairvoyant_determinism(small_cfg):
    cfg = with_overrides(small_cfg, {"demand.horizon_days": 3})
    a = run_once(cfg, "p4", seed=7).metrics
    b = run_once(cfg, "p4", seed=7).metrics
    assert a == b
