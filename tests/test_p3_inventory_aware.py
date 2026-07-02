"""P3: the walk-in protection mechanism, handcrafted and end-to-end.

Handcrafted setup: one store at the customer's location with 2 units of stock,
one DC 50 km away with plenty. With the test cost parameters the store is
myopically cheaper by $0.175, so P2 picks it. P3 adds
pi = 1.0 * margin * P(D >= stock) which, with a high walk-in forecast,
makes the store ~$8 more expensive -> P3 diverts to the DC.
"""

import numpy as np

from omnifulfill.config import with_overrides
from omnifulfill.demand import Forecast, Order, OrderLine
from omnifulfill.network import Geography, Network
from omnifulfill.policies.p2_milp import P2BatchMILP
from omnifulfill.policies.p3_inventory_aware import P3InventoryAware
from omnifulfill.run import run_once
from omnifulfill.state import NetworkState

from test_p2_milp import COST_PARAMS, POLICY_CFG, STATE_CFG

STORE, DC = 0, 1


def protection_network() -> Network:
    geo = Geography(
        size_km=100.0,
        city_centers=np.array([[50.0, 50.0]]),
        city_sigmas=np.array([5.0]),
        city_weights=np.array([1.0]),
        urban_share=0.5,
    )
    store_xy = np.array([[0.0, 0.0]])
    dc_xy = np.array([[50.0, 0.0]])
    return Network(
        geography=geo,
        store_xy=store_xy,
        dc_xy=dc_xy,
        sortation_xy=np.empty((0, 2)),
        store_sortation=np.array([-1], dtype=np.int64),
        node_xy=np.vstack([store_xy, dc_xy]),
        sku_weight_kg=np.array([1.0]),
        sku_margin=np.array([8.0]),
        sku_popularity=np.array([1.0]),
        initial_inventory=np.array([[2], [10]], dtype=np.int64),  # store scarce
        store_walkin_weight=np.array([1.0]),
        circuity=1.3,
    )


def one_line_order() -> Order:
    return Order(0, 0.5, 0, np.array([0.0, 0.0]), (OrderLine(sku=0, qty=1),))


def make_forecast(daily_rate: float) -> Forecast:
    return Forecast(walkin_rate_hat=np.array([[daily_rate]]), horizon_days=10)


def fresh_state(network: Network) -> NetworkState:
    return NetworkState(network, np.zeros_like(network.initial_inventory), STATE_CFG)


def test_p2_takes_scarce_store_stock_p3_protects_it():
    network = protection_network()
    order = one_line_order()
    forecast = make_forecast(daily_rate=2.0)  # mu = 2 * 9.5 = 19 >> stock of 2

    p2 = P2BatchMILP(network, COST_PARAMS, POLICY_CFG)
    [a2] = p2.assign([order], fresh_state(network), forecast)
    assert a2.lines[0].node == STORE  # myopically cheapest

    p3 = P3InventoryAware(network, COST_PARAMS, POLICY_CFG)
    [a3] = p3.assign([order], fresh_state(network), forecast)
    assert a3.lines[0].node == DC  # protected: pi ~ 8.0 >> 0.175 store advantage


def test_p3_equals_p2_when_no_walkin_expected():
    network = protection_network()
    order = one_line_order()
    forecast = make_forecast(daily_rate=0.0)  # mu = 0 -> pi = 0

    p3 = P3InventoryAware(network, COST_PARAMS, POLICY_CFG)
    [a3] = p3.assign([order], fresh_state(network), forecast)
    assert a3.lines[0].node == STORE  # no penalty -> same choice as P2


def test_p3_takes_store_when_stock_is_ample():
    network = protection_network()
    network.initial_inventory[STORE, 0] = 200  # s >> mu -> P(D >= s) ~ 0
    forecast = make_forecast(daily_rate=2.0)

    p3 = P3InventoryAware(network, COST_PARAMS, POLICY_CFG)
    [a3] = p3.assign([one_line_order()], fresh_state(network), forecast)
    assert a3.lines[0].node == STORE


def test_p3_penalty_value_matches_derivation():
    """pi = factor * margin * P(D >= s) for qty 1, checked numerically."""
    from omnifulfill.stats import poisson_sf

    network = protection_network()
    order = one_line_order()
    forecast = make_forecast(daily_rate=2.0)
    p3 = P3InventoryAware(network, COST_PARAMS, POLICY_CFG)
    state = fresh_state(network)

    line = order.lines[0]
    penalty = p3._protection_penalty(order, line, STORE, state, forecast)
    mu = 2.0 * (10 - 0.5)
    expected = 1.0 * 8.0 * poisson_sf(2, mu)
    assert abs(penalty - expected) < 1e-12


def test_full_run_p3_equals_p2_without_walkin(small_cfg):
    """With zero walk-in demand pi vanishes everywhere: identical metrics."""
    cfg = with_overrides(small_cfg, {
        "demand.walkin_units_per_day": 0,
        "demand.horizon_days": 3,
        "policy.batch_minutes": 120,
    })
    m2 = run_once(cfg, "p2", seed=0).metrics
    m3 = run_once(cfg, "p3", seed=0).metrics
    m2.pop("policy"), m3.pop("policy")
    assert m2 == m3


def test_full_run_p3_walkin_fill_at_least_p2(small_cfg):
    """Milestone (plan §5): P3 >= P2 on walk-in fill rate, paired seed."""
    cfg = with_overrides(small_cfg, {
        "demand.horizon_days": 3,
        "policy.batch_minutes": 120,
    })
    out2 = run_once(cfg, "p2", seed=0)
    out3 = run_once(cfg, "p3", seed=0)
    assert out3.state.conservation_ok()
    assert out3.policy.n_fallback_batches == 0 and out3.policy.n_patches == 0
    assert out3.metrics["walkin_fill_rate"] >= out2.metrics["walkin_fill_rate"] - 1e-9
    # P3 never uses stores *more* than P2 (it only adds store-side penalties).
    assert out3.metrics["store_unit_share"] <= out2.metrics["store_unit_share"] + 1e-9


def test_p3_determinism(small_cfg):
    cfg = with_overrides(small_cfg, {
        "demand.horizon_days": 3,
        "policy.batch_minutes": 120,
    })
    a = run_once(cfg, "p3", seed=42).metrics
    b = run_once(cfg, "p3", seed=42).metrics
    assert a == b
