"""Demand generator sanity: rates, basket structure, forecasts, phantom stock."""

import numpy as np
import pytest

from omnifulfill.config import with_overrides
from omnifulfill.demand import generate_demand
from omnifulfill.network import generate_network


@pytest.fixture()
def net_and_trace(small_cfg):
    network = generate_network(small_cfg, np.random.default_rng(1))
    trace = generate_demand(small_cfg, network, np.random.default_rng(2))
    return network, trace


def test_arrival_rate_sanity(small_cfg, net_and_trace):
    """Little's-law style check: realized arrivals ~= configured rate (4 sigma)."""
    _, trace = net_and_trace
    expected = small_cfg["demand"]["online_orders_per_day"] * small_cfg["demand"]["horizon_days"]
    assert abs(len(trace.orders) - expected) <= 4 * np.sqrt(expected)


def test_orders_well_formed(small_cfg, net_and_trace):
    network, trace = net_and_trace
    dcfg = small_cfg["demand"]
    times = [o.t for o in trace.orders]
    assert times == sorted(times)
    for order in trace.orders:
        assert 0 <= order.t < dcfg["horizon_days"]
        assert order.day == int(order.t)
        assert 1 <= len(order.lines) <= dcfg["max_basket_lines"]
        skus = [line.sku for line in order.lines]
        assert len(set(skus)) == len(skus)  # no duplicate SKUs in a basket
        for line in order.lines:
            assert 0 <= line.sku < network.n_skus
            assert 1 <= line.qty <= len(dcfg["line_qty_probs"])


def test_walkin_rate_sanity(small_cfg, net_and_trace):
    _, trace = net_and_trace
    dcfg = small_cfg["demand"]
    expected = dcfg["walkin_units_per_day"] * dcfg["horizon_days"]
    realized = trace.walkin_demand.sum()
    assert abs(realized - expected) <= 4 * np.sqrt(expected)


def test_perfect_forecast_when_error_zero(net_and_trace):
    _, trace = net_and_trace
    assert np.allclose(trace.forecast.walkin_rate_hat, trace.walkin_rate)


def test_forecast_noise_when_error_set(small_cfg):
    cfg = with_overrides(small_cfg, {"demand.forecast_error": 0.5})
    network = generate_network(cfg, np.random.default_rng(1))
    trace = generate_demand(cfg, network, np.random.default_rng(2))
    ratio = trace.forecast.walkin_rate_hat / np.maximum(trace.walkin_rate, 1e-12)
    assert not np.allclose(ratio, 1.0)
    assert ratio.mean() == pytest.approx(1.0, abs=0.1)  # mean-one noise


def test_phantom_stock(small_cfg):
    cfg = with_overrides(small_cfg, {"demand.record_inaccuracy_prob": 0.2})
    network = generate_network(cfg, np.random.default_rng(1))
    trace = generate_demand(cfg, network, np.random.default_rng(2))
    n_stores = network.n_stores
    assert trace.phantom[:n_stores].sum() > 0
    assert (trace.phantom[n_stores:] == 0).all()  # DCs have accurate records
    assert trace.phantom.max() <= cfg["demand"]["phantom_units_max"]


def test_determinism(small_cfg):
    network = generate_network(small_cfg, np.random.default_rng(1))
    a = generate_demand(small_cfg, network, np.random.default_rng(9))
    b = generate_demand(small_cfg, network, np.random.default_rng(9))
    assert len(a.orders) == len(b.orders)
    assert all(x.t == y.t and x.lines == y.lines for x, y in zip(a.orders, b.orders))
    assert np.array_equal(a.walkin_demand, b.walkin_demand)


def test_record_inaccuracy_toggle_leaves_other_components_paired(small_cfg):
    """CRN across factor levels: switching phantom records on must not shift
    orders, walk-in demand, or forecast noise (per-component RNG streams)."""
    network = generate_network(small_cfg, np.random.default_rng(1))
    clean = generate_demand(small_cfg, network, np.random.default_rng(9))
    noisy_cfg = with_overrides(small_cfg, {
        "demand.record_inaccuracy_prob": 0.2,
        "demand.forecast_error": 0.5,
    })
    noisy = generate_demand(noisy_cfg, network, np.random.default_rng(9))
    assert len(clean.orders) == len(noisy.orders)
    assert all(x.t == y.t and x.lines == y.lines for x, y in zip(clean.orders, noisy.orders))
    assert np.array_equal(clean.walkin_demand, noisy.walkin_demand)
    assert noisy.phantom.sum() > 0 and clean.phantom.sum() == 0
