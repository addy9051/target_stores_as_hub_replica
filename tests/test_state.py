"""Inventory/capacity ledger: pick semantics, phantom correction, conservation."""

import numpy as np
import pytest

from omnifulfill.config import with_overrides
from omnifulfill.demand import generate_demand
from omnifulfill.network import generate_network
from omnifulfill.state import NetworkState, PickResult


@pytest.fixture()
def setup(small_cfg):
    network = generate_network(small_cfg, np.random.default_rng(3))
    trace = generate_demand(small_cfg, network, np.random.default_rng(4))
    state = NetworkState(network, trace.phantom, small_cfg)
    return network, trace, state


def _node_with_stock(state, min_qty=2):
    nodes, skus = np.nonzero(state.true >= min_qty)
    return int(nodes[0]), int(skus[0])


def test_successful_pick_decrements_everything(setup):
    _, _, state = setup
    node, sku = _node_with_stock(state)
    true0, rec0, cap0 = state.true[node, sku], state.record[node, sku], state.capacity_left[node]
    assert state.try_pick(node, sku, 2) is PickResult.OK
    assert state.true[node, sku] == true0 - 2
    assert state.record[node, sku] == rec0 - 2
    assert state.capacity_left[node] == cap0 - 2
    assert state.total_picked == 2


def test_no_stock(setup):
    _, _, state = setup
    node, sku = _node_with_stock(state)
    state.true[node, sku] = 0
    state.record[node, sku] = 0
    assert state.try_pick(node, sku, 1) is PickResult.NO_STOCK


def test_no_capacity(setup):
    _, _, state = setup
    node, sku = _node_with_stock(state)
    state.capacity_left[node] = 0
    assert state.try_pick(node, sku, 1) is PickResult.NO_CAPACITY


def test_phantom_pick_corrects_record(small_cfg):
    cfg = with_overrides(small_cfg, {"demand.record_inaccuracy_prob": 0.5})
    network = generate_network(cfg, np.random.default_rng(3))
    trace = generate_demand(cfg, network, np.random.default_rng(4))
    state = NetworkState(network, trace.phantom, cfg)
    # Find a (store, sku) where the record overstates truth and truth is short.
    nodes, skus = np.nonzero((trace.phantom > 0) & (state.record >= 1))
    found = False
    for node, sku in zip(nodes, skus):
        qty = int(state.record[node, sku])
        if state.true[node, sku] < qty:
            assert state.try_pick(int(node), int(sku), qty) is PickResult.PHANTOM
            assert state.record[node, sku] == state.true[node, sku]  # cycle-counted
            found = True
            break
    assert found


def test_end_of_day_conservation(setup):
    network, trace, state = setup
    for day in range(trace.walkin_demand.shape[0]):
        sold, lost = state.end_of_day(trace.walkin_demand[day])
        assert (sold >= 0).all() and (lost >= 0).all()
    assert state.conservation_ok()
    assert (state.record >= state.true).all()  # records never understate after sales


def test_capacity_resets_daily(setup):
    network, trace, state = setup
    node, sku = _node_with_stock(state)
    state.try_pick(node, sku, 1)
    assert state.capacity_left[node] == state.daily_capacity[node] - 1
    state.end_of_day(trace.walkin_demand[0])
    assert (state.capacity_left == state.daily_capacity).all()
