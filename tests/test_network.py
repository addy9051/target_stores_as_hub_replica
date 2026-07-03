"""Network generator invariants."""

import numpy as np
import pytest

from omnifulfill.config import with_overrides
from omnifulfill.demand import expected_daily_online_units
from omnifulfill.network import generate_network


@pytest.fixture()
def network(small_cfg):
    return generate_network(small_cfg, np.random.default_rng(42))


def test_shapes_and_bounds(small_cfg, network):
    n_stores = small_cfg["network"]["n_stores"]
    n_dcs = small_cfg["network"]["n_dcs"]
    size = small_cfg["region"]["size_km"]
    assert network.n_stores == n_stores
    assert network.n_dcs == n_dcs
    assert network.node_xy.shape == (n_stores + n_dcs, 2)
    assert (network.node_xy >= 0).all() and (network.node_xy <= size).all()


def test_store_separation(small_cfg, network):
    min_sep = small_cfg["network"]["min_store_separation_km"]
    xy = network.store_xy
    d = np.hypot(*(xy[:, None, :] - xy[None, :, :]).T)
    np.fill_diagonal(d, np.inf)
    assert d.min() >= min_sep - 1e-9


def test_popularity_and_weights_normalized(network):
    assert network.sku_popularity.sum() == pytest.approx(1.0)
    assert network.store_walkin_weight.sum() == pytest.approx(1.0)
    # Zipf: strictly decreasing popularity by rank.
    assert (np.diff(network.sku_popularity) < 0).all()


def test_inventory_totals_exact(small_cfg, network):
    """Allocation must conserve the sized totals exactly, per SKU."""
    inv = small_cfg["inventory"]
    daily = small_cfg["demand"]["walkin_units_per_day"] + expected_daily_online_units(small_cfg)
    expected_total = np.rint(inv["cover_days"] * daily * network.sku_popularity).astype(np.int64)
    assert (network.initial_inventory.sum(axis=0) == expected_total).all()
    # Store tier share honored (up to per-SKU rounding).
    store_share = network.initial_inventory[: network.n_stores].sum() / network.initial_inventory.sum()
    assert store_share == pytest.approx(inv["store_share"], abs=0.02)


def test_sortation_assignment(network):
    assert network.has_sortation
    assert network.store_sortation.shape == (network.n_stores,)
    assert (network.store_sortation >= 0).all()
    assert (network.store_sortation < len(network.sortation_xy)).all()


def test_sortation_disabled(small_cfg):
    cfg = with_overrides(small_cfg, {"network.sortation_enabled": False})
    net = generate_network(cfg, np.random.default_rng(42))
    assert not net.has_sortation
    assert (net.store_sortation == -1).all()


def test_determinism(small_cfg):
    a = generate_network(small_cfg, np.random.default_rng(7))
    b = generate_network(small_cfg, np.random.default_rng(7))
    assert np.array_equal(a.initial_inventory, b.initial_inventory)
    assert np.allclose(a.node_xy, b.node_xy)


def test_sortation_toggle_leaves_other_components_paired(small_cfg):
    """CRN across factor levels: toggling sortation must not shift the draws
    of geography, stores, SKUs, or inventory (per-component RNG streams)."""
    on = generate_network(small_cfg, np.random.default_rng(7))
    off = generate_network(
        with_overrides(small_cfg, {"network.sortation_enabled": False}),
        np.random.default_rng(7),
    )
    assert np.allclose(on.store_xy, off.store_xy)
    assert np.allclose(on.dc_xy, off.dc_xy)
    assert np.allclose(on.sku_weight_kg, off.sku_weight_kg)
    assert np.allclose(on.sku_margin, off.sku_margin)
    assert np.array_equal(on.initial_inventory, off.initial_inventory)
    assert on.has_sortation and not off.has_sortation
