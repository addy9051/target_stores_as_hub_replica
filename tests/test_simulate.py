"""End-to-end simulation checks (PROJECT_PLAN.md §3.8 items 2-3)."""

import pytest

from omnifulfill.config import with_overrides
from omnifulfill.run import run_once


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


def test_warmup_excluded(small_cfg):
    """More warm-up days -> fewer measured orders, all else equal."""
    full = run_once(small_cfg, "p1", seed=0).metrics
    cfg = with_overrides(small_cfg, {"simulation.warmup_days": 3})
    trimmed = run_once(cfg, "p1", seed=0).metrics
    assert trimmed["n_orders"] < full["n_orders"]
