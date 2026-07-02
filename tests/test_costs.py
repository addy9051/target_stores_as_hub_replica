"""Hand-computed cost cases (PROJECT_PLAN.md §3.8 item 1)."""

import pytest

from omnifulfill import costs as C
from omnifulfill.costs import CostParams

P = CostParams(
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


def test_direct_shipping():
    # 4.5 + 0.015*100 + 0.35*2 = 4.5 + 1.5 + 0.7
    assert C.direct_shipping_cost(100.0, 2.0, P) == pytest.approx(6.7)


def test_sortation_shipping():
    # 0.9 + 3.9 + 0.005*40 + 0.35*1.5 = 0.9 + 3.9 + 0.2 + 0.525
    assert C.sortation_shipping_cost(40.0, 1.5, P) == pytest.approx(5.525)


def test_sortation_break_even_around_30km():
    """Sortation must lose nearby and win far out (equal leg distances)."""
    assert C.direct_shipping_cost(20.0, 1.0, P) < C.sortation_shipping_cost(20.0, 1.0, P)
    assert C.sortation_shipping_cost(40.0, 1.0, P) < C.direct_shipping_cost(40.0, 1.0, P)
    # Exact break-even: (0.9 + 3.9 - 4.5) / (0.015 - 0.005) = 30 km.
    assert C.direct_shipping_cost(30.0, 1.0, P) == pytest.approx(
        C.sortation_shipping_cost(30.0, 1.0, P)
    )


def test_best_package_shipping_picks_cheaper_route():
    # Nearby: direct wins even though a sortation option exists.
    cost, km, via = C.best_package_shipping(10.0, 12.0, 1.0, P)
    assert (cost, km, via) == (pytest.approx(C.direct_shipping_cost(10.0, 1.0, P)), 10.0, False)
    # Far out: sortation wins; last-mile km reported from the sortation center.
    cost, km, via = C.best_package_shipping(80.0, 75.0, 1.0, P)
    assert via and km == 75.0
    assert cost == pytest.approx(C.sortation_shipping_cost(75.0, 1.0, P))
    # No sortation option: always direct.
    cost, km, via = C.best_package_shipping(80.0, None, 1.0, P)
    assert (via, km) == (False, 80.0)


def test_pick_labor():
    assert C.pick_labor_cost(True, 3, P) == pytest.approx(3.75)
    assert C.pick_labor_cost(False, 2, P) == pytest.approx(0.90)


def test_package_fixed():
    assert C.package_fixed_cost(2, P) == pytest.approx(3.6)


def test_lost_sales():
    assert C.online_lost_sale_cost(8.0, 2, P) == pytest.approx(24.0)
    assert C.walkin_lost_sale_cost(8.0, 3, P) == pytest.approx(24.0)


def test_from_config_matches_yaml(default_cfg):
    p = CostParams.from_config(default_cfg)
    assert p.ship_base == pytest.approx(4.5)
    assert p.store_pick_per_unit > p.dc_pick_per_unit  # stores cost more to pick
