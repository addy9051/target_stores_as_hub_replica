"""Cost model — the only module where money is computed (PROJECT_PLAN.md §3.4)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostParams:
    ship_base: float
    ship_per_km: float
    ship_per_kg: float
    sortation_injection_fee: float
    sortation_base: float
    sortation_per_km: float
    store_pick_per_unit: float
    dc_pick_per_unit: float
    package_fixed: float
    online_lost_sale_margin_factor: float
    walkin_lost_sale_margin_factor: float
    reroute_fee: float

    @classmethod
    def from_config(cls, cfg: dict) -> "CostParams":
        c = cfg["costs"]
        # Exact-name mapping so config keys and parameters cannot drift apart.
        return cls(**{f: float(c[f]) for f in cls.__dataclass_fields__})


def direct_shipping_cost(distance_km: float, weight_kg: float, p: CostParams) -> float:
    """One package shipped straight from the fulfilling node to the customer."""
    return p.ship_base + p.ship_per_km * distance_km + p.ship_per_kg * weight_kg


def sortation_shipping_cost(sc_to_customer_km: float, weight_kg: float, p: CostParams) -> float:
    """One package injected through a sortation center.

    The sortation path carries a higher fixed component (injection handling on
    top of the carrier base) but aggregated volume buys a reduced per-km rate,
    priced from the sortation center. With default parameters the break-even
    against direct shipping is ~30 km, so nearby deliveries go direct and
    distant ones aggregate — the trade-off RQ3 studies.
    """
    return (
        p.sortation_injection_fee
        + p.sortation_base
        + p.sortation_per_km * sc_to_customer_km
        + p.ship_per_kg * weight_kg
    )


def pick_labor_cost(is_store: bool, units: int, p: CostParams) -> float:
    rate = p.store_pick_per_unit if is_store else p.dc_pick_per_unit
    return rate * units


def package_fixed_cost(n_packages: int, p: CostParams) -> float:
    return p.package_fixed * n_packages


def online_lost_sale_cost(margin: float, qty: int, p: CostParams) -> float:
    return p.online_lost_sale_margin_factor * margin * qty


def walkin_lost_sale_cost(margin: float, qty: int, p: CostParams) -> float:
    return p.walkin_lost_sale_margin_factor * margin * qty
