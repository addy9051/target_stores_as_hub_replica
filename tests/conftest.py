from pathlib import Path

import pytest

from omnifulfill.config import load_config, with_overrides

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "config" / "default.yaml"

# Small instance so the full test suite runs in seconds.
SMALL = {
    "region.n_cities": 2,
    "network.n_stores": 8,
    "network.min_store_separation_km": 2.0,
    "network.n_sortation_centers": 2,
    "skus.n_skus": 60,
    "inventory.cover_days": 10,
    "demand.horizon_days": 6,
    "demand.online_orders_per_day": 40,
    "demand.walkin_units_per_day": 400,
    "simulation.warmup_days": 1,
}


@pytest.fixture(scope="session")
def default_cfg() -> dict:
    return load_config(DEFAULT_CONFIG)


@pytest.fixture()
def small_cfg(default_cfg) -> dict:
    return with_overrides(default_cfg, SMALL)
