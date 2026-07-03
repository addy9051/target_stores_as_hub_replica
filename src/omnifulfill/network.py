"""Synthetic network generator: geography, stores, DCs, sortation, SKUs, inventory.

PROJECT_PLAN.md §3.2. All randomness flows through the caller's Generator.
Node indexing convention used everywhere: stores are nodes 0..n_stores-1,
DCs are nodes n_stores..n_stores+n_dcs-1.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .demand import expected_daily_online_units


@dataclass(frozen=True)
class Geography:
    """Customer density: mixture of city Gaussians plus a uniform rural floor."""

    size_km: float
    city_centers: np.ndarray  # (n_cities, 2)
    city_sigmas: np.ndarray  # (n_cities,)
    city_weights: np.ndarray  # (n_cities,), sums to 1
    urban_share: float

    def sample_points(self, rng: np.random.Generator, n: int) -> np.ndarray:
        pts = np.empty((n, 2))
        urban = rng.random(n) < self.urban_share
        n_urban = int(urban.sum())
        if n_urban:
            idx = rng.choice(len(self.city_weights), size=n_urban, p=self.city_weights)
            offsets = rng.normal(0.0, 1.0, (n_urban, 2)) * self.city_sigmas[idx, None]
            pts[urban] = self.city_centers[idx] + offsets
        n_rural = n - n_urban
        if n_rural:
            pts[~urban] = rng.random((n_rural, 2)) * self.size_km
        return np.clip(pts, 0.0, self.size_km)

    def density(self, points: np.ndarray) -> np.ndarray:
        """Relative (unnormalized) customer density at each point."""
        points = np.atleast_2d(points)
        d2 = ((points[:, None, :] - self.city_centers[None, :, :]) ** 2).sum(-1)
        sig2 = self.city_sigmas**2
        gauss = np.exp(-d2 / (2.0 * sig2)) / (2.0 * np.pi * sig2)
        urban = (gauss * self.city_weights).sum(axis=1)
        rural = (1.0 - self.urban_share) / self.size_km**2
        return self.urban_share * urban + rural


@dataclass
class Network:
    geography: Geography
    store_xy: np.ndarray  # (n_stores, 2)
    dc_xy: np.ndarray  # (n_dcs, 2)
    sortation_xy: np.ndarray  # (n_sortation, 2); empty if disabled
    store_sortation: np.ndarray  # (n_stores,) index into sortation_xy, -1 if none
    node_xy: np.ndarray  # (n_nodes, 2) = stores then DCs
    sku_weight_kg: np.ndarray  # (n_skus,)
    sku_margin: np.ndarray  # (n_skus,)
    sku_popularity: np.ndarray  # (n_skus,), sums to 1
    initial_inventory: np.ndarray  # (n_nodes, n_skus) int64 — the *record* at t=0
    store_walkin_weight: np.ndarray  # (n_stores,), sums to 1
    circuity: float

    @property
    def n_stores(self) -> int:
        return len(self.store_xy)

    @property
    def n_dcs(self) -> int:
        return len(self.dc_xy)

    @property
    def n_nodes(self) -> int:
        return len(self.node_xy)

    @property
    def n_skus(self) -> int:
        return len(self.sku_weight_kg)

    @property
    def has_sortation(self) -> bool:
        return len(self.sortation_xy) > 0

    def is_store(self, node: int) -> bool:
        return node < self.n_stores

    def distances_to(self, xy: np.ndarray) -> np.ndarray:
        """Road distance (km) from every node to a customer location."""
        return np.hypot(*(self.node_xy - xy).T) * self.circuity

    def distance(self, a_xy: np.ndarray, b_xy: np.ndarray) -> float:
        return float(np.hypot(*(a_xy - b_xy)) * self.circuity)


def _sample_separated(geo: Geography, n: int, min_sep: float, rng: np.random.Generator) -> np.ndarray:
    """Rejection-sample n points from customer density with minimum separation.

    If the region is too crowded for the separation constraint the constraint
    is relaxed geometrically rather than looping forever.
    """
    points: list[np.ndarray] = []
    attempts = 0
    sep = min_sep
    while len(points) < n:
        cand = geo.sample_points(rng, 1)[0]
        if not points or np.min(np.hypot(*(np.array(points) - cand).T)) >= sep:
            points.append(cand)
        attempts += 1
        if attempts > 200 * max(n, 1):
            sep *= 0.8
            attempts = 0
    return np.array(points)


def _kmeans(points: np.ndarray, k: int, rng: np.random.Generator, iters: int = 100) -> tuple[np.ndarray, np.ndarray]:
    centers = points[rng.choice(len(points), size=k, replace=False)].copy()
    labels = np.zeros(len(points), dtype=np.int64)
    for _ in range(iters):
        d2 = ((points[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
        labels = d2.argmin(axis=1)
        for j in range(k):
            members = points[labels == j]
            if len(members):
                centers[j] = members.mean(axis=0)
            else:  # re-seed an empty cluster
                centers[j] = points[rng.integers(len(points))]
    return centers, labels


def generate_network(cfg: dict, rng: np.random.Generator) -> Network:
    region, net, skus, inv = cfg["region"], cfg["network"], cfg["skus"], cfg["inventory"]
    n_stores = int(net["n_stores"])
    n_dcs = int(net["n_dcs"])
    n_skus = int(skus["n_skus"])
    if n_stores < 1 or n_dcs < 1:
        raise ValueError("network requires at least 1 store and 1 DC")

    # One independent stream per component: toggling a single factor (e.g.
    # sortation on/off) must not shift the draws of any other component, so
    # experiment cells stay paired across factor levels at the same seed
    # (common random numbers, PROJECT_PLAN.md §3.6).
    geo_rng, store_rng, dc_rng, sort_rng, sku_rng, inv_rng = rng.spawn(6)

    size = float(region["size_km"])
    n_cities = int(region["n_cities"])
    geo = Geography(
        size_km=size,
        # keep city centers away from the region edge
        city_centers=geo_rng.uniform(0.1 * size, 0.9 * size, (n_cities, 2)),
        city_sigmas=geo_rng.uniform(float(region["city_sigma_km_min"]), float(region["city_sigma_km_max"]), n_cities),
        city_weights=geo_rng.dirichlet(np.full(n_cities, 2.0)),
        urban_share=float(region["urban_share"]),
    )

    store_xy = _sample_separated(geo, n_stores, float(net["min_store_separation_km"]), store_rng)

    # DCs at demand-weighted centroids of x-quantile slices of the region.
    ref = geo.sample_points(dc_rng, 20_000)
    qs = np.quantile(ref[:, 0], np.linspace(0.0, 1.0, n_dcs + 1))
    dc_xy = np.array(
        [ref[(ref[:, 0] >= qs[i]) & (ref[:, 0] <= qs[i + 1])].mean(axis=0) for i in range(n_dcs)]
    )

    if bool(net["sortation_enabled"]) and int(net["n_sortation_centers"]) > 0:
        k = min(int(net["n_sortation_centers"]), n_stores)
        sortation_xy, store_sortation = _kmeans(store_xy, k, sort_rng)
    else:
        sortation_xy = np.empty((0, 2))
        store_sortation = np.full(n_stores, -1, dtype=np.int64)

    # SKU catalog: lognormal weights, lognormal margins, Zipf popularity.
    weight = sku_rng.lognormal(0.0, float(skus["weight_lognormal_sigma"]), n_skus)
    weight = np.clip(weight, float(skus["weight_min_kg"]), float(skus["weight_max_kg"]))
    m_sigma = float(skus["margin_lognormal_sigma"])
    margin = sku_rng.lognormal(np.log(float(skus["margin_mean"])) - 0.5 * m_sigma**2, m_sigma, n_skus)
    ranks = np.arange(1, n_skus + 1, dtype=float)
    popularity = ranks ** -float(skus["zipf_s"])
    popularity /= popularity.sum()

    # Initial inventory: cover_days of expected total demand, split store/DC tier,
    # stores allocated proportional to local demand with lognormal imbalance.
    walkin_weight = geo.density(store_xy)
    walkin_weight = walkin_weight / walkin_weight.sum()

    daily_units = float(cfg["demand"]["walkin_units_per_day"]) + expected_daily_online_units(cfg)
    total_per_sku = np.rint(float(inv["cover_days"]) * daily_units * popularity).astype(np.int64)
    store_total = np.rint(total_per_sku * float(inv["store_share"])).astype(np.int64)
    dc_total = total_per_sku - store_total

    noise_sigma = float(inv["allocation_noise_sigma"])
    noise = inv_rng.lognormal(-0.5 * noise_sigma**2, noise_sigma, (n_stores, n_skus))
    inventory = np.zeros((n_stores + n_dcs, n_skus), dtype=np.int64)
    dc_probs = np.full(n_dcs, 1.0 / n_dcs)
    for k_ in range(n_skus):
        probs = walkin_weight * noise[:, k_]
        probs = probs / probs.sum()
        inventory[:n_stores, k_] = inv_rng.multinomial(store_total[k_], probs)
        inventory[n_stores:, k_] = inv_rng.multinomial(dc_total[k_], dc_probs)

    return Network(
        geography=geo,
        store_xy=store_xy,
        dc_xy=dc_xy,
        sortation_xy=sortation_xy,
        store_sortation=store_sortation,
        node_xy=np.vstack([store_xy, dc_xy]),
        sku_weight_kg=weight,
        sku_margin=margin,
        sku_popularity=popularity,
        initial_inventory=inventory,
        store_walkin_weight=walkin_weight,
        circuity=float(net["circuity_factor"]),
    )
