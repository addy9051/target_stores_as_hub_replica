"""Simulation core: applies policy decisions to state and accounts costs.

One run = (network, demand trace, policy) -> metrics row (PROJECT_PLAN.md §3.1).
State changes always happen; costs and counters are only accumulated for days
at or beyond the warm-up cutoff.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from . import costs as C
from .costs import CostParams
from .demand import DemandTrace, Order
from .network import Network
from .policies.base import Assignment, IllegalAssignmentError, SourcingPolicy
from .state import NetworkState, PickResult

COST_COMPONENTS = (
    "cost_shipping",
    "cost_labor",
    "cost_package",
    "cost_lost_online",
    "cost_lost_walkin",
    "cost_reroute",
)


@dataclass
class SimOutput:
    metrics: dict
    state: NetworkState
    policy: SourcingPolicy


def _batches(orders: list[Order], window_days: float) -> list[list[Order]]:
    if window_days <= 0:
        return [[o] for o in orders]
    batches: list[list[Order]] = []
    current: list[Order] = []
    window_end = None
    for order in orders:
        if window_end is None or order.t >= window_end:
            if current:
                batches.append(current)
            current = []
            window_end = order.t + window_days
        current.append(order)
    if current:
        batches.append(current)
    return batches


def run_simulation(
    network: Network,
    trace: DemandTrace,
    policy: SourcingPolicy,
    cost_params: CostParams,
    cfg: dict,
) -> SimOutput:
    horizon = int(cfg["demand"]["horizon_days"])
    warmup = int(cfg["simulation"]["warmup_days"])
    state = NetworkState(network, trace.phantom, cfg)
    forecast = trace.forecast

    acc: defaultdict[str, float] = defaultdict(float)

    orders_by_day: defaultdict[int, list[Order]] = defaultdict(list)
    for order in trace.orders:
        orders_by_day[order.day].append(order)

    window_days = policy.batch_minutes / (24.0 * 60.0)

    for day in range(horizon):
        measured = day >= warmup
        for batch in _batches(orders_by_day.get(day, []), window_days):
            assignments = policy.assign(batch, state, forecast)
            if len(assignments) != len(batch):
                raise IllegalAssignmentError(
                    f"{policy.name} returned {len(assignments)} assignments for {len(batch)} orders"
                )
            # Once a phantom is discovered while applying this batch, the
            # record correction (and any reroute picks) can invalidate
            # reservations later lines legally made against the pre-batch
            # record. Failures after that point are races, not policy bugs.
            batch_ctx = {"phantom_seen": False}
            for order, assignment in zip(batch, assignments):
                _process_order(order, assignment, network, state, policy, forecast,
                               cost_params, acc, measured, batch_ctx)

        sold_per_sku, lost_per_sku = state.end_of_day(trace.walkin_demand[day])
        if measured:
            acc["walkin_units_sold"] += float(sold_per_sku.sum())
            acc["walkin_units_lost"] += float(lost_per_sku.sum())
            acc["cost_lost_walkin"] += float(
                sum(C.walkin_lost_sale_cost(network.sku_margin[k], int(lost_per_sku[k]), cost_params)
                    for k in np.nonzero(lost_per_sku)[0])
            )

    return SimOutput(metrics=_finalize(policy, acc), state=state, policy=policy)


def _process_order(
    order: Order,
    assignment: Assignment,
    network: Network,
    state: NetworkState,
    policy: SourcingPolicy,
    forecast,
    p: CostParams,
    acc: defaultdict,
    measured: bool,
    batch_ctx: dict,
) -> None:
    packages: dict[int, list] = {}  # node -> lines picked there

    if measured:
        acc["n_orders"] += 1
        acc["units_ordered"] += order.total_units

    for la in assignment.lines:
        line = order.lines[la.line_idx]
        if la.node is None:
            _lose_line(line, network, p, acc, measured)
            continue
        result = state.try_pick(la.node, line.sku, line.qty)
        if result is PickResult.OK:
            packages.setdefault(la.node, []).append(line)
            _add_pick_costs(la.node, line, network, p, acc, measured)
        elif result is PickResult.PHANTOM:
            batch_ctx["phantom_seen"] = True
            _reroute_line(order, line, network, state, policy, forecast, p, acc,
                          measured, packages, batch_ctx, counter="n_phantom_reroutes")
        elif batch_ctx["phantom_seen"]:
            # Race: an earlier phantom discovery in this batch corrected a
            # record (or a reroute consumed stock/capacity) that this line's
            # reservation relied on. Operationally the picker finds an empty
            # shelf — same handling and fee as a phantom discovery.
            _reroute_line(order, line, network, state, policy, forecast, p, acc,
                          measured, packages, batch_ctx, counter="n_race_reroutes")
        else:
            # No phantom has touched this batch, so apply-time state matches
            # what the policy's ledger saw: this is a genuine policy bug.
            raise IllegalAssignmentError(
                f"{policy.name} assigned line (sku={line.sku}, qty={line.qty}) to node "
                f"{la.node} without stock/capacity ({result.value})"
            )

    _ship_packages(order, packages, network, p, acc, measured)


def _reroute_line(order, line, network, state, policy, forecast, p, acc, measured,
                  packages, batch_ctx, counter):
    """A pick failed (phantom discovery or post-phantom race): one retry.

    The retry assignment is applied immediately after the policy call, so
    nothing can invalidate it in between; if it still fails (e.g. the retry
    itself lands on another phantom), the line is lost — one retry only.
    """
    if measured:
        acc["cost_reroute"] += p.reroute_fee
        acc[counter] += 1
    retry = Order(order.order_id, order.t, order.day, order.xy, (line,))
    [assignment] = policy.assign([retry], state, forecast)
    node = assignment.lines[0].node
    if node is None:
        _lose_line(line, network, p, acc, measured)
        return
    result = state.try_pick(node, line.sku, line.qty)
    if result is PickResult.OK:
        packages.setdefault(node, []).append(line)
        _add_pick_costs(node, line, network, p, acc, measured)
    else:
        if result is PickResult.PHANTOM:
            batch_ctx["phantom_seen"] = True
        _lose_line(line, network, p, acc, measured)


def _lose_line(line, network, p, acc, measured):
    if measured:
        acc["cost_lost_online"] += C.online_lost_sale_cost(network.sku_margin[line.sku], line.qty, p)
        acc["units_lost_online"] += line.qty


def _add_pick_costs(node, line, network, p, acc, measured):
    if measured:
        acc["cost_labor"] += C.pick_labor_cost(network.is_store(node), line.qty, p)
        acc["units_shipped"] += line.qty
        if network.is_store(node):
            acc["units_from_stores"] += line.qty


def _ship_packages(order, packages, network, p, acc, measured):
    for node, lines in packages.items():
        weight = float(sum(line.qty * network.sku_weight_kg[line.sku] for line in lines))
        direct_km = network.distance(network.node_xy[node], order.xy)
        sc_km = None
        if network.is_store(node) and network.has_sortation:
            sc = network.store_sortation[node]
            sc_km = network.distance(network.sortation_xy[sc], order.xy)
        cost, last_mile_km, via_sortation = C.best_package_shipping(direct_km, sc_km, weight, p)
        if measured:
            acc["cost_shipping"] += cost
            acc["cost_package"] += C.package_fixed_cost(1, p)
            acc["n_packages"] += 1
            acc["delivery_km_sum"] += last_mile_km
            if via_sortation:
                acc["n_packages_sortation"] += 1
    if measured and packages:
        acc["n_orders_shipped"] += 1
        if len(packages) >= 2:
            acc["n_orders_split"] += 1


def _finalize(policy: SourcingPolicy, acc: dict) -> dict:
    def ratio(num: str, den: str) -> float:
        return acc[num] / acc[den] if acc.get(den) else 0.0

    metrics = {"policy": policy.name}
    for key in COST_COMPONENTS:
        metrics[key] = round(acc[key], 6)
    metrics["cost_total"] = round(sum(acc[k] for k in COST_COMPONENTS), 6)
    metrics["n_orders"] = int(acc["n_orders"])
    metrics["units_ordered"] = int(acc["units_ordered"])
    metrics["units_shipped"] = int(acc["units_shipped"])
    metrics["units_lost_online"] = int(acc["units_lost_online"])
    metrics["cost_per_order"] = metrics["cost_total"] / metrics["n_orders"] if metrics["n_orders"] else 0.0
    metrics["online_fill_rate"] = ratio("units_shipped", "units_ordered")
    walkin_total = acc["walkin_units_sold"] + acc["walkin_units_lost"]
    metrics["walkin_fill_rate"] = acc["walkin_units_sold"] / walkin_total if walkin_total else 0.0
    metrics["split_shipment_rate"] = ratio("n_orders_split", "n_orders_shipped")
    metrics["packages_per_order"] = ratio("n_packages", "n_orders_shipped")
    metrics["avg_delivery_km"] = ratio("delivery_km_sum", "n_packages")
    metrics["store_unit_share"] = ratio("units_from_stores", "units_shipped")
    metrics["sortation_package_share"] = ratio("n_packages_sortation", "n_packages")
    metrics["n_phantom_reroutes"] = int(acc["n_phantom_reroutes"])
    metrics["n_race_reroutes"] = int(acc["n_race_reroutes"])
    return metrics
