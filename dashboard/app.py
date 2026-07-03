"""Streamlit demo for the thesis defense (PROJECT_PLAN.md §8).

Run:  streamlit run dashboard/app.py

Three panels: the generated network, the experiment results explorer, and an
interactive order-routing comparison where P1 and P3 visibly disagree.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from omnifulfill.analysis import paired_differences
from omnifulfill.config import load_config, with_overrides
from omnifulfill.costs import CostParams
from omnifulfill.demand import Forecast, Order, OrderLine
from omnifulfill.network import generate_network
from omnifulfill.policies.p1_myopic import P1Myopic
from omnifulfill.policies.p3_inventory_aware import P3InventoryAware
from omnifulfill.simulate import COST_COMPONENTS
from omnifulfill.state import NetworkState

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"

st.set_page_config(page_title="omnifulfill", layout="wide")
st.title("Stores-as-Hubs Order Sourcing — simulation testbed")


@st.cache_resource
def build_instance(seed: int, n_stores: int):
    cfg = with_overrides(load_config(REPO / "config" / "default.yaml"),
                         {"network.n_stores": n_stores})
    net_rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    network = generate_network(cfg, net_rng)
    # True expected walk-in rate (same formula as the demand generator).
    walkin_rate = (float(cfg["demand"]["walkin_units_per_day"])
                   * network.store_walkin_weight[:, None]
                   * network.sku_popularity[None, :])
    return cfg, network, walkin_rate


def network_map(network, customer=None, choices=None):
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    cloud = network.geography.sample_points(np.random.default_rng(1), 3000)
    ax.scatter(*cloud.T, s=2, color="#d0d0d0", alpha=0.4)
    if network.has_sortation:
        ax.scatter(*network.sortation_xy.T, s=150, marker="^", color="#2ca02c",
                   edgecolor="k", label="sortation center", zorder=5)
    ax.scatter(*network.store_xy.T, s=30, color="#1f77b4", edgecolor="k",
               lw=0.4, label="store", zorder=4)
    ax.scatter(*network.dc_xy.T, s=220, marker="s", color="#d62728",
               edgecolor="k", label="DC", zorder=6)
    if customer is not None:
        ax.scatter(*customer, s=260, marker="*", color="gold", edgecolor="k",
                   label="customer", zorder=8)
    for label, node, color in choices or []:
        ax.annotate("", xy=network.node_xy[node], xytext=customer,
                    arrowprops=dict(arrowstyle="->", color=color, lw=2))
        ax.annotate(label, xy=(network.node_xy[node] + customer) / 2,
                    color=color, fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.set(xlabel="km", ylabel="km")
    ax.set_aspect("equal")
    return fig


with st.sidebar:
    st.header("Network instance")
    seed = st.number_input("seed", 0, 999, 0)
    n_stores = st.select_slider("stores", [20, 50, 100], value=50)

cfg, network, walkin_rate = build_instance(int(seed), int(n_stores))
cost_params = CostParams.from_config(cfg)
horizon = int(cfg["demand"]["horizon_days"])

tab_map, tab_results, tab_route = st.tabs(
    ["Network", "Experiment results", "Route an order: P1 vs P3"]
)

with tab_map:
    left, right = st.columns([3, 2])
    with left:
        st.pyplot(network_map(network), use_container_width=True)
    with right:
        inv = network.initial_inventory
        st.metric("stores / DCs", f"{network.n_stores} / {network.n_dcs}")
        st.metric("SKUs", f"{network.n_skus:,}")
        st.metric("system inventory (units)", f"{inv.sum():,}")
        st.metric("share held at stores",
                  f"{inv[:network.n_stores].sum() / inv.sum():.0%}")
        st.caption("Grey cloud: customer density. Stores follow population; "
                   "DCs sit at demand-weighted centroids; sortation centers "
                   "at k-means centroids of stores.")

with tab_results:
    files = sorted(RESULTS.glob("*.parquet")) if RESULTS.exists() else []
    if not files:
        st.info("No experiment results found. Run an experiment first, e.g. "
                "`python -m omnifulfill.experiment config/experiments/smoke.yaml`.")
    else:
        file = st.selectbox("results file", files, format_func=lambda p: p.name)
        df = pd.read_parquet(file)
        c1, c2 = st.columns(2)
        metric = c1.selectbox("metric", ["cost_total", "walkin_fill_rate",
                                         "online_fill_rate", "gap_to_lb",
                                         "split_shipment_rate", "store_unit_share"])
        policies = sorted(df["policy_key"].unique())
        baseline = c2.selectbox("baseline policy", policies,
                                index=policies.index("p1") if "p1" in policies else 0)
        st.subheader("Paired differences vs baseline (95% CI, common random numbers)")
        st.dataframe(paired_differences(df, metric, baseline).round(4),
                     use_container_width=True)

        st.subheader("Cost decomposition (mean per run)")
        cell = st.selectbox("cell", sorted(df["cell_id"].unique()))
        comp = (df[df.cell_id == cell].groupby("policy_key")[list(COST_COMPONENTS)]
                .mean().rename(columns=lambda c: c.removeprefix("cost_")))
        st.bar_chart(comp, use_container_width=True)

with tab_route:
    st.caption("One online order, two policies. P1 grabs the nearest in-stock "
               "store; P3 prices in the walk-in sales that pick would displace "
               "(π) and diverts when protection beats proximity.")
    c1, c2, c3, c4 = st.columns(4)
    size = network.geography.size_km
    cx = c1.slider("customer x (km)", 0.0, size, size * 0.3)
    cy = c2.slider("customer y (km)", 0.0, size, size * 0.4)
    sku_rank = c3.slider("SKU (1 = most popular)", 1, network.n_skus, 5)
    demand_mult = c4.slider("walk-in demand forecast ×", 0.0, 5.0, 1.0, 0.5)

    sku = sku_rank - 1
    customer = np.array([cx, cy])
    order = Order(0, 0.5, 0, customer, (OrderLine(sku=sku, qty=1),))
    forecast = Forecast(walkin_rate * demand_mult, horizon)
    phantom = np.zeros_like(network.initial_inventory)

    choices, rows = [], []
    for name, cls, color in (("P1", P1Myopic, "#d62728"),
                             ("P3", P3InventoryAware, "#2ca02c")):
        policy = cls(network, cost_params, cfg["policy"])
        state = NetworkState(network, phantom, cfg)
        [assignment] = policy.assign([order], state, forecast)
        node = assignment.lines[0].node
        row = {"policy": name}
        if node is None:
            row |= {"choice": "reject", "distance (km)": None, "π penalty ($)": None}
        else:
            kind = "store" if network.is_store(node) else "DC"
            dist = network.distance(network.node_xy[node], customer)
            pi = None
            if network.is_store(node):
                p3 = P3InventoryAware(network, cost_params, cfg["policy"])
                pi = p3._protection_penalty(order, order.lines[0], node,
                                            NetworkState(network, phantom, cfg), forecast)
            row |= {"choice": f"{kind} #{node}", "distance (km)": round(dist, 1),
                    "π penalty ($)": None if pi is None else round(pi, 2)}
            choices.append((name, node, color))
        rows.append(row)

    left, right = st.columns([3, 2])
    with left:
        st.pyplot(network_map(network, customer, choices), use_container_width=True)
    with right:
        st.table(pd.DataFrame(rows).set_index("policy"))
        agree = len({n for _, n, _ in choices}) <= 1
        if agree:
            st.success("Policies agree here — raise the walk-in forecast "
                       "multiplier or pick a scarcer SKU to see P3 divert.")
        else:
            st.warning("Policies disagree: P3 is protecting store stock "
                       "for forecast walk-in demand.")
