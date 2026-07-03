"""Publication figures from experiment results (thesis results chapter).

Usage:
    python -m omnifulfill.figures [--results results] [--out figures]

Reads the experiment Parquets and writes each figure as PNG (300 dpi) and PDF
(for LaTeX). Figures whose input file is missing are skipped with a notice,
so the module works with any subset of completed experiments.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .analysis import paired_differences  # noqa: E402
from .config import load_config  # noqa: E402
from .network import generate_network  # noqa: E402
from .stats import t_crit_95  # noqa: E402

COLORS = {"p0": "#7f7f7f", "p1": "#d62728", "p2": "#1f77b4", "p3": "#2ca02c"}
LABELS = {"p0": "P0 DC-only", "p1": "P1 myopic",
          "p2": "P2 batch MILP", "p3": "P3 inventory-aware"}
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "default.yaml"


def _paired_by_factor(df: pd.DataFrame, metric: str, baseline: str, policy: str,
                      factors: list[str]) -> pd.DataFrame:
    """Cell-level paired mean diff + CI, joined with the cells' factor levels."""
    cells = df[["cell_id", *factors]].drop_duplicates().set_index("cell_id")
    s = paired_differences(df, metric, baseline)
    s = s[s.policy_key == policy].set_index("cell_id").join(cells)
    return s.reset_index().sort_values(factors)


def _errbar(s: pd.DataFrame) -> np.ndarray:
    return (s["mean_diff"] - s["ci_low"]).to_numpy()


def _log_rate_axis(ax: plt.Axes, rates: list[float]) -> None:
    """Log x-axis showing exactly the swept rate levels, no minor-tick labels."""
    ax.set_xscale("log")
    ax.set_xticks(rates, [f"{v:g}" for v in rates])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())


# ------------------------------------------------------------------- figures


def fig_h1_dose_response(df: pd.DataFrame) -> plt.Figure:
    """H1: store usage and the value of stores-as-hubs vs last-mile rate."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6), constrained_layout=True)
    on = df[df["network.sortation_enabled"] == True]  # noqa: E712 (pandas mask)
    share = on.groupby(["costs.ship_per_km", "policy_key"])["store_unit_share"].mean().unstack()
    for p in ("p1", "p2", "p3"):
        ax1.plot(share.index, share[p], "o-", color=COLORS[p], label=LABELS[p])
    ax1.set(xlabel="last-mile rate ($/km, log scale)",
            ylabel="share of units shipped from stores", title="Store usage")
    _log_rate_axis(ax1, list(share.index))
    ax1.legend(fontsize=8)

    for sort_on, style in ((False, "--"), (True, "-")):
        sub = df[df["network.sortation_enabled"] == sort_on]
        s = _paired_by_factor(sub, "cost_total", "p0", "p3", ["costs.ship_per_km"])
        pct = 100 * s["pct_change"]
        pct_err = 100 * _errbar(s) / s["mean_baseline"]
        ax2.errorbar(s["costs.ship_per_km"], pct, yerr=pct_err, fmt="o" + style,
                     color=COLORS["p3"], alpha=1.0 if sort_on else 0.45,
                     label=f"sortation {'on' if sort_on else 'off'}")
    ax2.axhline(0, color="k", lw=0.8)
    ax2.set(xlabel="last-mile rate ($/km, log scale)",
            ylabel="P3 vs P0 cost (%)", title="Value of stores-as-hubs (P3 vs DC-only)")
    _log_rate_axis(ax2, sorted(df["costs.ship_per_km"].unique()))
    ax2.legend(fontsize=8)
    return fig


def fig_h2_inverted_u(df: pd.DataFrame) -> plt.Figure:
    """H2 (refined): policy gaps peak at intermediate inventory scarcity."""
    fig, ax = plt.subplots(figsize=(6.2, 4), constrained_layout=True)
    for baseline, color, label in (("p1", COLORS["p1"], "P3 − P1"),
                                   ("p2", COLORS["p2"], "P3 − P2"),
                                   ("p0", COLORS["p0"], "P3 − P0")):
        s = _paired_by_factor(df, "cost_total", baseline, "p3", ["inventory.cover_days"])
        ax.errorbar(s["inventory.cover_days"], s["mean_diff"] / 1e3,
                    yerr=_errbar(s) / 1e3, fmt="o-", color=color, label=label)
    ax.axhline(0, color="k", lw=0.8)
    ax.axvline(28, color="k", lw=0.8, ls=":", alpha=0.6)
    ax.annotate("horizon (28 d)", xy=(28.6, ax.get_ylim()[0] * 0.92),
                fontsize=8, rotation=90, va="bottom")
    ax.set(xlabel="inventory cover (days of expected demand)",
           ylabel="paired mean cost difference ($ thousands)",
           title="Value of inventory awareness peaks at intermediate scarcity")
    ax.legend(fontsize=9)
    return fig


def fig_h3_sortation_trap(df: pd.DataFrame) -> plt.Figure:
    """H3: paired effect of enabling sortation, by policy and last-mile rate."""
    d = df.copy()
    d["base_cell"] = d.cell_id.str.replace(r"\|?sortation_enabled=(True|False)", "", regex=True)
    piv = d.pivot_table(index=["policy_key", "costs.ship_per_km", "base_cell", "seed"],
                        columns="network.sortation_enabled", values="cost_total")
    piv["diff"] = piv[True] - piv[False]
    g = piv.groupby(level=["policy_key", "costs.ship_per_km"])["diff"].agg(["mean", "count", "std"]).reset_index()
    g["ci"] = [t_crit_95(int(n) - 1) * s / math.sqrt(n) for n, s in zip(g["count"], g["std"])]

    fig, ax = plt.subplots(figsize=(6.2, 4), constrained_layout=True)
    for p in ("p1", "p2", "p3"):
        s = g[g.policy_key == p]
        ax.errorbar(s["costs.ship_per_km"], s["mean"] / 1e3, yerr=s["ci"] / 1e3,
                    fmt="o-", color=COLORS[p], label=LABELS[p])
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel="last-mile rate ($/km, log scale)",
           ylabel="cost effect of sortation ON ($ thousands)",
           title="Sortation helps P1/P3 but hurts the inventory-blind P2")
    _log_rate_axis(ax, sorted(df["costs.ship_per_km"].unique()))
    ax.legend(fontsize=9)
    return fig


def fig_headline_forest(df: pd.DataFrame) -> plt.Figure:
    """All 24 headline cells: paired cost change vs P1 with 95% CIs."""
    factors = ["inventory.cover_days", "inventory.store_share",
               "network.n_stores", "network.sortation_enabled"]
    cells = df[["cell_id", *factors]].drop_duplicates().set_index("cell_id")
    order = cells.sort_values(factors).index.tolist()
    fig, ax = plt.subplots(figsize=(7.5, 8), constrained_layout=True)
    for offset, p in ((-0.22, "p0"), (0.0, "p2"), (0.22, "p3")):
        s = paired_differences(df, "cost_total", "p1")
        s = s[s.policy_key == p].set_index("cell_id").loc[order].reset_index()
        y = np.arange(len(order)) + offset
        ax.errorbar(100 * s["pct_change"], y,
                    xerr=100 * _errbar(s) / s["mean_baseline"],
                    fmt="o", ms=3.5, color=COLORS[p], label=LABELS[p])
    ax.axvline(0, color="k", lw=0.8)
    labels = [c.replace("cover_days=", "cov ").replace("store_share=", "sh ")
               .replace("n_stores=", "N ").replace("sortation_enabled=", "sort ")
              for c in order]
    ax.set_yticks(np.arange(len(order)), labels, fontsize=7)
    ax.set(xlabel="total cost vs P1 (%), 95% CI", title="Headline grid: every policy beats P1 in every cell")
    ax.legend(fontsize=8, loc="lower right")
    ax.invert_yaxis()
    return fig


def fig_rq4_robustness(df: pd.DataFrame) -> plt.Figure:
    """RQ4: P3's edge over P2 degrades gracefully with forecast error."""
    fig, ax = plt.subplots(figsize=(6.2, 4), constrained_layout=True)
    for p_err, style in ((0.0, "o-"), (0.05, "s--")):
        sub = df[df["demand.record_inaccuracy_prob"] == p_err]
        s = _paired_by_factor(sub, "cost_total", "p2", "p3", ["demand.forecast_error"])
        ax.errorbar(100 * s["demand.forecast_error"], s["mean_diff"] / 1e3,
                    yerr=_errbar(s) / 1e3, fmt=style, color=COLORS["p3"],
                    alpha=1.0 if p_err == 0 else 0.5,
                    label=f"record inaccuracy {p_err:.0%}")
    ax.axhline(0, color="k", lw=0.8)
    ax.set(xlabel="walk-in forecast error (CV, %)",
           ylabel="P3 − P2 paired cost difference ($ thousands)",
           title="P3 retains most of its edge under heavy forecast error")
    ax.legend(fontsize=9)
    return fig


def fig_gap_to_lb(df: pd.DataFrame) -> plt.Figure:
    """Optimality gaps vs the P4a lower bound, headline grid."""
    g = df.groupby(["inventory.cover_days", "policy_key"])["gap_to_lb"].mean().unstack()
    fig, ax = plt.subplots(figsize=(6.2, 3.6), constrained_layout=True)
    x = np.arange(len(g.index))
    width = 0.2
    for i, p in enumerate(("p0", "p1", "p2", "p3")):
        ax.bar(x + (i - 1.5) * width, 100 * g[p], width, color=COLORS[p], label=LABELS[p])
    ax.set_xticks(x, [f"cover {c} d" for c in g.index])
    ax.set(ylabel="mean gap to hindsight lower bound (%)",
           title="Distance from the provable cost floor (P4a)")
    ax.legend(fontsize=8)
    return fig


def fig_network_example(cfg_path: Path, seed: int = 0) -> plt.Figure:
    """Methodology figure: one generated network instance."""
    cfg = load_config(cfg_path)
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(2)[0])
    net = generate_network(cfg, rng)
    customers = net.geography.sample_points(np.random.default_rng(1), 4000)
    fig, ax = plt.subplots(figsize=(5.8, 5.8), constrained_layout=True)
    ax.scatter(*customers.T, s=2, color="#c9c9c9", alpha=0.4, label="customer density")
    if net.has_sortation:
        for i, sc in enumerate(net.store_sortation):
            ax.plot(*zip(net.store_xy[i], net.sortation_xy[sc]), color="#2ca02c", lw=0.4, alpha=0.5)
        ax.scatter(*net.sortation_xy.T, s=140, marker="^", color="#2ca02c",
                   edgecolor="k", label="sortation center", zorder=5)
    ax.scatter(*net.store_xy.T, s=28, color="#1f77b4", edgecolor="k",
               lw=0.4, label="store", zorder=4)
    ax.scatter(*net.dc_xy.T, s=200, marker="s", color="#d62728", edgecolor="k",
               label="distribution center", zorder=6)
    ax.set(xlabel="km", ylabel="km", title=f"Generated network (seed {seed}, "
           f"{net.n_stores} stores, {net.n_dcs} DCs)")
    ax.legend(fontsize=8, loc="upper right")
    ax.set_aspect("equal")
    return fig


FIGURES = {
    "h1_dose_response": ("sensitivity_shipping.parquet", fig_h1_dose_response),
    "h2_inverted_u": ("sensitivity_cover.parquet", fig_h2_inverted_u),
    "h3_sortation_trap": ("sensitivity_shipping.parquet", fig_h3_sortation_trap),
    "headline_forest": ("headline.parquet", fig_headline_forest),
    "rq4_robustness": ("sensitivity_rq4.parquet", fig_rq4_robustness),
    "gap_to_lb": ("headline.parquet", fig_gap_to_lb),
}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    args = ap.parse_args(argv)
    results, out = Path(args.results), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def save(fig: plt.Figure, name: str) -> None:
        fig.savefig(out / f"{name}.png", dpi=300)
        fig.savefig(out / f"{name}.pdf")
        plt.close(fig)
        print(f"wrote {out / name}.png/.pdf")

    for name, (source, fn) in FIGURES.items():
        path = results / source
        if not path.exists():
            print(f"skip {name}: {path} not found")
            continue
        save(fn(pd.read_parquet(path)), name)
    save(fig_network_example(Path(args.config)), "network_example")


if __name__ == "__main__":
    main()
