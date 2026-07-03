"""Paired policy comparisons (PROJECT_PLAN.md §3.6).

Because experiments use common random numbers, a policy comparison within a
(cell, seed) is paired: compute per-seed differences against the baseline
policy and a t-based 95% CI on the mean difference per cell.

Usage:
    python -m omnifulfill.analysis results/headline.parquet \
        --metric cost_total --baseline p1
"""

from __future__ import annotations

import argparse
import math

import pandas as pd

from .stats import t_crit_95


def paired_differences(
    df: pd.DataFrame, metric: str, baseline: str = "p1"
) -> pd.DataFrame:
    """Per (cell, policy): mean paired difference vs baseline with 95% CI.

    Returns one row per (cell_id, policy_key != baseline) with columns:
    n, mean_baseline, mean_diff, ci_low, ci_high, pct_change, significant
    (CI excludes zero). Negative mean_diff = policy beats baseline on a
    cost-like metric.
    """
    pivot = df.pivot_table(
        index=["cell_id", "seed"], columns="policy_key", values=metric, aggfunc="first"
    )
    if baseline not in pivot.columns:
        raise ValueError(f"baseline '{baseline}' not found; have {list(pivot.columns)}")

    rows = []
    for cell, cell_df in pivot.groupby(level="cell_id"):
        base = cell_df[baseline].dropna()
        for policy in pivot.columns:
            if policy == baseline:
                continue
            diff = (cell_df[policy] - cell_df[baseline]).dropna()
            n = len(diff)
            if n == 0:
                continue
            mean_diff = float(diff.mean())
            if n > 1:
                half = t_crit_95(n - 1) * float(diff.std(ddof=1)) / math.sqrt(n)
            else:
                half = float("nan")
            mean_base = float(base.mean())
            rows.append({
                "cell_id": cell,
                "policy_key": policy,
                "metric": metric,
                "n": n,
                "mean_baseline": mean_base,
                "mean_diff": mean_diff,
                "ci_low": mean_diff - half,
                "ci_high": mean_diff + half,
                "pct_change": mean_diff / mean_base if mean_base else float("nan"),
                "significant": not (mean_diff - half <= 0.0 <= mean_diff + half),
            })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("results", help="Parquet file written by omnifulfill.experiment")
    ap.add_argument("--metric", default="cost_total")
    ap.add_argument("--baseline", default="p1")
    args = ap.parse_args(argv)

    df = pd.read_parquet(args.results)
    summary = paired_differences(df, args.metric, args.baseline)
    if summary.empty:
        print("no comparable rows found")
        return
    with pd.option_context("display.max_rows", None, "display.width", 200):
        print(summary.to_string(index=False, float_format=lambda v: f"{v:,.4f}"))


if __name__ == "__main__":
    main()
