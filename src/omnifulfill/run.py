"""CLI: run one simulation and print metrics.

Example:
    python -m omnifulfill.run --policy p1 --seed 0 \
        --set network.n_stores=20 --set demand.online_orders_per_day=500
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from .config import apply_override, load_config
from .costs import CostParams
from .demand import generate_demand
from .network import generate_network
from .policies import POLICIES, build_policy
from .policies.p4_hindsight import hindsight_lower_bound
from .simulate import SimOutput, run_simulation

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "default.yaml"


def run_once(cfg: dict, policy_name: str, seed: int, compute_bound: bool = False) -> SimOutput:
    """Build network + demand from a seed and simulate one policy.

    Common random numbers: the same seed yields the identical network and
    demand trace regardless of policy, so policy comparisons are paired.
    With compute_bound, the P4a hindsight lower bound and the run's gap to it
    are added to the metrics (the bound depends only on cfg and seed).
    """
    net_rng, demand_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    network = generate_network(cfg, net_rng)
    trace = generate_demand(cfg, network, demand_rng)
    cost_params = CostParams.from_config(cfg)
    policy = build_policy(policy_name, network, cost_params, cfg, trace=trace)
    out = run_simulation(network, trace, policy, cost_params, cfg)
    out.metrics["seed"] = seed
    if compute_bound:
        bound = hindsight_lower_bound(
            network, trace, cost_params, int(cfg["simulation"]["warmup_days"])
        )
        out.metrics.update(bound)
        lb = bound["lb_total"]
        out.metrics["gap_to_lb"] = out.metrics["cost_total"] / lb - 1.0 if lb > 0 else 0.0
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--policy", required=True, choices=sorted(POLICIES))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    metavar="KEY=VALUE", help="dotted config override, e.g. network.n_stores=20")
    ap.add_argument("--bound", action="store_true",
                    help="also compute the P4a hindsight lower bound and this run's gap to it")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    for override in args.overrides:
        key, _, value = override.partition("=")
        apply_override(cfg, key, value)

    start = time.perf_counter()
    out = run_once(cfg, args.policy, args.seed, compute_bound=args.bound)
    elapsed = time.perf_counter() - start

    width = max(len(k) for k in out.metrics)
    for key, value in out.metrics.items():
        text = f"{value:,.4f}" if isinstance(value, float) else str(value)
        print(f"{key:<{width}}  {text}")
    print(f"{'conservation_ok':<{width}}  {out.state.conservation_ok()}")
    print(f"{'runtime_s':<{width}}  {elapsed:,.2f}")
    solve_times = getattr(out.policy, "solve_seconds", None)
    if solve_times:
        print(f"{'milp_batches':<{width}}  {len(solve_times)}")
        print(f"{'milp_solve_mean_s':<{width}}  {sum(solve_times) / len(solve_times):,.2f}")
        print(f"{'milp_solve_max_s':<{width}}  {max(solve_times):,.2f}")
        print(f"{'milp_fallback_batches':<{width}}  {out.policy.n_fallback_batches}")
        print(f"{'milp_patches':<{width}}  {out.policy.n_patches}")


if __name__ == "__main__":
    main()
