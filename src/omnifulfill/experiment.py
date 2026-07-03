"""Experiment grid runner (PROJECT_PLAN.md §3.6, §4).

Usage:
    python -m omnifulfill.experiment config/experiments/headline.yaml [--workers N]

One output row per (grid cell, seed, policy). Common random numbers: within a
(cell, seed) task the network and demand trace are generated once and shared
by every policy, so cross-policy comparisons are paired. The P4a hindsight
lower bound is computed once per task and merged into each row.

Completed rows are checkpointed to the output Parquet after every task;
re-running the same experiment resumes, computing only missing
(cell, seed, policy) rows. Each row carries the experiment name, a config
hash, and the git commit for provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config, with_overrides
from .costs import CostParams
from .demand import generate_demand
from .network import generate_network
from .policies import build_policy
from .policies.p4_hindsight import hindsight_lower_bound
from .simulate import run_simulation

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "config" / "default.yaml"


def expand_grid(grid: dict[str, list]) -> list[dict]:
    """Cartesian product of {dotted-key: [levels]} into per-cell override dicts."""
    keys = sorted(grid)
    return [dict(zip(keys, combo)) for combo in itertools.product(*(grid[k] for k in keys))]


def cells_from_spec(spec: dict) -> list[dict]:
    """Grid cells from an experiment spec: cartesian `grid` crossed with any
    `linked` groups, whose factor lists advance together (zip semantics) —
    e.g. sweeping ship_per_km with sortation_per_km scaled in lockstep."""
    cells = expand_grid(spec["grid"]) if spec.get("grid") else [{}]
    for group in spec.get("linked") or []:
        keys = sorted(group)
        lengths = {len(group[k]) for k in keys}
        if len(lengths) != 1:
            raise ValueError(f"linked group lists must have equal length: {keys}")
        levels = [dict(zip(keys, values)) for values in zip(*(group[k] for k in keys))]
        cells = [{**cell, **level} for cell in cells for level in levels]
    return cells


def _cell_id(cell: dict) -> str:
    if not cell:
        return "base"
    return "|".join(f"{k.split('.')[-1]}={v}" for k, v in sorted(cell.items()))


def _config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, timeout=10,
            cwd=Path(__file__).resolve().parents[2],
        )
        return out.stdout.strip() or "unknown"
    except OSError:
        return "unknown"


def run_cell_seed(
    cfg: dict, cell: dict, seed: int, policies: list[str], compute_bound: bool
) -> list[dict]:
    """Run every requested policy on one (cell, seed) network + demand trace."""
    net_rng, demand_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)
    )
    network = generate_network(cfg, net_rng)
    trace = generate_demand(cfg, network, demand_rng)
    cost_params = CostParams.from_config(cfg)
    warmup = int(cfg["simulation"]["warmup_days"])
    bound = hindsight_lower_bound(network, trace, cost_params, warmup) if compute_bound else {}

    rows = []
    for key in policies:
        policy = build_policy(key, network, cost_params, cfg, trace=trace)
        start = time.perf_counter()
        out = run_simulation(network, trace, policy, cost_params, cfg)
        row = dict(out.metrics)
        row["policy_key"] = key
        row["seed"] = seed
        row["cell_id"] = _cell_id(cell)
        row["runtime_s"] = round(time.perf_counter() - start, 3)
        row["conservation_ok"] = out.state.conservation_ok()
        if bound:
            row.update(bound)
            lb = bound["lb_total"]
            row["gap_to_lb"] = row["cost_total"] / lb - 1.0 if lb > 0 else 0.0
        solve_times = getattr(out.policy, "solve_seconds", None)
        if solve_times:
            row["milp_solve_mean_s"] = round(sum(solve_times) / len(solve_times), 4)
            row["milp_solve_max_s"] = round(max(solve_times), 4)
            row["milp_fallback_batches"] = out.policy.n_fallback_batches
            row["milp_patches"] = out.policy.n_patches
        for factor, value in cell.items():
            row[factor] = value
        rows.append(row)
    return rows


def _worker(task: tuple) -> tuple[str, int, list[dict] | None, str | None]:
    """Retry once: PuLP/CBC subprocess failures are rare and transient."""
    cfg, cell, seed, policies, compute_bound = task
    last_error = None
    for _ in range(2):
        try:
            return _cell_id(cell), seed, run_cell_seed(cfg, cell, seed, policies, compute_bound), None
        except Exception as exc:  # noqa: BLE001 — must survive to report/resume
            last_error = f"{type(exc).__name__}: {exc}"
    return _cell_id(cell), seed, None, last_error


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("experiment", help="experiment YAML (see config/experiments/)")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel worker processes (default 1 = sequential)")
    args = ap.parse_args(argv)

    spec = load_config(args.experiment)
    base_cfg = with_overrides(load_config(args.config), spec.get("base") or {})
    cells = cells_from_spec(spec)
    seeds = spec["seeds"]
    seeds = list(range(seeds)) if isinstance(seeds, int) else list(seeds)
    policies = list(spec["policies"])
    compute_bound = bool(spec.get("compute_bound", True))
    output = Path(spec["output"])
    output.parent.mkdir(parents=True, exist_ok=True)

    existing = pd.read_parquet(output) if output.exists() else None
    done: set[tuple] = set()
    if existing is not None:
        done = set(zip(existing["cell_id"], existing["seed"], existing["policy_key"]))

    experiment_name = spec.get("name", Path(args.experiment).stem)
    git_commit = _git_commit()
    tasks = []
    for cell in cells:
        cfg = with_overrides(base_cfg, cell)
        cid = _cell_id(cell)
        pending_by_seed = {
            seed: [p for p in policies if (cid, seed, p) not in done] for seed in seeds
        }
        for seed, pending in pending_by_seed.items():
            if pending:
                tasks.append((cfg, cell, seed, pending, compute_bound))

    total_rows = sum(len(t[3]) for t in tasks)
    print(f"{experiment_name}: {len(cells)} cells x {len(seeds)} seeds x "
          f"{len(policies)} policies; {total_rows} rows to compute, "
          f"{len(done)} already in {output}")
    if not tasks:
        return 0

    frames = [existing] if existing is not None else []
    failures: list[str] = []
    started = time.perf_counter()

    def checkpoint(rows: list[dict], cfg: dict) -> None:
        for row in rows:
            row["experiment"] = experiment_name
            row["config_hash"] = _config_hash(cfg)
            row["git_commit"] = git_commit
        frames.append(pd.DataFrame(rows))
        pd.concat(frames, ignore_index=True).to_parquet(output, index=False)

    cfg_by_key = {(_cell_id(t[1]), t[2]): t[0] for t in tasks}
    completed = 0
    if args.workers <= 1:
        for task in tasks:
            cid, seed, rows, error = _worker(task)
            completed += 1
            _report(cid, seed, rows, error, completed, len(tasks), started, failures)
            if rows:
                checkpoint(rows, cfg_by_key[(cid, seed)])
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_worker, task) for task in tasks]
            for future in as_completed(futures):
                cid, seed, rows, error = future.result()
                completed += 1
                _report(cid, seed, rows, error, completed, len(tasks), started, failures)
                if rows:
                    checkpoint(rows, cfg_by_key[(cid, seed)])

    if failures:
        print(f"\n{len(failures)} task(s) FAILED (rerun the same command to retry just those):")
        for line in failures:
            print(f"  {line}")
        return 1
    print(f"\ndone: {output}")
    return 0


def _report(cid, seed, rows, error, completed, total, started, failures):
    elapsed = time.perf_counter() - started
    if error is None:
        print(f"[{completed}/{total}] {cid} seed={seed} ok ({elapsed:,.0f}s elapsed)")
    else:
        failures.append(f"{cid} seed={seed}: {error}")
        print(f"[{completed}/{total}] {cid} seed={seed} FAILED: {error}")


if __name__ == "__main__":
    raise SystemExit(main())
