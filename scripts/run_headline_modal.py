"""Run an experiment grid on Modal (https://modal.com) instead of locally.

The grid is embarrassingly parallel: each (cell, seed) task is independent,
so Modal fans tasks out to many containers and the wall time collapses to
roughly the slowest single task. Results are written to the same Parquet
format (and path) as the local runner, with the same resume semantics.

One-time setup (from the repo root, inside the venv):
    pip install modal
    modal setup                      # browser auth, creates ~/.modal.toml

Run:
    modal run scripts/run_headline_modal.py
    modal run scripts/run_headline_modal.py --experiment config/experiments/smoke.yaml

IMPORTANT (thesis reproducibility): CBC tie-breaking can differ between
Windows and Linux builds even though the RNG streams are identical, so do
not mix locally-computed and cloud-computed rows in one results file.
Generate the whole experiment in one environment and say which one in the
thesis. Delete the local Parquet before switching environments.
"""

from __future__ import annotations

from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]

app = modal.App("omnifulfill-experiment")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy>=1.26", "pandas>=2.0", "PyYAML>=6.0", "pyarrow>=14.0", "pulp>=2.7,<4")
    # The package itself; /root is on sys.path in Modal containers.
    .add_local_dir(str(REPO_ROOT / "src" / "omnifulfill"), remote_path="/root/omnifulfill")
)


@app.function(image=image, cpu=2.0, memory=4096, timeout=3600, retries=2)
def run_task(cfg: dict, cell: dict, seed: int, policies: list[str], compute_bound: bool) -> list[dict]:
    """One (cell, seed) task: all policies on a shared network + trace."""
    from omnifulfill.experiment import run_cell_seed

    return run_cell_seed(cfg, cell, seed, policies, compute_bound)


@app.local_entrypoint()
def main(experiment: str = "config/experiments/headline.yaml") -> None:
    # Everything below runs locally: parse spec, build tasks, gather, write.
    import pandas as pd

    from omnifulfill.config import load_config, with_overrides
    from omnifulfill.experiment import _cell_id, _config_hash, _git_commit, expand_grid

    spec = load_config(experiment)
    base_cfg = with_overrides(load_config(str(REPO_ROOT / "config" / "default.yaml")),
                              spec.get("base") or {})
    cells = expand_grid(spec["grid"]) if spec.get("grid") else [{}]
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

    tasks = []
    for cell in cells:
        cfg = with_overrides(base_cfg, cell)
        cid = _cell_id(cell)
        for seed in seeds:
            pending = [p for p in policies if (cid, seed, p) not in done]
            if pending:
                tasks.append((cfg, cell, seed, pending, compute_bound))

    name = spec.get("name", Path(experiment).stem)
    print(f"{name}: {len(tasks)} tasks -> Modal ({len(done)} rows already in {output})")
    if not tasks:
        return

    git_commit = _git_commit()
    frames = [existing] if existing is not None else []
    failures = 0
    # return_exceptions: a failed task (after Modal's own retries) must not
    # sink the batch — resume by re-running this command.
    for task, result in zip(tasks, run_task.starmap(tasks, return_exceptions=True)):
        cfg, cell, seed = task[0], task[1], task[2]
        if isinstance(result, Exception):
            failures += 1
            print(f"FAILED {_cell_id(cell)} seed={seed}: {result}")
            continue
        for row in result:
            row["experiment"] = name
            row["config_hash"] = _config_hash(cfg)
            row["git_commit"] = git_commit
        frames.append(pd.DataFrame(result))
        pd.concat(frames, ignore_index=True).to_parquet(output, index=False)

    total = len(pd.read_parquet(output)) if output.exists() else 0
    print(f"done: {output} ({total} rows, {failures} failed task(s))")
    if failures:
        print("re-run the same command to retry only the failed tasks")
