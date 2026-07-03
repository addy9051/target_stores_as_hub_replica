# omnifulfill

Simulation testbed for comparing order-sourcing policies in a stores-as-hubs
omnichannel retail network. See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the full
problem statement, simulation design, and experiment plan.

## Setup

```
python -m venv .venv
.venv\Scripts\python -m pip install -e .[dev]
```

## Run tests

```
.venv\Scripts\python -m pytest
```

## Run a single simulation

```
.venv\Scripts\python -m omnifulfill.run --policy p1 --seed 0 ^
    --set network.n_stores=20 --set demand.online_orders_per_day=500
```

Add `--bound` to also print the P4a hindsight lower bound and the run's gap.

## Run an experiment grid

```
.venv\Scripts\python -m omnifulfill.experiment config/experiments/smoke.yaml
.venv\Scripts\python -m omnifulfill.experiment config/experiments/headline.yaml --workers 4
```

Rows are checkpointed to the output Parquet after every (cell, seed) task;
re-running the same command resumes from where it stopped.

To fan the grid out to cloud containers instead (minutes instead of hours;
fits in Modal's free credits), see
[scripts/run_headline_modal.py](scripts/run_headline_modal.py):

```
pip install modal && modal setup
modal run scripts/run_headline_modal.py
```

Do not mix locally-computed and cloud-computed rows in one results file —
CBC tie-breaking can differ across platforms; generate each experiment in
one environment. Analyze with
paired 95% confidence intervals (common random numbers make comparisons
paired by construction):

```
.venv\Scripts\python -m omnifulfill.analysis results/headline.parquet ^
    --metric cost_total --baseline p1
```

## Figures and demo

```
.venv\Scripts\python -m omnifulfill.figures          # thesis figures -> figures/
.venv\Scripts\streamlit run dashboard/app.py         # interactive defense demo
```

Findings are consolidated in [docs/results_summary.md](docs/results_summary.md).

Policies implemented so far: `p0` (DC-only control), `p1` (myopic nearest-node
baseline), `p2` (batch cost-minimizing MILP — formulation in
[docs/p2_milp_formulation.md](docs/p2_milp_formulation.md)), `p3`
(inventory-aware MILP with the walk-in protection penalty — derivation in
[docs/p3_penalty_derivation.md](docs/p3_penalty_derivation.md)), `p4`
(day-clairvoyant hindsight benchmark; pass `--bound` to any run for the
provable P4a lower bound and gap — validity argument in
[docs/p4_hindsight_bounds.md](docs/p4_hindsight_bounds.md)). The experiment
grid runner is next per the work plan.
