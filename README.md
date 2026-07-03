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

Policies implemented so far: `p0` (DC-only control), `p1` (myopic nearest-node
baseline), `p2` (batch cost-minimizing MILP — formulation in
[docs/p2_milp_formulation.md](docs/p2_milp_formulation.md)), `p3`
(inventory-aware MILP with the walk-in protection penalty — derivation in
[docs/p3_penalty_derivation.md](docs/p3_penalty_derivation.md)), `p4`
(day-clairvoyant hindsight benchmark; pass `--bound` to any run for the
provable P4a lower bound and gap — validity argument in
[docs/p4_hindsight_bounds.md](docs/p4_hindsight_bounds.md)). The experiment
grid runner is next per the work plan.
