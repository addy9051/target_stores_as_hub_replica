"""Grid runner: expansion, end-to-end Parquet output, resume, paired analysis."""

import math

import pandas as pd
import pytest
import yaml

from omnifulfill import experiment
from omnifulfill.analysis import paired_differences
from omnifulfill.experiment import expand_grid


def test_expand_grid_cartesian():
    cells = expand_grid({"a.b": [1, 2, 3], "c.d": [True, False]})
    assert len(cells) == 6
    assert all(set(c) == {"a.b", "c.d"} for c in cells)
    assert len({tuple(sorted(c.items())) for c in cells}) == 6  # all distinct
    assert expand_grid({"a.b": [1, 2, 3], "c.d": [True, False]}) == cells  # deterministic


def test_cells_from_spec_linked_factors():
    from omnifulfill.experiment import cells_from_spec

    spec = {
        "grid": {"a.b": [1, 2]},
        "linked": [{"c.d": [10, 20, 30], "e.f": [0.1, 0.2, 0.3]}],
    }
    cells = cells_from_spec(spec)
    assert len(cells) == 6  # 2 grid x 3 linked levels (zip, not product)
    # Linked factors always move together.
    assert all((c["c.d"], c["e.f"]) in {(10, 0.1), (20, 0.2), (30, 0.3)} for c in cells)
    with pytest.raises(ValueError, match="equal length"):
        cells_from_spec({"grid": {}, "linked": [{"x": [1, 2], "y": [1]}]})


@pytest.fixture()
def tiny_experiment(tmp_path):
    output = tmp_path / "out.parquet"
    spec = {
        "name": "tiny",
        "base": {
            "region.n_cities": 2,
            "network.n_stores": 6,
            "skus.n_skus": 40,
            "demand.horizon_days": 3,
            "demand.online_orders_per_day": 30,
            "demand.walkin_units_per_day": 300,
            "simulation.warmup_days": 1,
        },
        "grid": {"inventory.cover_days": [5, 10]},
        "policies": ["p0", "p1"],
        "seeds": 2,
        "compute_bound": True,
        "output": str(output),
    }
    spec_path = tmp_path / "exp.yaml"
    spec_path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return spec_path, output


def test_experiment_end_to_end_and_resume(tiny_experiment):
    spec_path, output = tiny_experiment
    assert experiment.main([str(spec_path), "--workers", "1"]) == 0
    df = pd.read_parquet(output)

    assert len(df) == 2 * 2 * 2  # cells x seeds x policies
    assert set(df["policy_key"]) == {"p0", "p1"}
    assert set(df["inventory.cover_days"]) == {5, 10}
    assert df["conservation_ok"].all()
    assert (df["cost_total"] >= df["lb_total"] - 1e-6).all()
    # The bound is policy-independent within a (cell, seed).
    assert (df.groupby(["cell_id", "seed"])["lb_total"].nunique() == 1).all()
    # Provenance columns present.
    assert df["experiment"].eq("tiny").all()
    assert df["config_hash"].nunique() == 2  # one hash per grid cell

    # Resume: nothing left to compute, file unchanged.
    assert experiment.main([str(spec_path), "--workers", "1"]) == 0
    assert len(pd.read_parquet(output)) == 8


def test_paired_differences_hand_computed():
    rows = []
    for seed, (v1, v3) in enumerate(zip([10.0, 12.0, 14.0], [9.0, 10.0, 12.0])):
        rows.append({"cell_id": "A", "seed": seed, "policy_key": "p1", "cost_total": v1})
        rows.append({"cell_id": "A", "seed": seed, "policy_key": "p3", "cost_total": v3})
    summary = paired_differences(pd.DataFrame(rows), "cost_total", baseline="p1")

    assert len(summary) == 1
    row = summary.iloc[0]
    # diffs = [-1, -2, -2]: mean -5/3, sd 1/sqrt(3), half-width t(2)=4.303 * sd/sqrt(3)
    assert row["n"] == 3
    assert row["mean_diff"] == pytest.approx(-5 / 3)
    half = 4.303 * (1 / math.sqrt(3)) / math.sqrt(3)
    assert row["ci_low"] == pytest.approx(-5 / 3 - half, abs=1e-9)
    assert row["ci_high"] == pytest.approx(-5 / 3 + half, abs=1e-9)
    assert row["mean_baseline"] == pytest.approx(12.0)
    assert row["pct_change"] == pytest.approx(-5 / 36)
    assert bool(row["significant"]) is True  # CI (-3.10, -0.23) excludes 0


def test_paired_differences_requires_baseline():
    df = pd.DataFrame(
        [{"cell_id": "A", "seed": 0, "policy_key": "p0", "cost_total": 1.0}]
    )
    with pytest.raises(ValueError, match="baseline"):
        paired_differences(df, "cost_total", baseline="p1")
