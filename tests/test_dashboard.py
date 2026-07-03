"""The Streamlit demo must execute end-to-end without exceptions."""

from pathlib import Path

import pytest

st = pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"


def test_app_runs_without_exception():
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception, at.exception


def test_route_panel_reacts_to_demand_multiplier():
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    # Crank the walk-in forecast multiplier: P3 should still route legally
    # and the app must re-run cleanly.
    sliders = at.slider
    assert len(sliders) >= 4
    sliders[-1].set_value(5.0).run()
    assert not at.exception, at.exception
