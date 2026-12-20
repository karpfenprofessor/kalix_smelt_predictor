from datetime import UTC, datetime

import pandas as pd
import pytest
from conftest import daily_rows, hydro_csv, metobs_csv

from kalix.analysis.snow import SnowParameters
from kalix.app import create_app
from kalix.app.data_jobs import DataJobs
from kalix.app.refresh import REFRESH_STEPS, run_refresh
from kalix.core.models import CatchmentElevation
from kalix.services import recalculate_snowpack

from .data import END, START

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("forecast_fails", [False, True])
def test_header_refresh_prepares_overlap_and_runs_snowpack(
    context, served, monkeypatch, forecast_fails
):
    start, end = "2024-05-04", "2025-08-29"
    precipitation = metobs_csv(
        "179960",
        "Nikkaluokta A",
        "Nederbördsmängd",
        daily_rows(start, [1.5] * len(pd.date_range(start, END))),
        window_end_hour=6,
    )
    served["5/station/179960/period/corrected-archive/data.csv"] = precipitation
    served["5/station/179960/period/latest-months/data.csv"] = precipitation
    served["1/station/1456/period/corrected-archive/data.csv"] = hydro_csv(
        "1456", daily_rows(START, [20.0] * len(pd.date_range(START, end)))
    )
    for url, content in served.responses.items():
        if "/station/179960/" in url and isinstance(content, bytes):
            served.responses[url] = content.replace(b";1143.653;", b";500;")
    context.store.save_catchment_elevation(
        CatchmentElevation(
            provider="smhi",
            station_id="1456",
            band_edges_m=(500, 1000, 1500),
            area_fractions=(0.5, 0.5),
            min_m=500,
            mean_m=1000,
            median_m=1000,
            max_m=1490,
            area_km2=100,
            cell_count=100,
            void_cells=0,
            source="test",
            sha256="dem",
            catchment_sha256="boundary",
            fetched_at=datetime.now(UTC),
        )
    )
    context.store.write_window("2024-06-01", "2024-06-30")

    if forecast_fails:

        def fail_forecast(*args, **kwargs):
            raise RuntimeError("Forecast source unavailable.")

        monkeypatch.setattr(context.sync, "sync_forecasts", fail_forecast)

    runs = []
    start_job = DataJobs.start

    def capture(jobs, *args):
        worker = start_job(jobs, *args)
        runs.append((jobs, worker))
        return worker

    monkeypatch.setattr(DataJobs, "start", capture)
    app = create_app(context)
    header = app.layout().children[0]
    refresh_panel = header.children[1]
    button, tracker = refresh_panel.children
    assert button.id == "refresh-run" and button.disabled is False
    assert tracker.id == "refresh-tracker"
    assert [step.children[1].children[0] for step in tracker.children] == list(
        REFRESH_STEPS.values()
    )
    assert all(step.className == "step-pending" for step in tracker.children)

    output = next(
        key
        for key, callback in app.callback_map.items()
        if callback["inputs"] == [{"id": "refresh-run", "property": "n_clicks"}]
    )
    response = app.server.test_client().post(
        "/_dash-update-component",
        json={
            "output": output,
            "outputs": [],
            "inputs": [{"id": "refresh-run", "property": "n_clicks", "value": 1}],
            "state": [],
            "changedPropIds": ["refresh-run.n_clicks"],
        },
    )
    assert response.status_code == 204
    [(jobs, worker)] = runs
    worker.join(10)
    assert not worker.is_alive()
    state, revision = jobs.snapshot()
    assert state["active"] is None and revision == 1
    steps = state["runs"]["refresh"]["steps"]
    assert [step["status"] for step in steps] == [
        "warning",  # No station metadata fixture for Nikkaluokta.
        "failed" if forecast_fails else "complete",
        "complete",
        "complete",
        "complete",
    ]
    assert steps[2]["detail"] == f"{start} to {end}"
    _, tracker = app.layout().children[0].children[1].children
    assert [step.children[0].children for step in tracker.children] == [
        "!",
        "×" if forecast_fails else "✓",
        "✓",
        "✓",
        "✓",
    ]
    assert steps[2]["detail"] not in str(tracker)
    assert tracker.children[2].children[1].children[1].children == ": Done"
    assert context.store.read_window() == (pd.Timestamp(start), pd.Timestamp(end))
    snowpack = context.store.snowpack_run()
    assert (snowpack["start"], snowpack["end"]) == (start, end)
    assert snowpack["parameters"]["degree_day_factor"] == SnowParameters().degree_day_factor

    if not forecast_fails:
        recalculate_snowpack(context, SnowParameters(degree_day_factor=4))
        worker = jobs.start(
            "refresh", "Refresh", REFRESH_STEPS, lambda job: run_refresh(context, job)
        )
        worker.join(10)
        assert not worker.is_alive()
        state, _ = jobs.snapshot()
        assert state["runs"]["refresh"]["steps"][-1]["status"] == "complete"
        assert context.store.snowpack_run()["parameters"]["degree_day_factor"] == 4


def test_refresh_without_overlap_keeps_previous_preparation_window(context, served):
    served["1/station/1456/period/corrected-archive/data.csv"] = hydro_csv(
        "1456", daily_rows("2026-01-01", [20.0])
    )
    context.store.write_window(START, END)
    jobs = DataJobs()
    worker = jobs.start("refresh", "Refresh", REFRESH_STEPS, lambda job: run_refresh(context, job))
    worker.join(10)

    state, _ = jobs.snapshot()
    steps = state["runs"]["refresh"]["steps"]
    assert [step["status"] for step in steps[2:]] == ["failed", "skipped", "skipped"]
    assert "No period overlaps" in steps[2]["detail"]
    assert context.store.read_window() == (pd.Timestamp(START), pd.Timestamp(END))
