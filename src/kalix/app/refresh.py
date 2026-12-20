"""Application-wide refresh and its header progress tracker."""

from dash import Dash, Input, Output, html

from kalix.analysis.snow import SnowParameters
from kalix.app.data_jobs import DataJobs, JobProgress, render_step
from kalix.app.data_page import run_forecast_sync, run_station_sync
from kalix.app.prep_page import common_raw_span, prepare_period
from kalix.context import AppContext
from kalix.services import recalculate_snowpack

REFRESH_STEPS = {
    "stations": "Stations",
    "forecasts": "Forecasts",
    "temperatures": "Preparation",
    "bands": "Elevation bands",
    "snowpack": "Snowpack",
}


def run_refresh(context: AppContext, job: JobProgress) -> None:
    run_station_sync(context, False, job)
    try:
        run_forecast_sync(context, job)
    except Exception as error:
        job.result("failed", str(error) or type(error).__name__)

    job.step("temperatures", "Finding the period shared by all observation series.")
    window = common_raw_span(context)
    if window is None:
        raise ValueError("No period overlaps all configured observation series.")
    if not prepare_period(context, *window, job):
        return

    job.step("snowpack")
    if context.catalog.snow is None:
        job.result("skipped", "No snowpack model configured.")
        return
    saved = context.store.snowpack_run()
    parameters = SnowParameters(**saved["parameters"]) if saved else SnowParameters()
    try:
        run = recalculate_snowpack(context, parameters)
    except ValueError as error:
        job.result("failed", f"{error} Any previous snowpack run was kept.")
        return
    job.result("complete", f"{run['days']} days × {run['bands']} bands saved.")


def render_progress(state: dict) -> tuple[bool, list]:
    run = state.get("runs", {}).get("refresh")
    if run is None:
        steps = [render_step(label, "pending", compact=True) for label in REFRESH_STEPS.values()]
    else:
        steps = [render_step(step["label"], step["status"], compact=True) for step in run["steps"]]
    return bool(state.get("active")), steps


def layout(state: dict) -> html.Section:
    disabled, steps = render_progress(state)
    return html.Section(
        [
            html.Button(
                "Run refresh", id="refresh-run", className="primary", n_clicks=0, disabled=disabled
            ),
            html.Ol(
                steps,
                id="refresh-tracker",
                className="step-tracker",
                role="list",
                **{"aria-live": "polite"},
            ),
        ],
        className="header-refresh",
        **{"aria-label": "Data and snowpack refresh"},
    )


def register(app: Dash, context: AppContext, jobs: DataJobs) -> None:
    @app.callback(Input("refresh-run", "n_clicks"), prevent_initial_call=True)
    def _start(clicks):
        if clicks:
            jobs.start("refresh", "Refresh", REFRESH_STEPS, lambda job: run_refresh(context, job))

    @app.callback(
        Output("refresh-run", "disabled"),
        Output("refresh-tracker", "children"),
        Input("data-job-state", "data"),
    )
    def _progress(state):
        return render_progress(state or {})
