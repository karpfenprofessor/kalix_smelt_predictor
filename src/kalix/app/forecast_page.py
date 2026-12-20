"""Station forecasts for the complete available future period."""

from dash import Dash, Input, Output, ctx, dcc, html, no_update

from kalix.app.data_jobs import DataJobs
from kalix.app.figures import forecast_figure
from kalix.context import AppContext
from kalix.services import forecast_frame


def _charts(context: AppContext):
    return [
        dcc.Graph(
            id={"type": "forecast-graph", "station": location.station_id},
            figure=forecast_figure(forecast_frame(context, location.station_id), location.name),
            config={"displaylogo": False},
        )
        for location in context.catalog.forecasts
    ]


def layout(context: AppContext):
    if not context.catalog.forecasts:
        return html.Div(
            html.Div(html.P("No forecast locations configured."), className="output"),
            className="page single",
        )

    return html.Div(
        html.Div(
            [
                html.Div(
                    html.Button("Reload forecasts", id="forecast-reload", n_clicks=0),
                    className="forecast-toolbar",
                ),
                html.Div(id="forecast-status", className="forecast-status", role="status"),
                dcc.Loading(
                    html.Div(_charts(context), id="forecast-charts", className="forecast-grid")
                ),
            ],
            className="output",
        ),
        className="page single",
    )


def register(app: Dash, context: AppContext, jobs: DataJobs) -> None:
    if not context.catalog.forecasts:
        return

    @app.callback(
        Output("forecast-charts", "children"),
        Output("forecast-status", "children"),
        Input("forecast-reload", "n_clicks"),
        Input("viewer-subtabs", "value"),
        Input("data-refresh", "data"),
    )
    def _update(clicks, _tab, _counter):
        messages = no_update
        if ctx.triggered_id == "forecast-reload" and clicks:
            with jobs.reserve("forecast", "Reload forecasts") as reserved:
                if not reserved:
                    return no_update, html.Div("Another job is running.", className="hint")
                reports = context.sync.sync_forecasts(context.catalog.forecasts)
            messages = [
                html.Div(report.summary(), className="hint" if report.ok else "hint error")
                for report in reports
            ]
        return _charts(context), messages

    @app.callback(Output("forecast-reload", "disabled"), Input("data-job-state", "data"))
    def _disabled(state):
        return bool(state and state.get("active"))
