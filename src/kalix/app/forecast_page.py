"""Station forecasts for the complete available future period."""

from dash import Dash, Input, Output, ctx, dcc, html

from kalix.app.figures import forecast_figure
from kalix.context import AppContext
from kalix.core.config import ForecastLocation
from kalix.services import forecast_frame


def reload_forecast(context: AppContext, station_id: str):
    """Refresh exactly one configured forecast, without observation sync/preparation."""
    location = next(
        (point for point in context.catalog.forecasts if point.station_id == station_id), None
    )
    if location is None:
        raise ValueError(f"Unknown forecast station {station_id!r}.")
    report = context.sync.sync_forecasts([location])[0]
    figure = forecast_figure(forecast_frame(context, station_id), location.name)
    return figure, report.summary(), "hint" if report.ok else "hint error"


def layout(context: AppContext):
    cards = [
        html.Div(
            className="forecast-card",
            children=[
                html.Div(
                    className="forecast-toolbar",
                    children=[
                        html.Span(
                            id={"type": "model-forecast-status", "station": location.station_id},
                            className="hint",
                            role="status",
                        ),
                        html.Button(
                            "Reload forecast",
                            id={"type": "model-forecast-reload", "station": location.station_id},
                            n_clicks=0,
                            title=f"Reload only the forecast for {location.name}",
                        ),
                    ],
                ),
                dcc.Loading(
                    dcc.Graph(
                        id={"type": "model-forecast", "station": location.station_id},
                        figure=forecast_figure(
                            forecast_frame(context, location.station_id), location.name
                        ),
                        config={"displaylogo": False},
                    )
                ),
            ],
        )
        for location in context.catalog.forecasts
    ] or [html.P("No forecast locations configured.")]
    return html.Div(html.Div(cards, className="output"), className="page single")


def register(app: Dash, context: AppContext) -> None:
    for location in context.catalog.forecasts:
        _register_forecast(app, context, location)


def _register_forecast(app: Dash, context: AppContext, location: ForecastLocation) -> None:
    """Concrete per-station outputs avoid redrawing the other forecast on reload."""
    graph_id = {"type": "model-forecast", "station": location.station_id}
    reload_id = {"type": "model-forecast-reload", "station": location.station_id}
    status_id = {"type": "model-forecast-status", "station": location.station_id}

    @app.callback(
        Output(graph_id, "figure"),
        Output(status_id, "children"),
        Output(status_id, "className"),
        Input(reload_id, "n_clicks"),
        Input("viewer-subtabs", "value"),
        Input("data-refresh", "data"),
        running=[(Output(reload_id, "disabled"), True, False)],
    )
    def _update(clicks, _tab, _counter):
        if ctx.triggered_id == reload_id and clicks:
            return reload_forecast(context, location.station_id)
        return (
            forecast_figure(forecast_frame(context, location.station_id), location.name),
            "",
            "hint",
        )
