"""Latest SMHI weather forecasts, one chart per configured station."""

import pandas as pd
from dash import ALL, Dash, Input, Output, ctx, dcc, html
from dash.exceptions import PreventUpdate

from kalix.app.figures import forecast_figure
from kalix.app.viewer import full_range, winter_presets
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


def update_models(context: AppContext):
    """Always show every configured station's complete available future forecast."""
    return [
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


def layout(context: AppContext):
    today = pd.Timestamp.today().normalize()
    window = full_range(context)
    return html.Div(
        className="page",
        children=[
            html.Div(
                className="controls",
                children=[
                    html.Label("Time series"),
                    dcc.Checklist(
                        id="models-series",
                        options=[
                            {"label": spec.display_label, "value": spec.series_id}
                            for spec in context.catalog.series
                        ],
                        value=[spec.series_id for spec in context.catalog.series],
                        labelStyle={"display": "block"},
                    ),
                    html.Label("Period"),
                    dcc.DatePickerRange(
                        id="models-period",
                        start_date=window[0]
                        if window
                        else (today - pd.DateOffset(years=3)).date().isoformat(),
                        end_date=window[1] if window else today.date().isoformat(),
                        display_format="YYYY-MM-DD",
                    ),
                    html.Div(
                        "Filters are reserved for future model charts. "
                        "Weather forecasts always show the full available future period "
                        "for both stations, independently of these controls. Times are UTC.",
                        className="hint",
                    ),
                    html.Button("Full prepared period", id="models-full-range", n_clicks=0),
                    html.Div(
                        className="row",
                        children=[
                            html.Button(
                                preset.label,
                                id={"type": "models-winter", "index": index},
                                n_clicks=0,
                            )
                            for index, preset in enumerate(winter_presets(today.date()))
                        ],
                    ),
                ],
            ),
            html.Div(
                className="output",
                children=html.Div(id="models-charts", children=update_models(context)),
            ),
        ],
    )


def register(app: Dash, context: AppContext) -> None:
    @app.callback(
        Output("models-period", "start_date"),
        Output("models-period", "end_date"),
        Input({"type": "models-winter", "index": ALL}, "n_clicks"),
        Input("models-full-range", "n_clicks"),
        prevent_initial_call=True,
    )
    def _period(_winters, _full):
        if ctx.triggered_id == "models-full-range":
            window = full_range(context)
            if window is None:
                raise PreventUpdate
            return window
        if not isinstance(ctx.triggered_id, dict):
            raise PreventUpdate
        preset = winter_presets()[ctx.triggered_id["index"]]
        return preset.start, preset.end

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
