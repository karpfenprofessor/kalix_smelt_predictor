"""Prepared catchment elevation-band temperatures."""

import pandas as pd
from dash import Dash, Input, Output, dcc, html

from kalix.app.figures import band_temperature_figure
from kalix.app.viewer import full_range, winter_presets
from kalix.context import AppContext
from kalix.services import band_temperature_frame


def update_band_temperatures(context: AppContext, start=None, end=None):
    """Build the historical band chart without recalculating any temperatures."""
    return band_temperature_figure(band_temperature_frame(context, start, end))


def layout(context: AppContext):
    today = pd.Timestamp.today().normalize()
    window = full_range(context)
    return html.Div(
        className="page",
        children=[
            html.Div(
                className="controls",
                children=[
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
                        "Dates are shared with Source Data and apply to catchment temperatures.",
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
                children=[
                    html.P(
                        "The daily candle spans estimated band means, not night/day extremes. "
                        "Its tick is the area-weighted catchment mean. Estimates outside the "
                        "station elevations are less certain; gaps are not filled.",
                        className="hint",
                    ),
                    dcc.Loading(dcc.Graph(id="models-band-temperature")),
                ],
            ),
        ],
    )


def register(app: Dash, context: AppContext) -> None:
    @app.callback(
        Output("models-band-temperature", "figure"),
        Input("models-period", "start_date"),
        Input("models-period", "end_date"),
        Input("viewer-subtabs", "value"),
        Input("data-refresh", "data"),
    )
    def _bands(start, end, _tab, _refresh):
        return update_band_temperatures(context, start, end)
