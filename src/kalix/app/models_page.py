"""Prepared catchment elevation-band temperatures and saved snow water equivalent."""

import pandas as pd
from dash import Dash, Input, Output, dcc, html

from kalix.app.figures import band_temperature_figure, catchment_swe_figure, empty_figure
from kalix.app.viewer import full_range, winter_presets
from kalix.context import AppContext
from kalix.services import band_temperature_frame, snowpack_frame


def update_band_temperatures(context: AppContext, start=None, end=None):
    """Build the historical band chart without recalculating any temperatures."""
    return band_temperature_figure(band_temperature_frame(context, start, end))


def update_swe(context: AppContext, start=None, end=None):
    """Browse the latest saved snowpack run without recalculating it."""
    run = context.store.snowpack_run()
    if run is None:
        return empty_figure("Calculate snowpack in the Catchment Snowpack tab first.")
    first = pd.Timestamp(start or run["start"])
    last = pd.Timestamp(end or run["end"])
    frame, discharge_label = snowpack_frame(context, first, last)
    return catchment_swe_figure(frame, discharge_label=discharge_label)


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
                        "Dates are shared with Source Data and apply to catchment temperatures "
                        "and saved SWE.",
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
                    html.P(
                        "SWE is the modeled, area-weighted catchment snow water equivalent. "
                        "Daily bars stack rain and snowmelt on the right axis (mm/day); "
                        "their total is liquid water input. "
                        "Observed station discharge uses an independent hidden scale; "
                        "hover for m³/s. Compare timing, not heights, with rain/melt. "
                        "This chart uses the latest saved snowpack run; dates outside that "
                        "run have no modeled values. Recalculate in Catchment Snowpack "
                        "to update it.",
                        className="hint",
                    ),
                    dcc.Loading(dcc.Graph(id="models-swe")),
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

    @app.callback(
        Output("models-swe", "figure"),
        Input("models-period", "start_date"),
        Input("models-period", "end_date"),
        Input("viewer-subtabs", "value"),
        Input("snow-run-status", "children"),
        Input("data-refresh", "data"),
    )
    def _swe(start, end, _tab, _run, _refresh):
        return update_swe(context, start, end)
