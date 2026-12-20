"""Chart viewer: pick series and period."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import pandas as pd
from dash import ALL, Dash, Input, Output, ctx, dcc, html
from dash.exceptions import PreventUpdate

from kalix.app.figures import SeriesView, empty_figure, timeseries_figure
from kalix.context import AppContext
from kalix.services import prepared_view_frame

WINTERS = 5


@dataclass(frozen=True)
class WinterPreset:
    label: str
    start: str  # ISO date: 1 August
    end: str  # ISO date: 31 July of the following year


def winter_presets(today: date | None = None, count: int = WINTERS) -> list[WinterPreset]:
    """The current winter, then the ``count`` before it.

    A winter runs 1 Aug – 31 Jul. From August on, the winter starting that August is
    the current one; before August it is the winter that started last August.
    Newest first; the current winter is labeled "(current)" while it is running.
    """
    today = today or date.today()
    current = today.year if (today.month, today.day) >= (8, 1) else today.year - 1
    presets = []
    for start_year in range(current, current - count - 1, -1):
        end_year = start_year + 1
        start, end = date(start_year, 8, 1), date(end_year, 7, 31)
        running = start <= today <= end and start_year == current
        presets.append(
            WinterPreset(
                label=f"Winter {start_year}/{str(end_year)[-2:]}"
                + (" (current)" if running else ""),
                start=start.isoformat(),
                end=end.isoformat(),
            )
        )
    return presets


def full_range(context: AppContext) -> tuple[str, str] | None:
    """The prepared window as ISO dates, or None if nothing has been prepared."""
    window = context.store.read_window()
    if window is None:
        return None
    return f"{window[0]:%Y-%m-%d}", f"{window[1]:%Y-%m-%d}"


def window_hint(context: AppContext) -> str:
    window = context.store.read_window()
    if window is None:
        return "Not prepared yet."
    return f"Only prepared data is shown (period: {window[0]:%Y-%m-%d} – {window[1]:%Y-%m-%d})."


def layout(context: AppContext) -> html.Div:
    specs = context.catalog.series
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
                        id="viewer-series",
                        options=[{"label": s.display_label, "value": s.series_id} for s in specs],
                        value=[s.series_id for s in specs],
                        labelStyle={"display": "block"},
                    ),
                    html.Label("Period"),
                    dcc.DatePickerRange(
                        id="viewer-period",
                        start_date=window[0]
                        if window
                        else (today - pd.DateOffset(years=3)).date().isoformat(),
                        end_date=window[1] if window else today.date().isoformat(),
                        display_format="YYYY-MM-DD",
                    ),
                    html.Div(window_hint(context), id="viewer-hint", className="hint"),
                    html.Button("Full prepared period", id="viewer-full-range", n_clicks=0),
                    html.Div(
                        className="row",
                        children=[
                            html.Button(
                                preset.label,
                                id={"type": "viewer-winter", "index": index},
                                n_clicks=0,
                            )
                            for index, preset in enumerate(winter_presets(today.date()))
                        ],
                    ),
                ],
            ),
            html.Div(
                className="output",
                children=dcc.Loading(dcc.Graph(id="viewer-graph", figure=empty_figure("Loading…"))),
            ),
        ],
    )


def update_viewer(
    context: AppContext,
    series_ids: list[str] | None,
    start: str | None,
    end: str | None,
):
    if not series_ids:
        return empty_figure("Please select at least one time series.")
    specs = [context.catalog.by_id(series_id) for series_id in series_ids]
    if context.store.read_window() is None:
        return empty_figure(
            "Not prepared yet – choose a period under Data → Preparation and click Prepare."
        )
    frame = prepared_view_frame(context, specs, start, end)
    if frame.empty or frame[[spec.alias for spec in specs]].isna().all().all():
        return empty_figure("No data in the period – sync under Data → Stations if needed.")
    views = [SeriesView(spec.alias, spec.display_label, spec.info.unit) for spec in specs]
    return timeseries_figure(frame, views)


def register(app: Dash, context: AppContext) -> None:
    @app.callback(
        Output("viewer-period", "start_date"),
        Output("viewer-period", "end_date"),
        Output("models-period", "start_date"),
        Output("models-period", "end_date"),
        Input({"type": "viewer-winter", "index": ALL}, "n_clicks"),
        Input("viewer-full-range", "n_clicks"),
        Input({"type": "models-winter", "index": ALL}, "n_clicks"),
        Input("models-full-range", "n_clicks"),
        Input("viewer-period", "start_date"),
        Input("viewer-period", "end_date"),
        Input("models-period", "start_date"),
        Input("models-period", "end_date"),
        prevent_initial_call=True,
    )
    def _winter(_clicks, _full, _model_clicks, _model_full, start, end, model_start, model_end):
        trigger = ctx.triggered_id
        if trigger in ("viewer-full-range", "models-full-range"):
            window = full_range(context)
            if window is None:
                raise PreventUpdate
            return *window, *window
        if trigger in ("viewer-period", "models-period"):
            window = (start, end) if trigger == "viewer-period" else (model_start, model_end)
            return *window, *window
        if not isinstance(trigger, dict):
            raise PreventUpdate
        preset = winter_presets()[trigger["index"]]
        return preset.start, preset.end, preset.start, preset.end

    @app.callback(
        Output("viewer-graph", "figure"),
        Output("viewer-hint", "children"),
        Input("viewer-series", "value"),
        Input("viewer-period", "start_date"),
        Input("viewer-period", "end_date"),
        Input("data-refresh", "data"),
    )
    def _update(series_ids, start, end, _refresh):
        return update_viewer(context, series_ids, start, end), window_hint(context)
