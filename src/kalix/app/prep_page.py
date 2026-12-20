"""Preparation subtab: how each temperature day was obtained, gaps, and the donor model."""

from __future__ import annotations

import numpy as np
import pandas as pd
from dash import Dash, Input, Output, State, ctx, dcc, html, no_update

from kalix.analysis.preparation import COEFFICIENT_NAMES, OffsetFit, offset_curve
from kalix.app.data_jobs import DataJobs, JobProgress, action_panel
from kalix.app.data_page import html_table
from kalix.app.figures import (
    SeriesView,
    coverage_figure,
    empty_figure,
    gap_figure,
    offset_figure,
    preparation_figure,
)
from kalix.context import AppContext
from kalix.core.config import PreparationConfig
from kalix.services import (
    coverage_tables,
    gap_at_day,
    gap_detail_frame,
    preparation_gaps,
    preparation_source,
    prepare_all,
    windowed_coverage,
)

PREPARATION_STEPS = {
    "validate": "Validate date range",
    "temperatures": "Prepare station temperatures",
    "bands": "Prepare elevation-band temperatures",
}


def _date(value) -> str:
    return "" if value is None or pd.isna(value) else pd.Timestamp(value).strftime("%Y-%m-%d")


def _number(value, decimals: int) -> str:
    return "" if value is None or pd.isna(value) else f"{float(value):.{decimals}f}"


def _int(value) -> int:
    return 0 if value is None or pd.isna(value) else int(value)


def settings_text(config: PreparationConfig) -> str:
    return (
        f"Donor model from {config.min_overlap_days} common days · "
        f"interpolation up to {config.max_interp_days} days when both stations are missing"
    )


def summary_rows(context: AppContext) -> list[dict]:
    """One row per prepared series; series without a preparation yet show dashes."""
    config = context.catalog.preparation
    stored = {
        row["series_id"]: row for row in context.store.preparation_summary().to_dict("records")
    }
    rows = []
    for target_alias, donor_alias in config.donors:
        target = context.catalog.by_alias(target_alias)
        row = stored.get(target.series_id, {})
        rows.append(
            {
                "Series": target.display_label,
                "Donor": context.catalog.by_alias(donor_alias).display_label,
                "Observed": _int(row.get("observed_days")) if row else "–",
                "Interpolated": _int(row.get("interpolated_days")) if row else "–",
                "Modeled": _int(row.get("regression_days")) if row else "–",
                "Missing": _int(row.get("missing_days")) if row else "–",
                "Holdout pairs": _int(row.get("holdout_pairs")) if row else "–",
                "Holdout-Bias (°C)": _number(row.get("holdout_bias"), 2) if row else "–",
                "Holdout-RMSE (°C)": _number(row.get("holdout_rmse"), 2) if row else "–",
                "Prepared (UTC)": (
                    pd.Timestamp(row["prepared_at"]).strftime("%Y-%m-%d %H:%M") if row else "–"
                ),
            }
        )
    return rows


def gap_rows(context: AppContext, alias: str) -> list[dict]:
    gaps = preparation_gaps(context, alias)
    return [
        {
            "From": _date(row["start"]),
            "To": _date(row["end"]),
            "Days": int(row["days"]),
            "Donor model": int(row["regression"]),
            "Interpolation": int(row["interpolated"]),
            "Missing": int(row["unfilled"]),
            "Outcome": row["outcome"],
        }
        for row in gaps.to_dict("records")
    ]


def stored_fit(context: AppContext, alias: str) -> dict | None:
    """The stored offset model of a prepared series as a record, else None."""
    spec = context.catalog.by_alias(alias)
    models = context.store.preparation_models()
    models = models.loc[models["series_id"] == spec.series_id]
    return None if models.empty else models.iloc[0].to_dict()


def model_rows(context: AppContext, alias: str) -> list[dict]:
    record = stored_fit(context, alias)
    if record is None:
        return []
    donor = context.catalog.by_alias(context.catalog.preparation.donor_for(alias)).display_label
    status = "fitted" if record["fitted"] else f"not fitted: {record['reason'] or ''}"
    return [
        {
            "Donor": donor,
            "Common days": int(record["pairs"]),
            "Base offset (°C)": _number(record["intercept"], 2),
            "sin 1": _number(record["sin1"], 3),
            "cos 1": _number(record["cos1"], 3),
            "sin 2": _number(record["sin2"], 3),
            "cos 2": _number(record["cos2"], 3),
            "γ (per °C donor)": _number(record["gamma"], 3),
            "Residual SD (°C)": _number(record["residual_sd"], 2),
            "R²": _number(record["r2"], 3),
            "Status": status,
        }
    ]


def model_section(context: AppContext, alias: str) -> list:
    """Model table plus the learned offset curve over the day of the year."""
    rows = model_rows(context, alias)
    if not rows:
        return []
    children = [html_table(rows)]
    record = stored_fit(context, alias)
    if record["fitted"]:
        fit = OffsetFit(
            pairs=int(record["pairs"]),
            coefficients=tuple(float(record[name]) for name in COEFFICIENT_NAMES),
            residual_sd=record["residual_sd"],
            r2=record["r2"],
        )
        days = np.arange(1, 366)
        label = context.catalog.by_alias(alias).display_label
        children.append(
            dcc.Graph(
                figure=offset_figure(
                    days, offset_curve(fit, days), title=f"Height offset {label} − donor"
                )
            )
        )
    return children


def run_preparation(context: AppContext, start: str | None, end: str | None, job: JobProgress):
    job.step("validate")
    if not start or not end:
        raise ValueError("Choose the start and end of the period.")
    first, last = pd.Timestamp(start), pd.Timestamp(end)
    if pd.isna(first) or pd.isna(last) or first > last:
        raise ValueError("Choose a valid period with the start on or before the end.")
    bounds = common_raw_span(context)
    if bounds is None or not bounds[0] <= first <= last <= bounds[1]:
        raise ValueError("Choose dates inside the common raw-data range.")
    job.result("complete", f"{_date(first)} to {_date(last)}")
    prepare_period(context, first, last, job)


def prepare_period(
    context: AppContext, first: pd.Timestamp, last: pd.Timestamp, job: JobProgress
) -> bool:
    """Run preparation and report its temperature and elevation-band stages."""
    period = f"{_date(first)} to {_date(last)}"
    job.step("temperatures", period)

    def progress(key: str, detail: str) -> None:
        if key == "bands":
            job.result("complete", period)
        else:
            detail = f"{period} · {detail}"
        job.step(key, detail)

    reports = prepare_all(context, first, last, progress=progress)
    if not reports:
        job.result("skipped", "No station temperature preparation configured.")
        return False

    job.log(*(report.summary() for report in reports))
    band_report = reports[0]
    job.result(
        "warning" if band_report.band_warning else "complete", band_report.band_summary.strip()
    )
    return True


def common_raw_span(context: AppContext) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    return context.store.common_observation_span(
        [spec.series_id for spec in context.catalog.series]
    )


def _labels(context: AppContext) -> dict[str, str]:
    return {spec.alias: spec.display_label for spec in context.catalog.series}


def raw_coverage(context: AppContext):
    """Heatmap of the current (unprepared) data, as on the Data tab."""
    _, yearly = coverage_tables(context)
    return coverage_figure(yearly, _labels(context))


def prepared_coverage(context: AppContext):
    """Heatmap of the data kept for preparation, temperatures filled."""
    _, yearly = windowed_coverage(context)
    if yearly.empty:
        return empty_figure("Not prepared yet – choose a period and press “Prepare”.")
    return coverage_figure(yearly, _labels(context))


MAX_GAP_WINDOWS = 6


def show_gap_detail(context: AppContext, click_data: dict | None, *, prepared: bool):
    """Popup content for a clicked heatmap cell: (visible, title, children).

    Only cells below 100 % open the popup; one chart per gap window of that year shows
    both temperature stations (plus the clicked series if it is not a temperature).
    """
    points = (click_data or {}).get("points") or []
    if not points:
        return False, "", []
    point = points[0]
    labels = {label: alias for alias, label in _labels(context).items()}
    alias = labels.get(point.get("y"))
    z = point.get("z")
    if alias is None or z is None or pd.isna(z) or z >= 100:
        return False, "", []
    year = int(point["x"])
    frame, windows, aliases = gap_detail_frame(context, alias, year, prepared=prepared)
    label = context.catalog.by_alias(alias).display_label
    mode = "prepared" if prepared else "raw data"
    title = f"{label} · {year} ({mode}): {z:.1f} % of days"
    if not windows:
        return True, title, [html.Div("No gaps in the data range.", className="hint")]
    views = [
        SeriesView(spec.alias, spec.display_label, spec.info.unit)
        for spec in (context.catalog.by_alias(name) for name in aliases)
    ]
    children = [
        dcc.Graph(
            figure=gap_figure(
                frame, window, views, alias, title=f"{window[0]:%Y-%m-%d} – {window[1]:%Y-%m-%d}"
            )
        )
        for window in windows[:MAX_GAP_WINDOWS]
    ]
    if len(windows) > MAX_GAP_WINDOWS:
        extra = len(windows) - MAX_GAP_WINDOWS
        children.append(html.Div(f"… and {extra} more gap ranges.", className="hint"))
    return True, title, children


def heatmap_day(click_data: dict | None) -> pd.Timestamp | None:
    """Calendar day of a clicked "Daily history" cell (x = day on a leap-year axis, y = year)."""
    points = (click_data or {}).get("points") or []
    if not points:
        return None
    try:
        year, doy = int(points[0]["y"]), int(points[0]["x"])
        leap_day = pd.Timestamp(2000, 1, 1) + pd.Timedelta(days=doy - 1)
        return pd.Timestamp(year, leap_day.month, leap_day.day)
    except (KeyError, TypeError, ValueError):  # missing fields, or 29 Feb in a non-leap year
        return None


def show_day_gap_detail(context: AppContext, click_data: dict | None, alias: str | None):
    """Popup content for a clicked day cell: (visible, title, children).

    Opens for any day that was not observed; the chart shows the whole raw gap around it
    with the filled days marked.
    """
    day = heatmap_day(click_data)
    found = None if day is None or alias is None else gap_at_day(context, alias, day)
    if found is None:
        return False, "", []
    frame, window, aliases, gap, outcome = found
    views = [
        SeriesView(spec.alias, spec.display_label, spec.info.unit)
        for spec in (context.catalog.by_alias(name) for name in aliases)
    ]
    label = context.catalog.by_alias(alias).display_label
    title = f"{label} · gap {gap.describe()} ({outcome})"
    figure = gap_figure(
        frame,
        window,
        views,
        alias,
        title=f"{window[0]:%Y-%m-%d} – {window[1]:%Y-%m-%d}",
        shade=[gap],
    )
    return True, title, [dcc.Graph(figure=figure)]


def date_picker_values(context: AppContext):
    bounds = common_raw_span(context)
    if bounds is None:
        return (
            None,
            None,
            None,
            None,
            True,
            ("The raw series have no common date range. Sync station data and check Quality."),
        )
    saved = context.store.read_window()
    start, end = saved if saved and bounds[0] <= saved[0] <= saved[1] <= bounds[1] else bounds
    first, last = map(_date, bounds)
    return first, last, _date(start), _date(end), False, f"Common raw-data range: {first} to {last}"


def update_prep(context: AppContext, alias: str | None):
    """Return (raw heatmap, prepared heatmap, summary, series heatmap, gaps, fits)."""
    raw, prepared = raw_coverage(context), prepared_coverage(context)
    if context.catalog.preparation is None:
        return (
            raw,
            prepared,
            html.Div("No preparation configured.", className="hint"),
            empty_figure(""),
            "",
            "",
        )
    summary = html_table(summary_rows(context))
    if alias is None:
        return raw, prepared, summary, empty_figure("No series selected."), "", ""
    source = preparation_source(context, alias)
    figure = preparation_figure(source)
    gaps = html_table(gap_rows(context, alias)) if not source.empty else ""
    is_target = alias in context.catalog.preparation.aliases
    fits = model_section(context, alias) if is_target and not source.empty else ""
    return raw, prepared, summary, figure, gaps, fits


def layout(context: AppContext) -> html.Div:
    config = context.catalog.preparation
    if config is None:
        return html.Div("No [preparation] configuration in config/catalog.toml.")
    options = [
        {"label": context.catalog.by_alias(alias).display_label, "value": alias}
        for alias in (spec.alias for spec in context.catalog.series)
    ]
    first, last, start, end, disabled, range_text = date_picker_values(context)
    return html.Div(
        children=[
            action_panel(
                "preparation",
                "Prepare raw data",
                [
                    dcc.DatePickerRange(
                        id="prep-range",
                        start_date=start,
                        end_date=end,
                        min_date_allowed=first,
                        max_date_allowed=last,
                        disabled=disabled,
                        display_format="YYYY-MM-DD",
                        start_date_placeholder_text="From",
                        end_date_placeholder_text="To",
                    ),
                    html.Button("Prepare", id="prep-run", className="primary", disabled=disabled),
                ],
                [
                    html.P(range_text, id="prep-range-status", className="hint"),
                    html.P(settings_text(config), className="hint"),
                ],
            ),
            html.H3("Current data"),
            dcc.Graph(id="prep-raw-coverage"),
            html.H3("Prepared data"),
            dcc.Graph(id="prep-coverage"),
            html.H3("Overview"),
            html.Div(id="prep-summary"),
            html.H3("Daily history"),
            dcc.Dropdown(
                id="prep-series",
                options=options,
                value=config.aliases[0],
                clearable=False,
            ),
            dcc.Graph(id="prep-heatmap"),
            html.H3("Gaps in the raw data"),
            html.Div(id="prep-gaps"),
            html.H3("Height-offset model"),
            html.Div(id="prep-fits"),
            html.Div(
                id="prep-modal",
                className="modal hidden",
                children=html.Div(
                    className="modal-box",
                    children=[
                        html.Div(
                            className="row",
                            children=[
                                html.H3(id="prep-modal-title", className="grow"),
                                html.Button("Close", id="prep-modal-close"),
                            ],
                        ),
                        html.Div(id="prep-modal-body"),
                    ],
                ),
            ),
        ],
    )


def register(app: Dash, context: AppContext, jobs: DataJobs) -> None:
    if context.catalog.preparation is None:
        return

    @app.callback(
        Input("prep-run", "n_clicks"),
        State("prep-range", "start_date"),
        State("prep-range", "end_date"),
        prevent_initial_call=True,
    )
    def _prepare(clicks, start, end):
        if clicks:
            jobs.start(
                "preparation",
                "Prepare raw data",
                PREPARATION_STEPS,
                lambda job: run_preparation(context, start, end, job),
            )

    @app.callback(
        Output("prep-range", "min_date_allowed"),
        Output("prep-range", "max_date_allowed"),
        Output("prep-range", "start_date"),
        Output("prep-range", "end_date"),
        Output("prep-range", "disabled"),
        Output("prep-run", "disabled"),
        Output("prep-range-status", "children"),
        Input("data-refresh", "data"),
    )
    def _date_range(_revision):
        first, last, start, end, disabled, text = date_picker_values(context)
        return first, last, start, end, disabled, disabled, text

    @app.callback(
        Output("prep-raw-coverage", "figure"),
        Output("prep-coverage", "figure"),
        Output("prep-summary", "children"),
        Output("prep-heatmap", "figure"),
        Output("prep-gaps", "children"),
        Output("prep-fits", "children"),
        Input("prep-series", "value"),
        Input("data-refresh", "data"),
    )
    def _update(alias, _revision):
        return update_prep(context, alias)

    @app.callback(
        Output("prep-modal", "className"),
        Output("prep-modal-title", "children"),
        Output("prep-modal-body", "children"),
        Output("prep-raw-coverage", "clickData"),
        Output("prep-coverage", "clickData"),
        Output("prep-heatmap", "clickData"),
        Input("prep-raw-coverage", "clickData"),
        Input("prep-coverage", "clickData"),
        Input("prep-heatmap", "clickData"),
        Input("prep-modal-close", "n_clicks"),
        State("prep-series", "value"),
        prevent_initial_call=True,
    )
    def _gap_popup(raw_click, prepared_click, day_click, _close, alias):
        trigger = ctx.triggered_id
        if trigger == "prep-modal-close":
            return "modal hidden", no_update, no_update, None, None, None
        click = {
            "prep-raw-coverage": raw_click,
            "prep-coverage": prepared_click,
            "prep-heatmap": day_click,
        }.get(trigger)
        if not click:  # clickData was just reset
            return (no_update,) * 6
        if trigger == "prep-heatmap":
            visible, title, children = show_day_gap_detail(context, click, alias)
        else:
            visible, title, children = show_gap_detail(
                context, click, prepared=trigger == "prep-coverage"
            )
        if not visible:
            return no_update, no_update, no_update, None, None, None
        return "modal", title, children, None, None, None
