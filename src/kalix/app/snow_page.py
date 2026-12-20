"""Configure and explicitly rebuild the persisted catchment snowpack."""

from __future__ import annotations

from math import isfinite

from dash import Dash, Input, Output, State, ctx, dcc, html, no_update

from kalix.analysis.snow import SnowParameters
from kalix.app.data_jobs import DataJobs
from kalix.app.figures import empty_figure, snow_figure, snowpack_figure
from kalix.context import AppContext
from kalix.services import (
    SnowRequest,
    recalculate_snowpack,
    run_snow_model,
    snowpack_input_summary,
    snowpack_winter_frame,
    snowpack_winters,
)


def parse_numbers(text: str | None) -> tuple[float, ...]:
    if not text or not text.strip():
        raise ValueError("At least one value is required.")
    try:
        return tuple(float(part) for part in text.replace(";", ",").split(",") if part.strip())
    except ValueError:
        raise ValueError(f"Invalid list of numbers: {text!r}.") from None


def parse_weight_sets(text: str | None) -> tuple[tuple[float, ...], ...]:
    """``"0.75/0.25; 0.5/0.5"`` → ((0.75, 0.25), (0.5, 0.5))."""
    if not text or not text.strip():
        raise ValueError("At least one weight set is required.")
    try:
        return tuple(
            tuple(float(value) for value in group.split("/"))
            for group in text.split(";")
            if group.strip()
        )
    except ValueError:
        raise ValueError(f"Invalid weight sets: {text!r}.") from None


def _number(id_: str, value: float, step: float = 0.1) -> dcc.Input:
    return dcc.Input(id=id_, type="number", value=value, step=step, debounce=True, className="num")


def layout(context: AppContext) -> html.Div:
    snow = context.catalog.snow
    if snow is None:
        return html.Div("No [snow] section in config/catalog.toml.", className="page")
    saved = context.store.snowpack_run()
    parameters = SnowParameters(**saved["parameters"]) if saved else SnowParameters()
    figure, winter_label, winter, previous_disabled, next_disabled = update_snowpack_chart(context)
    precipitation = context.catalog.by_alias(snow.precipitation).display_label
    return html.Div(
        className="page",
        children=[
            html.Div(
                className="controls",
                children=[
                    html.H3("Model settings"),
                    html.P("One degree-day model per elevation band.", className="hint"),
                    html.Label("Melt factor [mm/(°C·day)]", htmlFor="snow-factor"),
                    dcc.Slider(
                        id="snow-factor-slider",
                        min=0,
                        max=max(8, parameters.degree_day_factor),
                        step=0.1,
                        value=parameters.degree_day_factor,
                        marks={value: str(value) for value in (0, 2, 4, 6, 8)},
                    ),
                    _number("snow-factor", parameters.degree_day_factor),
                    html.Small(
                        "Water melted per degree above the melt threshold each day.",
                        className="hint",
                    ),
                    html.Label("Temperature thresholds [°C]"),
                    html.Div(
                        className="row",
                        children=[
                            html.Div(
                                [
                                    html.Label("All snow ≤", htmlFor="snow-t-snow"),
                                    html.Br(),
                                    _number("snow-t-snow", parameters.snow_temperature_c),
                                ]
                            ),
                            html.Div(
                                [
                                    html.Label("All rain ≥", htmlFor="snow-t-rain"),
                                    html.Br(),
                                    _number("snow-t-rain", parameters.rain_temperature_c),
                                ]
                            ),
                            html.Div(
                                [
                                    html.Label("Melt above", htmlFor="snow-t-melt"),
                                    html.Br(),
                                    _number("snow-t-melt", parameters.melt_temperature_c),
                                ]
                            ),
                        ],
                    ),
                    html.Small(
                        "Between these temperatures, precipitation is a snow/rain mix.",
                        className="hint",
                    ),
                    html.Button("Reset to defaults", id="snow-reset-defaults"),
                    html.Small(
                        "Restore recommended settings without recalculating "
                        "or changing saved results.",
                        className="hint",
                    ),
                    html.Hr(),
                    html.Button("Recalculate Snowpack", id="snow-recalculate", className="primary"),
                    html.Small(
                        "A successful calculation overwrites all saved snowpack results. "
                        "Editing settings alone does not change saved data.",
                        className="hint",
                    ),
                ],
            ),
            html.Div(
                className="output",
                children=[
                    html.H2("Catchment Snowpack"),
                    html.P("Configure, calculate, and save daily snow water equivalent (SWE)."),
                    dcc.Store(id="snow-winter", data=winter),
                    html.Div(
                        className="row",
                        children=[
                            html.Button(
                                "‹ Previous winter", id="snow-previous", disabled=previous_disabled
                            ),
                            html.Strong(
                                winter_label,
                                id="snow-winter-label",
                                className="grow",
                                style={"textAlign": "center"},
                            ),
                            html.Button("Next winter ›", id="snow-next", disabled=next_disabled),
                        ],
                    ),
                    dcc.Loading(dcc.Graph(id="snow-graph", figure=figure)),
                    html.Small(
                        "Saved results only. Blank dates are outside the saved calculation. "
                        "The green line is observed river discharge, "
                        "not modeled liquid water input. "
                        "Daily bars show snowfall beside stacked rain and snowmelt; "
                        "rain + melt is liquid water input, not routed river outflow.",
                        className="hint",
                    ),
                    html.H3("Inputs & calculation period"),
                    html.Div(id="snow-coverage", children=coverage_status(context)),
                    html.P(f"Precipitation for every band: {precipitation}", className="notice"),
                    html.P(
                        "Band temperatures: prepared data. Band weights: catchment area fractions.",
                        className="notice",
                    ),
                    html.P(
                        "Calculation uses the exact window set under Data → Preparation. "
                        "Winter labels run August 1 – July 31; partial winters are included.",
                        className="notice",
                    ),
                    html.H3("Saved calculation"),
                    dcc.Loading(html.Div(id="snow-run-status", children=saved_status(context))),
                    html.Div(id="snow-messages", role="status"),
                    html.H3("What is saved"),
                    html.P(
                        "Daily SWE, snowfall, rain, actual snowmelt, and liquid water input "
                        "(rain + melt), per band and area-weighted for the catchment, in mm."
                    ),
                    html.P(
                        "Liquid water input is not river discharge: soil storage, groundwater, "
                        "and travel time are not modeled.",
                        className="notice",
                    ),
                    html.P(
                        "Initial SWE is zero on the preparation start date; existing snow "
                        "at that date is unknown. Snow carries across winter boundaries. "
                        "Missing precipitation is assumed 0 mm for this model only. "
                        "Missing band temperatures block saving. "
                        "Failed calculations preserve previous results.",
                        className="notice",
                    ),
                    html.P(
                        "Provisional model — not independently calibrated. No liquid-water "
                        "retention, refreezing, sublimation, glaciers, or routing.",
                        className="hint",
                    ),
                ],
            ),
        ],
    )


def update_snow(
    context: AppContext,
    display_start,
    display_end,
    warmup,
    weights: list[float | None],
    factor,
    t_snow,
    t_rain,
    t_melt,
    scenario_factors: str,
    scenario_weights: str,
    source: str = "prepared",
):
    """Return (figure, messages, stored result) for the current inputs."""
    snow = context.catalog.snow
    try:
        request = SnowRequest(
            warmup_start=warmup,
            display_start=display_start,
            display_end=display_end,
            zone_weights={
                zone.name: float(weight or 0.0)
                for zone, weight in zip(snow.zones, weights, strict=True)
            },
            central_factor=float(factor),
            scenario_factors=parse_numbers(scenario_factors),
            scenario_weight_sets=parse_weight_sets(scenario_weights),
            snow_temperature_c=float(t_snow),
            rain_temperature_c=float(t_rain),
            melt_temperature_c=float(t_melt),
            use_prepared=source != "raw",
        )
    except (TypeError, ValueError) as error:
        return empty_figure("Invalid input."), _messages([str(error)], error=True), None
    outcome = run_snow_model(context, request)
    if outcome.error:
        return (
            empty_figure("No calculation possible."),
            _messages([outcome.error], error=True),
            None,
        )
    discharge_label = (
        context.catalog.by_alias(snow.discharge).display_label if snow.discharge else "Discharge"
    )
    figure = snow_figure(
        outcome.result.frame,
        outcome.zone_labels,
        discharge_column=snow.discharge,
        discharge_label=discharge_label,
    )
    convergence = ", ".join(
        f"Factor {factor_}: {info['first_convergence_date'] or 'not converged'}"
        for factor_, info in outcome.result.convergence.items()
    )
    notices = [*outcome.notices, f"Convergence of initial states (0 vs. 1000 mm): {convergence}."]
    stored = {
        "csv": outcome.result.frame.to_csv(index_label="date", lineterminator="\n"),
        "metadata": outcome.result.metadata,
    }
    return figure, _messages(notices), stored


def _messages(lines: list[str], error: bool = False) -> html.Ul:
    return html.Ul([html.Li(line) for line in lines], className="error" if error else "notice")


def coverage_status(context: AppContext):
    try:
        info = snowpack_input_summary(context)
    except ValueError as error:
        return html.P(str(error), className="notice")
    messages = [
        f"{info['start']} – {info['end']} · {info['bands']} elevation bands.",
        f"Missing band temperatures: {info['missing_temperatures']}.",
        f"Precipitation days assumed 0 mm: {info['missing_precipitation']}. "
        "Original observations remain unchanged.",
    ]
    if info["stale"]:
        messages.append(
            "Inputs have changed since the saved calculation. Recalculate to update it."
        )
    blocked = bool(info["missing_temperatures"])
    if blocked:
        messages.append(
            "Calculation is blocked by these gaps. Review the inputs or change the window "
            "under Data → Preparation; saved results remain unchanged."
        )
    return _messages(messages, error=blocked)


def saved_status(context: AppContext):
    run = context.store.snowpack_run()
    if run is None:
        return html.P("No snowpack calculation saved yet.", className="notice")
    p = run["parameters"]
    return _messages(
        [
            f"Saved {run['calculated_at']} UTC · {run['start']} – {run['end']} · "
            f"{run['days']} days × {run['bands']} bands.",
            f"Saved settings: melt factor {p['degree_day_factor']:g}; "
            f"snow ≤ {p['snow_temperature_c']:g} °C, rain ≥ {p['rain_temperature_c']:g} °C, "
            f"melt > {p['melt_temperature_c']:g} °C.",
            run["initialization_warning"],
            f"Precipitation days assumed 0 mm: "
            f"{run.get('precipitation_zero_substitution_days', 0)}.",
        ]
    )


def recalculate(context: AppContext, factor, t_snow, t_rain, t_melt):
    """Explicit UI action; invalid inputs and failed runs never erase saved results."""
    try:
        parameters = SnowParameters(
            degree_day_factor=float(factor),
            snow_temperature_c=float(t_snow),
            rain_temperature_c=float(t_rain),
            melt_temperature_c=float(t_melt),
        )
        recalculate_snowpack(context, parameters)
    except Exception as error:
        return (
            _messages(
                [f"Calculation failed: {error}", "Previous saved results have not been changed."],
                error=True,
            ),
            saved_status(context),
            coverage_status(context),
        )
    return (
        _messages(["Calculation complete. Saved results have been replaced."]),
        saved_status(context),
        coverage_status(context),
    )


def update_snowpack_chart(context: AppContext, selected=None, direction=0):
    """Read-only navigation; preserve the selected winter when saved data is refreshed."""
    years = snowpack_winters(context)
    if not years:
        return (
            empty_figure("No saved results. Click Recalculate Snowpack to calculate and save."),
            "No saved winter",
            None,
            True,
            True,
        )
    year = selected if selected in years else years[-1]
    position = min(max(years.index(year) + direction, 0), len(years) - 1)
    year = years[position]
    frame, discharge_label = snowpack_winter_frame(context, year)
    return (
        snowpack_figure(frame, year, discharge_label),
        f"Winter {year}/{str(year + 1)[-2:]} · 01 Aug – 31 Jul",
        year,
        position == 0,
        position == len(years) - 1,
    )


def register(app: Dash, context: AppContext, jobs: DataJobs) -> None:
    if context.catalog.snow is None:
        return

    @app.callback(
        Output("snow-messages", "children"),
        Output("snow-run-status", "children"),
        Output("snow-coverage", "children"),
        Input("snow-recalculate", "n_clicks"),
        State("snow-factor", "value"),
        State("snow-t-snow", "value"),
        State("snow-t-rain", "value"),
        State("snow-t-melt", "value"),
        prevent_initial_call=True,
    )
    def _recalculate(_clicks, *args):
        with jobs.reserve("snowpack", "Recalculate snowpack") as reserved:
            if not reserved:
                return _messages(["Another job is running."], error=True), no_update, no_update
            return recalculate(context, *args)

    @app.callback(Output("snow-recalculate", "disabled"), Input("data-job-state", "data"))
    def _disabled(state):
        return bool(state and state.get("active"))

    @app.callback(
        Output("snow-coverage", "children", allow_duplicate=True),
        Output("snow-run-status", "children", allow_duplicate=True),
        Input("data-refresh", "data"),
        prevent_initial_call=True,
    )
    def _saved_run(*_):
        return coverage_status(context), saved_status(context)

    @app.callback(
        Output("snow-factor-slider", "value"),
        Output("snow-factor", "value"),
        Output("snow-factor-slider", "max"),
        Output("snow-t-snow", "value"),
        Output("snow-t-rain", "value"),
        Output("snow-t-melt", "value"),
        Input("snow-factor-slider", "value"),
        Input("snow-factor", "value"),
        Input("snow-reset-defaults", "n_clicks"),
        prevent_initial_call=True,
    )
    def _settings(slider, number, _reset):
        if ctx.triggered_id == "snow-reset-defaults":
            defaults = SnowParameters()
            return (
                defaults.degree_day_factor,
                defaults.degree_day_factor,
                max(8, defaults.degree_day_factor),
                defaults.snow_temperature_c,
                defaults.rain_temperature_c,
                defaults.melt_temperature_c,
            )
        value = slider if ctx.triggered_id == "snow-factor-slider" else number
        if value is None or not isfinite(value) or value < 0:
            return (no_update,) * 6
        return value, value, max(8, value), no_update, no_update, no_update

    @app.callback(
        Output("snow-graph", "figure"),
        Output("snow-winter-label", "children"),
        Output("snow-winter", "data"),
        Output("snow-previous", "disabled"),
        Output("snow-next", "disabled"),
        Input("snow-previous", "n_clicks"),
        Input("snow-next", "n_clicks"),
        Input("snow-run-status", "children"),
        Input("data-refresh", "data"),
        State("snow-winter", "data"),
    )
    def _chart(_previous, _next, _saved, _data, selected):
        direction = {"snow-previous": -1, "snow-next": 1}.get(ctx.triggered_id, 0)
        return update_snowpack_chart(context, selected, direction)
