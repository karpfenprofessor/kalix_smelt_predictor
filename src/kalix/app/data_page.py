"""Data and sync page: stations, catchment map and elevation, and quality overview.

The page is organised in sub-tabs: "Stations" (sync controls, station table and
fetch history), "Catchment" (station map next to the catchment elevation) and
"Quality" (yearly completeness and per-series details).
"""

from __future__ import annotations

import pandas as pd
from dash import Dash, Input, Output, State, ctx, dcc, html

from kalix.analysis.hypsometry import fraction_above
from kalix.app.figures import catchment_elevation_figure, coverage_figure, station_map_figure
from kalix.context import AppContext
from kalix.services import coverage_tables, sync_and_prepare


def _date(value) -> str:
    return "" if value is None or pd.isna(value) else pd.Timestamp(value).strftime("%Y-%m-%d")


def _datetime(value) -> str:
    return "" if value is None or pd.isna(value) else pd.Timestamp(value).strftime("%Y-%m-%d %H:%M")


def _text(value) -> str:
    return "" if value is None or pd.isna(value) else str(value)


def _int(value) -> int:
    return 0 if value is None or pd.isna(value) else int(value)


def _number(value, decimals: int) -> str:
    return "" if value is None or pd.isna(value) else f"{float(value):.{decimals}f}"


def _yes_no(value) -> str:
    return "" if value is None or pd.isna(value) else ("Yes" if value else "No")


def _optional(value):
    return None if value is None or pd.isna(value) else value


def _station_category(categories: set[str]) -> str:
    """ "weather", "river", or "mixed" when a station measures both kinds."""
    return categories.pop() if len(categories) == 1 else "mixed"


def station_records(context: AppContext) -> list[dict]:
    """One record per configured station, with raw values for the table and the map."""
    parameters: dict[tuple[str, str], list[str]] = {}
    categories: dict[tuple[str, str], set[str]] = {}
    for spec in context.catalog.series:
        key = (spec.provider, spec.station_id)
        parameters.setdefault(key, []).append(spec.info.label)
        categories.setdefault(key, set()).add(spec.info.category)
    stored = {
        (row["provider"], row["station_id"]): row
        for row in context.store.stations().to_dict("records")
    }
    records = []
    for key, labels in parameters.items():
        row = stored.get(key, {})
        records.append(
            {
                "station_id": key[1],
                "name": _text(row.get("name")) or key[1],
                "latitude": _optional(row.get("latitude")),
                "longitude": _optional(row.get("longitude")),
                "elevation_m": _optional(row.get("elevation_m")),
                "measuring_height_m": _optional(row.get("measuring_height_m")),
                "owner": _text(row.get("owner")),
                "network": _text(row.get("network")),
                "active": _optional(row.get("active")),
                "first_observation": _optional(row.get("first_observation")),
                "last_observation": _optional(row.get("last_observation")),
                "catchment_name": _text(row.get("catchment_name")),
                "catchment_area_km2": _optional(row.get("catchment_area_km2")),
                "parameters": ", ".join(labels),
                "category": _station_category(categories[key]),
            }
        )
    return records


def station_rows(records: list[dict]) -> list[dict]:
    return [
        {
            "Station": record["name"],
            "ID": record["station_id"],
            "Latitude": _number(record["latitude"], 4),
            "Longitude": _number(record["longitude"], 4),
            "Elevation (m a.s.l.)": _number(record["elevation_m"], 1),
            "Measuring height (m)": _number(record["measuring_height_m"], 1),
            "Operator": record["owner"],
            "Network": record["network"],
            "Active": _yes_no(record["active"]),
            "From": _date(record["first_observation"]),
            "To": _date(record["last_observation"]),
            "Catchment": record["catchment_name"],
            "Area (km²)": _number(record["catchment_area_km2"], 1),
            "Parameters": record["parameters"],
        }
        for record in records
    ]


def refresh_stations(context: AppContext, show_elevation: bool = False):
    records = station_records(context)
    catchments = list(context.store.catchments().values())
    layers = list(context.store.catchment_maps().values()) if show_elevation else []
    return html_table(station_rows(records)), station_map_figure(
        records, catchments, layers, show_elevation
    )


def map_status(context: AppContext) -> str:
    catchments = context.store.catchments()
    layers = context.store.catchment_maps(include_geometry=False)
    if not catchments:
        return "No catchment data – use Reload all source data in the Stations tab."
    missing = sum(key not in layers for key in catchments)
    if missing:
        return (
            f"{missing} catchment(s) have no elevation map bands. Rebuild from saved data "
            "below, or use Reload all source data if the archives are missing or incomplete. "
            "The existing outline and chart remain available until a successful rebuild."
        )
    return (
        "50 m bands and chart use the same DEM cells inside the full-resolution SMHI boundary. "
        "Missing DEM cells are uncolored. Map bands are clipped to the catchment perimeter."
    )


def _station_elevations(records: list[dict]) -> list[dict]:
    return [
        record
        for record in records
        if record["category"] != "river" and record.get("elevation_m") is not None
    ]


def elevation_summary_rows(elevation: dict, stations: list[dict]) -> list[tuple[str, str]]:
    """Key/value rows describing a stored catchment elevation distribution."""
    rows = [
        ("Lowest point", f"{elevation['min_m']:.0f} m a.s.l."),
        ("Mean elevation", f"{elevation['mean_m']:.0f} m a.s.l."),
        ("Median elevation", f"{elevation['median_m']:.0f} m a.s.l."),
        ("Highest point", f"{elevation['max_m']:.0f} m a.s.l."),
        ("Area (from DEM cells)", f"{elevation['area_km2']:,.0f} km²"),
    ]
    for station in stations:
        share = fraction_above(
            elevation["band_edges_m"], elevation["area_fractions"], station["elevation_m"]
        )
        rows.append(
            (
                f"Above {station['name']} ({station['elevation_m']:.0f} m)",
                f"{100 * share:.0f} % of the area",
            )
        )
    if elevation["void_cells"]:
        rows.append(("Void DEM cells (excluded)", str(elevation["void_cells"])))
    rows.append(("Source", str(elevation["source"])))
    return rows


def refresh_elevation(context: AppContext):
    """Elevation figure and summary of the first stored catchment (one per river station)."""
    elevations = list(context.store.catchment_elevations().values())
    stations = _station_elevations(station_records(context))
    if not elevations:
        return catchment_elevation_figure(None), html.Div(
            "No elevation data – use Reload all source data in the Stations tab.",
            className="hint",
        )
    elevation = elevations[0]
    summary = html.Table(
        html.Tbody(
            [
                html.Tr([html.Th(key), html.Td(value, style={"white-space": "normal"})])
                for key, value in elevation_summary_rows(elevation, stations)
            ]
        )
    )
    return catchment_elevation_figure(elevation, stations), html.Div(
        summary, className="table-wrap"
    )


def series_rows(context: AppContext) -> list[dict]:
    table = context.store.series_table()
    summary, _ = coverage_tables(context)
    gaps = summary.set_index("column") if not summary.empty else pd.DataFrame()
    rows = []
    for record in table.to_dict("records"):
        alias = record["alias"]
        info = gaps.loc[alias].to_dict() if alias in gaps.index else {}
        rows.append(
            {
                "Series": record["label"],
                "Station": _text(record["station_name"]) or record["station_id"],
                "Unit": record["unit"],
                "From": _date(record["first_date"]),
                "To": _date(record["last_date"]),
                "Values": _int(record["values"]),
                "Missing days": _int(info.get("missing_days")),
                "Gaps": _int(info.get("gaps")),
                "Last full sync": _datetime(record["last_full_sync"]),
                "Last checked": _datetime(record["last_checked"]),
                "Error": _text(record["last_error"]),
            }
        )
    return rows


def ingest_rows(context: AppContext, limit: int = 30) -> list[dict]:
    history = context.store.ingest_history(limit)
    return [
        {
            "ID": int(row["ingest_id"]),
            "Series": row["series_id"],
            "Period": row["period"],
            "Fetched (UTC)": _datetime(row["fetched_at"]),
            "Status": row["status"],
            "New": int(row["inserted"]),
            "Changed": int(row["updated"]),
            "Unchanged": int(row["unchanged"]),
            "SHA-256": str(row["sha256"])[:12],
            "Error": _text(row["error"]),
        }
        for row in history.to_dict("records")
    ]


def html_table(rows: list[dict]) -> html.Div:
    if not rows:
        return html.Div("No entries.", className="hint")
    columns = list(rows[0])
    return html.Div(
        className="table-wrap",
        children=html.Table(
            [
                html.Thead(html.Tr([html.Th(column) for column in columns])),
                html.Tbody([html.Tr([html.Td(row[column]) for column in columns]) for row in rows]),
            ]
        ),
    )


def layout(_context: AppContext) -> html.Div:
    return html.Div(
        className="page single",
        children=[
            dcc.Tabs(
                id="data-subtabs",
                className="subtabs",
                value="data-stations",
                children=[
                    dcc.Tab(
                        label="Stations",
                        value="data-stations",
                        children=[
                            html.H3("Stations"),
                            html.Div(
                                className="row",
                                children=[
                                    html.Button(
                                        "Sync station data", id="data-sync", className="primary"
                                    ),
                                    html.Button("Reload all source data", id="data-reload"),
                                ],
                            ),
                            html.P(
                                "Sync station data updates observations and station details; "
                                "saved catchment data stays untouched.",
                                className="hint",
                            ),
                            html.P(
                                "Reload all source data re-downloads the observation archive, "
                                "catchment boundary, and elevation data. Keeps existing records. "
                                "Use it to load missing catchment data or retry a failed refresh.",
                                className="hint",
                            ),
                            dcc.Loading(html.Pre(id="data-sync-output", className="log")),
                            html.Div(id="data-stations"),
                            html.H3("Fetch history"),
                            html.Div(id="data-ingests"),
                        ],
                    ),
                    dcc.Tab(
                        label="Catchment",
                        value="data-catchment",
                        children=[
                            html.Div(
                                className="row map-row",
                                style={"align-items": "stretch"},
                                children=[
                                    html.Div(
                                        className="output grow map-wrap",
                                        children=[
                                            html.H3("Station and Catchment map"),
                                            dcc.Checklist(
                                                id="data-map-layers",
                                                options=[
                                                    {
                                                        "label": "Show 50 m elevation bands",
                                                        "value": "elevation",
                                                    }
                                                ],
                                                value=[],
                                            ),
                                            dcc.Graph(
                                                id="data-stations-map",
                                                config={"responsive": True},
                                            ),
                                            html.P(id="data-map-status", className="hint"),
                                            html.Button(
                                                "Rebuild catchment from saved data",
                                                id="data-rebuild-catchment",
                                            ),
                                            html.P(
                                                "Offline: rebuild boundary, chart and map bands "
                                                "from the saved SMHI and Copernicus archives.",
                                                className="hint",
                                            ),
                                            dcc.Loading(
                                                html.Pre(
                                                    id="data-catchment-output", className="log"
                                                )
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        className="output",
                                        style={"width": "360px"},
                                        children=[
                                            html.H3("Catchment information"),
                                            dcc.Graph(id="data-catchment-elevation"),
                                            html.Div(id="data-catchment-summary"),
                                        ],
                                    ),
                                ],
                            ),
                        ],
                    ),
                    dcc.Tab(
                        label="Quality",
                        value="data-quality",
                        children=[
                            html.H3("Yearly completeness"),
                            dcc.Graph(id="data-coverage"),
                            html.H3("Time series"),
                            html.Div(id="data-series"),
                        ],
                    ),
                ],
            ),
            dcc.Store(id="data-refresh", data=0),
        ],
    )


def run_sync(context: AppContext, archive: bool) -> str:
    reports, prepared = sync_and_prepare(context, context.catalog.series, force_full=archive)
    lines = [
        "Reload all source data: existing records are retained."
        if archive
        else "Sync station data: catchment data left untouched."
    ]
    lines += [report.summary() for report in reports]
    inserted = sum(report.inserted for report in reports)
    updated = sum(report.updated for report in reports)
    lines.append(f"Total: {inserted} new, {updated} changed.")
    lines += [f"Prepared: {item.summary()}" for item in prepared]
    return "\n".join(lines)


def run_rebuild_catchments(context: AppContext) -> str:
    reports = context.sync.rebuild_catchments()
    return "\n".join(report.summary() for report in reports) or (
        "No saved catchments – use Reload all source data first."
    )


def refresh(context: AppContext):
    labels = {spec.alias: spec.display_label for spec in context.catalog.series}
    _, yearly = coverage_tables(context)
    return series_rows(context), coverage_figure(yearly, labels), ingest_rows(context)


def register(app: Dash, context: AppContext) -> None:
    @app.callback(
        Output("data-sync-output", "children"),
        Output("data-catchment-output", "children"),
        Output("data-refresh", "data"),
        Input("data-sync", "n_clicks"),
        Input("data-reload", "n_clicks"),
        Input("data-rebuild-catchment", "n_clicks"),
        State("data-refresh", "data"),
        prevent_initial_call=True,
        running=[
            (Output("data-sync", "disabled"), True, False),
            (Output("data-reload", "disabled"), True, False),
            (Output("data-rebuild-catchment", "disabled"), True, False),
        ],
    )
    def _sync(_clicks, _reload_clicks, _rebuild_clicks, counter):
        if ctx.triggered_id == "data-rebuild-catchment":
            output = run_rebuild_catchments(context)
        else:
            output = run_sync(context, ctx.triggered_id == "data-reload")
        return output, output, (counter or 0) + 1

    @app.callback(
        Output("data-stations", "children"),
        Output("data-stations-map", "figure"),
        Output("data-map-status", "children"),
        Input("data-refresh", "data"),
        Input("data-map-layers", "value"),
    )
    def _stations(_counter, layers):
        table, figure = refresh_stations(context, "elevation" in (layers or []))
        return table, figure, map_status(context)

    @app.callback(
        Output("data-catchment-elevation", "figure"),
        Output("data-catchment-summary", "children"),
        Input("data-refresh", "data"),
    )
    def _elevation(_counter):
        return refresh_elevation(context)

    @app.callback(
        Output("data-series", "children"),
        Output("data-coverage", "figure"),
        Output("data-ingests", "children"),
        Input("data-refresh", "data"),
    )
    def _refresh(_counter):
        series, coverage, ingests = refresh(context)
        return html_table(series), coverage, html_table(ingests)
