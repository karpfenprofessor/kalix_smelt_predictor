"""Pure Plotly figure builders (no Dash, no I/O) so they can be unit-tested."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from kalix.analysis.coverage import Gap, gap_intervals
from kalix.analysis.discharge import MODEL_NAMES

UNIT_QUANTITIES = {"°C": "Temperature", "mm": "Precipitation", "m³/s": "Discharge"}
PALETTE = ["#2a6fdb", "#e07b39", "#2e9e6a", "#b4489c", "#7d6b3a", "#d64545", "#3fa7b5"]
SCENARIO_COLOR = "rgba(42, 111, 219, 0.18)"
DISCHARGE_COLOR = "#2e9e6a"
CATCHMENT_FILL = "rgba(46, 158, 106, 0.28)"
CATCHMENT_BAR = "rgba(46, 158, 106, 0.45)"


@dataclass(frozen=True)
class SeriesView:
    alias: str
    label: str
    unit: str


def empty_figure(message: str) -> go.Figure:
    figure = go.Figure()
    figure.add_annotation(
        text=message, showarrow=False, x=0.5, y=0.5, xref="paper", yref="paper", font={"size": 14}
    )
    figure.update_layout(
        xaxis={"visible": False}, yaxis={"visible": False}, template="plotly_white", height=360
    )
    return figure


def discharge_model_figure(
    frame: pd.DataFrame, year: int | None, *, selected_tree_label: str | None = None
) -> go.Figure:
    """Held-out daily estimates with calendar gaps, plus aligned historical forcing."""
    if frame.empty or year is None:
        return empty_figure("Run evaluation to view held-out discharge estimates.")
    start, end = pd.Timestamp(year, 8, 1), pd.Timestamp(year + 1, 7, 31)
    data = frame.reindex(pd.date_range(start, end))
    figure = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.07
    )
    for column, label, color in [
        ("discharge_m3_s", "Observed discharge", "#1d2330"),
        *[
            (
                model,
                selected_tree_label if model == "trees_selected" and selected_tree_label else label,
                PALETTE[i],
            )
            for i, (model, label) in enumerate(MODEL_NAMES.items())
            if model in frame.columns
        ],
    ]:
        figure.add_trace(
            go.Scatter(
                x=data.index,
                y=data[column],
                name=label,
                mode="lines",
                connectgaps=False,
                line={"color": color, "dash": "dot" if column == "persistence" else "solid"},
                hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f} m³/s<extra>%{fullData.name}</extra>",
            ),
            row=1,
            col=1,
        )
    for column, label, color in [
        ("rain_mm", "Rain", "#2a6fdb"),
        ("melt_mm", "Snowmelt", "#e07b39"),
    ]:
        figure.add_trace(
            go.Bar(
                x=data.index,
                y=data[column],
                name=label,
                marker_color=color,
                hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f} mm/day<extra>%{fullData.name}</extra>",
            ),
            row=2,
            col=1,
        )
    affected = data.loc[data.precipitation_affected.eq(True)]
    figure.add_trace(
        go.Scatter(
            x=affected.index,
            y=affected.discharge_m3_s,
            mode="markers",
            marker={"symbol": "circle-open", "size": 7, "color": "#b42318"},
            name="Zero-assumed precipitation in 30-day inputs",
            hovertemplate="%{x|%Y-%m-%d}<br>Input includes missing precipitation<extra></extra>",
        ),
        row=1,
        col=1,
    )
    figure.update_layout(
        title=f"Held-out discharge estimates · {year}–{year + 1}",
        template="plotly_white",
        height=650,
        barmode="stack",
        legend={"orientation": "h", "y": -0.15},
        margin={"b": 140},
    )
    figure.update_yaxes(title_text="Discharge [m³/s]", row=1, col=1)
    figure.update_yaxes(title_text="Water [mm/day]", row=2, col=1)
    figure.update_xaxes(range=[start, end])
    return figure


def discharge_response_figure(frame: pd.DataFrame, year: int | None) -> go.Figure:
    """Fold-specific empirical 1 mm response including fitted flow persistence."""
    if frame.empty or year is None:
        return empty_figure("Run evaluation to inspect the fitted routing responses.")
    data = frame.loc[frame.winter_start_year.eq(year)]
    figure = go.Figure()
    for source, color in (("rain", "#2a6fdb"), ("melt", "#e07b39")):
        response = data.loc[data.source.eq(source)]
        figure.add_trace(
            go.Scatter(
                x=response.lag,
                y=response.response,
                name=source.title(),
                mode="lines",
                line={"color": color},
                hovertemplate=(
                    "Lag %{x} days<br>%{y:.3f} m³/s per mm<extra>%{fullData.name}</extra>"
                ),
            )
        )
    figure.update_layout(
        title=f"Routing response fitted before August {year}",
        template="plotly_white",
        height=330,
        xaxis_title="Days after a 1 mm rain or melt input",
        yaxis_title="Fitted response [m³/s per mm]",
    )
    return figure


def forecast_figure(frame: pd.DataFrame, station_name: str) -> go.Figure:
    """Native forecast steps; precipitation is an interval total, not an hourly rate."""
    if frame.empty:
        return empty_figure(
            f"{station_name}: no future forecast saved.<br>"
            "Use Reload forecasts or sync under Data → Stations."
        )
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    # Explicit UTC wall times avoid browser-local timezone changes on the axes.
    times = pd.to_datetime(frame.valid_at, utc=True).dt.tz_localize(None)
    starts = pd.to_datetime(frame.interval_start, utc=True).dt.tz_localize(None)
    figure.add_trace(
        go.Scatter(
            x=times,
            y=frame.air_temperature,
            name="Temperature",
            mode="lines",
            connectgaps=False,
            line={"color": PALETTE[1]},
            zorder=1,
            hovertemplate="%{x|%Y-%m-%d %H:%M} UTC<br>%{y} °C<extra>Temperature</extra>",
        ),
        secondary_y=False,
    )
    figure.add_trace(
        go.Bar(
            x=starts + (times - starts) / 2,
            y=frame.precipitation_amount_mean,
            width=(times - starts).dt.total_seconds() * 1000,
            name="Mean precipitation",
            marker_color="rgba(114, 158, 220, 0.65)",
            customdata=list(
                zip(
                    starts.dt.strftime("%Y-%m-%d %H:%M"),
                    times.dt.strftime("%Y-%m-%d %H:%M"),
                    strict=True,
                )
            ),
            hovertemplate=(
                "%{customdata[0]} – %{customdata[1]} UTC<br>"
                "%{y} mm over this interval<extra>Mean precipitation</extra>"
            ),
        ),
        secondary_y=True,
    )
    metadata = frame.iloc[0]
    figure.update_layout(
        title={
            "text": (
                f"{station_name} — SMHI SNOW1g"
                f"<br><sup>Issued {metadata.created_at:%Y-%m-%d %H:%M} UTC<br>"
                f"Fetched {metadata.fetched_at:%Y-%m-%d %H:%M} UTC; "
                f"grid {metadata.latitude:.5f}° N, {metadata.longitude:.5f}° E</sup>"
            )
        },
        template="plotly_white",
        height=420,
        margin={"t": 110},
        legend={"orientation": "h", "y": -0.12},
    )
    figure.update_xaxes(title_text="Forecast time [UTC]")
    figure.update_yaxes(title_text="Temperature [°C]", zeroline=True, secondary_y=False)
    figure.update_yaxes(
        title_text="Precipitation [mm / interval]",
        rangemode="tozero",
        showgrid=False,
        secondary_y=True,
    )
    return figure


def timeseries_figure(
    frame: pd.DataFrame,
    series: Sequence[SeriesView],
    *,
    title: str | None = None,
) -> go.Figure:
    """One subplot per unit with a shared time axis; missing days break the lines.

    If ``frame`` has ``<alias>_quality`` columns, the original quality code is shown
    on hover.
    """
    if frame.empty or not series:
        return empty_figure("No data for the selection.")
    units = list(dict.fromkeys(view.unit for view in series))
    figure = make_subplots(
        rows=len(units),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=[
            f"{UNIT_QUANTITIES[unit]} [{unit}]" if unit in UNIT_QUANTITIES else f"[{unit}]"
            for unit in units
        ],
    )
    for position, view in enumerate(series):
        row = units.index(view.unit) + 1
        color = PALETTE[position % len(PALETTE)]
        values = frame[view.alias]
        quality_column = f"{view.alias}_quality"
        has_quality = quality_column in frame.columns
        quality = (
            frame[quality_column].astype(object).where(frame[quality_column].notna(), "–")
            if has_quality
            else pd.Series("–", index=frame.index)
        )
        figure.add_trace(
            go.Scattergl(
                x=frame.index,
                y=values,
                mode="lines",
                name=view.label,
                line={"color": color, "width": 1.2},
                connectgaps=False,
                customdata=np.asarray(quality, dtype=object).reshape(-1, 1),
                hovertemplate=(
                    "%{x|%Y-%m-%d}<br>%{y:.2f} " + view.unit + "<br>Quality: %{customdata[0]}"
                    "<extra>" + view.label + "</extra>"
                ),
            ),
            row=row,
            col=1,
        )
    figure.update_layout(
        template="plotly_white",
        height=max(380, 260 * len(units)),
        title=title,
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.12},
        margin={"l": 60, "r": 20, "t": 50, "b": 40},
    )
    figure.update_xaxes(rangeslider={"visible": False}, showticklabels=True)
    return figure


def catchment_swe_figure(frame: pd.DataFrame, *, discharge_label: str | None = None) -> go.Figure:
    """Saved SWE and rain/melt with optional observed discharge on a hidden scale."""
    if frame.empty or frame["swe_mm"].isna().all():
        return empty_figure("No saved snowpack data in the selected period.")
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    figure.add_trace(
        go.Scatter(
            x=frame.index,
            y=frame["swe_mm"],
            name="Catchment SWE (modeled)",
            mode="lines",
            line={"color": PALETTE[0], "width": 2.5},
            connectgaps=False,
            zorder=1,
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:.1f} mm<extra>Catchment SWE (modeled)</extra>",
        ),
        secondary_y=False,
    )
    for column, label, color, base in (
        ("rain_mm", "Rain", "#0891b2", 0),
        ("melt_mm", "Snowmelt", PALETTE[1], frame["rain_mm"]),
    ):
        figure.add_trace(
            go.Bar(
                x=frame.index,
                y=frame[column],
                name=label,
                marker_color=color,
                # Borderless bars remain visible when daily widths are below one pixel.
                marker_line_width=0,
                opacity=0.65,
                width=0.8 * 24 * 60 * 60 * 1000,
                base=base,
                customdata=frame[[column, "liquid_water_input_mm"]].to_numpy(),
                hovertemplate=(
                    label + ": %{customdata[0]:.1f} mm/day"
                    "<br>Liquid water (rain + melt): %{customdata[1]:.1f} mm/day"
                    "<extra>" + label + "</extra>"
                ),
            ),
            secondary_y=True,
        )
    if "discharge_m3_s" in frame and frame["discharge_m3_s"].notna().any():
        figure.add_trace(
            go.Scatter(
                x=frame.index,
                y=frame["discharge_m3_s"],
                name=f"Observed discharge — {discharge_label or 'station'}",
                mode="lines",
                line={"color": "#7c3aed", "width": 2},
                connectgaps=False,
                zorder=2,
                yaxis="y3",
                hovertemplate="Observed discharge: %{y:.1f} m³/s<extra>%{fullData.name}</extra>",
            )
        )
        figure.update_layout(
            yaxis3={
                "overlaying": "y",
                "anchor": "x",
                "side": "right",
                "visible": False,
                "showgrid": False,
                "rangemode": "tozero",
            }
        )
    figure.update_layout(
        template="plotly_white",
        title="Catchment SWE (modeled)",
        height=380,
        hovermode="x unified",
        barmode="overlay",
        legend={"orientation": "h", "y": -0.15},
        margin={"l": 60, "r": 80, "t": 50, "b": 65},
    )
    figure.update_yaxes(
        title_text="SWE [mm water equivalent]", rangemode="tozero", secondary_y=False
    )
    figure.update_yaxes(
        title_text="Rain + snowmelt [mm/day]",
        rangemode="tozero",
        showgrid=False,
        secondary_y=True,
    )
    figure.update_xaxes(range=[frame.index.min(), frame.index.max()], hoverformat="%Y-%m-%d")
    return figure


def snow_figure(
    frame: pd.DataFrame,
    zone_labels: dict[str, str],
    *,
    discharge_column: str | None = None,
    discharge_label: str = "Discharge",
) -> go.Figure:
    """Scenario band, central combined SWE, per-zone SWE, and observed discharge."""
    if frame.empty:
        return empty_figure("No model results.")
    figure = make_subplots(specs=[[{"secondary_y": True}]])
    figure.add_trace(
        go.Scatter(
            x=frame.index,
            y=frame["scenario_swe_max_mm"],
            mode="lines",
            line={"width": 0},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    figure.add_trace(
        go.Scatter(
            x=frame.index,
            y=frame["scenario_swe_min_mm"],
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor=SCENARIO_COLOR,
            name="Scenario range",
            hovertemplate="%{x|%Y-%m-%d}<br>min %{y:.0f} mm<extra>Scenarios</extra>",
        )
    )
    for position, (zone, label) in enumerate(zone_labels.items(), start=1):
        column = f"{zone}_swe_mm"
        if column in frame:
            figure.add_trace(
                go.Scatter(
                    x=frame.index,
                    y=frame[column],
                    mode="lines",
                    name=f"SWE {label}",
                    line={"color": PALETTE[position % len(PALETTE)], "width": 1, "dash": "dot"},
                    hovertemplate="%{y:.0f} mm",
                )
            )
    figure.add_trace(
        go.Scatter(
            x=frame.index,
            y=frame["combined_swe_mm"],
            mode="lines",
            name="SWE central (weighted)",
            line={"color": PALETTE[0], "width": 2.5},
            hovertemplate="%{y:.0f} mm",
        )
    )
    if discharge_column and discharge_column in frame:
        figure.add_trace(
            go.Scatter(
                x=frame.index,
                y=frame[discharge_column],
                mode="lines",
                name=discharge_label,
                line={"color": DISCHARGE_COLOR, "width": 1.5},
                connectgaps=False,
                hovertemplate="%{y:.1f} m³/s",
            ),
            secondary_y=True,
        )
        figure.update_yaxes(title_text="Discharge [m³/s]", secondary_y=True, showgrid=False)
    figure.update_yaxes(
        title_text="Snow water equivalent [mm]", secondary_y=False, rangemode="tozero"
    )
    figure.update_layout(
        template="plotly_white",
        height=520,
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.15},
        margin={"l": 60, "r": 60, "t": 30, "b": 40},
    )
    return figure


def snowpack_figure(
    frame: pd.DataFrame, year: int, discharge_label: str | None = None
) -> go.Figure:
    """Saved winter storage, observed discharge, and daily catchment water inputs."""
    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.65, 0.35],
        vertical_spacing=0.08,
        specs=[[{"secondary_y": True}], [{}]],
    )
    figure.add_trace(
        go.Scatter(
            x=frame.index,
            y=frame["swe_mm"],
            name="Catchment SWE",
            mode="lines",
            line={"color": PALETTE[0], "width": 2.5},
            connectgaps=False,
            hovertemplate="%{y:.1f} mm<extra>Catchment SWE</extra>",
        ),
        row=1,
        col=1,
        secondary_y=False,
    )
    if discharge_label and "discharge_m3_s" in frame:
        figure.add_trace(
            go.Scatter(
                x=frame.index,
                y=frame["discharge_m3_s"],
                name=discharge_label,
                mode="lines",
                line={"color": DISCHARGE_COLOR, "width": 1.5},
                connectgaps=False,
                hovertemplate="%{y:.1f} m³/s",
            ),
            row=1,
            col=1,
            secondary_y=True,
        )
    # Explicit offsets and bases also support grouped stacks with Plotly 5.x.
    # Snowfall occupies the left half-day; rain and melt share the right half-day.
    day_ms = 24 * 60 * 60 * 1000
    for column, label, color, offset, base in (
        ("snowfall_mm", "Snowfall", "#93c5fd", -0.42, 0),
        ("rain_mm", "Rain", "#0891b2", 0.02, 0),
        ("melt_mm", "Snowmelt", PALETTE[1], 0.02, frame["rain_mm"]),
    ):
        figure.add_trace(
            go.Bar(
                x=frame.index,
                y=frame[column],
                name=label,
                marker_color=color,
                width=0.4 * day_ms,
                offset=offset * day_ms,
                base=base,
                # With an explicit base, hover y is the stack endpoint,
                # not the segment height. Use saved values for the tooltip.
                customdata=frame[[column, "liquid_water_input_mm"]].to_numpy(),
                hovertemplate=(
                    label
                    + ": %{customdata[0]:.1f} mm/day"
                    + (
                        "<br>Liquid water (rain + melt): %{customdata[1]:.1f} mm/day"
                        if column != "snowfall_mm"
                        else "<br>Water equivalent added as snow, not liquid water input"
                    )
                    + "<extra>"
                    + label
                    + "</extra>"
                ),
            ),
            row=2,
            col=1,
        )
    figure.update_yaxes(
        title_text="Snow water equivalent [mm]",
        rangemode="tozero",
        row=1,
        col=1,
        secondary_y=False,
    )
    figure.update_yaxes(
        title_text="Observed discharge [m³/s]" if discharge_label else None,
        visible=bool(discharge_label),
        rangemode="tozero",
        showgrid=False,
        row=1,
        col=1,
        secondary_y=True,
    )
    figure.update_yaxes(title_text="Daily water flux [mm/day]", rangemode="tozero", row=2, col=1)
    figure.update_xaxes(
        range=[pd.Timestamp(year, 8, 1), pd.Timestamp(year + 1, 7, 31)],
        dtick="M1",
        tickformat="%b\n%Y",
        hoverformat="%Y-%m-%d",
    )
    figure.update_layout(
        template="plotly_white",
        height=720,
        barmode="overlay",
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.18},
        margin={"l": 60, "r": 60, "t": 20, "b": 65},
    )
    return figure


def coverage_figure(yearly: pd.DataFrame, labels: dict[str, str]) -> go.Figure:
    """Heatmap of yearly completeness (share of days with values) per series."""
    if yearly.empty:
        return empty_figure("No data yet – please sync.")
    columns = list(yearly.columns)
    figure = go.Figure(
        go.Heatmap(
            z=(yearly[columns].T.to_numpy() * 100),
            x=yearly.index.year,
            y=[labels.get(column, column) for column in columns],
            zmin=0,
            zmax=100,
            colorscale=[[0, "#d64545"], [0.9, "#f2c14e"], [1, "#2e9e6a"]],
            colorbar={"title": "% of days"},
            hovertemplate="%{y}<br>%{x}: %{z:.1f} % of days<extra></extra>",
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=140 + 45 * len(columns),
        margin={"l": 220, "r": 20, "t": 20, "b": 40},
    )
    return figure


STATION_CATEGORIES = {
    # category: (legend label, marker color)
    "weather": ("Weather station", "#d62728"),
    "river": ("Discharge station", "#9467bd"),
    "mixed": ("Weather and discharge station", PALETTE[3]),
}


def _station_hover(record: dict) -> str:
    label = STATION_CATEGORIES.get(record.get("category", ""), ("Station", ""))[0]
    lines = [f"<b>{record['name']}</b>", label, f"ID {record['station_id']}"]
    if record.get("parameters"):
        lines.append(f"Data: {record['parameters']}")
    if record.get("elevation_m") is not None:
        lines.append(f"Elevation {record['elevation_m']:.1f} m a.s.l.")
    if record.get("catchment_name"):
        lines.append(f"Catchment {record['catchment_name']}")
    return "<br>".join(lines)


# Topographic base map (contour lines + hillshade) so that height differences are visible.
TOPO_LAYER = {
    "below": "traces",
    "sourcetype": "raster",
    "sourceattribution": (
        'Map data © <a href="https://openstreetmap.org/copyright">OpenStreetMap</a> '
        'contributors, SRTM | Style © <a href="https://opentopomap.org">OpenTopoMap'
        "</a> (CC-BY-SA)"
    ),
    "source": ["https://a.tile.opentopomap.org/{z}/{x}/{y}.png"],
}
MAP_ZOOM_BOOST = 1.2  # zoom in beyond the plain "fit everything" view (default view)


def _geometry_points(geometry: dict) -> list[tuple[float, float]]:
    """(longitude, latitude) of every vertex of a Polygon/MultiPolygon."""
    polygons = (
        [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
    )
    return [(x, y) for polygon in polygons for ring in polygon for x, y, *_ in ring]


def _fit_view(longitudes: Sequence[float], latitudes: Sequence[float]) -> tuple[dict, float]:
    """Map center and a zoom level that shows the whole bounding box (single point: zoom 6)."""
    west, east = min(longitudes), max(longitudes)
    south, north = min(latitudes), max(latitudes)
    center = {"lat": (south + north) / 2, "lon": (west + east) / 2}
    span = max(east - west, (north - south) * 2, 1e-6)  # longitude degrees are about half as long
    zoom = float(np.clip(np.log2(360 / (span * 1.3)) - 1, 3, 9)) if span > 0.05 else 6.0
    return center, float(np.clip(zoom + MAP_ZOOM_BOOST, 3, 9))


def station_map_figure(
    records: Sequence[dict],
    catchments: Sequence[dict] = (),
    map_layers: Sequence[dict] = (),
    show_elevation: bool = False,
) -> go.Figure:
    """Map of stations with coordinates, one colored legend group per station category.

    ``catchments`` (records from ``TimeSeriesStore.catchments``) are drawn as shaded areas
    under the markers. Cached elevation bands are optional; no raster processing occurs here.
    """
    located = [
        record
        for record in records
        if record.get("latitude") is not None and record.get("longitude") is not None
    ]
    if not located:
        return empty_figure("No station coordinates – please sync.")
    latitudes = [record["latitude"] for record in located]
    longitudes = [record["longitude"] for record in located]
    figure = go.Figure()
    band_keys = {
        (layer["provider"], layer["station_id"])
        for layer in map_layers
        if layer["bands"]["features"]
    }
    area_indices = []
    band_indices = []
    for catchment in catchments:
        points = _geometry_points(catchment["geometry"])
        longitudes += [x for x, _ in points]
        latitudes += [y for _, y in points]
        label = f"Catchment {catchment.get('name') or catchment['station_id']}"
        area = catchment.get("upstream_area_km2")
        has_bands = (catchment.get("provider"), catchment["station_id"]) in band_keys
        area_indices.append((len(figure.data), has_bands))
        figure.add_trace(
            go.Choroplethmap(
                name=f"{label} ({area:,.0f} km²)" if area else label,
                geojson={
                    "type": "FeatureCollection",
                    "features": [
                        {"type": "Feature", "id": "area", "geometry": catchment["geometry"]}
                    ],
                },
                locations=["area"],
                z=[1],
                colorscale=[[0, CATCHMENT_FILL], [1, CATCHMENT_FILL]],
                visible=not (show_elevation and has_bands),
                showscale=False,
                showlegend=True,
                marker={"line": {"width": 1.5, "color": "#24594b"}},
                hovertext=[
                    f"<b>{label}</b><br>{area:,.0f} km² upstream<br>"
                    f"{catchment.get('polygon_count')} sub-catchments<br>{catchment.get('source')}"
                ],
                hoverinfo="text",
            )
        )
    if map_layers:
        all_features = [feature for layer in map_layers for feature in layer["bands"]["features"]]
        if all_features:
            low = min(f["properties"]["low_m"] for f in all_features)
            high = max(f["properties"]["high_m"] for f in all_features)
            for layer in map_layers:
                features = layer["bands"]["features"]
                if not features:
                    continue
                first_band = not band_indices
                band_indices.append(len(figure.data))
                figure.add_trace(
                    go.Choroplethmap(
                        name="Elevation bands",
                        geojson=layer["bands"],
                        locations=[f["id"] for f in features],
                        z=[
                            (f["properties"]["low_m"] + f["properties"]["high_m"]) / 2
                            for f in features
                        ],
                        zmin=low,
                        zmax=high,
                        colorscale="Viridis",
                        showscale=first_band,
                        visible=show_elevation,
                        colorbar={
                            "title": {"text": "Elevation (m)", "side": "right"},
                            "thickness": 14,
                            "x": 1.02,
                            "xanchor": "left",
                        },
                        marker={"line": {"width": 0.3, "color": "rgba(255,255,255,0.4)"}},
                        hovertext=[
                            f"{f['properties']['low_m']:.0f}–"
                            f"{f['properties']['high_m']:.0f} m<br>"
                            f"{100 * f['properties']['area_fraction']:.1f} % of catchment area"
                            for f in features
                        ],
                        hoverinfo="text",
                        showlegend=False,
                    )
                )
            # Keep the original catchment perimeter visible above the elevation polygons.
            for catchment in catchments:
                geometry = catchment["geometry"]
                parts = (
                    [geometry["coordinates"]]
                    if geometry["type"] == "Polygon"
                    else geometry["coordinates"]
                )
                rings = [ring for polygon in parts for ring in polygon]
                figure.add_trace(
                    go.Scattermap(
                        lat=[v for ring in rings for v in [*(p[1] for p in ring), None]],
                        lon=[v for ring in rings for v in [*(p[0] for p in ring), None]],
                        mode="lines",
                        line={"width": 2, "color": "#24594b"},
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )
    for category, (label, color) in STATION_CATEGORIES.items():
        group = [record for record in located if record.get("category") == category]
        if not group:
            continue
        figure.add_trace(
            go.Scattermap(
                name=label,
                lat=[record["latitude"] for record in group],
                lon=[record["longitude"] for record in group],
                mode="markers+text",
                text=[record["name"] for record in group],
                textposition="top right",
                hovertext=[_station_hover(record) for record in group],
                hoverinfo="text",
                marker={"size": 14, "color": color},
            )
        )
    center, zoom = _fit_view(longitudes, latitudes)
    area_visibility = [index not in band_indices for index in range(len(figure.data))]
    band_visibility = [True] * len(figure.data)
    for index, has_bands in area_indices:
        band_visibility[index] = not has_bands
    figure.update_layout(
        map={
            "style": "white-bg",
            "center": center,
            "zoom": zoom,
            "layers": [TOPO_LAYER],
        },
        # Reserve the same legend/color-scale space with or without elevation bands.
        # CSS owns the graph height; a figure update must not reset its flex sizing.
        margin={"l": 0, "r": 110, "t": 45, "b": 0, "autoexpand": False},
        autosize=True,
        uirevision="catchment-map",
        showlegend=True,
        legend={"orientation": "h", "y": 1.02, "x": 0},
        updatemenus=[
            {
                "type": "dropdown",
                "x": 1,
                "y": 0.98,
                "xanchor": "right",
                "yanchor": "top",
                "active": 1 if show_elevation else 0,
                "buttons": [
                    {
                        "label": "OpenTopoMap with catchment area",
                        "method": "restyle",
                        "args": [{"visible": area_visibility}],
                    },
                    {
                        "label": "OpenTopoMap with catchment height bands",
                        "method": "restyle",
                        "args": [{"visible": band_visibility}],
                    },
                ],
            }
        ],
    )
    return figure


def catchment_elevation_figure(elevation: dict | None, stations: Sequence[dict] = ()) -> go.Figure:
    """Area per elevation band (bars) and the hypsometric curve (share of the area above).

    ``elevation`` is a record from ``TimeSeriesStore.catchment_elevations``; ``stations``
    (records with ``name`` and ``elevation_m``) are marked as horizontal lines.
    """
    if not elevation:
        return empty_figure("No elevation data – use Reload catchment sources.")
    edges = np.asarray(elevation["band_edges_m"], dtype=float)
    fractions = np.asarray(elevation["area_fractions"], dtype=float)
    middles = (edges[:-1] + edges[1:]) / 2
    above = 100 * (1 - np.concatenate([[0.0], np.cumsum(fractions)]))
    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=100 * fractions,
            y=middles,
            orientation="h",
            width=float(edges[1] - edges[0]),
            name="Area per band",
            marker={"color": CATCHMENT_BAR},
            customdata=np.stack([edges[:-1], edges[1:]], axis=-1),
            hovertemplate="%{customdata[0]:.0f}–%{customdata[1]:.0f} m<br>%{x:.1f} % of area"
            "<extra></extra>",
        )
    )
    figure.add_trace(
        go.Scatter(
            x=above,
            y=edges,
            xaxis="x2",
            mode="lines",
            name="Area above",
            line={"color": DISCHARGE_COLOR, "width": 2},
            hovertemplate="%{y:.0f} m<br>%{x:.1f} % of area above<extra></extra>",
        )
    )
    for index, station in enumerate(
        record for record in stations if record.get("elevation_m") is not None
    ):
        figure.add_hline(
            y=station["elevation_m"],
            line={"color": PALETTE[(index + 1) % len(PALETTE)], "dash": "dash", "width": 1.5},
            annotation_text=f"{station['name']} {station['elevation_m']:.0f} m",
            annotation_position="top right",
        )
    figure.update_layout(
        template="plotly_white",
        height=380,
        margin={"l": 60, "r": 20, "t": 40, "b": 40},
        bargap=0.05,
        xaxis={"title": "Area per 50 m band (%)", "rangemode": "tozero"},
        xaxis2={
            "title": "Area above (%)",
            "overlaying": "x",
            "side": "top",
            "range": [0, 100],
            "showgrid": False,
        },
        yaxis={"title": "Elevation (m a.s.l.)"},
        legend={"orientation": "h", "y": -0.18, "x": 0},
    )
    return figure


PREPARATION_LABELS = {
    "missing": "missing",
    "observed": "observed",
    "interpolated": "interpolated",
    "regression": "donor model",
}
# Neutral for observed days so that filled days stand out; the two filled sources
# use the first validated categorical slots of the reference palette.
PREPARATION_COLORS = {
    "missing": "#eef2f7",
    "observed": "#9aa5b5",
    "interpolated": "#f47230",
    "regression": "#00b894",
}
_PREPARATION_CODES = {"missing": 0, "observed": 1, "interpolated": 2, "regression": 3}
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def offset_figure(days: np.ndarray, offsets: np.ndarray, *, title: str) -> go.Figure:
    """Learned height offset (target minus donor) over the day of the year."""
    figure = go.Figure(
        go.Scatter(
            x=days,
            y=offsets,
            mode="lines",
            line={"color": PALETTE[0], "width": 2},
            hovertemplate="Day %{x}<br>%{y:.2f} °C<extra></extra>",
        )
    )
    figure.update_layout(
        title=title,
        xaxis={"title": "Day of year"},
        yaxis={"title": "Offset (°C), donor at 0 °C"},
        margin={"l": 60, "r": 20, "t": 50, "b": 40},
        height=300,
    )
    return figure


def gap_figure(
    frame: pd.DataFrame,
    window: tuple[pd.Timestamp, pd.Timestamp],
    views: Sequence[SeriesView],
    gap_alias: str,
    *,
    title: str | None = None,
    shade: Sequence[Gap] | None = None,
) -> go.Figure:
    """One subplot per series over ``window``; the gaps of ``gap_alias`` are shaded.

    ``shade`` replaces the detected gaps (needed when the frame is already filled).
    Days filled by the preparation (``<alias>_source`` column) get colored markers.
    """
    part = frame.loc[window[0] : window[1]]
    if part.empty or not views:
        return empty_figure("No data for the selection.")
    figure = make_subplots(
        rows=len(views),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=[f"{view.label} [{view.unit}]" for view in views],
    )
    for row, view in enumerate(views, start=1):
        figure.add_trace(
            go.Scatter(
                x=part.index,
                y=part[view.alias],
                mode="lines+markers",
                marker={"size": 4},
                name=view.label,
                line={"color": PALETTE[(row - 1) % len(PALETTE)], "width": 1.4},
                connectgaps=False,
                showlegend=False,
                hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f} " + view.unit + "<extra></extra>",
            ),
            row=row,
            col=1,
        )
        source_column = f"{view.alias}_source"
        if source_column in part.columns:
            for key in ("interpolated", "regression"):
                filled = part.loc[part[source_column] == key, view.alias].dropna()
                if filled.empty:
                    continue
                figure.add_trace(
                    go.Scatter(
                        x=filled.index,
                        y=filled,
                        mode="markers",
                        marker={"size": 8, "color": PREPARATION_COLORS[key]},
                        name=PREPARATION_LABELS[key],
                        legendgroup=key,
                        showlegend=not _legend_has(figure, key),
                        hovertemplate="%{x|%Y-%m-%d}<br>%{y:.2f} "
                        + view.unit
                        + f"<br>{PREPARATION_LABELS[key]}<extra></extra>",
                    ),
                    row=row,
                    col=1,
                )
    day = pd.Timedelta(hours=12)
    for gap in shade if shade is not None else gap_intervals(part[gap_alias], gap_alias):
        figure.add_vrect(
            x0=gap.start - day,
            x1=gap.end + day,
            fillcolor="rgba(214, 69, 69, 0.15)",
            line_width=0,
            layer="below",
        )
    figure.update_layout(
        template="plotly_white",
        height=max(340, 250 * len(views)),
        title=title,
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.1},
        margin={"l": 60, "r": 20, "t": 60, "b": 40},
    )
    figure.update_xaxes(range=[window[0] - day, window[1] + day])
    return figure


def _legend_has(figure: go.Figure, key: str) -> bool:
    return any(trace.legendgroup == key and trace.showlegend for trace in figure.data)


def preparation_figure(source: pd.Series) -> go.Figure:
    """Year × day heatmap of how each day was obtained (observed, filled, or missing)."""
    if source.empty:
        return empty_figure("No prepared data.")
    keys = list(PREPARATION_LABELS)
    index = pd.DatetimeIndex(source.index)
    # Day-of-year on a fixed leap-year axis, so columns line up across years.
    column = pd.to_datetime("2000-" + index.strftime("%m-%d")).day_of_year
    frame = pd.DataFrame(
        {
            "year": index.year,
            "column": column,
            "code": source.map(_PREPARATION_CODES).to_numpy(),
            "text": [
                f"{day:%Y-%m-%d}: {PREPARATION_LABELS[label]}"
                for day, label in zip(index, source.to_numpy(), strict=True)
            ],
        }
    )
    codes = frame.pivot(index="year", columns="column", values="code").reindex(
        columns=range(1, 367)
    )
    texts = frame.pivot(index="year", columns="column", values="text").reindex(
        index=codes.index, columns=range(1, 367)
    )
    colors = [PREPARATION_COLORS[key] for key in keys]
    scale = []
    for position, color in enumerate(colors):
        scale += [[position / 4, color], [(position + 1) / 4, color]]
    figure = go.Figure(
        go.Heatmap(
            z=codes.to_numpy(dtype="float64"),
            x=codes.columns,
            y=codes.index,
            text=texts.to_numpy(),
            hovertemplate="%{text}<extra></extra>",
            colorscale=scale,
            zmin=-0.5,
            zmax=3.5,
            showscale=False,
            xgap=0,
            ygap=1,
        )
    )
    for key in keys:  # legend entries; invisible traces carry the colors
        figure.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker={"symbol": "square", "size": 12, "color": PREPARATION_COLORS[key]},
                name=PREPARATION_LABELS[key],
            )
        )
    month_starts = [pd.Timestamp(2000, month, 1).day_of_year for month in range(1, 13)]
    figure.update_xaxes(tickvals=month_starts, ticktext=list(_MONTHS), showgrid=False)
    figure.update_yaxes(autorange="reversed", dtick=5, showgrid=False)
    figure.update_layout(
        template="plotly_white",
        height=max(320, 16 * len(codes.index) + 150),
        margin={"l": 50, "r": 20, "t": 40, "b": 40},
        legend={"orientation": "h", "y": 1.12, "x": 0},
    )
    return figure


def band_temperature_figure(frame):
    """Spatial range of daily means, not daily minimum/maximum air temperature."""
    if frame.empty:
        return empty_figure(
            "No band temperatures – run Prepare under Data → Preparation with catchment elevations."
        )
    figure = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(
            "Daily temperature range across elevation bands",
            "Daily mean temperature by elevation band",
        ),
    )
    for (provider, station), group in frame.groupby(["provider", "station_id"]):
        bands = group.pivot(index="date", columns="lower_m", values="temperature_c").sort_index()
        details = group.drop_duplicates("lower_m").set_index("lower_m").loc[bands.columns]
        complete = bands.notna().all(axis=1)
        cold = bands.min(axis=1).where(complete)
        warm = bands.max(axis=1).where(complete)
        mean = bands.mul(details["area_fraction"], axis=1).sum(axis=1).where(complete)
        name = f"{provider}:{station}"
        figure.add_trace(
            go.Scatter(
                x=bands.index,
                y=mean,
                mode="markers",
                marker={"symbol": "line-ew", "size": 8, "color": "#2a6fdb"},
                error_y={
                    "type": "data",
                    "symmetric": False,
                    "array": warm - mean,
                    "arrayminus": mean - cold,
                    "width": 4,
                    "thickness": 2,
                },
                name=f"{name} range / area-weighted mean",
                customdata=list(zip(cold, warm, strict=True)),
                hovertemplate="%{x|%Y-%m-%d}<br>Mean %{y:.2f} °C"
                "<br>Coldest %{customdata[0]:.2f} °C"
                "<br>Warmest %{customdata[1]:.2f} °C<extra></extra>",
            ),
            row=1,
            col=1,
        )
        labels = [f"{lower:g}–{details.loc[lower, 'upper_m']:g} m" for lower in bands.columns]
        figure.add_trace(
            go.Heatmap(
                x=bands.index,
                y=labels,
                z=bands.to_numpy().T,
                colorscale="RdBu_r",
                zmid=0,
                colorbar={"title": "°C", "len": 0.45, "y": 0.22},
                name=name,
                hoverinfo="skip",
            ),
            row=2,
            col=1,
        )
    figure.add_hline(y=0, line_dash="dot", line_color="gray", row=1, col=1)
    figure.update_yaxes(title_text="Daily mean (°C)", row=1, col=1)
    figure.update_layout(
        height=800,
        template="plotly_white",
        title="Catchment temperature by elevation",
        legend={"orientation": "h", "y": 1.12},
    )
    return figure
