import json
import shutil
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from conftest import (
    Clock,
    Routes,
    copy_project_catalog,
    daily_rows,
    fixture_bytes,
    hydro_csv,
    make_smhi_provider,
    metobs_csv,
    serve_forecasts,
)

from kalix.app import create_app, data_page, prep_page, snow_page, viewer
from kalix.app.figures import (
    SeriesView,
    coverage_figure,
    gap_figure,
    snow_figure,
    timeseries_figure,
)
from kalix.app.prep_page import run_preparation, settings_text, update_prep
from kalix.cli import main
from kalix.context import open_context
from kalix.core.config import load_config
from kalix.services import (
    SnowRequest,
    default_snow_period,
    default_window,
    preparation_gaps,
    preparation_source,
    prepare_all,
    prepared_view_frame,
    run_snow_model,
    sync_and_prepare,
    windowed_coverage,
)

START, END = "2024-05-01", "2025-08-31"


def seasonal(offset: float) -> list[float]:
    index = pd.date_range(START, END, freq="D")
    return list(np.round(3 - 14 * np.cos(2 * np.pi * (index.day_of_year - 15) / 365) + offset, 1))


def serve_app_data(project, routes):
    serve_forecasts(project, routes)
    n = len(pd.date_range(START, END))
    for station, name, offset in (("179960", "Nikkaluokta A", 0.0), ("178970", "Tarfala A", -6.0)):
        content = metobs_csv(
            station, name, "Lufttemperatur", daily_rows(START, seasonal(offset), "Y")
        )
        routes[f"2/station/{station}/period/corrected-archive/data.csv"] = content
        routes[f"2/station/{station}/period/latest-months/data.csv"] = content
    precip = metobs_csv(
        "179960",
        "Nikkaluokta A",
        "Nederbördsmängd",
        daily_rows(START, [1.5] * n, "G"),
        window_end_hour=6,
    )
    routes["5/station/179960/period/corrected-archive/data.csv"] = precip
    routes["5/station/179960/period/latest-months/data.csv"] = precip
    routes["1/station/1456/period/corrected-archive/data.csv"] = hydro_csv(
        "1456", daily_rows(START, [20.0] * n, "G")
    )
    routes["2/station/178970.json"] = fixture_bytes("station_metobs_tarfala_temperature.json")
    routes["1/station/1456.json"] = fixture_bytes("station_hydroobs_kaalasjarvi.json")


@pytest.fixture
def served(project, routes):
    serve_app_data(project, routes)
    return routes


@pytest.fixture
def context(project, smhi, served):
    context = open_context(project, providers={"smhi": smhi})
    yield context
    context.close()


@pytest.fixture(scope="module")
def synced_snapshot(tmp_path_factory):
    project = copy_project_catalog(tmp_path_factory.mktemp("synced-app"))
    routes = Routes()
    serve_app_data(project, routes)
    provider = make_smhi_provider(routes, Clock())
    context = open_context(project, providers={"smhi": provider})
    try:
        reports, prepared = sync_and_prepare(context, context.catalog.series)
        assert all(report.ok for report in reports), [report.summary() for report in reports]
        assert prepared
    finally:
        # Close DuckDB before copying so committed changes are in the database file.
        context.close()
    return context.config.data_dir


@pytest.fixture
def synced(project, smhi, synced_snapshot):
    config = load_config(project)
    # Each test can change its own observations, preparation window, and derived data.
    shutil.copytree(synced_snapshot, config.data_dir)
    context = open_context(config=config, providers={"smhi": smhi})
    try:
        yield context
    finally:
        context.close()


def test_app_layout_has_expected_tabs_and_viewer_controls(context):
    app = create_app(context)
    tabs = app.layout().children[1].children
    assert [tab.label for tab in tabs] == [
        "Chart Viewer",
        "Catchment Snowpack",
        "Data preparation",
        "Data & Sync",
    ]
    subtabs = tabs[0].children
    assert subtabs.id == "viewer-subtabs"
    assert subtabs.value == "source-data"
    assert [tab.label for tab in subtabs.children] == ["Source Data", "Models", "Forecast"]
    source_data, models, forecast = subtabs.children
    assert source_data.value == "source-data"
    controls, output = source_data.children.children
    assert controls.children[1].id == "viewer-series"
    assert controls.children[3].id == "viewer-period"
    assert output.children.children.id == "viewer-graph"
    assert models.value == "models"
    assert models.children.className == "page"
    controls, output = models.children.children
    assert controls.className == "controls"
    assert controls.children[1].id == "models-period"
    assert output.className == "output"
    _, band_chart = output.children
    assert band_chart.children.id == "models-band-temperature"
    assert forecast.value == "forecast"
    assert forecast.children.className == "page single"
    assert forecast.children.children.className == "output"


def test_preparation_persists_catchment_band_temperatures(context, served):
    from datetime import UTC, datetime

    from kalix.core.models import CatchmentElevation

    # The generic CSV fixture gives every weather station the same elevation.
    for url, content in served.responses.items():
        if "/station/179960/" in url and isinstance(content, bytes):
            served.responses[url] = content.replace(b";1143.653;", b";500;")
    data_page.run_sync(context, archive=False)
    store = context.store
    before = store.read_long([spec.series_id for spec in context.catalog.series])
    store.save_catchment_elevation(
        CatchmentElevation(
            provider="smhi",
            station_id="1456",
            band_edges_m=(0, 500, 1000, 1500),
            area_fractions=(0.2, 0.5, 0.3),
            min_m=100,
            mean_m=800,
            median_m=800,
            max_m=1490,
            area_km2=100,
            cell_count=100,
            void_cells=0,
            source="test",
            sha256="dem",
            catchment_sha256="boundary",
            fetched_at=datetime.now(UTC),
        )
    )
    reports = prepare_all(context, START, END)
    assert "daily band values" in reports[0].summary()
    bands = store.read_band_temperatures()
    assert len(bands) == len(pd.date_range(START, END)) * 3
    assert bands["temperature_c"].notna().all()
    assert set(bands["low_source"]) == {"observed"}
    prepare_all(context, "2024-06-01", "2024-08-31")
    bands = store.read_band_temperatures()
    assert bands["date"].min() == pd.Timestamp("2024-06-01")
    assert bands["date"].max() == pd.Timestamp("2024-08-31")
    from kalix.app.models_page import update_band_temperatures

    chart = update_band_temperatures(context, "2024-06-02", "2024-06-03")
    assert len(chart.data) == 2
    assert len(chart.data[0].x) == 2
    pd.testing.assert_frame_equal(
        before, store.read_long([spec.series_id for spec in context.catalog.series])
    )


def test_data_refresh_actions_are_explicit(context):
    layout = str(data_page.layout(context))
    assert "Sync station data" in layout
    assert "Reload all source data" in layout
    assert "Keeps existing records" in layout
    assert "data-archive" not in layout
    app = create_app(context)
    callback = app.callback_map[
        "..data-sync-output.children...data-catchment-output.children...data-refresh.data.."
    ]
    assert [item["id"] for item in callback["inputs"]] == [
        "data-sync",
        "data-reload",
        "data-rebuild-catchment",
    ]


def test_catchment_map_is_responsive_and_empty_log_is_hidden(context):
    from kalix.app import CSS

    def components(component):
        yield component
        children = getattr(component, "children", None)
        if children is not None:
            for child in children if isinstance(children, (list, tuple)) else [children]:
                yield from components(child)

    by_id = {
        component.id: component
        for component in components(data_page.layout(context))
        if getattr(component, "id", None)
    }
    assert by_id["data-stations-map"].responsive is True
    assert "data-map-base" not in by_id
    assert "data-map-layers" not in by_id
    app = create_app(context)
    callback = app.callback_map[
        "..data-stations.children...data-stations-map.figure...data-map-status.children.."
    ]
    assert [item["id"] for item in callback["inputs"]] == [
        "data-refresh",
    ]
    assert by_id["data-catchment-output"].children is None
    assert "#data-catchment-output:empty { display:none; }" in CSS


def test_app_layout_is_rebuilt_per_page_load_with_current_window(context):
    app = create_app(context)
    assert callable(app.layout)
    for start in (START, END):
        context.store.write_window(start, END)
        preparation_tab = app.layout().children[1].children[2]
        picker = preparation_tab.children.children[3].children[0]
        assert picker.id == "prep-range"
        assert (picker.start_date, picker.end_date) == (start, END)


def test_viewer_shows_empty_hint_before_sync_and_series_after(context):
    ids = [spec.series_id for spec in context.catalog.series]
    empty = viewer.update_viewer(context, ids, START, END)
    assert "Not prepared yet" in empty.layout.annotations[0].text
    assert "catchment data left untouched" in data_page.run_sync(context, archive=False)
    hint = viewer.update_viewer(context, ids, START, END)
    assert "Not prepared yet" in hint.layout.annotations[0].text
    prepare_all(context, START, END)
    figure = viewer.update_viewer(context, ids, START, END)
    names = [trace.name for trace in figure.data]
    assert "Tarfala A – Temperature" in names
    assert "Please" in viewer.update_viewer(context, [], START, END).layout.annotations[0].text


def test_viewer_shows_only_prepared_window_and_full_range_button(synced):
    assert viewer.full_range(synced) is None
    prepare_all(synced, "2024-06-01", "2025-03-31")
    assert viewer.full_range(synced) == ("2024-06-01", "2025-03-31")
    specs = list(synced.catalog.series)
    frame = prepared_view_frame(synced, specs, "2024-01-01", "2026-01-01")
    assert frame.index.min() == pd.Timestamp("2024-06-01")
    assert frame.index.max() == pd.Timestamp("2025-03-31")
    assert not any(column.endswith("_quality") and "temperature" in column for column in frame)
    assert prepared_view_frame(synced, specs, "2025-06-01", "2025-07-01").empty
    layout = str(viewer.layout(synced))
    assert "viewer-full-range" in layout


def test_snow_model_runs_with_defaults_and_reports_gaps(synced):
    warmup, start, end = default_snow_period(synced)
    assert (warmup, start, end) == ("2024-05-01", "2024-09-01", "2025-08-31")
    figure, messages, stored = snow_page.update_snow(
        synced,
        start,
        end,
        warmup,
        [0.5, 0.5],
        3,
        -1,
        1,
        0,
        "2, 3, 5",
        "0.75/0.25; 0.5/0.5; 0.25/0.75",
    )
    assert stored is not None and "combined_swe_mm" in stored["csv"]
    assert (
        stored["metadata"]["series"]["tarfala_temperature_c"]
        == "smhi:178970:air_temperature_daily_mean"
    )
    assert any(trace.name == "Kaalasjärvi – Discharge" for trace in figure.data)
    assert "Convergence" in str(messages)
    json.dumps(stored["metadata"], default=str)

    outcome = run_snow_model(
        synced,
        SnowRequest("2024-04-01", "2024-09-01", "2025-08-31", {"nikkaluokta": 1, "tarfala": 1}),
    )
    assert outcome.result is None and "Missing forcing" in outcome.error
    assert "available from 2024-05-01" in outcome.error


def test_snow_weights_are_normalized_and_bad_input_reported(synced):
    outcome = run_snow_model(
        synced,
        SnowRequest("2024-05-01", "2024-09-01", "2025-08-31", {"nikkaluokta": 2, "tarfala": 2}),
    )
    assert outcome.error is None and "normalized" in outcome.notices[0]
    _, messages, stored = snow_page.update_snow(
        synced, "2024-09-01", "2025-08-31", "2024-05-01", [0.5, 0.5], 3, -1, 1, 0, "zwei", "0.5/0.5"
    )
    assert stored is None and "Invalid" in str(messages)
    assert snow_page.parse_weight_sets("0.75/0.25; 0.5/0.5") == ((0.75, 0.25), (0.5, 0.5))


def test_data_page_tables_after_sync(synced):
    rows, coverage, ingests = data_page.refresh(synced)
    assert len(rows) == 4 and {row["Error"] for row in rows} == {""}
    assert {row["Status"] for row in ingests} == {"ok"}
    assert coverage.data[0].type == "heatmap"


def test_figure_builders_handle_units_and_empty_input():
    index = pd.date_range("2024-01-01", periods=3, freq="D")
    frame = pd.DataFrame(
        {"a": [1.0, None, 3.0], "a_quality": ["G", None, "Y"], "b": [5.0, 6.0, 7.0]}, index=index
    )
    figure = timeseries_figure(frame, [SeriesView("a", "A", "°C"), SeriesView("b", "B", "mm")])
    assert len(figure.data) == 2 and figure.data[1].yaxis == "y2"
    assert figure.data[0].connectgaps is False
    assert "No data" in timeseries_figure(frame.iloc[0:0], []).layout.annotations[0].text
    assert "No" in snow_figure(pd.DataFrame(), {}).layout.annotations[0].text
    assert "sync" in coverage_figure(pd.DataFrame(), {}).layout.annotations[0].text


def test_cli_init_sync_status_export(project, smhi, served, monkeypatch, capsys):
    import kalix.cli

    monkeypatch.setattr(
        kalix.cli, "open_context", lambda root: open_context(root, providers={"smhi": smhi})
    )
    root = ["--root", str(project)]
    assert main([*root, "init"]) == 0
    assert main([*root, "sync"]) == 0
    output = capsys.readouterr().out
    assert "Forecast Nikkaluokta A" in output and "Forecast Tarfala A" in output
    assert "Prepared nikkaluokta_temperature_c" in output
    forecast_calls = sum("snow1g" in url for url in served.calls)
    assert forecast_calls == 2
    assert main([*root, "sync", "--series", "nikkaluokta_temperature_c"]) == 0
    assert sum("snow1g" in url for url in served.calls) == forecast_calls
    assert main([*root, "status"]) == 0
    target = project / "exports" / "kalix.csv"
    assert main([*root, "export", str(target), "--series", "tarfala_temperature_c"]) == 0
    exported = pd.read_csv(target, index_col="date")
    assert list(exported.columns) == [
        "tarfala_temperature_c",
        "tarfala_temperature_c_quality",
        "tarfala_temperature_c_missing",
    ]
    assert main([*root, "export", str(project / "x.txt")]) == 2
    assert main([*root, "sync", "--series", "unknown"]) == 1


def test_cli_forecast_failure_reports_error_without_losing_observations(
    project, smhi, served, monkeypatch, capsys
):
    import kalix.cli

    for url in list(served.responses):
        if "snow1g" in url:
            served[url] = 503
    monkeypatch.setattr(
        kalix.cli, "open_context", lambda root: open_context(root, providers={"smhi": smhi})
    )
    assert main(["--root", str(project), "sync"]) == 1
    output = capsys.readouterr().out
    assert "Forecast Nikkaluokta A (179960): FAILED" in output
    assert "Prepared nikkaluokta_temperature_c" in output
    context = open_context(project, providers={"smhi": smhi})
    try:
        assert not context.store.read_frame(context.catalog.series).empty
    finally:
        context.close()


def test_station_table_and_map_after_sync(synced):
    records = data_page.station_records(synced)
    assert len(records) == 3  # one per configured station, not per series
    by_id = {record["station_id"]: record for record in records}
    tarfala = by_id["178970"]
    assert tarfala["elevation_m"] == pytest.approx(1143.653)
    assert tarfala["measuring_height_m"] == pytest.approx(2.0)
    assert tarfala["owner"] == "SMHI" and tarfala["network"] == "CORE"
    assert tarfala["active"] is True
    kaalas = by_id["1456"]
    assert kaalas["catchment_name"] == "KALIXÄLVEN"
    assert kaalas["catchment_area_km2"] == pytest.approx(1472.5)
    assert kaalas["parameters"] == "Discharge (daily mean)"
    assert by_id["179960"]["parameters"] == (
        "Air temperature (daily mean), Precipitation (daily sum)"
    )

    rows = data_page.station_rows(records)
    kaalas_row = next(row for row in rows if row["ID"] == "1456")
    assert kaalas_row["Latitude"] == "67.7445" and kaalas_row["Active"] == "Yes"
    assert kaalas_row["Catchment"] == "KALIXÄLVEN" and kaalas_row["Area (km²)"] == "1472.5"

    table, figure = data_page.refresh_stations(synced)
    tbody = table.children.children[1]  # Table → [Thead, Tbody]
    assert len(tbody.children) == 3
    assert {trace.type for trace in figure.data} == {"scattermap"}
    assert sorted(trace.name for trace in figure.data) == ["Discharge station", "Weather station"]
    colors = {trace.name: trace.marker.color for trace in figure.data}
    assert colors["Discharge station"] != colors["Weather station"]
    assert sum(len(trace.lat) for trace in figure.data) == 3
    river = next(trace for trace in figure.data if trace.name == "Discharge station")
    assert (
        "Discharge station" in river.hovertext[0] and "Discharge (daily mean)" in river.hovertext[0]
    )


def test_station_map_without_coordinates_shows_hint():
    from kalix.app.figures import station_map_figure

    figure = station_map_figure([{"name": "X", "station_id": "1", "latitude": None}])
    assert figure.layout.annotations[0].text.startswith("No station coordinates")


def test_winter_presets_start_with_the_current_winter():
    from datetime import date

    from kalix.app.viewer import winter_presets

    presets = winter_presets(date(2026, 12, 17))
    assert [preset.label for preset in presets] == [
        "Winter 2026/27 (current)",
        "Winter 2025/26",
        "Winter 2024/25",
        "Winter 2023/24",
        "Winter 2022/23",
        "Winter 2021/22",
    ]
    assert (presets[0].start, presets[0].end) == ("2026-08-01", "2027-07-31")
    assert (presets[-1].start, presets[-1].end) == ("2021-08-01", "2022-07-31")


def test_winter_presets_before_august_use_the_winter_still_running():
    from datetime import date

    from kalix.app.viewer import winter_presets

    presets = winter_presets(date(2026, 3, 15))
    assert presets[0].label == "Winter 2025/26 (current)"
    assert presets[1].label == "Winter 2024/25"


@pytest.mark.parametrize("day", [1, 15, 31])
def test_winter_presets_in_august_show_the_current_winter(day):
    from datetime import date

    from kalix.app.viewer import winter_presets

    presets = winter_presets(date(2026, 8, day))
    assert presets[0].label == "Winter 2026/27 (current)"
    assert presets[1].label == "Winter 2025/26"
    assert (presets[0].start, presets[0].end) == ("2026-08-01", "2027-07-31")


def test_winter_presets_on_july_31_keep_the_previous_winter_current():
    from datetime import date

    from kalix.app.viewer import winter_presets

    presets = winter_presets(date(2026, 7, 31))
    assert presets[0].label == "Winter 2025/26 (current)"
    assert (presets[0].start, presets[0].end) == ("2025-08-01", "2026-07-31")


NIKKALUOKTA = "nikkaluokta_temperature_c"
TARFALA = "tarfala_temperature_c"


def _delete_days(context, alias: str, start: str, end: str) -> None:
    """Remove stored observations to create gaps; preparation is then rebuilt by hand."""
    series_id = context.catalog.by_alias(alias).series_id
    context.store._con.execute(
        "DELETE FROM observations WHERE series_id = ? AND label_date BETWEEN ? AND ?",
        [series_id, start, end],
    )


def _relax_overlap(context, days: int = 20) -> None:
    """The synthetic fixture spans two years, so the offset model needs a lower overlap."""
    preparation = replace(context.catalog.preparation, min_overlap_days=days)
    context.config = replace(
        context.config, catalog=replace(context.catalog, preparation=preparation)
    )


def test_preparation_fills_gaps_by_interpolation_regression_or_not_at_all(synced):
    _relax_overlap(synced)
    # Both stations miss 10–11 May: interpolated. Only Nikkaluokta misses 10–19 July: regressed
    # on Tarfala. Both miss 20–30 May: no donor and too long to interpolate: stays open.
    _delete_days(synced, NIKKALUOKTA, "2024-05-10", "2024-05-11")
    _delete_days(synced, TARFALA, "2024-05-10", "2024-05-11")
    _delete_days(synced, NIKKALUOKTA, "2024-07-10", "2024-07-19")
    _delete_days(synced, NIKKALUOKTA, "2024-05-20", "2024-05-30")
    _delete_days(synced, TARFALA, "2024-05-20", "2024-05-30")
    reports = prepare_all(synced)
    assert [report.alias for report in reports] == [NIKKALUOKTA, TARFALA]
    assert reports[0].interpolated_days == 2
    assert reports[0].regression_days == 10
    assert reports[0].missing_days == 11

    source = preparation_source(synced, NIKKALUOKTA)
    assert source["2024-05-10"] == "interpolated"
    assert source["2024-07-15"] == "regression"
    assert source["2024-05-25"] == "missing"
    assert source.index.max() == pd.Timestamp("2025-08-31")

    series_id = synced.catalog.by_alias(NIKKALUOKTA).series_id
    prepared = synced.store.read_prepared([series_id])
    regressed = prepared[prepared["source"] == "regression"]
    assert regressed["donor_series_id"].eq("smhi:178970:air_temperature_daily_mean").all()
    assert regressed["uncertainty"].notna().all()
    observed = prepared[prepared["source"] == "observed"].set_index("label_date")["value"]
    raw = synced.store.read_long([series_id]).set_index("label_date")["value"]
    assert (observed == raw.reindex(observed.index)).all()

    gaps = preparation_gaps(synced, NIKKALUOKTA)
    assert gaps["outcome"].tolist() == ["fully filled", "open", "fully filled"]


def test_snow_model_uses_prepared_temperatures_by_default(synced):
    # Both stations miss two days, so Tarfala can only be interpolated.
    _delete_days(synced, TARFALA, "2024-05-10", "2024-05-11")
    _delete_days(synced, NIKKALUOKTA, "2024-05-10", "2024-05-11")
    prepare_all(synced)
    weights = {"nikkaluokta": 0.5, "tarfala": 0.5}
    prepared = run_snow_model(
        synced, SnowRequest("2024-05-01", "2024-09-01", "2025-08-31", weights)
    )
    assert prepared.error is None
    forcing = prepared.result.metadata["forcing"]
    assert forcing["temperature_source"] == "prepared"
    assert forcing["sources"][TARFALA]["interpolated"] == 2
    assert any("interpolated" in notice for notice in prepared.notices)

    raw = run_snow_model(
        synced,
        SnowRequest("2024-05-01", "2024-09-01", "2025-08-31", weights, use_prepared=False),
    )
    assert raw.result is None and "Missing forcing" in raw.error
    assert "2024-05-10" in raw.error


def test_preparation_tab_functions_show_summary_gaps_and_fits(synced):
    _relax_overlap(synced)
    _delete_days(synced, NIKKALUOKTA, "2024-07-10", "2024-07-19")
    assert "Prepared" in run_preparation(synced, "2024-01-01", "2025-12-31")
    raw, prepared, summary, figure, gaps, fits = update_prep(synced, NIKKALUOKTA)
    assert len(raw.data) == 1 and len(prepared.data) == 1
    assert {trace.name for trace in figure.data} >= {"observed", "donor model"}
    assert not figure.layout.title.text
    assert "Nikkaluokta" in str(summary)
    assert "interpolation up to" in settings_text(synced.catalog.preparation)
    model = prep_page.model_rows(synced, NIKKALUOKTA)
    assert len(model) == 1 and model[0]["Status"] == "fitted"
    assert len(fits) == 2  # model table and offset curve
    assert prep_page.gap_rows(synced, NIKKALUOKTA)[0]["Outcome"] == "fully filled"
    app = create_app(synced)
    assert len(app.layout().children[1].children) == 4


def test_snow_page_source_switch_is_passed_to_the_model(synced):
    _delete_days(synced, TARFALA, "2024-05-10", "2024-05-11")
    _delete_days(synced, NIKKALUOKTA, "2024-05-10", "2024-05-11")
    prepare_all(synced)
    args = ("2024-09-01", "2025-08-31", "2024-05-01", [0.5, 0.5], 3, -1, 1, 0)
    scenarios = ("2, 3, 5", "0.75/0.25; 0.5/0.5; 0.25/0.75")
    _, _, stored = snow_page.update_snow(synced, *args, *scenarios, "prepared")
    assert stored is not None and stored["metadata"]["forcing"]["temperature_source"] == "prepared"
    _, messages, stored = snow_page.update_snow(synced, *args, *scenarios, "raw")
    assert stored is None and "Missing forcing" in str(messages)


def test_preparation_window_cuts_data_and_is_reused(synced):
    _relax_overlap(synced)
    reports = prepare_all(synced, "2024-06-01", "2024-10-31")
    assert reports
    series_id = synced.catalog.by_alias(NIKKALUOKTA).series_id
    prepared = synced.store.read_prepared([series_id])
    assert prepared["label_date"].min() >= pd.Timestamp("2024-06-01")
    assert prepared["label_date"].max() <= pd.Timestamp("2024-10-31")
    assert synced.store.read_window() == (pd.Timestamp("2024-06-01"), pd.Timestamp("2024-10-31"))
    # A second call without arguments reuses the stored window.
    prepare_all(synced)
    again = synced.store.read_prepared([series_id])
    assert again["label_date"].max() <= pd.Timestamp("2024-10-31")
    assert synced.store.read_window()[0] == pd.Timestamp("2024-06-01")
    # Observations are untouched.
    assert synced.store.read_long([series_id])["label_date"].min() < pd.Timestamp("2024-06-01")


def test_preparation_window_validation(synced):
    assert "Error" in run_preparation(synced, "2024-06-01", "2024-01-01")
    assert "Error" in run_preparation(synced, None, None)
    assert "Error" in run_preparation(synced, "1990-01-01", "1990-02-01")
    assert synced.store.read_window() is None  # nothing stored after a failure


def test_default_window_is_common_overlap(synced):
    start, end = default_window(synced)
    table = synced.store.series_table()
    assert start == table["first_date"].max() and end == table["last_date"].min()
    assert prep_page.window_dates(synced) == (f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}")


def test_windowed_coverage_uses_prepared_temperatures_and_raw_rest(synced):
    _relax_overlap(synced)
    _delete_days(synced, NIKKALUOKTA, "2024-07-10", "2024-07-19")
    assert windowed_coverage(synced)[0].empty  # nothing prepared yet
    prepare_all(synced, "2024-01-01", "2025-06-30")
    frame, yearly = windowed_coverage(synced)
    assert frame.index.min() == pd.Timestamp("2024-01-01")
    assert frame.index.max() == pd.Timestamp("2025-06-30")
    assert frame.loc["2024-07-12", NIKKALUOKTA] == frame.loc["2024-07-12", NIKKALUOKTA]  # filled
    raw = synced.store.read_frame(list(synced.catalog.series), "2024-01-01", "2025-06-30")
    assert raw.loc["2024-07-12", NIKKALUOKTA] != raw.loc["2024-07-12", NIKKALUOKTA]  # NaN raw
    precipitation = synced.catalog.snow.precipitation
    assert frame[precipitation].equals(raw[precipitation])
    assert yearly.index.max().year == 2025


def test_snow_model_rejects_dates_outside_the_window(synced):
    prepare_all(synced, "2024-05-01", "2025-08-31")
    weights = {"nikkaluokta": 0.5, "tarfala": 0.5}
    outcome = run_snow_model(synced, SnowRequest("2024-04-01", "2024-09-01", "2025-08-31", weights))
    assert outcome.result is None and "2024-05-01" in outcome.error
    outcome = run_snow_model(synced, SnowRequest("2024-05-01", "2024-09-01", "2025-09-30", weights))
    assert outcome.result is None and "2025-08-31" in outcome.error
    warmup, _, end = default_snow_period(synced)
    assert "2024-05-01" <= warmup and end <= "2025-08-31"
    assert (
        run_snow_model(synced, SnowRequest("2024-05-01", "2024-09-01", "2025-08-31", weights)).error
        is None
    )


def test_prep_series_dropdown_includes_untouched_series(synced):
    precipitation = synced.catalog.snow.precipitation
    layout = str(prep_page.layout(synced))
    assert precipitation in layout and "kaalasjarvi_discharge_m3_s" in layout
    prepare_all(synced, "2024-06-01", "2025-05-31")
    _, _, _, figure, gaps, fits = update_prep(synced, precipitation)
    assert len(figure.data) > 1 and fits == ""
    source = preparation_source(synced, precipitation)
    assert source.index.min() >= pd.Timestamp("2024-06-01")
    assert source.index.max() <= pd.Timestamp("2025-05-31")
    assert set(source) <= {"observed", "missing"}


def _click(label: str, year: int, z: float) -> dict:
    return {"points": [{"x": year, "y": label, "z": z}]}


def test_gap_popup_shows_both_temperature_stations_raw_and_prepared(synced):
    _relax_overlap(synced)
    # An open gap (both stations, nothing to fill it) and a short one that gets filled.
    for alias in (NIKKALUOKTA, TARFALA):
        _delete_days(synced, alias, "2024-07-10", "2024-07-19")
    _delete_days(synced, NIKKALUOKTA, "2024-07-03", "2024-07-04")
    prepare_all(synced, "2024-01-01", "2025-06-30")
    label = synced.catalog.by_alias(NIKKALUOKTA).display_label
    labels = {synced.catalog.by_alias(a).display_label for a in (NIKKALUOKTA, TARFALA)}
    for prepared in (False, True):
        visible, title, children = prep_page.show_gap_detail(
            synced, _click(label, 2024, 97.0), prepared=prepared
        )
        assert visible and "2024" in title
        figure = children[0].figure
        assert labels <= {trace.name for trace in figure.data}  # both stations, one has the gap
        assert figure.layout.shapes  # shaded gap
        start, end = figure.layout.xaxis.range
        assert (pd.Timestamp(end) - pd.Timestamp(start)).days >= 30
    # The prepared view marks the filled days.
    assert {trace.name for trace in figure.data} & {"interpolated", "donor model"}


def test_gap_popup_ignores_complete_or_unknown_cells(context):
    label = context.catalog.by_alias(NIKKALUOKTA).display_label
    assert (
        prep_page.show_gap_detail(context, _click(label, 2024, 100.0), prepared=False)[0] is False
    )
    assert prep_page.show_gap_detail(context, None, prepared=False)[0] is False
    assert prep_page.show_gap_detail(context, _click("?", 2024, 50.0), prepared=False)[0] is False


def test_gap_popup_for_non_temperature_series_adds_it(synced):
    precipitation = synced.catalog.snow.precipitation
    _delete_days(synced, precipitation, "2024-07-10", "2024-07-12")
    label = synced.catalog.by_alias(precipitation).display_label
    visible, _, children = prep_page.show_gap_detail(
        synced, _click(label, 2024, 99.0), prepared=False
    )
    assert visible and len(children[0].figure.layout.annotations) == 3  # one subplot each


def test_gap_figure_without_data_is_empty():
    window = (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-02-01"))
    figure = gap_figure(pd.DataFrame({"a": []}), window, [SeriesView("a", "A", "°C")], "a")
    assert not figure.data


def _day_click(day: str) -> dict:
    """Click on the "Verlauf je Tag" heatmap: x = day on a leap-year axis, y = year."""
    stamp = pd.Timestamp(day)
    return {
        "points": [{"x": pd.Timestamp(2000, stamp.month, stamp.day).day_of_year, "y": stamp.year}]
    }


def test_day_heatmap_click_opens_gap_popup(synced):
    _relax_overlap(synced)
    for alias in (NIKKALUOKTA, TARFALA):
        _delete_days(synced, alias, "2024-07-10", "2024-07-19")
    _delete_days(synced, NIKKALUOKTA, "2024-07-03", "2024-07-04")
    prepare_all(synced, "2024-01-01", "2025-06-30")
    labels = {synced.catalog.by_alias(a).display_label for a in (NIKKALUOKTA, TARFALA)}
    source = preparation_source(synced, NIKKALUOKTA)
    for day in ("2024-07-03", "2024-07-12"):  # filled by the model / still open
        assert source.loc[day] != "observed"
        visible, title, children = prep_page.show_day_gap_detail(
            synced, _day_click(day), NIKKALUOKTA
        )
        assert visible and "gap" in title
        figure = children[0].figure
        assert labels <= {trace.name for trace in figure.data}
        # One shaded interval (drawn once per subplot): exactly the clicked gap.
        assert len({(s.x0, s.x1) for s in figure.layout.shapes}) == 1
    # An observed day opens nothing.
    assert prep_page.show_day_gap_detail(synced, _day_click("2024-09-01"), NIKKALUOKTA)[0] is False
    assert prep_page.show_day_gap_detail(synced, None, NIKKALUOKTA)[0] is False


def test_heatmap_day_maps_leap_axis_to_calendar_day():
    # Day 61 on the leap-year axis is 1 March in 2023 and 1 March in 2024, but 29 Feb has no
    # cell in a non-leap year.
    assert prep_page.heatmap_day({"points": [{"x": 61, "y": 2023}]}) == pd.Timestamp("2023-03-01")
    assert prep_page.heatmap_day({"points": [{"x": 60, "y": 2024}]}) == pd.Timestamp("2024-02-29")
    assert prep_page.heatmap_day({"points": [{"x": 60, "y": 2023}]}) is None
    assert prep_page.heatmap_day({"points": []}) is None
