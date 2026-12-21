from threading import Event

import pytest

from kalix.app import create_app, data_page
from kalix.app.data_jobs import DataJobs

from .data import END, START


@pytest.mark.integration
def test_app_layout_has_expected_tabs_and_viewer_controls(context):
    app = create_app(context)
    main_tabs = app.layout().children[1]
    assert main_tabs.value == "data"
    tabs = main_tabs.children
    assert [tab.label for tab in tabs] == [
        "Chart Viewer",
        "Catchment Snowpack",
        "Discharge Model",
        "Data",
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
    _, band_chart, _, swe_chart = output.children
    assert band_chart.children.id == "models-band-temperature"
    assert swe_chart.children.id == "models-swe"
    assert forecast.value == "forecast"
    assert forecast.children.className == "page single"
    assert forecast.children.children.className == "output"
    data_tab = next(tab for tab in tabs if tab.value == "data")
    data_subtabs = data_tab.children.children[0]
    assert data_subtabs.id == "data-subtabs"
    assert data_subtabs.value == "data-stations"
    assert [tab.label for tab in data_subtabs.children] == [
        "Stations",
        "Catchment",
        "Quality",
        "Preparation",
    ]
    stations, history = data_subtabs.children[0].children[2::2]
    assert stations.children.className == "table-wrap"
    assert all(spec.station_id in str(stations.children) for spec in context.catalog.series)
    assert history.children.children == "No fetches recorded yet."


@pytest.mark.integration
def test_data_refresh_actions_are_explicit(context):
    stations, catchment, _, preparation = data_page.layout(context).children[0].children
    for panel, expected in [
        (stations.children[0], ("Sync station data", "Reload station archives")),
        (catchment.children[0], ("Reload catchment sources", "Rebuild from saved data")),
        (preparation.children.children[0], ("Prepare",)),
    ]:
        assert panel.className == "data-action-panel"
        assert all(text in str(panel.children[1]) for text in expected)


@pytest.mark.integration
@pytest.mark.usefixtures("served")
@pytest.mark.parametrize("action", ["data-sync", "data-reload"])
def test_stations_tracker_reports_live_progress_without_preparing(context, monkeypatch, action):
    entered, release = Event(), Event()
    workers = []
    start = DataJobs.start
    sync = context.sync.sync

    def capture(self, *args):
        worker = start(self, *args)
        if worker:
            workers.append(worker)
        return worker

    def blocked_sync(*args, on_series, **kwargs):
        on_series("1 of 4")
        entered.set()
        assert release.wait(5)
        return sync(*args, on_series=on_series, **kwargs)

    def unexpected_catchment(*_):
        pytest.fail("Station actions must not fetch catchment sources")

    monkeypatch.setattr(DataJobs, "start", capture)
    monkeypatch.setattr(context.sync, "sync", blocked_sync)
    monkeypatch.setattr(context.sync.providers["smhi"], "fetch_catchment", unexpected_catchment)
    app = create_app(context)
    client = app.server.test_client()

    def click(button, buttons):
        output = next(
            key
            for key, callback in app.callback_map.items()
            if callback["no_output"] and [item["id"] for item in callback["inputs"]] == buttons
        )
        return client.post(
            "/_dash-update-component",
            json={
                "output": output,
                "outputs": [],
                "inputs": [
                    {"id": item, "property": "n_clicks", "value": int(item == button)}
                    for item in buttons
                ],
                "state": [],
                "changedPropIds": [f"{button}.n_clicks"],
            },
        )

    def poll():
        response = client.post(
            "/_dash-update-component",
            json={
                "output": "..data-job-state.data...data-refresh.data..",
                "outputs": [
                    {"id": "data-job-state", "property": "data"},
                    {"id": "data-refresh", "property": "data"},
                ],
                "inputs": [{"id": "data-job-poll", "property": "n_intervals", "value": 1}],
                "state": [
                    {"id": "data-job-state", "property": "data", "value": None},
                    {"id": "data-refresh", "property": "data", "value": 0},
                ],
                "changedPropIds": ["data-job-poll.n_intervals"],
            },
        )
        assert response.status_code == 200
        return response.get_json()["response"]

    try:
        assert click(action, ["data-sync", "data-reload"]).status_code == 204
        assert entered.wait(5)
        live = poll()["data-job-state"]["data"]
        assert live["active"] == "stations"
        step = live["runs"]["stations"]["steps"][0]
        assert (step["status"], step["detail"]) == ("running", "1 of 4")
        assert (
            click(
                "data-rebuild-catchment", ["data-reload-catchment", "data-rebuild-catchment"]
            ).status_code
            == 204
        )
        assert len(workers) == 1
    finally:
        release.set()
        for worker in workers:
            worker.join(10)

    finished = poll()
    assert finished["data-refresh"]["data"] == 1
    state = finished["data-job-state"]["data"]
    assert state["active"] is None and set(state["runs"]) == {"stations"}
    assert state["runs"]["stations"]["steps"][1]["status"] == "complete"
    ids = [spec.series_id for spec in context.catalog.series]
    assert not context.store.read_long(ids).empty
    assert context.store.read_prepared(ids).empty
    assert context.store.read_window() is None


@pytest.mark.integration
def test_catchment_map_is_responsive(context):
    def components(component):
        yield component
        children = getattr(component, "children", None)
        if children is not None:
            for child in children if isinstance(children, (list, tuple)) else [children]:
                yield from components(child)

    by_id = {
        component.id: component
        for component in components(data_page.layout(context))
        if isinstance(getattr(component, "id", None), str)
    }
    assert by_id["data-stations-map"].responsive is True
    assert "data-map-base" not in by_id
    assert "data-map-layers" not in by_id
    app = create_app(context)
    callback = app.callback_map[
        "..data-catchment-elevation.figure...data-catchment-summary.children"
        "...data-stations-map.figure...data-map-status.children.."
    ]
    assert [item["id"] for item in callback["inputs"]] == [
        "data-subtabs",
        "data-refresh",
    ]
    quality_callback = app.callback_map["..data-series.children...data-coverage.figure.."]
    assert [item["id"] for item in quality_callback["inputs"]] == [
        "data-subtabs",
        "data-refresh",
    ]


@pytest.mark.integration
def test_app_layout_is_rebuilt_per_page_load_with_current_window(synced):
    app = create_app(synced)
    assert callable(app.layout)
    for start in (START, END):
        synced.store.write_window(start, END)
        data_tab = next(tab for tab in app.layout().children[1].children if tab.value == "data")
        subtabs = data_tab.children.children[0]
        history = subtabs.children[0].children[4]
        assert history.children.className == "table-wrap"
        preparation_tab = next(tab for tab in subtabs.children if tab.value == "prep")
        picker = preparation_tab.children.children[0].children[1].children[0]
        assert picker.id == "prep-range"
        assert (picker.start_date, picker.end_date) == (start, END)
        assert (picker.min_date_allowed, picker.max_date_allowed) == (START, END)


@pytest.mark.integration
def test_data_page_tables_after_sync(synced):
    rows, coverage = data_page.refresh(synced)
    assert len(rows) == 4 and {row["Error"] for row in rows} == {""}
    assert {row["Status"] for row in data_page.ingest_rows(synced)} == {"ok"}
    assert coverage.data[0].type == "heatmap"


@pytest.mark.integration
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

    figure = data_page.refresh_station_map(synced)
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
