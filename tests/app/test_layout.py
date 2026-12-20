from unittest.mock import Mock

import pytest

from kalix.app import create_app, data_page

from .data import END, START


@pytest.mark.integration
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
    _, band_chart, _, swe_chart = output.children
    assert band_chart.children.id == "models-band-temperature"
    assert swe_chart.children.id == "models-swe"
    assert forecast.value == "forecast"
    assert forecast.children.className == "page single"
    assert forecast.children.children.className == "output"


@pytest.mark.integration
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


@pytest.mark.integration
@pytest.mark.parametrize(
    ("action", "output_id", "archive"),
    [
        ("data-sync", "data-sync-output", False),
        ("data-reload", "data-sync-output", True),
        ("data-rebuild-catchment", "data-catchment-output", None),
    ],
)
def test_data_actions_only_update_their_own_log(context, monkeypatch, action, output_id, archive):
    sync = Mock(return_value="Station sync log")
    rebuild = Mock(return_value="Catchment rebuild log")
    monkeypatch.setattr(data_page, "run_sync", sync)
    monkeypatch.setattr(data_page, "run_rebuild_catchments", rebuild)
    app = create_app(context)
    response = app.server.test_client().post(
        "/_dash-update-component",
        json={
            "output": (
                "..data-sync-output.children...data-catchment-output.children...data-refresh.data.."
            ),
            "outputs": [
                {"id": "data-sync-output", "property": "children"},
                {"id": "data-catchment-output", "property": "children"},
                {"id": "data-refresh", "property": "data"},
            ],
            "inputs": [
                {"id": item, "property": "n_clicks", "value": int(item == action)}
                for item in ("data-sync", "data-reload", "data-rebuild-catchment")
            ],
            "state": [{"id": "data-refresh", "property": "data", "value": 4}],
            "changedPropIds": [f"{action}.n_clicks"],
        },
    )
    assert response.status_code == 200
    expected_log = rebuild.return_value if archive is None else sync.return_value
    assert response.get_json()["response"] == {
        output_id: {"children": expected_log},
        "data-refresh": {"data": 5},
    }
    if archive is None:
        rebuild.assert_called_once_with(context)
        sync.assert_not_called()
    else:
        sync.assert_called_once_with(context, archive)
        rebuild.assert_not_called()


@pytest.mark.integration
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


@pytest.mark.integration
def test_app_layout_is_rebuilt_per_page_load_with_current_window(context):
    app = create_app(context)
    assert callable(app.layout)
    for start in (START, END):
        context.store.write_window(start, END)
        preparation_tab = app.layout().children[1].children[2]
        picker = preparation_tab.children.children[3].children[0]
        assert picker.id == "prep-range"
        assert (picker.start_date, picker.end_date) == (start, END)


@pytest.mark.integration
def test_data_page_tables_after_sync(synced):
    rows, coverage, ingests = data_page.refresh(synced)
    assert len(rows) == 4 and {row["Error"] for row in rows} == {""}
    assert {row["Status"] for row in ingests} == {"ok"}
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
