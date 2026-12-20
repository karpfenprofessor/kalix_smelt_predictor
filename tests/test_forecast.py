import copy
import json
from dataclasses import replace

import pandas as pd
import pytest
from conftest import forecast_json
from duckdb import ConstraintException

from kalix.app import create_app, models_page
from kalix.app.figures import forecast_figure
from kalix.app.viewer import winter_presets
from kalix.context import open_context
from kalix.core.config import ForecastLocation, parse_catalog
from kalix.providers.base import ProviderError
from kalix.providers.smhi.forecast import (
    PARAMETERS,
    SmhiForecastProvider,
    forecast_url,
    parse_forecast,
)
from kalix.services import forecast_frame, sync_and_prepare
from kalix.storage import RawArchive, TimeSeriesStore
from kalix.sync import SyncService

LOCATION = ForecastLocation("179960", "Nikkaluokta A", 19.021199, 67.852698)
TARFALA = ForecastLocation("178970", "Tarfala A", 18.610118, 67.912350)


def route_url(location):
    return forecast_url(location) + "?parameters=" + ",".join(PARAMETERS)


def test_catalog_forecast_locations():
    catalog = parse_catalog("""
[[forecasts]]
station = "179960"
name = "Nikkaluokta A"
longitude = 19.021199
latitude = 67.852698
""")
    assert catalog.forecasts == (LOCATION,)
    assert parse_catalog("").forecasts == ()
    with pytest.raises(ValueError):
        ForecastLocation("x", "bad", 200, 68)


def test_parse_keeps_future_native_steps_and_missing_values(clock):
    data = forecast_json(clock.now)
    data["timeSeries"][-1]["data"]["air_temperature"] = 9999
    del data["timeSeries"][-1]["data"]["wind_speed"]
    snapshot = parse_forecast(data, clock.now)
    assert len(snapshot.frame) == 3
    assert (snapshot.frame.valid_at > clock.now).all()
    assert (
        snapshot.frame.valid_at - snapshot.frame.interval_start
    ).dt.total_seconds().tolist() == [3600, 10800, 21600]
    assert snapshot.frame.precipitation_amount_mean.tolist() == [1.5, 1.5, 1.5]
    assert pd.isna(snapshot.frame.iloc[-1].air_temperature)
    assert pd.isna(snapshot.frame.iloc[-1].wind_speed)


@pytest.mark.parametrize(
    "problem", ["empty", "duplicate", "interval", "timezone", "number", "expired"]
)
def test_bad_forecast_rejected(clock, problem):
    data = forecast_json(clock.now)
    if problem == "empty":
        data["timeSeries"] = []
    elif problem == "duplicate":
        data["timeSeries"].append(copy.deepcopy(data["timeSeries"][-1]))
    elif problem == "interval":
        data["timeSeries"][-1]["intervalParametersStartTime"] = data["timeSeries"][-1]["time"]
    elif problem == "timezone":
        data["createdTime"] = "2026-12-16T12:00:00"
    elif problem == "number":
        data["timeSeries"][-1]["data"]["air_temperature"] = float("inf")
    else:
        data["timeSeries"] = data["timeSeries"][:2]
    with pytest.raises(ValueError):
        parse_forecast(data, clock.now)


def test_provider_uses_coordinates_and_selected_parameters(smhi, routes, clock):
    routes[route_url(LOCATION)] = json.dumps(forecast_json(clock.now)).encode()
    provider = SmhiForecastProvider(smhi.client)
    assert len(provider.fetch(LOCATION, clock.now).frame) == 3
    assert routes.calls == [route_url(LOCATION)]
    assert "," in routes.calls[0] and "%2C" not in routes.calls[0]
    routes[route_url(LOCATION)] = b"not json"
    with pytest.raises(ProviderError, match="Invalid SMHI forecast"):
        provider.fetch(LOCATION, clock.now)


@pytest.mark.parametrize("parameter", ["air_temperature", "precipitation_amount_mean"])
def test_missing_required_parameter_rejected_but_explicit_missing_is_preserved(clock, parameter):
    data = forecast_json(clock.now)
    del data["timeSeries"][-1]["data"][parameter]
    with pytest.raises(ValueError, match=f"missing required parameter {parameter}"):
        parse_forecast(data, clock.now)
    data["timeSeries"][-1]["data"][parameter] = 9999
    snapshot = parse_forecast(data, clock.now)
    assert pd.isna(snapshot.frame.iloc[-1][parameter])
    data["timeSeries"][-1]["data"][parameter] = 0
    assert parse_forecast(data, clock.now).frame.iloc[-1][parameter] == 0


def test_snapshot_replacement_pruning_and_failed_sync(project, smhi, routes, clock):
    with TimeSeriesStore(project / "test.duckdb") as store:
        sync = SyncService(
            store,
            {},
            RawArchive(project / "raw"),
            clock=clock,
            forecast_provider=SmhiForecastProvider(smhi.client),
        )
        data = forecast_json(clock.now)
        routes[route_url(LOCATION)] = json.dumps(data).encode()
        routes[route_url(TARFALA)] = json.dumps(data).encode()
        assert all(report.ok for report in sync.sync_forecasts([LOCATION, TARFALA]))
        assert len(store.read_forecast(LOCATION.station_id, clock.now)) == 3
        assert not (project / "raw").exists() or not list((project / "raw").rglob("*"))
        clock.advance(hours=2)
        routes[route_url(LOCATION)] = 503
        newer = forecast_json(clock.now)
        newer["timeSeries"][-1]["data"]["air_temperature"] = 15
        routes[route_url(TARFALA)] = json.dumps(newer).encode()
        reports = sync.sync_forecasts([LOCATION, TARFALA])
        assert not reports[0].ok and reports[1].ok
        assert "retained" in reports[0].summary()
        assert len(store.read_forecast(LOCATION.station_id, clock.now)) == 2
        assert len(store.read_forecast(TARFALA.station_id, clock.now)) == 3
        assert store.read_forecast(TARFALA.station_id, clock.now).iloc[-1].air_temperature == 15
        assert store._query("SELECT count(*) AS n FROM forecast_steps").iloc[0].n == 5
        assert store._query("SELECT count(*) AS n FROM observations").iloc[0].n == 0
        # Older issues cannot overwrite a successful newer snapshot.
        routes[route_url(TARFALA)] = json.dumps(data).encode()
        assert not sync.sync_forecasts([TARFALA])[0].ok
        assert store.read_forecast(TARFALA.station_id, clock.now).iloc[-1].air_temperature == 15
        routes[route_url(TARFALA)] = b"{}"
        assert not sync.sync_forecasts([TARFALA])[0].ok
        assert store.read_forecast(TARFALA.station_id, clock.now).iloc[-1].air_temperature == 15
        incomplete = copy.deepcopy(newer)
        del incomplete["timeSeries"][-1]["data"]["precipitation_amount_mean"]
        routes[route_url(TARFALA)] = json.dumps(incomplete).encode()
        assert not sync.sync_forecasts([TARFALA])[0].ok
        assert store.read_forecast(TARFALA.station_id, clock.now).iloc[-1].air_temperature == 15
        clock.advance(days=1)
        assert store.read_forecast(TARFALA.station_id, clock.now).empty
        store.prune_forecasts(clock.now)
        assert store._query("SELECT count(*) AS n FROM forecast_steps").iloc[0].n == 0


def test_storage_rolls_back_invalid_replacement(project, clock):
    with TimeSeriesStore(project / "test.duckdb") as store:
        snapshot = parse_forecast(forecast_json(clock.now), clock.now)
        store.replace_forecast(LOCATION.station_id, snapshot)
        before = store.read_forecast(LOCATION.station_id, clock.now)
        snapshot.frame.loc[1, "valid_at"] = snapshot.frame.loc[0, "valid_at"]
        with pytest.raises(ConstraintException):
            store.replace_forecast(LOCATION.station_id, snapshot)
        pd.testing.assert_frame_equal(before, store.read_forecast(LOCATION.station_id, clock.now))


def test_forecast_figure_intervals_missing_values_and_empty_state(project, smhi, routes, clock):
    context = open_context(project, providers={"smhi": smhi})
    try:
        context.config = replace(context.config, catalog=replace(context.catalog, preparation=None))
        context.sync.clock = clock
        data = forecast_json(clock.now)
        data["timeSeries"][-1]["data"]["air_temperature"] = 9999
        for location in context.catalog.forecasts:
            routes[route_url(location)] = json.dumps(data).encode()
        # Shared use case syncs forecasts without historical observations or preparation.
        reports, prepared = sync_and_prepare(context, [])
        assert all(report.ok for report in reports) and not prepared
        context.store.write_window("2020-01-01", "2020-01-31")
        frame = forecast_frame(context, LOCATION.station_id)
        assert len(frame) == 3 and str(frame.valid_at.dt.tz) == "UTC"
        figure = forecast_figure(frame, LOCATION.name)
        assert len(figure.data) == 2
        assert figure.data[0].connectgaps is False
        assert pd.isna(figure.data[0].y[-1])
        bars = next(trace for trace in figure.data if trace.type == "bar")
        assert list(bars.width) == [3600000, 10800000, 21600000]
        assert list(bars.y) == [1.5, 1.5, 1.5]
        assert "Issued" in figure.layout.title.text
        assert figure.layout.xaxis.title.text == "Forecast time [UTC]"
        assert figure.data[0].yaxis == "y" and bars.yaxis == "y2"
        assert figure.layout.yaxis.title.text == "Temperature [°C]"
        assert figure.layout.yaxis2.title.text == "Precipitation [mm / interval]"
        assert len(models_page.update_models(context)) == 2
        app = create_app(context)
        assert app.layout().children[-1].id == "data-refresh"
        charts = models_page.update_models(context)
        assert len(charts) == 2
        assert "SMHI SNOW1g" in charts[0].children[1].children.figure.layout.title.text
        calls = len(routes.calls)
        sync_and_prepare(context, [], include_forecasts=False)
        assert len(routes.calls) == calls
        clock.advance(days=1)
        empty = models_page.update_models(context)[0].children[1].children.figure
        assert "no future forecast" in empty.layout.annotations[0].text
    finally:
        context.close()


@pytest.fixture
def forecast_context(project, smhi, routes, clock):
    clock.now = clock.now.replace(hour=22)
    context = open_context(project, providers={"smhi": smhi})
    context.sync.clock = clock
    for location in context.catalog.forecasts:
        routes[route_url(location)] = json.dumps(forecast_json(clock.now)).encode()
    assert all(report.ok for report in context.sync.sync_forecasts(context.catalog.forecasts))
    yield context
    context.close()


def test_models_filters_are_reserved_and_forecasts_show_the_full_horizon(forecast_context):
    context = forecast_context
    context.store.write_window("2020-01-01", "2020-01-31")
    controls, output = models_page.layout(context).children
    assert controls.className == "controls" and output.className == "output"
    assert controls.children[1].value == [spec.series_id for spec in context.catalog.series]
    assert controls.children[3].start_date == "2020-01-01"
    assert controls.children[3].end_date == "2020-01-31"
    assert controls.children[5].children == "Full prepared period"
    charts = models_page.update_models(context)
    assert len(charts) == 2
    for chart in charts:
        toolbar, loading = chart.children
        assert toolbar.children[1].children == "Reload forecast"
        assert len(loading.children.figure.data[0].x) == 3
    app = create_app(context)
    for key, callback in app.callback_map.items():
        if "model-forecast" in key:
            assert not any(
                item["id"] in {"models-series", "models-period"} for item in callback["inputs"]
            )


def test_models_period_callbacks_use_prepared_range_and_same_winter_presets(forecast_context):
    context = forecast_context
    context.store.write_window("2020-01-01", "2020-01-31")
    app = create_app(context)
    output = next(key for key in app.callback_map if "viewer-period.start_date" in key)
    inputs = app.callback_map[output]["inputs"]
    client = app.server.test_client()
    for trigger, expected in (
        ("models-full-range.n_clicks", models_page.full_range(context)),
        (
            json.dumps({"index": 0, "type": "models-winter"}, separators=(",", ":")) + ".n_clicks",
            (winter_presets()[0].start, winter_presets()[0].end),
        ),
        ("viewer-period.start_date", ("2020-01-03", "2020-01-15")),
        ("models-period.end_date", ("2020-01-05", "2020-01-20")),
    ):
        response = client.post(
            "/_dash-update-component",
            json={
                "output": output,
                "outputs": [
                    {"id": "viewer-period", "property": "start_date"},
                    {"id": "viewer-period", "property": "end_date"},
                    {"id": "models-period", "property": "start_date"},
                    {"id": "models-period", "property": "end_date"},
                ],
                "inputs": [
                    {**inputs[0], "value": [1] * len(winter_presets())},
                    {**inputs[1], "value": 1},
                    {**inputs[2], "value": [1] * len(winter_presets())},
                    {**inputs[3], "value": 1},
                    {**inputs[4], "value": "2020-01-03"},
                    {**inputs[5], "value": "2020-01-15"},
                    {**inputs[6], "value": "2020-01-05"},
                    {**inputs[7], "value": "2020-01-20"},
                ],
                "state": [],
                "changedPropIds": [trigger],
            },
        )
        assert response.status_code == 200
        dates = response.json["response"]["models-period"]
        assert (dates["start_date"], dates["end_date"]) == expected
        assert response.json["response"]["viewer-period"] == dates


def test_reload_forecast_only_fetches_and_updates_its_station(forecast_context, routes, clock):
    context = forecast_context
    before = forecast_frame(context, TARFALA.station_id)
    calls = len(routes.calls)
    figure, message, css = models_page.reload_forecast(context, LOCATION.station_id)
    assert len(routes.calls) == calls + 1
    assert routes.calls[-1] == route_url(LOCATION)
    assert len(figure.data) == 2 and "future steps saved" in message and css == "hint"
    pd.testing.assert_frame_equal(before, forecast_frame(context, TARFALA.station_id))
    saved = forecast_frame(context, LOCATION.station_id)
    routes[route_url(LOCATION)] = 503
    figure, message, css = models_page.reload_forecast(context, LOCATION.station_id)
    assert "FAILED" in message and "error" in css
    assert len(figure.data) == 2
    pd.testing.assert_frame_equal(saved, forecast_frame(context, LOCATION.station_id))
    with pytest.raises(ValueError, match="Unknown forecast station"):
        models_page.reload_forecast(context, "unknown")
    clock.advance(days=1)
    cards = models_page.update_models(context)
    assert cards[0].children[0].children[1].children == "Reload forecast"
    assert "no future forecast" in cards[0].children[1].children.figure.layout.annotations[0].text
    routes[route_url(LOCATION)] = json.dumps(forecast_json(clock.now)).encode()
    figure, _, css = models_page.reload_forecast(context, LOCATION.station_id)
    assert len(figure.data) == 2 and css == "hint"


def test_reload_callback_targets_one_card(forecast_context, routes):
    context = forecast_context
    app = create_app(context)
    key, callback = next(
        (key, callback)
        for key, callback in app.callback_map.items()
        if "model-forecast-status" in key and LOCATION.station_id in key
    )
    inputs = callback["inputs"]
    calls = len(routes.calls)
    response = app.server.test_client().post(
        "/_dash-update-component",
        json={
            "output": key,
            "outputs": [
                {"id": output.component_id, "property": output.component_property}
                for output in callback["output"]
            ],
            "inputs": [
                {**inputs[0], "value": 1},
                {**inputs[1], "value": "models"},
                {**inputs[2], "value": 0},
            ],
            "state": [],
            "changedPropIds": [inputs[0]["id"] + ".n_clicks"],
        },
    )
    assert response.status_code == 200
    assert len(routes.calls) == calls + 1 and routes.calls[-1] == route_url(LOCATION)
    assert all(TARFALA.station_id not in component_id for component_id in response.json["response"])
