"""Catchment snowpack persistence and Dash callbacks."""

import duckdb
import numpy as np
import pandas as pd
import pytest
from snowpack_data import band_frame

from kalix.analysis.forcing import ForcingGapError
from kalix.analysis.snow import SnowParameters
from kalix.app import create_app, models_page, snow_page, viewer
from kalix.context import open_context
from kalix.services import recalculate_snowpack, snowpack_input_summary

pytestmark = pytest.mark.integration


@pytest.fixture
def context(project, smhi):
    context = open_context(project, providers={"smhi": smhi})
    try:
        yield context
    finally:
        context.close()


def _prepare_inputs(context, monkeypatch, *, end):
    start = "2023-08-01"
    bands = band_frame(start, end)
    context.store.write_window(start, end)
    context.store.replace_band_temperatures([("smhi", "1456", bands, {"version": 1})])
    precipitation = pd.DataFrame(
        {"nikkaluokta_precipitation_mm": 1.0},
        index=pd.date_range(start, end),
    )
    monkeypatch.setattr(context.store, "read_frame", lambda *_args, **_kw: precipitation.copy())
    return precipitation


@pytest.fixture
def prepared_context(context, monkeypatch):
    return context, _prepare_inputs(context, monkeypatch, end="2024-08-02")


def test_service_overwrite_provenance_failure_and_staleness(prepared_context):
    context, precipitation = prepared_context
    first = recalculate_snowpack(context, SnowParameters())
    assert first["start"] == "2023-08-01"
    assert first["bands"] == 2
    assert first["precipitation_series"] == "smhi:179960:precipitation_daily_sum"
    assert first["band_temperature_provenance"] == [{"version": 1}]
    assert not snowpack_input_summary(context)["stale"]
    before = context.store.read_snowpack()
    bands = context.store.read_band_temperatures().drop(columns=["provider", "station_id", "date"])
    bands.loc[2, "temperature_c"] = np.nan
    context.store.replace_band_temperatures([("smhi", "1456", bands, {"version": 1})])
    assert snowpack_input_summary(context)["stale"]
    with pytest.raises(ForcingGapError):
        recalculate_snowpack(context, SnowParameters())
    pd.testing.assert_frame_equal(context.store.read_snowpack(), before)
    assert context.store.snowpack_run() == first
    bands.loc[2, "temperature_c"] = 2.0
    context.store.replace_band_temperatures([("smhi", "1456", bands, {"version": 1})])
    precipitation.iloc[2, 0] = 2.0
    second = recalculate_snowpack(context, SnowParameters(degree_day_factor=4))
    assert second["parameters"]["degree_day_factor"] == 4
    assert len(context.store.read_snowpack()) == len(before)
    assert len(context.store.read_snowpack(per_band=True)) == 2 * len(before)
    assert second["input_hash"] != first["input_hash"]


def test_service_honors_preparation_window_and_records_substitutions(prepared_context):
    context, precipitation = prepared_context
    context.store.write_window("2023-12-01", "2024-02-29")
    precipitation.iloc[:, 0] = np.nan
    info = snowpack_input_summary(context)
    assert info["start"] == "2023-12-01"
    assert info["end"] == "2024-02-29"
    assert info["missing_precipitation"] == 91
    assert snow_page.coverage_status(context).className == "notice"
    run = recalculate_snowpack(context, SnowParameters())
    assert run["start"] == "2023-12-01"
    assert run["end"] == "2024-02-29"
    assert run["precipitation_zero_substitution_days"] == 91
    assert "2023-12-01" in run["initialization_warning"]
    assert len(context.store.read_snowpack()) == 91
    assert context.store.read_snowpack()["swe_mm"].eq(0).all()
    assert precipitation.isna().all().all()


def test_legacy_model_run_is_marked_stale(prepared_context):
    context, _ = prepared_context
    run = recalculate_snowpack(context, SnowParameters())
    run["version"] = 1
    context.store.replace_snowpack(
        context.store.read_snowpack(per_band=True), context.store.read_snowpack(), run
    )
    assert snowpack_input_summary(context)["stale"]


def test_models_reads_saved_swe_without_recalculating(prepared_context):
    context, _ = prepared_context
    empty = models_page.update_swe(context, "2023-08-01", "2024-07-31")
    assert "Calculate snowpack" in empty.layout.annotations[0].text
    run = recalculate_snowpack(context, SnowParameters())
    saved = context.store.read_snowpack().set_index("label_date")
    # Browsing the saved run is independent of later preparation-window changes.
    context.store.write_window("2024-01-01", "2024-01-31")
    figure = models_page.update_swe(context, "2023-07-31", "2024-08-03")
    assert len(figure.data) == 3
    swe, rain, melt = figure.data
    assert pd.isna(swe.y[0]) and pd.isna(swe.y[-1])
    assert list(swe.y[1:-1]) == list(saved["swe_mm"])
    assert list(rain.y[1:-1]) == list(saved["rain_mm"])
    assert list(melt.y[1:-1]) == list(saved["melt_mm"])
    assert pd.isna(rain.y[0]) and pd.isna(melt.y[-1])
    assert context.store.snowpack_run() == run
    outside = models_page.update_swe(context, "2026-01-01", "2026-02-01")
    assert "No saved snowpack data" in outside.layout.annotations[0].text
    options = viewer.layout(context).children[0].children[1].options
    assert [option["value"] for option in options] == [
        spec.series_id for spec in context.catalog.series
    ]
    full = models_page.update_swe(context)
    assert list(full.data[0].y) == list(saved["swe_mm"])


def test_models_swe_refreshes_after_snowpack_recalculation(context):
    app = create_app(context)
    callback = app.callback_map["models-swe.figure"]
    assert {"id": "snow-run-status", "property": "children"} in callback["inputs"]
    assert {"id": "models-period", "property": "start_date"} in callback["inputs"]
    assert {"id": "models-period", "property": "end_date"} in callback["inputs"]
    assert {"id": "data-refresh", "property": "data"} in callback["inputs"]


@pytest.mark.parametrize("matching_catchment", [True, False])
def test_models_discharge_reads_raw_observations_with_gaps(
    prepared_context, monkeypatch, matching_catchment
):
    context, _ = prepared_context
    run = recalculate_snowpack(context, SnowParameters())
    if not matching_catchment:
        run["catchment"] = "smhi:another-station"
        context.store.replace_snowpack(
            context.store.read_snowpack(per_band=True),
            context.store.read_snowpack(),
            run,
        )
    context.store.write_window("2024-01-01", "2024-01-31")
    observed = pd.DataFrame(
        {"kaalasjarvi_discharge_m3_s": [20.0, np.nan, 30.0]},
        index=pd.date_range("2023-08-01", periods=3),
    )
    reads = []

    def read_observed(specs, start, end):
        reads.append((specs, start, end))
        return observed

    monkeypatch.setattr(context.store, "read_frame", read_observed)
    figure = models_page.update_swe(context, "2023-07-31", "2023-08-04")
    if matching_catchment:
        assert len(figure.data) == 4
        discharge = figure.data[-1]
        assert discharge.yaxis == "y3"
        assert list(discharge.y[1:4:2]) == [20, 30]
        assert pd.isna(discharge.y[0])
        assert pd.isna(discharge.y[2])
        assert pd.isna(discharge.y[-1])
        specs, start, end = reads[0]
        assert specs == [context.catalog.by_alias(context.catalog.snow.discharge)]
        assert start == pd.Timestamp("2023-07-31")
        assert end == pd.Timestamp("2023-08-04")
    else:
        assert len(figure.data) == 3
        assert not reads
    assert context.store.snowpack_run() == run


def test_atomic_rollback_and_date_filter(prepared_context):
    context, _ = prepared_context
    recalculate_snowpack(context, SnowParameters())
    before = context.store.read_snowpack()
    bands = context.store.read_snowpack(per_band=True).drop(
        columns="temperature_c", errors="ignore"
    )
    with pytest.raises(duckdb.ConstraintException):
        context.store.replace_snowpack(bands, before.assign(swe_mm=np.nan), {"parameters": {}})
    pd.testing.assert_frame_equal(before, context.store.read_snowpack())
    assert len(context.store.read_snowpack("2024-02-29", "2024-02-29")) == 1
    assert context.store.snowpack_run()["parameters"]["degree_day_factor"] == 3


def test_ui_explicit_recalculate_validation_and_reload_settings(prepared_context):
    context, _ = prepared_context
    assert context.store.snowpack_run() is None
    snow_page.layout(context)
    assert context.store.snowpack_run() is None
    message, _, _ = snow_page.recalculate(context, None, -1, 1, 0)
    assert message.className == "error"
    assert context.store.snowpack_run() is None
    message, _, _ = snow_page.recalculate(context, 4, -1, 1, 0)
    assert message.className == "notice"
    controls, _ = snow_page.layout(context).children
    factor = next(
        child for child in controls.children if getattr(child, "id", None) == "snow-factor"
    )
    assert factor.value == 4
    message, _, _ = snow_page.recalculate(context, 3, 1, -1, 0)
    assert message.className == "error"
    assert context.store.snowpack_run()["parameters"]["degree_day_factor"] == 4


def test_dash_layout_and_recalculate_callback(context, monkeypatch):
    _prepare_inputs(context, monkeypatch, end="2023-08-02")
    app = create_app(context)
    client = app.server.test_client()
    assert client.get("/").status_code == 200
    layout = client.get("/_dash-layout")
    assert layout.status_code == 200
    assert b"Catchment Snowpack" in layout.data
    assert b"snow-recalculate" in layout.data
    assert b"snow-graph" in layout.data
    assert b"snow-factor-slider" in layout.data
    assert b"snow-reset-defaults" in layout.data
    assert b"snow-previous" in layout.data
    assert b"snow-next" in layout.data
    dependencies = client.get("/_dash-dependencies").get_json()
    callback = next(d for d in dependencies if "snow-run-status.children" in d["output"])
    assert callback["inputs"] == [{"id": "snow-recalculate", "property": "n_clicks"}]
    assert callback["prevent_initial_call"]
    response = client.post(
        "/_dash-update-component",
        json={
            "output": callback["output"],
            "outputs": [
                {"id": "snow-messages", "property": "children"},
                {"id": "snow-run-status", "property": "children"},
                {"id": "snow-coverage", "property": "children"},
            ],
            "inputs": [{"id": "snow-recalculate", "property": "n_clicks", "value": 1}],
            "state": [
                {"id": name, "property": "value", "value": value}
                for name, value in [
                    ("snow-factor", 3),
                    ("snow-t-snow", -1),
                    ("snow-t-rain", 1),
                    ("snow-t-melt", 0),
                ]
            ],
            "changedPropIds": ["snow-recalculate.n_clicks"],
        },
    )
    assert response.status_code == 200
    assert context.store.snowpack_run() is not None


def test_saved_chart_empty_latest_navigation_and_partial_winters(prepared_context):
    context, _ = prepared_context
    figure, label, selected, previous_disabled, next_disabled = snow_page.update_snowpack_chart(
        context
    )
    assert selected is None and previous_disabled and next_disabled
    assert "Recalculate Snowpack" in figure.layout.annotations[0].text
    run = recalculate_snowpack(context, SnowParameters())
    figure, label, selected, previous_disabled, next_disabled = snow_page.update_snowpack_chart(
        context
    )
    assert selected == 2024
    assert "Winter 2024/25" in label
    assert not previous_disabled and next_disabled
    assert tuple(figure.layout.xaxis.range) == (
        pd.Timestamp("2024-08-01"),
        pd.Timestamp("2025-07-31"),
    )
    assert len(figure.data) == 4
    assert len(figure.data[0].x) == 365
    assert pd.isna(figure.data[0].y[2])  # Only August 1–2 are calculated.
    for trace in figure.data[1:]:
        assert trace.type == "bar"
        assert pd.isna(trace.y[2])  # Missing saved fluxes are not presented as zero.
        assert trace.xaxis == "x2"
    assert figure.layout.xaxis2.range == figure.layout.xaxis.range
    assert figure.layout.xaxis.matches == "x2"
    figure, _, selected, previous_disabled, next_disabled = snow_page.update_snowpack_chart(
        context, selected, -1
    )
    assert selected == 2023
    assert previous_disabled and not next_disabled
    assert len(figure.data[0].x) == 366
    assert snow_page.update_snowpack_chart(context, selected, -1)[2] == 2023
    assert snow_page.update_snowpack_chart(context, 2024, 1)[2] == 2024
    assert snow_page.update_snowpack_chart(context, selected)[2] == selected
    assert snow_page.update_snowpack_chart(context, 1900)[2] == 2024
    assert context.store.snowpack_run() == run  # Browsing never recalculates.


def test_chart_uses_saved_window_and_observed_discharge(prepared_context, monkeypatch):
    context, _ = prepared_context
    recalculate_snowpack(context, SnowParameters())
    context.store.write_window("2024-08-01", "2024-08-02")
    observed = pd.DataFrame(
        {"kaalasjarvi_discharge_m3_s": [20.0, np.nan, 30.0]},
        index=pd.date_range("2023-08-01", periods=3),
    )
    monkeypatch.setattr(context.store, "read_frame", lambda *_args, **_kw: observed.copy())
    figure, _, year, _, _ = snow_page.update_snowpack_chart(context, 2023)
    assert year == 2023  # Not clipped to the newer preparation window.
    swe, discharge = figure.data[:2]
    assert swe.name == "Catchment SWE"
    assert swe.yaxis == "y" and discharge.yaxis == "y2"
    assert discharge.y[0] == 20
    assert pd.isna(discharge.y[1])
    assert discharge.connectgaps is False
    assert figure.layout.yaxis2.title.text == "Observed discharge [m³/s]"
    assert all("Scenario" not in trace.name for trace in figure.data)


def test_chart_refresh_preserves_or_replaces_selected_winter(prepared_context):
    context, _ = prepared_context
    recalculate_snowpack(context, SnowParameters())
    context.store.write_window("2023-12-01", "2024-08-02")
    recalculate_snowpack(context, SnowParameters(degree_day_factor=4))
    figure, _, year, _, _ = snow_page.update_snowpack_chart(context, 2023)
    assert year == 2023
    assert pd.isna(figure.data[0].y[0])
    context.store.write_window("2024-08-01", "2024-08-02")
    recalculate_snowpack(context, SnowParameters())
    _, _, year, previous_disabled, next_disabled = snow_page.update_snowpack_chart(context, 2023)
    assert year == 2024 and previous_disabled and next_disabled


@pytest.mark.parametrize("source,value", [("snow-factor-slider", 4.5), ("snow-factor", 12)])
def test_melt_factor_slider_and_number_stay_synchronized(context, source, value):
    app = create_app(context)
    client = app.server.test_client()
    callback = next(
        d
        for d in client.get("/_dash-dependencies").get_json()
        if "snow-factor-slider.value" in d["output"]
    )
    response = client.post(
        "/_dash-update-component",
        json={
            "output": callback["output"],
            "outputs": [
                {"id": "snow-factor-slider", "property": "value"},
                {"id": "snow-factor", "property": "value"},
                {"id": "snow-factor-slider", "property": "max"},
                {"id": "snow-t-snow", "property": "value"},
                {"id": "snow-t-rain", "property": "value"},
                {"id": "snow-t-melt", "property": "value"},
            ],
            "inputs": [
                {"id": name, "property": "value", "value": value if name == source else 3}
                for name in ("snow-factor-slider", "snow-factor")
            ]
            + [{"id": "snow-reset-defaults", "property": "n_clicks", "value": 0}],
            "changedPropIds": [f"{source}.value"],
        },
    )
    assert response.status_code == 200
    updated = response.get_json()["response"]
    assert updated["snow-factor-slider"]["value"] == value
    assert updated["snow-factor"]["value"] == value
    assert updated["snow-factor-slider"]["max"] == max(8, value)
    assert all(name not in updated for name in ("snow-t-snow", "snow-t-rain", "snow-t-melt"))
    assert context.store.snowpack_run() is None


@pytest.mark.parametrize("saved", [False, True])
def test_reset_defaults_only_changes_controls(context, monkeypatch, saved):
    if saved:
        _prepare_inputs(context, monkeypatch, end="2023-08-02")
        recalculate_snowpack(
            context,
            SnowParameters(
                degree_day_factor=5,
                snow_temperature_c=0,
                rain_temperature_c=2,
                melt_temperature_c=1,
            ),
        )
    before_run = context.store.snowpack_run()
    before_daily = context.store.read_snowpack()
    before_bands = context.store.read_snowpack(per_band=True)
    client = create_app(context).server.test_client()
    callback = next(
        d
        for d in client.get("/_dash-dependencies").get_json()
        if "snow-factor-slider.value" in d["output"]
    )
    assert callback["prevent_initial_call"]
    response = client.post(
        "/_dash-update-component",
        json={
            "output": callback["output"],
            "outputs": [
                {"id": "snow-factor-slider", "property": "value"},
                {"id": "snow-factor", "property": "value"},
                {"id": "snow-factor-slider", "property": "max"},
                {"id": "snow-t-snow", "property": "value"},
                {"id": "snow-t-rain", "property": "value"},
                {"id": "snow-t-melt", "property": "value"},
            ],
            "inputs": [
                {"id": "snow-factor-slider", "property": "value", "value": 12},
                {"id": "snow-factor", "property": "value", "value": 12},
                {"id": "snow-reset-defaults", "property": "n_clicks", "value": 1},
            ],
            "changedPropIds": ["snow-reset-defaults.n_clicks"],
        },
    )
    assert response.status_code == 200
    assert response.get_json()["response"] == {
        "snow-factor-slider": {"value": 3.0, "max": 8},
        "snow-factor": {"value": 3.0},
        "snow-t-snow": {"value": -1.0},
        "snow-t-rain": {"value": 1.0},
        "snow-t-melt": {"value": 0.0},
    }
    assert context.store.snowpack_run() == before_run
    pd.testing.assert_frame_equal(context.store.read_snowpack(), before_daily)
    pd.testing.assert_frame_equal(context.store.read_snowpack(per_band=True), before_bands)
