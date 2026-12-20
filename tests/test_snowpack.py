"""Band snow balance, winter boundaries, atomic persistence and explicit UI actions."""

import duckdb
import numpy as np
import pandas as pd
import pytest

from kalix.analysis.forcing import ForcingGapError
from kalix.analysis.snow import SnowParameters
from kalix.analysis.snowpack import calculate_snowpack
from kalix.app import create_app, snow_page
from kalix.app.figures import snowpack_figure
from kalix.context import open_context
from kalix.services import recalculate_snowpack, snowpack_input_summary


def band_frame(start="2023-08-01", end="2024-08-02"):
    days = pd.date_range(start, end)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "label_date": days,
                    "lower_m": lower,
                    "upper_m": lower + 50,
                    "area_fraction": weight,
                    "temperature_c": temperature,
                    "method": "interpolated",
                    "low_source": "observed",
                    "high_source": "regression",
                }
            )
            for lower, weight, temperature in [(0, 0.25, 2.0), (50, 0.75, -2.0)]
        ],
        ignore_index=True,
    )


def test_weighted_snow_balance_and_liquid_water_input():
    bands = band_frame(end="2023-08-03")
    precipitation = pd.Series(10.0, index=pd.date_range("2023-08-01", periods=3))
    result = calculate_snowpack(bands, precipitation, SnowParameters())
    assert result.daily["snowfall_mm"].tolist() == [7.5] * 3
    assert result.daily["rain_mm"].tolist() == [2.5] * 3
    assert result.daily["swe_mm"].tolist() == [7.5, 15, 22.5]
    np.testing.assert_allclose(
        result.daily["liquid_water_input_mm"],
        result.daily["rain_mm"] + result.daily["melt_mm"],
    )
    np.testing.assert_allclose(
        result.daily["swe_mm"].diff().iloc[1:],
        (result.daily["snowfall_mm"] - result.daily["melt_mm"]).iloc[1:],
    )


def test_august_boundary_leap_day_and_storage_carryover():
    bands = band_frame()
    bands["temperature_c"] = -2
    precipitation = pd.Series(1.0, index=pd.date_range("2023-08-01", "2024-08-02"))
    result = calculate_snowpack(bands, precipitation, SnowParameters())
    daily = result.daily.set_index("label_date")
    assert daily.loc["2024-02-29", "winter_start_year"] == 2023
    assert daily.loc["2024-07-31", "swe_mm"] == 366
    assert daily.loc["2024-08-01", "winter_start_year"] == 2024
    assert daily.loc["2024-08-01", "swe_mm"] == 367


def test_full_band_range_is_used_without_summer_or_precipitation_trimming():
    bands = band_frame(start="2023-09-01", end="2024-08-10")
    precipitation = pd.Series(1.0, index=pd.date_range("2023-10-01", "2024-08-05"))
    result = calculate_snowpack(bands, precipitation, SnowParameters())
    assert result.daily["label_date"].min() == pd.Timestamp("2023-09-01")
    assert result.daily["label_date"].max() == pd.Timestamp("2024-08-10")
    assert result.daily.loc[0, "rain_mm"] == 0
    assert result.daily.iloc[-1]["snowfall_mm"] == 0


@pytest.mark.parametrize("gap", ["temperature", "absent_day", "absent_band"])
def test_missing_temperatures_are_never_skipped(gap):
    bands = band_frame(end="2023-08-03")
    precipitation = pd.Series(1.0, index=pd.date_range("2023-08-01", periods=3))
    if gap == "temperature":
        bands.loc[1, "temperature_c"] = np.nan
    elif gap == "absent_day":
        bands = bands.loc[bands["label_date"] != pd.Timestamp("2023-08-02")]
    else:
        bands = bands.drop(index=1)
    with pytest.raises(ForcingGapError, match="2023-08-02"):
        calculate_snowpack(bands, precipitation, SnowParameters())


def test_mixed_precipitation_and_melt_are_saved_separately():
    bands = band_frame(end="2023-08-02")
    bands["temperature_c"] = 0.5
    precipitation = pd.Series(10.0, index=pd.date_range("2023-08-01", periods=2))
    result = calculate_snowpack(bands, precipitation, SnowParameters())
    assert result.daily["snowfall_mm"].tolist() == [2.5, 2.5]
    assert result.daily["melt_mm"].tolist() == [1.5, 1.5]
    assert result.daily["swe_mm"].tolist() == [1.0, 2.0]
    assert result.daily["liquid_water_input_mm"].tolist() == [9.0, 9.0]


def test_missing_band_day_does_not_report_valid_precipitation_as_missing():
    bands = band_frame(end="2023-08-03")
    bands = bands.loc[bands["label_date"] != pd.Timestamp("2023-08-02")]
    precipitation = pd.Series(1.0, index=pd.date_range("2023-08-01", periods=3))
    with pytest.raises(ForcingGapError) as error:
        calculate_snowpack(bands, precipitation, SnowParameters())
    assert all(gap.column.startswith("temperature_") for gap in error.value.gaps)


def test_midwinter_start_is_not_cut_to_august():
    bands = band_frame(start="2023-09-01", end="2023-09-03")
    precipitation = pd.Series(1.0, index=pd.date_range("2023-09-01", periods=3))
    result = calculate_snowpack(bands, precipitation, SnowParameters())
    assert len(result.daily) == 3
    assert result.daily["label_date"].min() == pd.Timestamp("2023-09-01")


@pytest.mark.parametrize("missing", ["internal", "all", "empty"])
def test_missing_precipitation_is_zero_only_in_model_forcing(missing):
    bands = band_frame(end="2023-08-03")
    precipitation = pd.Series(1.0, index=pd.date_range("2023-08-01", periods=3))
    if missing == "internal":
        precipitation.iloc[1] = np.nan
    elif missing == "all":
        precipitation[:] = np.nan
    else:
        precipitation = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    before = precipitation.copy()
    result = calculate_snowpack(bands, precipitation, SnowParameters())
    assert len(result.daily) == 3
    assert result.daily.loc[1, "snowfall_mm"] == 0
    assert result.daily.loc[1, "rain_mm"] == 0
    pd.testing.assert_series_equal(precipitation, before)


@pytest.mark.parametrize("start,end", [("2023-07-31", "2023-08-03"), ("2023-08-01", "2023-08-04")])
def test_missing_temperatures_at_preparation_boundaries_block_run(start, end):
    bands = band_frame(end="2023-08-03")
    precipitation = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    with pytest.raises(ForcingGapError):
        calculate_snowpack(bands, precipitation, SnowParameters(), start=start, end=end)


@pytest.mark.parametrize("invalid", ["weight", "geometry", "duplicate", "precipitation"])
def test_invalid_forcing_is_rejected(invalid):
    bands = band_frame(end="2023-08-03")
    precipitation = pd.Series(1.0, index=pd.date_range("2023-08-01", periods=3))
    if invalid == "weight":
        bands["area_fraction"] = 0.1
    elif invalid == "geometry":
        bands.loc[0, "upper_m"] = 100
    elif invalid == "duplicate":
        bands = pd.concat([bands, bands.iloc[:1]])
    else:
        precipitation.iloc[1] = -1
    with pytest.raises(ValueError):
        calculate_snowpack(bands, precipitation, SnowParameters())


@pytest.fixture
def prepared_context(project, smhi, monkeypatch):
    context = open_context(project, providers={"smhi": smhi})
    bands = band_frame()
    context.store.write_window("2023-08-01", "2024-08-02")
    context.store.replace_band_temperatures([("smhi", "1456", bands, {"version": 1})])
    precipitation = pd.DataFrame(
        {"nikkaluokta_precipitation_mm": 1.0},
        index=pd.date_range("2023-08-01", "2024-08-02"),
    )
    monkeypatch.setattr(context.store, "read_frame", lambda *_args, **_kw: precipitation.copy())
    try:
        yield context, precipitation
    finally:
        context.close()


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


def test_dash_layout_and_recalculate_callback(prepared_context):
    context, _ = prepared_context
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


@pytest.mark.parametrize("with_discharge", [False, True])
def test_daily_water_panel_groups_snowfall_and_stacks_rain_and_actual_melt(with_discharge):
    frame = pd.DataFrame(
        {
            "swe_mm": [20.0, 17.0, 17.0, np.nan],
            "snowfall_mm": [2.0, 0.0, 0.0, np.nan],
            "rain_mm": [3.0, 4.0, 5.0, np.nan],
            "melt_mm": [1.0, 3.0, 0.0, np.nan],
            "liquid_water_input_mm": [4.0, 7.0, 5.0, np.nan],
        },
        index=pd.date_range("2024-08-01", periods=4),
    )
    if with_discharge:
        frame["discharge_m3_s"] = [12.0, 14.0, 15.0, np.nan]
    before = frame.copy(deep=True)
    figure = snowpack_figure(frame, 2024, "Observed discharge" if with_discharge else None)
    snowfall, rain, melt = figure.data[-3:]
    assert [trace.name for trace in figure.data[-3:]] == ["Snowfall", "Rain", "Snowmelt"]
    for trace, column in ((snowfall, "snowfall_mm"), (rain, "rain_mm"), (melt, "melt_mm")):
        np.testing.assert_allclose(trace.y, frame[column], equal_nan=True)
        assert trace.yaxis == "y3"
        assert trace.xaxis == "x2"
        assert "mm/day" in trace.hovertemplate
        # Hover y includes the explicit base; read the saved component instead.
        assert "%{y" not in trace.hovertemplate
        assert "%{customdata[0]:.1f}" in trace.hovertemplate
        np.testing.assert_allclose(trace.customdata[:, 0], frame[column], equal_nan=True)
    assert snowfall.offset < 0 < rain.offset
    assert rain.offset == melt.offset
    assert snowfall.base == rain.base == 0
    melt_base = np.asarray(melt.base, dtype=float)
    np.testing.assert_allclose(melt_base, frame["rain_mm"], equal_nan=True)
    np.testing.assert_allclose(
        melt_base + np.array(melt.y), frame["liquid_water_input_mm"], equal_nan=True
    )
    for trace in (rain, melt):
        np.testing.assert_allclose(
            trace.customdata[:, 1], frame["liquid_water_input_mm"], equal_nan=True
        )
        assert "Liquid water (rain + melt)" in trace.hovertemplate
        assert "%{customdata[1]:.1f}" in trace.hovertemplate
    assert melt.customdata[0, 0] == 1.0  # Not the stack endpoint (4 mm).
    assert melt.customdata[2, 0] == 0.0  # Rain-only day must not show any melt.
    assert "not liquid water input" in snowfall.hovertemplate
    assert len(figure.data) == (5 if with_discharge else 4)  # No duplicate total bar.
    assert figure.layout.yaxis3.title.text == "Daily water flux [mm/day]"
    assert figure.layout.xaxis2.hoverformat == "%Y-%m-%d"
    assert figure.layout.yaxis2.visible == with_discharge
    assert figure.layout.yaxis.domain[0] > figure.layout.yaxis3.domain[1]
    pd.testing.assert_frame_equal(frame, before)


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
def test_melt_factor_slider_and_number_stay_synchronized(prepared_context, source, value):
    context, _ = prepared_context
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
def test_reset_defaults_only_changes_controls(prepared_context, saved):
    context, _ = prepared_context
    if saved:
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
