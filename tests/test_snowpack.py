"""Catchment snowpack calculations and figure building."""

import numpy as np
import pandas as pd
import pytest
from snowpack_data import band_frame

from kalix.analysis.forcing import ForcingGapError
from kalix.analysis.snow import SnowParameters
from kalix.analysis.snowpack import calculate_snowpack
from kalix.app.figures import snowpack_figure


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
