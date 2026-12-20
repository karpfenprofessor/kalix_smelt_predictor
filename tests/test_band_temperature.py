"""Elevation temperature estimates, provenance, persistence and chart semantics."""

import duckdb
import numpy as np
import pandas as pd
import pytest

from kalix.analysis.band_temperature import band_temperatures
from kalix.app.figures import band_temperature_figure
from kalix.storage.store import TimeSeriesStore


def stations():
    days = pd.date_range("2020-01-01", "2021-12-31", name="date")
    low = pd.DataFrame({"value": 2.0, "source": "observed"}, index=days)
    gradient = -0.006 + 0.002 * np.sin(2 * np.pi * days.day_of_year.to_numpy() / 365.25)
    high = pd.DataFrame({"value": 2 + gradient * 500, "source": "observed"}, index=days)
    return low, high, gradient


def calculate(low, high):
    return band_temperatures(low, high, 500, 1000, [0, 500, 1000, 1500], [0.2, 0.5, 0.3])


def test_seasonal_extrapolation_and_daily_interpolation_preserve_inversions():
    low, high, gradient = stations()
    day = low.index[20]
    high.loc[day, "value"] = 7
    high.loc[day, "source"] = "regression"  # must not influence the seasonal fit
    frame, metadata = calculate(low, high)
    today = frame.loc[frame["label_date"] == day].set_index("lower_m")
    assert today.loc[500, "temperature_c"] == pytest.approx(4.5)
    assert today.loc[0, "temperature_c"] == pytest.approx(2 - 250 * gradient[20])
    assert today.loc[1000, "temperature_c"] == pytest.approx(7 + 250 * gradient[20])
    assert today.loc[1000, "method"] == "extrapolated"
    assert today.loc[500, "high_source"] == "regression"
    assert metadata["observed_pairs"] == len(low) - 1
    assert metadata["seasonal_coefficients_c_per_m"][0] == pytest.approx(-0.006)


def test_gaps_and_insufficient_observations_do_not_create_values():
    low, high, _ = stations()
    low.iloc[0, 0] = np.nan
    high["source"] = "regression"
    frame, metadata = calculate(low, high)
    assert frame.loc[frame["label_date"] == low.index[0], "temperature_c"].isna().all()
    assert frame.loc[frame["method"] == "extrapolated", "temperature_c"].isna().all()
    assert frame.loc[frame["lower_m"] == 500, "temperature_c"].notna().sum() == len(low) - 1
    assert metadata["seasonal_coefficients_c_per_m"] is None


def test_equal_elevations_rejected_and_empty_bands_excluded():
    low, high, _ = stations()
    with pytest.raises(ValueError, match="distinct"):
        band_temperatures(low, high, 500, 500, [0, 500], [1])
    frame, _ = band_temperatures(low, high, 500, 1000, [0, 500, 1000], [0, 1])
    assert set(frame["lower_m"]) == {500}


@pytest.mark.integration
def test_store_roundtrip_replacement_date_filter_and_candle(tmp_path):
    low, high, _ = stations()
    frame, metadata = calculate(low, high)
    path = tmp_path / "bands.duckdb"
    with TimeSeriesStore(path) as store:
        store.replace_band_temperatures([("smhi", "1456", frame, metadata)])
        store.replace_band_temperatures([("smhi", "1456", frame, metadata)])
        assert len(store.read_band_temperatures()) == len(frame)
    with TimeSeriesStore(path) as store:
        saved = store.read_band_temperatures("2020-01-02", "2020-01-02")
        assert len(saved) == 3
        assert saved.set_index("lower_m")["method"].to_dict() == {
            0: "extrapolated",
            500: "interpolated",
            1000: "extrapolated",
        }
        figure = band_temperature_figure(saved)
        candle, heatmap = figure.data
        expected = saved["temperature_c"]
        mean = (expected * saved["area_fraction"]).sum()
        assert candle.y[0] == pytest.approx(mean)
        assert candle.error_y.array[0] == pytest.approx(expected.max() - mean)
        assert candle.error_y.arrayminus[0] == pytest.approx(mean - expected.min())
        assert len(heatmap.y) == 3
        assert heatmap.customdata is None
        assert heatmap.hoverinfo == "skip"
        # A failed replacement must preserve the previous complete dataset.
        with pytest.raises(duckdb.BinderException):
            store.replace_band_temperatures(
                [("smhi", "1456", frame.drop(columns="temperature_c"), metadata)]
            )
        assert len(store.read_band_temperatures()) == len(frame)
        store.replace_band_temperatures([])
        assert store.read_band_temperatures().empty


def test_chart_does_not_display_partial_catchment_range():
    low, high, _ = stations()
    frame, _ = calculate(low.iloc[:20], high.iloc[:20])
    frame["provider"], frame["station_id"] = "smhi", "1456"
    frame["date"] = frame["label_date"]
    candle = band_temperature_figure(frame).data[0]
    assert np.isnan(np.asarray(candle.y, dtype=float)).all()
