import pandas as pd
import pytest

from kalix.app import data_page, prep_page, viewer
from kalix.app.figures import (
    SeriesView,
    catchment_swe_figure,
    coverage_figure,
    gap_figure,
    snow_figure,
    timeseries_figure,
)
from kalix.services import prepare_all, prepared_view_frame

from .data import END, START


@pytest.mark.integration
@pytest.mark.usefixtures("served")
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


@pytest.mark.integration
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


def test_catchment_swe_figure_overlays_saved_curve_and_stacked_fluxes():
    index = pd.date_range("2024-01-01", periods=3)
    snowpack = pd.DataFrame(
        {
            "swe_mm": [30, 25, None],
            "rain_mm": [2, 3, None],
            "melt_mm": [0, 5, None],
            "liquid_water_input_mm": [2, 8, None],
        },
        index=index,
    )
    figure = catchment_swe_figure(snowpack)
    assert len(figure.data) == 3
    swe, rain, melt = figure.data
    assert swe.name == "Catchment SWE (modeled)"
    assert swe.type == "scatter" and swe.mode == "lines"
    assert list(swe.y[:2]) == [30, 25]
    assert pd.isna(swe.y[-1]) and swe.connectgaps is False
    assert figure.layout.yaxis.title.text == "SWE [mm water equivalent]"
    assert figure.layout.yaxis2.title.text == "Rain + snowmelt [mm/day]"
    assert {trace.xaxis for trace in figure.data} == {"x"}
    assert swe.yaxis == "y"
    assert rain.yaxis == melt.yaxis == "y2"
    assert rain.type == melt.type == "bar"
    # Plotly's default bar borders hide subpixel daily bars in multi-decade views.
    assert rain.marker.line.width == melt.marker.line.width == 0
    assert [trace.name for trace in figure.data] == ["Catchment SWE (modeled)", "Rain", "Snowmelt"]
    assert rain.base == 0
    assert list(melt.base[:2]) == [2, 3]
    assert list(rain.y[:2]) == [2, 3]
    assert list(melt.y[:2]) == [0, 5]
    assert pd.isna(rain.y[-1]) and pd.isna(melt.y[-1])
    assert list(melt.customdata[1]) == [5, 8]
    assert "Liquid water (rain + melt)" in melt.hovertemplate
    assert "mm/day" in rain.hovertemplate
    assert swe.zorder > (rain.zorder or 0)
    assert figure.layout.hovermode == "x unified"
    assert list(figure.layout.xaxis.range) == [index.min(), index.max()]
    assert "No saved snowpack" in catchment_swe_figure(snowpack.iloc[:0]).layout.annotations[0].text
    assert not catchment_swe_figure(snowpack.assign(swe_mm=float("nan"))).data


def test_gap_figure_without_data_is_empty():
    window = (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-02-01"))
    figure = gap_figure(pd.DataFrame({"a": []}), window, [SeriesView("a", "A", "°C")], "a")
    assert not figure.data


def test_catchment_swe_discharge_uses_a_hidden_independent_axis():
    index = pd.date_range("2024-01-01", periods=3)
    frame = pd.DataFrame(
        {
            "swe_mm": [30, 25, 20],
            "rain_mm": [2, 3, 0],
            "melt_mm": [0, 5, 1],
            "liquid_water_input_mm": [2, 8, 1],
            "discharge_m3_s": [20, None, 30],
        },
        index=index,
    )
    figure = catchment_swe_figure(frame, discharge_label="Kaalasjärvi")
    swe, rain, melt, discharge = figure.data
    assert discharge.name == "Observed discharge — Kaalasjärvi"
    assert discharge.type == "scatter" and discharge.mode == "lines"
    assert discharge.yaxis == "y3" and discharge.xaxis in (None, "x")
    assert list(discharge.y[::2]) == [20, 30]
    assert pd.isna(discharge.y[1]) and discharge.connectgaps is False
    assert "m³/s" in discharge.hovertemplate
    assert discharge.zorder > swe.zorder
    assert figure.layout.yaxis3.visible is False
    assert figure.layout.yaxis3.overlaying == "y"
    assert figure.layout.yaxis3.rangemode == "tozero"
    assert rain.yaxis == melt.yaxis == "y2"
    assert figure.layout.yaxis2.title.text == "Rain + snowmelt [mm/day]"
    assert figure.layout.hovermode == "x unified"
    assert len(catchment_swe_figure(frame.assign(discharge_m3_s=float("nan"))).data) == 3


def test_heatmap_day_maps_leap_axis_to_calendar_day():
    # Day 61 maps to March 1 in both years; February 29 is valid only in a leap year.
    assert prep_page.heatmap_day({"points": [{"x": 61, "y": 2023}]}) == pd.Timestamp("2023-03-01")
    assert prep_page.heatmap_day({"points": [{"x": 60, "y": 2024}]}) == pd.Timestamp("2024-02-29")
    assert prep_page.heatmap_day({"points": [{"x": 60, "y": 2023}]}) is None
    assert prep_page.heatmap_day({"points": []}) is None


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
