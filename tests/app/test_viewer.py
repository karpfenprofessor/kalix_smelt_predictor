import pandas as pd
import pytest

from kalix.app import data_page, prep_page, viewer
from kalix.app.figures import (
    SeriesView,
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


def test_gap_figure_without_data_is_empty():
    window = (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-02-01"))
    figure = gap_figure(pd.DataFrame({"a": []}), window, [SeriesView("a", "A", "°C")], "a")
    assert not figure.data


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
