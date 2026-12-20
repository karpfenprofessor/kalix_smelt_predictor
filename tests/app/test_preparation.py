from dataclasses import replace
from threading import Lock

import pandas as pd
import pytest

from kalix.app import prep_page
from kalix.app.data_jobs import JobProgress
from kalix.app.prep_page import PREPARATION_STEPS, run_preparation, settings_text, update_prep
from kalix.services import (
    default_window,
    preparation_gaps,
    preparation_source,
    prepare_all,
    windowed_coverage,
)

from .data import END, NIKKALUOKTA, START, TARFALA, _delete_days

pytestmark = pytest.mark.integration


def test_preparation_persists_catchment_band_temperatures(context, served):
    from datetime import UTC, datetime

    from kalix.core.models import CatchmentElevation

    # The generic CSV fixture gives every weather station the same elevation.
    for url, content in served.responses.items():
        if "/station/179960/" in url and isinstance(content, bytes):
            served.responses[url] = content.replace(b";1143.653;", b";500;")
    context.sync.sync(context.catalog.series)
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


def test_preparation_tab_functions_show_summary_gaps_and_fits(synced):
    _relax_overlap(synced)
    _delete_days(synced, NIKKALUOKTA, "2024-07-10", "2024-07-19")
    job = JobProgress(Lock(), "Prepare", PREPARATION_STEPS)
    run_preparation(synced, START, END, job)
    assert synced.store.read_window() == (pd.Timestamp(START), pd.Timestamp(END))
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


@pytest.mark.parametrize(
    ("start", "end"),
    [("2024-06-01", "2024-01-01"), (None, None), ("1990-01-01", "1990-02-01")],
)
def test_preparation_window_validation(synced, start, end):
    with pytest.raises(ValueError):
        run_preparation(synced, start, end, JobProgress(Lock(), "Prepare", PREPARATION_STEPS))
    assert synced.store.read_window() is None  # nothing stored after a failure


def test_default_window_is_common_overlap(synced):
    start, end = default_window(synced)
    table = synced.store.series_table()
    assert start == table["first_date"].max() and end == table["last_date"].min()
    assert prep_page.date_picker_values(synced)[:4] == (START, END, START, END)


def test_preparation_bounds_ignore_missing_values_and_disable_without_all_series(synced):
    series_id = synced.catalog.by_alias(NIKKALUOKTA).series_id
    with synced.store._lock:
        synced.store._con.execute(
            "UPDATE observations SET value=NULL WHERE series_id=? AND label_date=?",
            [series_id, START],
        )
    synced.store.write_window(START, END)
    first, last, start, end, disabled, _ = prep_page.date_picker_values(synced)
    assert (first, last, start, end, disabled) == ("2024-05-02", END, "2024-05-02", END, False)
    _delete_days(synced, NIKKALUOKTA, START, END)
    assert prep_page.date_picker_values(synced)[:5] == (None, None, None, None, True)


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
