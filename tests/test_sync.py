from pathlib import Path

import pytest
from conftest import daily_rows, fixture_bytes, hydro_csv, metobs_csv

from kalix.core.models import SeriesSpec
from kalix.providers import FetchMode
from kalix.storage import RawArchive, TimeSeriesStore, sha256_bytes
from kalix.sync import SyncService

pytestmark = pytest.mark.integration

TEMP = SeriesSpec("smhi", "178970", "air_temperature_daily_mean", "tarfala_temperature_c")
FLOW = SeriesSpec("smhi", "1456", "discharge_daily_mean", "kaalasjarvi_discharge_m3_s")
ARCHIVE = "178970/period/corrected-archive/data.csv"
RECENT = "178970/period/latest-months/data.csv"
HYDRO = "1456/period/corrected-archive/data.csv"


def temp_csv(start, values, quality="Y"):
    return metobs_csv("178970", "Tarfala A", "Lufttemperatur", daily_rows(start, values, quality))


@pytest.fixture
def service(tmp_path, smhi, clock):
    store = TimeSeriesStore(tmp_path / "db.duckdb")
    service = SyncService(
        store, {"smhi": smhi}, RawArchive(tmp_path / "raw"), archive_refresh_days=30, clock=clock
    )
    yield service
    store.close()


@pytest.fixture
def served(routes):
    routes[ARCHIVE] = temp_csv("2026-01-01", [1.0, 2.0, 3.0, 4.0], "G")
    routes[RECENT] = temp_csv("2026-01-03", [3.3, 4.0, 5.0])  # preliminary, overlaps archive
    routes[HYDRO] = hydro_csv("1456", daily_rows("2026-01-01", [10.0, None, 12.0], "O"))
    routes["2/station/178970.json"] = fixture_bytes("station_metobs_tarfala_temperature.json")
    routes["1/station/1456.json"] = fixture_bytes("station_hydroobs_kaalasjarvi.json")
    return routes


def test_first_sync_is_full_and_archive_wins_overlaps(service, served):
    reports = service.sync([TEMP, FLOW])
    assert all(report.ok for report in reports)
    assert reports[0].mode is FetchMode.FULL
    values = service.store.read_frame([TEMP])["tarfala_temperature_c"]
    # Corrected archive (priority 20) keeps 2026-01-03 = 3.0 over preliminary 3.3.
    assert values.tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
    flow = service.store.read_frame([FLOW])["kaalasjarvi_discharge_m3_s"]
    assert flow.isna().tolist() == [False, True, False]


def test_second_sync_is_incremental_noop(service, served):
    service.sync([TEMP, FLOW])
    calls_before = len(served.calls)
    reports = service.sync([TEMP, FLOW])
    assert [report.mode for report in reports] == [FetchMode.INCREMENTAL] * 2
    assert sum(report.inserted + report.updated for report in reports) == 0
    assert {p.status for report in reports for p in report.payloads} == {"unchanged"}
    data_calls = [url for url in served.calls[calls_before:] if "/period/" in url]
    assert len(data_calls) == 2  # latest-months + hydro archive only
    assert len(service.store.ingest_history()) == 3  # no new ingest rows


def test_new_recent_data_is_added_incrementally(service, served):
    service.sync([TEMP])
    served[RECENT] = temp_csv("2026-01-03", [3.3, 4.0, 5.0, 6.0])
    report = service.sync([TEMP])[0]
    assert (report.inserted, report.updated) == (1, 0)
    assert service.store.sync_state(TEMP.series_id)["watermark"].isoformat()[:10] == "2026-01-06"


def test_corrected_archive_replaces_preliminary_values_with_revision(service, served, clock):
    service.sync([TEMP])
    clock.advance(days=31)
    served[ARCHIVE] = temp_csv("2026-01-01", [1.0, 2.0, 3.0, 4.0, 5.5], "G")
    report = service.sync([TEMP])[0]
    assert report.mode is FetchMode.FULL
    assert report.updated == 1
    revisions = service.store.revisions(TEMP.series_id).set_index("label_date")
    # First sync: the archive already superseded the preliminary 3.3 on 2026-01-03.
    assert revisions.loc["2026-01-03", "value"] == 3.3
    assert revisions.loc["2026-01-05", "value"] == 5.0
    assert revisions.loc["2026-01-05", "quality_raw"] == "Y"


def test_raw_payloads_are_archived_byte_identical(service, served, tmp_path):
    service.sync([TEMP])
    history = service.store.ingest_history()
    for row in history.itertuples():
        content = (tmp_path / "raw" / row.raw_path).read_bytes()
        assert sha256_bytes(content) == row.sha256
    assert Path(tmp_path / "raw" / history.iloc[0]["raw_path"]).parent.name == "smhi"


def test_fetch_failure_is_reported_and_other_series_continue(service, served):
    served[HYDRO] = 404
    reports = service.sync([FLOW, TEMP])
    assert not reports[0].ok and "404" in reports[0].error
    assert reports[1].ok
    assert "404" in service.store.sync_state(FLOW.series_id)["last_error"]
    # A failed full sync is retried as full next time.
    assert service.choose_mode(FLOW) is FetchMode.FULL


def test_parse_failure_is_logged_and_keeps_existing_data(service, served):
    service.sync([TEMP])
    served[RECENT] = b"\xef\xbb\xbfgarbage;without;header\n"
    report = service.sync([TEMP])[0]
    assert report.payloads[0].status == "failed"
    history = service.store.ingest_history()
    assert history.iloc[0]["status"] == "failed"
    assert history.iloc[0]["raw_path"]  # failed payload is still archived for inspection
    assert len(service.store.read_long([TEMP.series_id])) == 5


def test_reparse_reapplies_archived_payloads_without_changes(service, served):
    service.sync([TEMP, FLOW])
    reports = service.reparse([TEMP, FLOW])
    assert len(reports) == 3
    assert all(r.status == "ingested" and r.inserted == 0 and r.updated == 0 for r in reports)


def test_failing_station_description_is_a_note_not_a_failure(service, served):
    del served.responses["2/station/178970.json"]
    report = service.sync([TEMP])[0]
    assert report.ok  # observations still ingested
    assert report.inserted > 0
    assert any("Station data not updated" in note for note in report.notes)
    assert "note" in report.summary()
