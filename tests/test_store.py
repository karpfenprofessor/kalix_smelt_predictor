from datetime import UTC, datetime

import pandas as pd
import pytest

from kalix.core.models import SeriesMeta, SeriesSpec, Station
from kalix.storage import IngestInfo, TimeSeriesStore

pytestmark = pytest.mark.integration

SPEC = SeriesSpec("test", "1", "air_temperature_daily_mean", "temp_c", "Temp")
OTHER = SeriesSpec("test", "2", "precipitation_daily_sum", "precip_mm", "Precip")
META = SeriesMeta(unit="°C", time_convention="test", source_parameter="t/1")


def observations(start: str, values, quality="G", quality_class="verified") -> pd.DataFrame:
    dates = pd.date_range(start, periods=len(values), freq="D")
    return pd.DataFrame(
        {
            "label_date": dates,
            "value": values,
            "quality_raw": quality,
            "quality_class": quality_class,
            "period_start_utc": dates + pd.Timedelta(seconds=1),
            "period_end_utc": dates + pd.Timedelta(days=1),
        }
    )


def info(priority: int = 10, sha: str = "abc", url: str = "u") -> IngestInfo:
    return IngestInfo("test", url, "p", priority, datetime(2026, 1, 1, tzinfo=UTC), sha, None)


@pytest.fixture
def store(tmp_path):
    store = TimeSeriesStore(tmp_path / "db.duckdb")
    store.register_series(SPEC, META)
    store.register_series(OTHER, META)
    yield store
    store.close()


def test_insert_and_read_wide_frame_on_complete_calendar(store):
    result = store.apply_batch(SPEC.series_id, info(), observations("2020-01-01", [1.0, None, 3.0]))
    assert (result.inserted, result.updated, result.unchanged) == (3, 0, 0)
    store.apply_batch(OTHER.series_id, info(), observations("2020-01-05", [0.0]))
    frame = store.read_frame([SPEC, OTHER])
    assert list(frame.index) == list(pd.date_range("2020-01-01", "2020-01-05"))
    assert frame["temp_c"].isna().tolist() == [False, True, False, True, True]
    assert frame["temp_c_missing"].tolist() == [False, True, False, True, True]
    assert frame["temp_c_quality"].iloc[0] == "G"
    assert frame["precip_mm"].iloc[-1] == 0.0  # genuine zero stays zero
    assert store.sync_state(SPEC.series_id)["watermark"].isoformat()[:10] == "2020-01-03"


def test_reapplying_identical_data_changes_nothing(store):
    batch = observations("2020-01-01", [1.0, 2.0])
    store.apply_batch(SPEC.series_id, info(), batch)
    again = store.apply_batch(SPEC.series_id, info(), batch)
    assert (again.inserted, again.updated, again.unchanged) == (0, 0, 2)
    assert store.revisions(SPEC.series_id).empty


def test_changed_value_creates_revision(store):
    store.apply_batch(
        SPEC.series_id, info(), observations("2020-01-01", [1.0, 2.0], "Y", "suspect")
    )
    result = store.apply_batch(SPEC.series_id, info(), observations("2020-01-02", [2.5, 4.0]))
    assert (result.inserted, result.updated, result.unchanged) == (1, 1, 0)
    revisions = store.revisions(SPEC.series_id)
    assert len(revisions) == 1
    assert revisions.iloc[0]["value"] == 2.0 and revisions.iloc[0]["quality_raw"] == "Y"
    stored = store.read_long([SPEC.series_id]).set_index("label_date")
    assert stored.loc["2020-01-02", "value"] == 2.5


def test_lower_priority_never_overrides_higher(store):
    store.apply_batch(SPEC.series_id, info(priority=20), observations("2020-01-01", [1.0]))
    result = store.apply_batch(SPEC.series_id, info(priority=10), observations("2020-01-01", [9.0]))
    assert result.updated == 0
    assert store.read_long([SPEC.series_id])["value"].tolist() == [1.0]


def test_higher_priority_confirmation_raises_rank_without_revision(store):
    store.apply_batch(SPEC.series_id, info(priority=10), observations("2020-01-01", [1.0]))
    store.apply_batch(SPEC.series_id, info(priority=20), observations("2020-01-01", [1.0]))
    assert store.read_long([SPEC.series_id])["priority"].tolist() == [20]
    assert store.revisions(SPEC.series_id).empty
    later = store.apply_batch(SPEC.series_id, info(priority=10), observations("2020-01-01", [5.0]))
    assert later.updated == 0


def test_failure_inside_transaction_rolls_back(store, monkeypatch):
    store.apply_batch(SPEC.series_id, info(), observations("2020-01-01", [1.0]))

    def broken(self, station):
        raise RuntimeError("disk full")

    monkeypatch.setattr(TimeSeriesStore, "_upsert_station", broken)
    with pytest.raises(RuntimeError):
        store.apply_batch(
            SPEC.series_id,
            info(sha="new"),
            observations("2020-01-01", [5.0, 6.0]),
            station=Station("test", "1", "X"),
        )
    assert store.read_long([SPEC.series_id])["value"].tolist() == [1.0]
    assert store.last_ok_sha(SPEC.series_id, "u") == "abc"
    assert len(store.ingest_history()) == 1


def test_unregistered_series_and_invalid_rows_are_rejected(store):
    with pytest.raises(ValueError, match="not registered"):
        store.apply_batch("x:y:z", info(), observations("2020-01-01", [1.0]))
    with pytest.raises(ValueError, match="quality_class"):
        store.apply_batch(SPEC.series_id, info(), observations("2020-01-01", [1.0], "G", "bogus"))


def test_failures_are_logged_without_touching_data(store):
    store.record_failure(SPEC.series_id, info(sha="bad"), "parse error")
    history = store.ingest_history()
    assert history.iloc[0]["status"] == "failed"
    assert store.sync_state(SPEC.series_id)["last_error"] == "parse error"
    assert store.last_ok_sha(SPEC.series_id, "u") is None


def test_station_metadata_and_persistence(tmp_path):
    path = tmp_path / "db.duckdb"
    with TimeSeriesStore(path) as store:
        store.register_series(SPEC, META)
        store.apply_batch(
            SPEC.series_id, info(), observations("2020-01-01", [1.0]), Station("test", "1", "Alpha")
        )
    with TimeSeriesStore(path) as store:
        table = store.series_table()
        assert table.iloc[0]["station_name"] == "Alpha"
        assert int(table.iloc[0]["values"]) == 1


def test_read_frame_with_explicit_bounds_and_no_data(store):
    frame = store.read_frame([SPEC], "2021-01-01", "2021-01-03")
    assert len(frame) == 3 and frame["temp_c_missing"].all()
    assert store.read_frame([SPEC]).empty


def test_station_details_and_data_file_fields_do_not_overwrite_each_other(store):
    store.register_series(SPEC, META)
    store.apply_batch(
        SPEC.series_id,
        info(),
        observations("2020-01-01", [1.0]),
        Station("test", "1", "Alpha", latitude=67.9, elevation_m=1143.0, measuring_height_m=2.0),
    )
    store.update_station_details(
        Station(
            "test",
            "1",
            "",
            owner="SMHI",
            network="CORE",
            active=True,
            first_observation=datetime(1995, 11, 1, 3, tzinfo=UTC),
        )
    )
    # A later sparse description response must not erase stored details.
    store.update_station_details(Station("test", "1", "", owner=None, active=False))
    # A later data-file parse must not erase description fields.
    store.apply_batch(
        SPEC.series_id,
        info(sha="def"),
        observations("2020-01-02", [2.0]),
        Station("test", "1", "Alpha", latitude=67.9, elevation_m=1143.0, measuring_height_m=2.0),
    )
    row = store.stations().iloc[0]
    assert row["name"] == "Alpha" and row["latitude"] == pytest.approx(67.9)
    assert row["measuring_height_m"] == pytest.approx(2.0)
    assert row["owner"] == "SMHI" and row["network"] == "CORE"
    assert bool(row["active"]) is False
    assert pd.Timestamp(row["first_observation"]) == pd.Timestamp("1995-11-01 03:00")


def test_version_one_database_is_migrated_in_place(tmp_path):
    import duckdb

    path = tmp_path / "old.duckdb"
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE schema_version (version INTEGER NOT NULL)")
    con.execute("INSERT INTO schema_version VALUES (1)")
    con.execute(
        """CREATE TABLE stations (provider VARCHAR NOT NULL, station_id VARCHAR NOT NULL,
           name VARCHAR NOT NULL, latitude DOUBLE, longitude DOUBLE, elevation_m DOUBLE,
           raw_metadata JSON, updated_at TIMESTAMP NOT NULL, PRIMARY KEY (provider, station_id))"""
    )
    con.execute(
        "INSERT INTO stations VALUES ('test', '1', 'Alpha', 67.9, 18.6, 1143.0, NULL, now())"
    )
    con.close()

    with TimeSeriesStore(path) as store:
        row = store.stations().iloc[0]
        assert row["name"] == "Alpha" and row["elevation_m"] == pytest.approx(1143.0)
        assert row["owner"] is None or pd.isna(row["owner"])
        store.update_station_details(Station("test", "1", "", owner="SMHI"))
        assert store.stations().iloc[0]["owner"] == "SMHI"
    with TimeSeriesStore(path) as store:  # reopening is a no-op
        assert store.stations().iloc[0]["owner"] == "SMHI"
        assert store._con.execute("SELECT version FROM schema_version").fetchone()[0] == 12
        assert store.discharge_model_metadata() is None


def test_preparation_window_round_trip(store):
    assert store.read_window() is None
    store.write_window("2020-01-01", "2023-12-31")
    store.write_window("2021-02-03", "2022-04-05")  # replaces
    assert store.read_window() == (pd.Timestamp("2021-02-03"), pd.Timestamp("2022-04-05"))
