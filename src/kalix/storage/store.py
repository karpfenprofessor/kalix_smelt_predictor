"""DuckDB-backed time-series store: the only module that talks to the database.

Observations are upserted per (series_id, label_date). A delivery replaces a
stored row only when its priority is at least as high; replaced rows are kept in
observation_revisions. Each payload is applied in one transaction.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb
import pandas as pd

if TYPE_CHECKING:
    from kalix.providers.smhi.forecast import ForecastSnapshot

from kalix.core.models import (
    Catchment,
    CatchmentElevation,
    CatchmentMapLayers,
    SeriesMeta,
    SeriesSpec,
    Station,
    validate_observations,
)

SCHEMA_VERSION = 12


class StoreLockedError(RuntimeError):
    """Another process holds the database (DuckDB allows one writer process)."""


@dataclass(frozen=True)
class IngestInfo:
    """Where a payload came from; stored in the ingest ledger."""

    provider: str
    url: str
    period: str
    priority: int
    fetched_at: datetime
    sha256: str
    raw_path: str | None


@dataclass(frozen=True)
class IngestResult:
    ingest_id: int
    inserted: int
    updated: int
    unchanged: int


def _now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


def _naive_utc(value: datetime | None) -> datetime | None:
    if value is None or value.tzinfo is None:
        return value
    return value.astimezone(UTC).replace(tzinfo=None)


class TimeSeriesStore:
    def __init__(self, path: str | Path, *, read_only: bool = False) -> None:
        self.path = Path(path)
        if not read_only:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._con = duckdb.connect(str(self.path), read_only=read_only)
        except duckdb.IOException as error:
            raise StoreLockedError(
                f"Database {self.path} is in use by another process (e.g. the running app). "
                "Close it or run the action from the app."
            ) from error
        self._lock = threading.RLock()
        if not read_only:
            self._migrate()

    # -- lifecycle -----------------------------------------------------------------
    def close(self) -> None:
        with self._lock:
            self._con.close()

    def __enter__(self) -> TimeSeriesStore:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def _migrate(self) -> None:
        schema = resources.files("kalix.storage").joinpath("schema.sql").read_text("utf-8")
        with self._lock:
            self._con.execute(schema)
            row = self._con.execute("SELECT max(version) FROM schema_version").fetchone()
            if row[0] is None:
                self._con.execute("INSERT INTO schema_version VALUES (?)", [SCHEMA_VERSION])
            elif row[0] > SCHEMA_VERSION:
                raise RuntimeError(
                    f"Database schema {row[0]} is newer than this program ({SCHEMA_VERSION})."
                )
            elif row[0] < SCHEMA_VERSION:
                self._con.execute("UPDATE schema_version SET version = ?", [SCHEMA_VERSION])

    def _query(self, sql: str, params: Sequence | None = None) -> pd.DataFrame:
        with self._lock:
            return self._con.execute(sql, params or []).df()

    # -- catalog -------------------------------------------------------------------
    def prune_forecasts(self, now: datetime, station_ids: Sequence[str] | None = None) -> None:
        with self._lock:
            if station_ids is None:
                self._con.execute(
                    "DELETE FROM forecast_steps WHERE valid_at <= ?", [_naive_utc(now)]
                )
            elif station_ids:
                self._con.execute(
                    "DELETE FROM forecast_steps WHERE valid_at <= ? AND station_id IN "
                    "(SELECT unnest(?))",
                    [_naive_utc(now), list(station_ids)],
                )

    def replace_forecast(self, station_id: str, snapshot: ForecastSnapshot) -> bool:
        """Atomically replace a snapshot; never roll back to an older SMHI issue."""
        frame = snapshot.frame.copy()
        for column in ("valid_at", "interval_start"):
            frame[column] = pd.to_datetime(frame[column], utc=True).dt.tz_localize(None)
        frame.insert(0, "station_id", station_id)
        with self._lock:
            self._con.register("_forecast_frame", frame)
            self._con.execute("BEGIN TRANSACTION")
            try:
                previous = self._con.execute(
                    "SELECT created_at FROM forecast_snapshots WHERE station_id = ?", [station_id]
                ).fetchone()
                if previous and previous[0] > _naive_utc(snapshot.created_at):
                    self._con.execute("ROLLBACK")
                    return False
                self._con.execute("DELETE FROM forecast_steps WHERE station_id = ?", [station_id])
                self._con.execute(
                    """INSERT OR REPLACE INTO forecast_snapshots VALUES (?, ?, ?, ?, ?, ?)""",
                    [
                        station_id,
                        _naive_utc(snapshot.created_at),
                        _naive_utc(snapshot.reference_at),
                        _naive_utc(snapshot.fetched_at),
                        snapshot.longitude,
                        snapshot.latitude,
                    ],
                )
                self._con.execute("INSERT INTO forecast_steps SELECT * FROM _forecast_frame")
                self._con.execute("COMMIT")
            except Exception:
                self._con.execute("ROLLBACK")
                raise
            finally:
                self._con.unregister("_forecast_frame")
        return True

    def read_forecast(self, station_id: str, now: datetime) -> pd.DataFrame:
        """Return only future steps with issue metadata; stored timestamps are UTC."""
        return self._query(
            """SELECT s.*, m.created_at, m.reference_at, m.fetched_at, m.longitude, m.latitude
               FROM forecast_steps s JOIN forecast_snapshots m USING (station_id)
               WHERE s.station_id = ? AND s.valid_at > ? ORDER BY s.valid_at""",
            [station_id, _naive_utc(now)],
        )

    def register_series(self, spec: SeriesSpec, meta: SeriesMeta) -> None:
        with self._lock:
            self._con.execute(
                """
                INSERT INTO series VALUES (?, ?, ?, ?, ?, ?, ?, 'P1D', ?, ?)
                ON CONFLICT (series_id) DO UPDATE SET
                    alias = excluded.alias, label = excluded.label, unit = excluded.unit,
                    time_convention = excluded.time_convention,
                    source_parameter = excluded.source_parameter
                """,
                [
                    spec.series_id,
                    spec.provider,
                    spec.station_id,
                    spec.parameter,
                    spec.alias,
                    spec.display_label,
                    meta.unit,
                    meta.time_convention,
                    meta.source_parameter,
                ],
            )
            self._con.execute(
                "INSERT INTO sync_state (series_id) VALUES (?) ON CONFLICT DO NOTHING",
                [spec.series_id],
            )

    def _upsert_station(self, station: Station) -> None:
        """Write the data-file fields (name, position, periods, preamble).

        Only the columns named here are updated, so station details written by
        ``update_station_details`` survive.
        """
        self._con.execute(
            """
            INSERT INTO stations (provider, station_id, name, latitude, longitude, elevation_m,
                                  measuring_height_m, raw_metadata, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (provider, station_id) DO UPDATE SET
                name = excluded.name, latitude = excluded.latitude,
                longitude = excluded.longitude, elevation_m = excluded.elevation_m,
                measuring_height_m = COALESCE(excluded.measuring_height_m,
                                              stations.measuring_height_m),
                raw_metadata = excluded.raw_metadata, updated_at = excluded.updated_at
            """,
            [
                station.provider,
                station.station_id,
                station.name,
                station.latitude,
                station.longitude,
                station.elevation_m,
                station.measuring_height_m,
                json.dumps(station.raw, ensure_ascii=False, default=str),
                _now(),
            ],
        )
        self._con.execute(
            "DELETE FROM station_periods WHERE provider = ? AND station_id = ?",
            [station.provider, station.station_id],
        )
        for period in station.periods:
            self._con.execute(
                "INSERT INTO station_periods VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    station.provider,
                    station.station_id,
                    period.valid_from,
                    period.valid_to,
                    period.elevation_m,
                    period.latitude,
                    period.longitude,
                ],
            )

    def update_station_details(self, station: Station) -> None:
        """Write station description fields from the provider's station endpoint.

        Null fields keep their stored value, so a sparse response never erases data.
        Name, position, and periods are left to the data-file parser.
        """
        with self._lock:
            self._con.execute(
                """
                INSERT INTO stations (provider, station_id, name, owner, network, active,
                                      first_observation, last_observation, catchment_name,
                                      catchment_number, catchment_area_km2, region, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (provider, station_id) DO UPDATE SET
                    owner = COALESCE(excluded.owner, stations.owner),
                    network = COALESCE(excluded.network, stations.network),
                    active = COALESCE(excluded.active, stations.active),
                    first_observation = COALESCE(excluded.first_observation,
                                                 stations.first_observation),
                    last_observation = COALESCE(excluded.last_observation,
                                                stations.last_observation),
                    catchment_name = COALESCE(excluded.catchment_name, stations.catchment_name),
                    catchment_number = COALESCE(excluded.catchment_number,
                                                stations.catchment_number),
                    catchment_area_km2 = COALESCE(excluded.catchment_area_km2,
                                                  stations.catchment_area_km2),
                    region = COALESCE(excluded.region, stations.region),
                    updated_at = excluded.updated_at
                """,
                [
                    station.provider,
                    station.station_id,
                    station.name,
                    station.owner,
                    station.network,
                    station.active,
                    _naive_utc(station.first_observation),
                    _naive_utc(station.last_observation),
                    station.catchment_name,
                    station.catchment_number,
                    station.catchment_area_km2,
                    station.region,
                    _now(),
                ],
            )

    def save_catchment_data(
        self,
        catchment: Catchment,
        elevation: CatchmentElevation | None,
        layers: CatchmentMapLayers | None = None,
    ) -> None:
        """Replace boundary, statistics and map layers together, or roll back all."""
        if layers is not None and (
            elevation is None
            or layers.catchment_sha256 != catchment.sha256
            or layers.dem_sha256 != elevation.sha256
            or elevation.catchment_sha256 != catchment.sha256
            or (layers.provider, layers.station_id) != (catchment.provider, catchment.station_id)
            or (elevation.provider, elevation.station_id)
            != (catchment.provider, catchment.station_id)
        ):
            raise ValueError("Catchment map layers must match the boundary and DEM archives.")
        with self._lock:
            self._con.execute("BEGIN TRANSACTION")
            try:
                self.save_catchment(catchment)
                if elevation is not None:
                    self.save_catchment_elevation(elevation)
                else:
                    self._con.execute(
                        "DELETE FROM station_catchment_elevation "
                        "WHERE provider = ? AND station_id = ?",
                        [catchment.provider, catchment.station_id],
                    )
                self._con.execute(
                    "DELETE FROM station_catchment_maps WHERE provider = ? AND station_id = ?",
                    [catchment.provider, catchment.station_id],
                )
                if layers is not None:
                    self._con.execute(
                        "INSERT INTO station_catchment_maps VALUES (?, ?, ?, ?, ?, ?, ?)",
                        [
                            layers.provider,
                            layers.station_id,
                            json.dumps(layers.bands, separators=(",", ":")),
                            layers.catchment_sha256,
                            layers.dem_sha256,
                            layers.method,
                            _naive_utc(layers.created_at),
                        ],
                    )
                self._con.execute("COMMIT")
            except Exception:
                self._con.execute("ROLLBACK")
                raise

    def save_catchment(self, catchment: Catchment) -> None:
        with self._lock:
            self._con.execute(
                """
                INSERT OR REPLACE INTO station_catchments
                (provider, station_id, aro_id, name, area_km2, upstream_area_km2,
                 polygon_count, geometry, source, sha256, fetched_at, geometry_method)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    catchment.provider,
                    catchment.station_id,
                    catchment.aro_id,
                    catchment.name,
                    catchment.area_km2,
                    catchment.upstream_area_km2,
                    catchment.polygon_count,
                    json.dumps(catchment.geometry, separators=(",", ":")),
                    catchment.source,
                    catchment.sha256,
                    _naive_utc(catchment.fetched_at),
                    catchment.geometry_method,
                ],
            )

    def catchments(self) -> dict[tuple[str, str], dict]:
        """Stored catchments by (provider, station_id); ``geometry`` is parsed GeoJSON."""
        frame = self._query("SELECT * FROM station_catchments ORDER BY provider, station_id")
        records = {}
        for row in frame.to_dict("records"):
            row["geometry"] = json.loads(row["geometry"])
            records[(row["provider"], row["station_id"])] = row
        return records

    def catchment_maps(self, *, include_geometry: bool = True) -> dict[tuple[str, str], dict]:
        """Cached map layers; legacy catchments have no entry until rebuilt."""
        columns = "*" if include_geometry else "* EXCLUDE (bands)"
        frame = self._query(
            f"SELECT {columns} FROM station_catchment_maps ORDER BY provider, station_id"
        )
        records = {}
        for row in frame.to_dict("records"):
            if include_geometry:
                row["bands"] = json.loads(row["bands"])
            records[(row["provider"], row["station_id"])] = row
        return records

    def save_catchment_elevation(self, elevation: CatchmentElevation) -> None:
        with self._lock:
            self._con.execute(
                """
                INSERT OR REPLACE INTO station_catchment_elevation
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    elevation.provider,
                    elevation.station_id,
                    json.dumps(list(elevation.band_edges_m)),
                    json.dumps(list(elevation.area_fractions)),
                    elevation.min_m,
                    elevation.mean_m,
                    elevation.median_m,
                    elevation.max_m,
                    elevation.area_km2,
                    elevation.cell_count,
                    elevation.void_cells,
                    elevation.source,
                    elevation.sha256,
                    elevation.catchment_sha256,
                    _naive_utc(elevation.fetched_at),
                ],
            )

    def catchment_elevations(self) -> dict[tuple[str, str], dict]:
        """Stored elevation distributions by (provider, station_id); arrays are parsed lists."""
        frame = self._query(
            "SELECT * FROM station_catchment_elevation ORDER BY provider, station_id"
        )
        records = {}
        for row in frame.to_dict("records"):
            row["band_edges_m"] = json.loads(row["band_edges_m"])
            row["area_fractions"] = json.loads(row["area_fractions"])
            records[(row["provider"], row["station_id"])] = row
        return records

    def station(self, provider: str, station_id: str) -> dict | None:
        frame = self._query(
            "SELECT * EXCLUDE (raw_metadata) FROM stations WHERE provider = ? AND station_id = ?",
            [provider, station_id],
        )
        return frame.to_dict("records")[0] if len(frame) else None

    # -- writes --------------------------------------------------------------------
    def apply_batch(
        self,
        series_id: str,
        info: IngestInfo,
        observations: pd.DataFrame,
        station: Station | None = None,
    ) -> IngestResult:
        """Upsert one parsed payload atomically and record it in the ingest ledger."""
        frame = validate_observations(observations)
        incoming = pd.DataFrame(
            {
                "series_id": series_id,
                "label_date": frame["label_date"],
                "value": frame["value"],
                "quality_raw": frame["quality_raw"],
                "quality_class": frame["quality_class"],
                "period_start_utc": frame["period_start_utc"],
                "period_end_utc": frame["period_end_utc"],
            }
        )
        changed = """
            i.priority >= o.priority AND (
                o.value IS DISTINCT FROM i.value
                OR o.quality_raw IS DISTINCT FROM i.quality_raw
                OR o.quality_class IS DISTINCT FROM i.quality_class
                OR o.period_start_utc IS DISTINCT FROM i.period_start_utc
                OR o.period_end_utc IS DISTINCT FROM i.period_end_utc)
        """
        matched = "o.series_id = i.series_id AND o.label_date = i.label_date"
        with self._lock:
            con = self._con
            if (
                con.execute("SELECT 1 FROM series WHERE series_id = ?", [series_id]).fetchone()
                is None
            ):
                raise ValueError(f"Series {series_id} is not registered.")
            con.execute("BEGIN TRANSACTION")
            try:
                ingest_id = con.execute("SELECT nextval('ingest_seq')").fetchone()[0]
                if station is not None:
                    self._upsert_station(station)
                con.register("incoming_frame", incoming)
                con.execute(
                    f"""
                    CREATE OR REPLACE TEMP TABLE incoming AS
                    SELECT series_id, CAST(label_date AS DATE) AS label_date,
                           CAST(value AS DOUBLE) AS value,
                           CAST(quality_raw AS VARCHAR) AS quality_raw,
                           CAST(quality_class AS VARCHAR) AS quality_class,
                           CAST(period_start_utc AS TIMESTAMP) AS period_start_utc,
                           CAST(period_end_utc AS TIMESTAMP) AS period_end_utc,
                           {int(info.priority)} AS priority, {int(ingest_id)} AS ingest_id
                    FROM incoming_frame
                    """
                )
                con.unregister("incoming_frame")
                now = _now()
                con.execute(
                    f"""
                    INSERT INTO observation_revisions
                    SELECT o.series_id, o.label_date, o.value, o.quality_raw, o.quality_class,
                           o.period_start_utc, o.period_end_utc, o.priority, o.ingest_id, ?, ?
                    FROM observations o JOIN incoming i ON {matched}
                    WHERE {changed}
                    """,
                    [ingest_id, now],
                )
                updated = con.execute(
                    f"SELECT count(*) FROM observations o JOIN incoming i ON {matched} "
                    f"WHERE {changed}"
                ).fetchone()[0]
                con.execute(
                    f"""
                    UPDATE observations AS o SET
                        value = i.value, quality_raw = i.quality_raw,
                        quality_class = i.quality_class, period_start_utc = i.period_start_utc,
                        period_end_utc = i.period_end_utc, priority = i.priority,
                        ingest_id = i.ingest_id
                    FROM incoming AS i WHERE {matched} AND {changed}
                    """
                )
                # Same content confirmed by a higher-priority source: raise the rank only.
                con.execute(
                    f"""
                    UPDATE observations AS o SET priority = i.priority
                    FROM incoming AS i WHERE {matched} AND i.priority > o.priority
                    """
                )
                inserted = con.execute(
                    f"""
                    SELECT count(*) FROM incoming i
                    WHERE NOT EXISTS (SELECT 1 FROM observations o WHERE {matched})
                    """
                ).fetchone()[0]
                con.execute(
                    f"""
                    INSERT INTO observations
                    SELECT i.series_id, i.label_date, i.value, i.quality_raw, i.quality_class,
                           i.period_start_utc, i.period_end_utc, i.priority, i.ingest_id
                    FROM incoming i
                    WHERE NOT EXISTS (SELECT 1 FROM observations o WHERE {matched})
                    """
                )
                unchanged = len(incoming) - inserted - updated
                con.execute(
                    """
                    INSERT INTO ingests VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'ok', ?, ?, ?, NULL)
                    """,
                    [
                        ingest_id,
                        series_id,
                        info.provider,
                        info.url,
                        info.period,
                        info.priority,
                        _naive_utc(info.fetched_at),
                        info.sha256,
                        info.raw_path,
                        inserted,
                        updated,
                        unchanged,
                    ],
                )
                con.execute(
                    """
                    UPDATE sync_state SET
                        watermark = (SELECT max(label_date) FROM observations
                                     WHERE series_id = ? AND value IS NOT NULL),
                        last_checked = ?, last_error = NULL
                    WHERE series_id = ?
                    """,
                    [series_id, now, series_id],
                )
                con.execute("DROP TABLE incoming")
                con.execute("COMMIT")
            except BaseException:
                con.execute("ROLLBACK")
                raise
        return IngestResult(int(ingest_id), int(inserted), int(updated), int(unchanged))

    def record_failure(self, series_id: str, info: IngestInfo | None, error: str) -> None:
        """Log a failed fetch/parse without touching observations."""
        with self._lock:
            if info is not None:
                ingest_id = self._con.execute("SELECT nextval('ingest_seq')").fetchone()[0]
                self._con.execute(
                    """
                    INSERT INTO ingests VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'failed', 0, 0, 0, ?)
                    """,
                    [
                        ingest_id,
                        series_id,
                        info.provider,
                        info.url,
                        info.period,
                        info.priority,
                        _naive_utc(info.fetched_at),
                        info.sha256,
                        info.raw_path,
                        error,
                    ],
                )
            self._con.execute(
                "UPDATE sync_state SET last_error = ?, last_checked = ? WHERE series_id = ?",
                [error, _now(), series_id],
            )

    def mark_checked(self, series_id: str) -> None:
        with self._lock:
            self._con.execute(
                "UPDATE sync_state SET last_checked = ?, last_error = NULL WHERE series_id = ?",
                [_now(), series_id],
            )

    def mark_full_sync(self, series_id: str, when: datetime | None = None) -> None:
        with self._lock:
            self._con.execute(
                "UPDATE sync_state SET last_full_sync = ? WHERE series_id = ?",
                [_naive_utc(when) or _now(), series_id],
            )

    # -- sync bookkeeping reads ------------------------------------------------------
    def last_ok_sha(self, series_id: str, url: str) -> str | None:
        row = self._query(
            """
            SELECT sha256 FROM ingests WHERE series_id = ? AND url = ? AND status = 'ok'
            ORDER BY ingest_id DESC LIMIT 1
            """,
            [series_id, url],
        )
        return None if row.empty else str(row.iloc[0, 0])

    def sync_state(self, series_id: str) -> dict:
        frame = self._query("SELECT * FROM sync_state WHERE series_id = ?", [series_id])
        if frame.empty:
            return {}
        record = frame.iloc[0].to_dict()
        return {key: (None if pd.isna(value) else value) for key, value in record.items()}

    def ok_ingests(self, series_ids: Iterable[str] | None = None) -> pd.DataFrame:
        sql = "SELECT * FROM ingests WHERE status = 'ok' AND raw_path IS NOT NULL"
        params: list = []
        ids = list(series_ids or [])
        if ids:
            sql += " AND list_contains(?, series_id)"
            params.append(ids)
        return self._query(sql + " ORDER BY ingest_id", params)

    # -- data reads ----------------------------------------------------------------
    def series_table(self) -> pd.DataFrame:
        """Registered series with coverage statistics and sync state."""
        return self._query(
            """
            SELECT s.series_id, s.alias, s.label, s.provider, s.station_id, s.parameter,
                   s.unit, s.time_convention, st.name AS station_name,
                   min(o.label_date)::TIMESTAMP AS first_date,
                   max(o.label_date)::TIMESTAMP AS last_date,
                   count(o.label_date) AS rows,
                   count(o.value) AS values,
                   y.watermark::TIMESTAMP AS watermark, y.last_full_sync, y.last_checked,
                   y.last_error
            FROM series s
            LEFT JOIN observations o USING (series_id)
            LEFT JOIN stations st ON st.provider = s.provider AND st.station_id = s.station_id
            LEFT JOIN sync_state y USING (series_id)
            GROUP BY ALL
            ORDER BY s.series_id
            """
        )

    def common_observation_span(
        self, series_ids: Sequence[str]
    ) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        """Intersection of the non-null observation spans of all requested series."""
        spans = self._query(
            """
            SELECT min(label_date)::TIMESTAMP AS first_date,
                   max(label_date)::TIMESTAMP AS last_date
            FROM observations
            WHERE list_contains(?, series_id) AND value IS NOT NULL
            GROUP BY series_id
            """,
            [list(series_ids)],
        )
        if spans.empty or len(spans) != len(set(series_ids)):
            return None
        start, end = spans["first_date"].max(), spans["last_date"].min()
        return (start, end) if start <= end else None

    def read_long(
        self,
        series_ids: Sequence[str],
        start: str | datetime | None = None,
        end: str | datetime | None = None,
    ) -> pd.DataFrame:
        """Stored observations (no calendar filling) for the given series."""
        frame = self._query(
            """
            SELECT series_id, label_date::TIMESTAMP AS label_date, value, quality_raw,
                   quality_class, period_start_utc, period_end_utc, priority, ingest_id
            FROM observations
            WHERE list_contains(?, series_id)
              AND (?::DATE IS NULL OR label_date >= ?::DATE)
              AND (?::DATE IS NULL OR label_date <= ?::DATE)
            ORDER BY series_id, label_date
            """,
            [list(series_ids), start, start, end, end],
        )
        frame["value"] = frame["value"].astype("float64")
        return frame

    def read_frame(
        self,
        specs: Sequence[SeriesSpec],
        start: str | datetime | None = None,
        end: str | datetime | None = None,
    ) -> pd.DataFrame:
        """Wide daily frame on a complete calendar, named by series alias.

        Per series: ``<alias>`` (float, NaN when missing), ``<alias>_quality``
        (original code) and ``<alias>_missing`` (bool). Without explicit bounds
        the calendar spans all stored dates of the selected series.
        """
        long = self.read_long([spec.series_id for spec in specs], start, end)
        if start is None or end is None:
            if long.empty and (start is None or end is None):
                return pd.DataFrame(index=pd.DatetimeIndex([], name="date", freq="D"))
            start = start if start is not None else long["label_date"].min()
            end = end if end is not None else long["label_date"].max()
        calendar = pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D", name="date")
        columns = {}
        for spec in specs:
            part = long.loc[long["series_id"] == spec.series_id].set_index("label_date")
            part = part.reindex(calendar)
            columns[spec.alias] = part["value"].astype("float64")
            columns[f"{spec.alias}_quality"] = part["quality_raw"].astype(object)
            columns[f"{spec.alias}_missing"] = part["value"].isna()
        return pd.DataFrame(columns, index=calendar)

    # -- preparation (derived series) -----------------------------------------------
    def write_preparation(
        self,
        series_id: str,
        donor_series_id: str,
        frame: pd.DataFrame,
        fits: pd.DataFrame,
        summary: dict,
    ) -> None:
        """Replace one series' preparation atomically.

        ``frame`` has columns label_date, value, source, uncertainty; missing days are skipped.
        Observations are not touched.
        """
        filled = frame.loc[frame["source"] != "missing"]
        rows = filled.assign(series_id=series_id, donor_series_id=None)
        rows.loc[rows["source"] == "regression", "donor_series_id"] = donor_series_id
        fit_rows = fits.assign(series_id=series_id, donor_series_id=donor_series_id)
        with self._lock:
            con = self._con
            con.execute("BEGIN TRANSACTION")
            try:
                con.execute("DELETE FROM prepared_observations WHERE series_id = ?", [series_id])
                con.execute("DELETE FROM preparation_models WHERE series_id = ?", [series_id])
                con.execute("DELETE FROM preparation_summary WHERE series_id = ?", [series_id])
                con.register("prepared_frame", rows)
                con.execute(
                    """
                    INSERT INTO prepared_observations
                    SELECT series_id, CAST(label_date AS DATE), CAST(value AS DOUBLE),
                           CAST(source AS VARCHAR), CAST(donor_series_id AS VARCHAR),
                           CAST(uncertainty AS DOUBLE)
                    FROM prepared_frame
                    """
                )
                con.unregister("prepared_frame")
                con.register("fit_frame", fit_rows)
                con.execute(
                    """
                    INSERT INTO preparation_models
                    SELECT series_id, donor_series_id, pairs, intercept, sin1, cos1, sin2, cos2,
                           gamma, residual_sd, r2, fitted, reason
                    FROM fit_frame
                    """
                )
                con.unregister("fit_frame")
                con.execute(
                    "INSERT INTO preparation_summary VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        series_id,
                        donor_series_id,
                        _now(),
                        summary["observed_days"],
                        summary["interpolated_days"],
                        summary["regression_days"],
                        summary["missing_days"],
                        summary["holdout_pairs"],
                        summary["holdout_bias"],
                        summary["holdout_rmse"],
                    ],
                )
                con.execute("COMMIT")
            except BaseException:
                con.execute("ROLLBACK")
                raise

    def read_prepared(
        self,
        series_ids: Sequence[str],
        start: str | datetime | None = None,
        end: str | datetime | None = None,
    ) -> pd.DataFrame:
        """Prepared daily values (observed and filled days) for the given series."""
        frame = self._query(
            """
            SELECT series_id, label_date::TIMESTAMP AS label_date, value, source,
                   donor_series_id, uncertainty
            FROM prepared_observations
            WHERE list_contains(?, series_id)
              AND (?::DATE IS NULL OR label_date >= ?::DATE)
              AND (?::DATE IS NULL OR label_date <= ?::DATE)
            ORDER BY series_id, label_date
            """,
            [list(series_ids), start, start, end, end],
        )
        frame["value"] = frame["value"].astype("float64")
        return frame

    def write_window(self, start: str | datetime, end: str | datetime) -> None:
        """Remember the period kept for preparation (replaces any earlier one)."""
        with self._lock:
            self._con.execute(
                """
                INSERT INTO preparation_window VALUES (1, ?::DATE, ?::DATE, ?)
                ON CONFLICT (id) DO UPDATE SET start_date = excluded.start_date,
                    end_date = excluded.end_date, prepared_at = excluded.prepared_at
                """,
                [start, end, _now()],
            )

    def read_window(self) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        frame = self._query(
            "SELECT start_date::TIMESTAMP AS s, end_date::TIMESTAMP AS e FROM preparation_window"
        )
        if frame.empty:
            return None
        return pd.Timestamp(frame.at[0, "s"]), pd.Timestamp(frame.at[0, "e"])

    def replace_band_temperatures(self, results: list[tuple]) -> None:
        """Replace all derived bands and their provenance together, including obsolete runs."""
        with self._lock:
            con = self._con
            con.execute("BEGIN TRANSACTION")
            try:
                con.execute("DELETE FROM band_temperatures")
                con.execute("DELETE FROM band_temperature_runs")
                for provider, station_id, frame, metadata in results:
                    con.register(
                        "band_frame", frame.assign(provider=provider, station_id=station_id)
                    )
                    try:
                        con.execute("""
                            INSERT INTO band_temperatures
                            SELECT provider, station_id, CAST(label_date AS DATE),
                                   lower_m, upper_m, area_fraction, temperature_c,
                                   method, low_source, high_source FROM band_frame
                        """)
                    finally:
                        con.unregister("band_frame")
                    con.execute(
                        "INSERT INTO band_temperature_runs VALUES (?, ?, ?, ?)",
                        [provider, station_id, _now(), json.dumps(metadata)],
                    )
                con.execute("COMMIT")
            except BaseException:
                con.execute("ROLLBACK")
                raise

    def read_band_temperatures(self, start=None, end=None) -> pd.DataFrame:
        return self._query(
            """
            SELECT *, label_date::TIMESTAMP AS date FROM band_temperatures
            WHERE (?::DATE IS NULL OR label_date >= ?::DATE)
              AND (?::DATE IS NULL OR label_date <= ?::DATE)
            ORDER BY provider, station_id, label_date, lower_m
        """,
            [start, start, end, end],
        )

    def band_temperature_metadata(self) -> list[dict]:
        frame = self._query(
            "SELECT metadata FROM band_temperature_runs ORDER BY provider, station_id"
        )
        return [json.loads(value) for value in frame["metadata"]]

    def replace_snowpack(self, bands: pd.DataFrame, daily: pd.DataFrame, metadata: dict) -> None:
        """Replace the latest accepted run and all its results in one transaction."""
        with self._lock:
            con = self._con
            con.execute("BEGIN TRANSACTION")
            try:
                for table, frame in (("snowpack_bands", bands), ("snowpack_daily", daily)):
                    con.execute(f"DELETE FROM {table}")
                    con.register("_snowpack_frame", frame)
                    try:
                        con.execute(f"INSERT INTO {table} BY NAME SELECT * FROM _snowpack_frame")
                    finally:
                        con.unregister("_snowpack_frame")
                con.execute("DELETE FROM snowpack_runs")
                con.execute(
                    "INSERT INTO snowpack_runs VALUES (1, ?, ?)", [_now(), json.dumps(metadata)]
                )
                con.execute("COMMIT")
            except BaseException:
                con.execute("ROLLBACK")
                raise

    def snowpack_run(self) -> dict | None:
        frame = self._query("SELECT calculated_at, metadata FROM snowpack_runs WHERE id = 1")
        if frame.empty:
            return None
        return {
            "calculated_at": str(frame.at[0, "calculated_at"]),
            **json.loads(frame.at[0, "metadata"]),
        }

    def read_snowpack(self, start=None, end=None, *, per_band: bool = False) -> pd.DataFrame:
        table = "snowpack_bands" if per_band else "snowpack_daily"
        return self._query(
            f"""SELECT * FROM {table}
                WHERE (?::DATE IS NULL OR label_date >= ?::DATE)
                  AND (?::DATE IS NULL OR label_date <= ?::DATE)
                ORDER BY label_date{", lower_m" if per_band else ""}""",
            [start, start, end, end],
        )

    def preparation_models(self) -> pd.DataFrame:
        return self._query("SELECT * FROM preparation_models ORDER BY series_id")

    def replace_discharge_model(self, artifact: bytes, metadata: dict) -> None:
        """Replace one locally generated artifact and its provenance in a single statement."""
        if not isinstance(artifact, bytes) or not artifact:
            raise ValueError("A nonempty discharge model artifact is required.")
        with self._lock:
            self._con.execute(
                "INSERT OR REPLACE INTO discharge_models VALUES (1, ?, ?, ?)",
                [_now(), json.dumps(metadata, allow_nan=False), artifact],
            )

    def discharge_model_metadata(self) -> dict | None:
        """Inspect status without loading or deserializing the model artifact."""
        frame = self._query("SELECT fitted_at, metadata FROM discharge_models WHERE id = 1")
        if frame.empty:
            return None
        return {"fitted_at": str(frame.at[0, "fitted_at"]), **json.loads(frame.at[0, "metadata"])}

    def read_discharge_model(self) -> tuple[bytes, dict] | None:
        """Read a consistent pair of artifact bytes and provenance from the trusted local DB."""
        with self._lock:
            row = self._con.execute(
                "SELECT artifact, metadata FROM discharge_models WHERE id = 1"
            ).fetchone()
        return (bytes(row[0]), json.loads(row[1])) if row else None

    def preparation_summary(self) -> pd.DataFrame:
        return self._query("SELECT * FROM preparation_summary ORDER BY series_id")

    def ingest_history(self, limit: int = 50) -> pd.DataFrame:
        return self._query(
            """
            SELECT ingest_id, series_id, period, fetched_at, status, inserted, updated,
                   unchanged, sha256, raw_path, error
            FROM ingests ORDER BY ingest_id DESC LIMIT ?
            """,
            [limit],
        )

    def revisions(self, series_id: str) -> pd.DataFrame:
        return self._query(
            """
            SELECT * FROM observation_revisions WHERE series_id = ?
            ORDER BY label_date, replaced_at
            """,
            [series_id],
        )

    def stations(self) -> pd.DataFrame:
        return self._query(
            "SELECT * EXCLUDE (raw_metadata) FROM stations ORDER BY provider, station_id"
        )
