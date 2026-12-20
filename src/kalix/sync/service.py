"""Incremental, idempotent synchronization of configured series into the store."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta

import pandas as pd
from rasterio.transform import array_bounds
from shapely.errors import ShapelyError

from kalix.analysis.catchment_geometry import (
    GEOMETRY_METHOD,
    LAYER_METHOD,
    full_catchment_geometry,
)
from kalix.analysis.hypsometry import compute_elevation_layers, geometry_bounds
from kalix.core.config import ForecastLocation
from kalix.core.models import Catchment, CatchmentElevation, CatchmentMapLayers, SeriesSpec
from kalix.providers.base import DataProvider, FetchMode, ProviderError, RawPayload
from kalix.providers.copernicus.dem import DemWindow, decode_window
from kalix.providers.smhi.forecast import SmhiForecastProvider
from kalix.storage import IngestInfo, RawArchive, TimeSeriesStore, sha256_bytes


@dataclass
class PayloadReport:
    url: str
    period: str
    status: str  # "ingested" | "unchanged" | "failed"
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    error: str | None = None


@dataclass
class SeriesReport:
    series_id: str
    mode: FetchMode
    payloads: list[PayloadReport] = field(default_factory=list)
    error: str | None = None
    notes: list[str] = field(default_factory=list)  # non-fatal, e.g. station lookup failed

    @property
    def ok(self) -> bool:
        return self.error is None and all(p.status != "failed" for p in self.payloads)

    @property
    def inserted(self) -> int:
        return sum(p.inserted for p in self.payloads)

    @property
    def updated(self) -> int:
        return sum(p.updated for p in self.payloads)

    def summary(self) -> str:
        if self.error:
            return f"{self.series_id}: FAILED – {self.error}"
        parts = [
            f"{p.period}: {p.status}"
            + (f" ({p.inserted} inserted, {p.updated} updated)" if p.status == "ingested" else "")
            + (f" – {p.error}" if p.error else "")
            for p in self.payloads
        ]
        text = (
            f"{self.series_id} [{self.mode.value}]: {self.inserted} inserted, "
            f"{self.updated} updated; " + "; ".join(parts)
        )
        return text + "".join(f" (note: {note})" for note in self.notes)


@dataclass(frozen=True)
class ForecastReport:
    station_id: str
    name: str
    steps: int = 0
    error: str | None = None
    # Forecast replacement counts are not observation insert/update counts.
    inserted: int = 0
    updated: int = 0

    @property
    def ok(self) -> bool:
        return self.error is None

    def summary(self) -> str:
        prefix = f"Forecast {self.name} ({self.station_id})"
        if self.error:
            return f"{prefix}: FAILED – {self.error}; previous future forecast retained."
        return f"{prefix}: {self.steps} future steps saved (latest snapshot only)."


@dataclass(frozen=True)
class CatchmentRebuildReport:
    provider: str
    station_id: str
    error: str | None = None
    notes: tuple[str, ...] = ()

    def summary(self) -> str:
        prefix = f"{self.provider}:{self.station_id}"
        if self.error:
            return f"{prefix}: saved catchment data unchanged – {self.error}"
        result = f"{prefix}: rebuilt full-resolution boundary, elevation statistics and map bands."
        return " ".join((result, *self.notes))


class SyncService:
    def __init__(
        self,
        store: TimeSeriesStore,
        providers: Mapping[str, DataProvider],
        archive: RawArchive,
        *,
        archive_refresh_days: int = 30,
        dem_fetch: Callable[[tuple[float, float, float, float]], DemWindow] | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        forecast_provider: SmhiForecastProvider | None = None,
    ) -> None:
        self.store = store
        self.providers = providers
        self.archive = archive
        self.archive_refresh = timedelta(days=archive_refresh_days)
        self.dem_fetch = dem_fetch
        self.clock = clock
        self.forecast_provider = forecast_provider

    def sync_forecasts(
        self,
        locations: Iterable[ForecastLocation],
        *,
        on_location: Callable[[str], None] | None = None,
    ) -> list[ForecastReport]:
        locations = list(locations)
        now = self.clock()
        self.store.prune_forecasts(now, [location.station_id for location in locations])
        reports = []
        for index, location in enumerate(locations, 1):
            if on_location:
                on_location(f"{index} of {len(locations)} · {location.name}")
            try:
                if self.forecast_provider is None:
                    raise ProviderError("No forecast provider configured.")
                snapshot = self.forecast_provider.fetch(location, now)
                if not self.store.replace_forecast(location.station_id, snapshot):
                    raise ProviderError("SMHI returned an older forecast issue.")
            except ProviderError as error:
                reports.append(ForecastReport(location.station_id, location.name, error=str(error)))
            else:
                reports.append(
                    ForecastReport(location.station_id, location.name, steps=len(snapshot.frame))
                )
        return reports

    def provider_for(self, spec: SeriesSpec) -> DataProvider:
        try:
            return self.providers[spec.provider]
        except KeyError:
            raise ProviderError(f"No provider configured for {spec.provider!r}.") from None

    def register(self, specs: Iterable[SeriesSpec]) -> None:
        for spec in specs:
            self.store.register_series(spec, self.provider_for(spec).describe_series(spec))

    def choose_mode(self, spec: SeriesSpec, force_full: bool = False) -> FetchMode:
        if force_full:
            return FetchMode.FULL
        last_full = self.store.sync_state(spec.series_id).get("last_full_sync")
        if last_full is None:
            return FetchMode.FULL
        now = self.clock().astimezone(UTC).replace(tzinfo=None)
        if now - pd.Timestamp(last_full).to_pydatetime() >= self.archive_refresh:
            return FetchMode.FULL
        return FetchMode.INCREMENTAL

    def sync(
        self,
        specs: Iterable[SeriesSpec],
        *,
        force_full: bool = False,
        reload_catchments: bool = True,
        on_series: Callable[[str], None] | None = None,
    ) -> list[SeriesReport]:
        specs = list(specs)
        self.register(specs)
        reports = []
        for index, spec in enumerate(specs, 1):
            if on_series:
                on_series(f"{index} of {len(specs)} · {spec.display_label}")
            reports.append(
                self.sync_series(spec, force_full=force_full, reload_catchment=reload_catchments)
            )
        return reports

    def sync_series(
        self, spec: SeriesSpec, *, force_full: bool = False, reload_catchment: bool = True
    ) -> SeriesReport:
        mode = self.choose_mode(spec, force_full)
        report = SeriesReport(spec.series_id, mode)
        provider = self.provider_for(spec)
        try:
            payloads = provider.fetch(spec, mode)
        except ProviderError as error:
            report.error = str(error)
            self.store.record_failure(spec.series_id, None, str(error))
            return report
        for payload in payloads:
            report.payloads.append(self._ingest(spec, provider, payload))
        self._refresh_station(spec, provider, report)
        if force_full and reload_catchment:
            try:
                result = self._reload_catchment(spec, provider, report.notes)
            except ValueError as error:
                report.notes.append(str(error))
            else:
                if result:
                    report.notes.append(result)
        if mode is FetchMode.FULL and report.ok:
            self.store.mark_full_sync(spec.series_id, self.clock())
        return report

    def _refresh_station(
        self, spec: SeriesSpec, provider: DataProvider, report: SeriesReport
    ) -> None:
        """Update station details on every sync; a failure only adds a note."""
        fetch_station = getattr(provider, "fetch_station", None)
        if fetch_station is None:
            return
        try:
            station = fetch_station(spec)
        except ProviderError as error:
            report.notes.append(f"Station data not updated: {error}")
            return
        self.store.update_station_details(station)

    def reload_catchment(
        self, spec: SeriesSpec, progress: Callable[[str, str], None] | None = None
    ) -> CatchmentRebuildReport:
        """Fetch both sources for a gauge, without downloading its observation archive."""
        key = (spec.provider, spec.station_id)
        notes: list[str] = []
        try:
            self._reload_catchment(
                spec, self.provider_for(spec), notes, require_elevation=True, progress=progress
            )
        except (ValueError, ProviderError) as error:
            return CatchmentRebuildReport(*key, error=str(error))
        return CatchmentRebuildReport(*key, notes=tuple(notes))

    def _reload_catchment(
        self,
        spec: SeriesSpec,
        provider: DataProvider,
        notes: list[str],
        *,
        require_elevation: bool = False,
        progress: Callable[[str, str], None] | None = None,
    ) -> str | None:
        """Build from fresh inputs and replace the saved products in one store operation."""
        fetch_catchment = getattr(provider, "fetch_catchment", None)
        if progress:
            progress("boundary", spec.display_label)
        if fetch_catchment is None:
            if require_elevation:
                raise ValueError("This provider does not supply catchment boundaries.")
            return None
        station = self.store.station(spec.provider, spec.station_id)
        number = station.get("catchment_number") if station else None
        area = station.get("catchment_area_km2") if station else None
        if require_elevation and (pd.isna(number) or pd.isna(area)):
            fetch_station = getattr(provider, "fetch_station", None)
            if fetch_station is not None:
                details = fetch_station(spec)
                self.store.update_station_details(details)
                number, area = details.catchment_number, details.catchment_area_km2
        if pd.isna(number) or pd.isna(area):
            if require_elevation:
                raise ValueError("The gauge has no catchment number or upstream area.")
            return None
        try:
            result = fetch_catchment(spec.station_id, int(number), float(area))
            if result is not None:
                self.archive.save(provider.name, result.raw, ".json")
        except (ProviderError, OSError, ValueError, ShapelyError) as error:
            raise ValueError(f"Catchment geometry not updated: {error}") from error
        if result is None:
            raise ValueError(
                f"No matching SMHI catchment for {area:g} km² (main catchment {int(number)})."
            )
        notes.extend(result.notes)
        catchment = asdict(result.catchment)
        if progress:
            progress("elevation", spec.display_label)
        if self.dem_fetch is None:
            if require_elevation:
                raise ValueError("No Copernicus elevation source is configured.")
            elevation, layers = None, None
        else:
            try:
                window = self.dem_fetch(geometry_bounds(catchment["geometry"]))
                digest, _ = self.archive.save("copernicus", window.raw, ".tif")
                if progress:
                    progress("build", spec.display_label)
                elevation, layers = self._derive_elevation(catchment, window, digest)
            except (ProviderError, OSError, ValueError, ShapelyError) as error:
                raise ValueError(f"Catchment elevation not updated: {error}") from error
        if progress:
            progress("save", spec.display_label)
        self.store.save_catchment_data(result.catchment, elevation, layers)
        return (
            "Catchment boundary and elevation reloaded."
            if elevation is not None
            else "Catchment boundary reloaded; no elevation source configured."
        )

    def _derive_elevation(
        self, catchment: dict, window: DemWindow, digest: str
    ) -> tuple[CatchmentElevation, CatchmentMapLayers]:
        stats, bands = compute_elevation_layers(
            window.elevation, window.transform, catchment["geometry"]
        )
        now = self.clock()
        elevation = CatchmentElevation(
            provider=catchment["provider"],
            station_id=catchment["station_id"],
            band_edges_m=stats.band_edges_m,
            area_fractions=stats.area_fractions,
            min_m=stats.min_m,
            mean_m=stats.mean_m,
            median_m=stats.median_m,
            max_m=stats.max_m,
            area_km2=stats.area_km2,
            cell_count=stats.cell_count,
            void_cells=stats.void_cells,
            source=window.source,
            sha256=digest,
            catchment_sha256=catchment["sha256"],
            fetched_at=now,
        )
        layers = CatchmentMapLayers(
            provider=catchment["provider"],
            station_id=catchment["station_id"],
            bands=bands,
            catchment_sha256=catchment["sha256"],
            dem_sha256=digest,
            method=f"{GEOMETRY_METHOD}/{LAYER_METHOD}",
            created_at=now,
        )
        return elevation, layers

    def rebuild_catchments(
        self, progress: Callable[[str, str], None] | None = None
    ) -> list[CatchmentRebuildReport]:
        """Rebuild from the two archived inputs only; never perform network requests."""
        elevations = self.store.catchment_elevations()
        reports = []
        for key, record in self.store.catchments().items():
            label = f"{key[0]}:{key[1]}"
            try:
                if progress:
                    progress("archives", label)
                if key not in elevations:
                    raise ValueError("No saved DEM reference.")
                payload = json.loads(
                    self.archive.load(f"{record['provider']}/{record['sha256']}.json")
                )
                previous = elevations[key]
                raw = self.archive.load(f"copernicus/{previous['sha256']}.tif")
                if progress:
                    progress("build", label)
                geometry = full_catchment_geometry(payload["features"])
                data, transform = decode_window(raw)
                west, south, east, north = array_bounds(*data.shape, transform)
                gw, gs, ge, gn = geometry_bounds(geometry, padding=0)
                if gw < west - 1e-9 or gs < south - 1e-9 or ge > east + 1e-9 or gn > north + 1e-9:
                    raise ValueError("Saved DEM does not cover the original boundary.")
                updated = {**record, "geometry": geometry, "geometry_method": GEOMETRY_METHOD}
                catchment = Catchment(**updated)
                window = DemWindow(data, transform, raw, previous["source"])
                elevation, layers = self._derive_elevation(updated, window, previous["sha256"])
                if progress:
                    progress("save", label)
                self.store.save_catchment_data(catchment, elevation, layers)
            except (OSError, ValueError, KeyError, RuntimeError, ShapelyError) as error:
                reports.append(CatchmentRebuildReport(*key, error=str(error)))
            else:
                reports.append(CatchmentRebuildReport(*key))
        return reports

    def _ingest(
        self, spec: SeriesSpec, provider: DataProvider, payload: RawPayload
    ) -> PayloadReport:
        digest = sha256_bytes(payload.content)
        if self.store.last_ok_sha(spec.series_id, payload.url) == digest:
            self.store.mark_checked(spec.series_id)
            return PayloadReport(payload.url, payload.period, "unchanged")
        digest, raw_path = self.archive.save(provider.name, payload.content, payload.suffix)
        info = IngestInfo(
            provider=provider.name,
            url=payload.url,
            period=payload.period,
            priority=payload.priority,
            fetched_at=payload.fetched_at,
            sha256=digest,
            raw_path=raw_path,
        )
        try:
            batch = provider.parse(payload, spec)
            result = self.store.apply_batch(spec.series_id, info, batch.observations, batch.station)
        except (ProviderError, ValueError) as error:
            self.store.record_failure(spec.series_id, info, str(error))
            return PayloadReport(payload.url, payload.period, "failed", error=str(error))
        return PayloadReport(
            payload.url,
            payload.period,
            "ingested",
            inserted=result.inserted,
            updated=result.updated,
            unchanged=result.unchanged,
        )

    def reparse(self, specs: Iterable[SeriesSpec]) -> list[PayloadReport]:
        """Re-apply archived payloads (e.g. after a parser fix) in their original order."""
        by_id = {spec.series_id: spec for spec in specs}
        reports = []
        for row in self.store.ok_ingests(by_id).itertuples(index=False):
            spec = by_id[row.series_id]
            provider = self.provider_for(spec)
            content = self.archive.load(row.raw_path)
            payload = RawPayload(
                url=row.url,
                content=content,
                content_type="text/csv",
                period=row.period,
                priority=int(row.priority),
                fetched_at=pd.Timestamp(row.fetched_at).to_pydatetime(),
            )
            info = IngestInfo(
                provider=provider.name,
                url=row.url,
                period=row.period,
                priority=int(row.priority),
                fetched_at=payload.fetched_at,
                sha256=row.sha256,
                raw_path=row.raw_path,
            )
            try:
                batch = provider.parse(payload, spec)
                result = self.store.apply_batch(
                    spec.series_id, info, batch.observations, batch.station
                )
            except (ProviderError, ValueError) as error:
                reports.append(PayloadReport(row.url, row.period, "failed", error=str(error)))
                continue
            reports.append(
                PayloadReport(
                    row.url,
                    row.period,
                    "ingested",
                    result.inserted,
                    result.updated,
                    result.unchanged,
                )
            )
        return reports
