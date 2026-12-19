"""SMHI Open Data provider (metobs weather observations and hydroobs discharge)."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from datetime import UTC, datetime

from kalix.analysis.catchment_geometry import full_catchment_geometry
from kalix.core.models import Catchment, SeriesMeta, SeriesSpec, Station, parameter_info
from kalix.providers.base import (
    CatchmentResult,
    FetchMode,
    ParsedBatch,
    ProviderError,
    RawPayload,
)
from kalix.providers.smhi.catalog import (
    PARAMETERS,
    PERIOD_PRIORITY,
    data_url,
    quality_class,
    smhi_parameter,
    station_description_url,
    station_list_url,
)
from kalix.providers.smhi.catchment import (
    SUM_TOLERANCE,
    find_outlet,
    geometry_request,
    main_catchment_rows,
    upstream_ids,
)
from kalix.providers.smhi.client import SmhiClient
from kalix.providers.smhi.parser import (
    parse_smhi_csv,
    station_details_from_api,
    station_from_preamble,
)


class SmhiProvider:
    name = "smhi"

    def __init__(
        self,
        client: SmhiClient | None = None,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._client = client
        self._clock = clock

    @property
    def client(self) -> SmhiClient:
        if self._client is None:
            self._client = SmhiClient()
        return self._client

    def describe_series(self, spec: SeriesSpec) -> SeriesMeta:
        parameter = smhi_parameter(spec.parameter)
        return SeriesMeta(
            unit=parameter_info(spec.parameter).unit,
            time_convention=parameter.time_convention,
            source_parameter=f"{parameter.api}/{parameter.parameter_id}",
            description=parameter.source_column,
        )

    def list_stations(self, parameter: str) -> list[Station]:
        smhi = smhi_parameter(parameter)
        response = self.client.get(station_list_url(smhi))
        try:
            entries = response.json()["station"]
        except (ValueError, KeyError) as error:
            raise ProviderError("Unexpected SMHI station list format.") from error
        stations = []
        for entry in entries:
            station_id = str(entry.get("key") or entry.get("id"))
            stations.append(
                Station(
                    provider=self.name,
                    station_id=station_id,
                    name=entry.get("name") or entry.get("title", station_id),
                    latitude=entry.get("latitude"),
                    longitude=entry.get("longitude"),
                    elevation_m=entry.get("height"),
                    raw={"active": entry.get("active")},
                )
            )
        return stations

    def fetch_station(self, spec: SeriesSpec) -> Station:
        """Station description (owner, network, activity, catchment) for ``spec``'s station.

        Raises SeriesNotFoundError when SMHI has no description for the station.
        """
        parameter = smhi_parameter(spec.parameter)
        url = station_description_url(parameter, spec.station_id)
        response = self.client.get(url)
        try:
            payload = response.json()
        except ValueError as error:
            raise ProviderError(f"Invalid JSON from {url}") from error
        return station_details_from_api(payload, self.name, parameter.api)

    def fetch_catchment(
        self, station_id: str, catchment_number: int, area_km2: float
    ) -> CatchmentResult | None:
        """Upstream catchment outline of a hydroobs station from SMHI's SVAR sub-catchments.

        Returns None when no sub-catchment matches the station's catchment number and
        size. Raises ProviderError when a request or response fails.
        """
        outlet = find_outlet(self.client, catchment_number, area_km2)
        if outlet is None:
            return None
        ids, summed = upstream_ids(main_catchment_rows(self.client, outlet), outlet.aro_id)
        notes = []
        if abs(summed - outlet.upstream_area_m2) > SUM_TOLERANCE * outlet.upstream_area_m2:
            notes.append(
                f"Polygon areas sum to {summed / 1e6:.1f} km², SMHI states "
                f"{outlet.upstream_area_m2 / 1e6:.1f} km²."
            )
        response = geometry_request(self.client, outlet, ids)
        try:
            features = response.json()["features"]
        except (ValueError, KeyError, TypeError) as error:
            raise ProviderError("Unexpected WFS geometry response.") from error
        raw = response.content
        catchment = Catchment(
            provider=self.name,
            station_id=station_id,
            aro_id=outlet.aro_id,
            name=outlet.name,
            area_km2=outlet.area_m2 / 1e6,
            upstream_area_km2=outlet.upstream_area_m2 / 1e6,
            polygon_count=len(features),
            geometry=full_catchment_geometry(features),
            source=f"SMHI SVAR {outlet.svar_version}, {outlet.district}".replace("  ", " "),
            sha256=hashlib.sha256(raw).hexdigest(),
            fetched_at=self._clock(),
        )
        return CatchmentResult(catchment, raw, notes)

    def fetch(self, spec: SeriesSpec, mode: FetchMode) -> list[RawPayload]:
        parameter = smhi_parameter(spec.parameter)
        periods = (
            parameter.full_periods if mode is FetchMode.FULL else parameter.incremental_periods
        )
        payloads = []
        for period in sorted(periods, key=PERIOD_PRIORITY.__getitem__):
            url = data_url(parameter, spec.station_id, period)
            response = self.client.get(url)
            payloads.append(
                RawPayload(
                    url=url,
                    content=response.content,
                    content_type=response.headers.get("content-type", "text/csv"),
                    period=period,
                    priority=PERIOD_PRIORITY[period],
                    fetched_at=self._clock(),
                )
            )
        return payloads

    def parse(self, payload: RawPayload, spec: SeriesSpec) -> ParsedBatch:
        parameter = smhi_parameter(spec.parameter)
        parsed = parse_smhi_csv(payload.content, parameter.source_column)
        observations = parsed.observations.copy()
        observations["quality_class"] = [
            quality_class(parameter.api, code).value for code in observations["quality_raw"]
        ]
        station = station_from_preamble(parsed, self.name)
        if station and station.station_id and station.station_id != spec.station_id:
            raise ProviderError(
                f"Payload is for station {station.station_id}, expected {spec.station_id}."
            )
        return ParsedBatch(observations=observations, station=station, notes=parsed.notes)


SUPPORTED_PARAMETERS = tuple(PARAMETERS)
