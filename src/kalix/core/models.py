"""Provider-independent domain model for daily time series."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

import numpy as np
import pandas as pd


class QualityClass(StrEnum):
    """Normalized quality class; the provider's original code is always kept alongside."""

    VERIFIED = "verified"
    SUSPECT = "suspect"
    UNVERIFIED = "unverified"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ParameterInfo:
    """Canonical parameter definition shared by all providers."""

    name: str
    label: str
    unit: str
    aggregation: str  # how daily values combine over longer periods: "mean" or "sum"
    category: str  # "weather" or "river"; used to group stations on the map


PARAMETERS: dict[str, ParameterInfo] = {
    info.name: info
    for info in (
        ParameterInfo(
            "air_temperature_daily_mean", "Air temperature (daily mean)", "°C", "mean", "weather"
        ),
        ParameterInfo(
            "precipitation_daily_sum", "Precipitation (daily sum)", "mm", "sum", "weather"
        ),
        ParameterInfo("discharge_daily_mean", "Discharge (daily mean)", "m³/s", "mean", "river"),
    )
}


def parameter_info(name: str) -> ParameterInfo:
    try:
        return PARAMETERS[name]
    except KeyError:
        known = ", ".join(sorted(PARAMETERS))
        raise ValueError(f"Unknown parameter {name!r}; known parameters: {known}.") from None


@dataclass(frozen=True)
class SeriesSpec:
    """One configured series: which provider, station, and parameter, plus display names.

    ``alias`` is the column name used in wide frames (e.g. ``tarfala_temperature_c``).
    """

    provider: str
    station_id: str
    parameter: str
    alias: str
    label: str = ""

    def __post_init__(self) -> None:
        parameter_info(self.parameter)
        if not self.alias.isidentifier():
            raise ValueError(f"Series alias must be a valid identifier: {self.alias!r}.")
        if not self.provider or not self.station_id:
            raise ValueError("Series provider and station_id must be nonempty.")

    @property
    def series_id(self) -> str:
        return f"{self.provider}:{self.station_id}:{self.parameter}"

    @property
    def info(self) -> ParameterInfo:
        return parameter_info(self.parameter)

    @property
    def display_label(self) -> str:
        return self.label or f"{self.station_id} – {self.info.label}"


@dataclass(frozen=True)
class SeriesMeta:
    """Provider-supplied description of how a series is measured."""

    unit: str
    time_convention: str
    source_parameter: str
    description: str = ""


@dataclass(frozen=True)
class StationPeriod:
    """A period with a fixed station position (stations are sometimes moved)."""

    valid_from: datetime | None
    valid_to: datetime | None
    elevation_m: float | None
    latitude: float | None
    longitude: float | None


@dataclass(frozen=True)
class Station:
    """Station metadata. Each field is optional; providers fill what they offer.

    Position fields come from the data files, the ``owner`` … ``region`` fields from
    the provider's station description endpoint.
    """

    provider: str
    station_id: str
    name: str
    latitude: float | None = None
    longitude: float | None = None
    elevation_m: float | None = None
    periods: tuple[StationPeriod, ...] = ()
    raw: dict = field(default_factory=dict, compare=False)
    measuring_height_m: float | None = None  # sensor height above ground
    owner: str | None = None
    network: str | None = None  # e.g. "CORE" or "ADDITIONAL"
    active: bool | None = None
    first_observation: datetime | None = None
    last_observation: datetime | None = None
    catchment_name: str | None = None
    catchment_number: int | None = None
    catchment_area_km2: float | None = None
    region: int | None = None


@dataclass(frozen=True)
class Catchment:
    """Upstream catchment of a river station (not used by the snow model).

    ``geometry`` is a full-resolution dissolved GeoJSON MultiPolygon; ``area_km2`` and
    ``upstream_area_km2`` come from the provider's catchment data.
    """

    provider: str
    station_id: str
    aro_id: str
    name: str
    area_km2: float | None
    upstream_area_km2: float
    polygon_count: int
    geometry: dict
    source: str
    sha256: str
    fetched_at: datetime
    geometry_method: str = "full-resolution-v1"


@dataclass(frozen=True)
class CatchmentElevation:
    """Area-weighted elevation distribution for display and band temperature preparation.

    ``band_edges_m`` has one more entry than ``area_fractions``; the fractions sum to 1.
    ``catchment_sha256`` ties the result to the catchment outline it was computed from.
    """

    provider: str
    station_id: str
    band_edges_m: tuple[float, ...]
    area_fractions: tuple[float, ...]
    min_m: float
    mean_m: float
    median_m: float
    max_m: float
    area_km2: float
    cell_count: int
    void_cells: int
    source: str
    sha256: str
    catchment_sha256: str
    fetched_at: datetime


@dataclass(frozen=True)
class CatchmentMapLayers:
    """Cached elevation polygons tied to both archives and the generation method."""

    provider: str
    station_id: str
    bands: dict
    catchment_sha256: str
    dem_sha256: str
    method: str
    created_at: datetime


# Columns every provider's parsed observations must have (in this order).
OBSERVATION_COLUMNS = (
    "label_date",  # source's daily label (date, no time zone)
    "value",  # float, NaN when the source row has no measurement
    "quality_raw",  # original provider quality code, None if absent
    "quality_class",  # QualityClass value
    "period_start_utc",  # measurement window start (naive UTC timestamp) or NaT
    "period_end_utc",  # measurement window end (naive UTC timestamp) or NaT
)


def empty_observations() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "label_date": pd.Series(dtype="datetime64[ns]"),
            "value": pd.Series(dtype="float64"),
            "quality_raw": pd.Series(dtype="object"),
            "quality_class": pd.Series(dtype="object"),
            "period_start_utc": pd.Series(dtype="datetime64[ns]"),
            "period_end_utc": pd.Series(dtype="datetime64[ns]"),
        }
    )


def validate_observations(frame: pd.DataFrame) -> pd.DataFrame:
    """Check the shared observation schema and return a normalized copy."""
    missing = [column for column in OBSERVATION_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Observations lack columns: {', '.join(missing)}.")
    result = frame.loc[:, list(OBSERVATION_COLUMNS)].copy()
    result["label_date"] = pd.to_datetime(result["label_date"]).dt.normalize()
    if result["label_date"].isna().any():
        raise ValueError("Observations contain missing label dates.")
    if result["label_date"].duplicated().any():
        duplicates = result.loc[result["label_date"].duplicated(), "label_date"]
        raise ValueError(f"Duplicate label dates, e.g. {duplicates.iloc[0].date()}.")
    result["value"] = pd.to_numeric(result["value"], errors="raise").astype("float64")
    if not np.isfinite(result["value"].dropna().to_numpy()).all():
        raise ValueError("Observations contain non-finite values.")
    valid_classes = {member.value for member in QualityClass}
    classes = result["quality_class"].astype(object)
    if not classes.isin(valid_classes).all():
        raise ValueError("Observations contain an unknown quality_class.")
    result["quality_class"] = classes
    result["quality_raw"] = (
        result["quality_raw"].astype(object).where(result["quality_raw"].notna(), None)
    )
    for column in ("period_start_utc", "period_end_utc"):
        result[column] = pd.to_datetime(result[column])
    return result.sort_values("label_date", ignore_index=True)
