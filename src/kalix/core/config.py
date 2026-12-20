"""Project paths and the declarative series catalog (config/catalog.toml)."""

from __future__ import annotations

import math
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from kalix.core.models import SeriesSpec

CATALOG_RELATIVE = Path("config") / "catalog.toml"


@dataclass(frozen=True)
class SnowZoneConfig:
    name: str
    temperature: str  # series alias
    weight: float


@dataclass(frozen=True)
class SnowConfig:
    """Default series assignment for the snow model page."""

    precipitation: str
    zones: tuple[SnowZoneConfig, ...]
    discharge: str | None = None


@dataclass(frozen=True)
class PreparationConfig:
    """Gap filling for temperature series: donor height-offset model, then interpolation.

    ``donors`` maps a temperature alias to the alias of the other station it is
    modelled on. Only the configured pairs are used; no station is inferred.
    """

    donors: tuple[tuple[str, str], ...]
    max_interp_days: int = 3
    min_overlap_days: int = 60

    def donor_for(self, alias: str) -> str | None:
        return dict(self.donors).get(alias)

    @property
    def aliases(self) -> tuple[str, ...]:
        return tuple(target for target, _ in self.donors)


@dataclass(frozen=True)
class ForecastLocation:
    station_id: str
    name: str
    longitude: float
    latitude: float

    def __post_init__(self) -> None:
        if (
            not self.station_id
            or not self.name
            or not math.isfinite(self.longitude)
            or not math.isfinite(self.latitude)
            or not -180 <= self.longitude <= 180
            or not -90 <= self.latitude <= 90
        ):
            raise ValueError("Invalid forecast location.")


@dataclass(frozen=True)
class Catalog:
    series: tuple[SeriesSpec, ...]
    archive_refresh_days: int = 30
    snow: SnowConfig | None = None
    preparation: PreparationConfig | None = None
    forecasts: tuple[ForecastLocation, ...] = ()

    def __post_init__(self) -> None:
        if len({point.station_id for point in self.forecasts}) != len(self.forecasts):
            raise ValueError("Duplicate forecast station.")
        seen_ids, seen_aliases = set(), set()
        for spec in self.series:
            if spec.series_id in seen_ids:
                raise ValueError(f"Series configured twice: {spec.series_id}.")
            if spec.alias in seen_aliases:
                raise ValueError(f"Series alias used twice: {spec.alias}.")
            seen_ids.add(spec.series_id)
            seen_aliases.add(spec.alias)
        if self.snow:
            needed = [self.snow.precipitation, *(zone.temperature for zone in self.snow.zones)]
            if self.snow.discharge:
                needed.append(self.snow.discharge)
            unknown = [alias for alias in needed if alias not in seen_aliases]
            if unknown:
                raise ValueError(f"Snow configuration references unknown series: {unknown}.")
        if self.preparation:
            for target, donor in self.preparation.donors:
                if target == donor:
                    raise ValueError(f"Series {target} cannot be its own donor.")
                missing = [alias for alias in (target, donor) if alias not in seen_aliases]
                if missing:
                    raise ValueError(f"Preparation references unknown series: {missing}.")

    def by_alias(self, alias: str) -> SeriesSpec:
        for spec in self.series:
            if spec.alias == alias:
                return spec
        raise KeyError(alias)

    def by_id(self, series_id: str) -> SeriesSpec:
        for spec in self.series:
            if spec.series_id == series_id:
                return spec
        raise KeyError(series_id)

    def select(self, keys: list[str] | None) -> list[SeriesSpec]:
        """Select series by id or alias; all series when ``keys`` is empty."""
        if not keys:
            return list(self.series)
        selected = []
        for key in keys:
            try:
                selected.append(self.by_id(key))
            except KeyError:
                try:
                    selected.append(self.by_alias(key))
                except KeyError:
                    raise ValueError(f"Unknown series {key!r}.") from None
        return selected


def parse_catalog(text: str) -> Catalog:
    data = tomllib.loads(text)
    settings = data.get("settings", {})
    series = tuple(
        SeriesSpec(
            provider=str(entry["provider"]),
            station_id=str(entry["station"]),
            parameter=str(entry["parameter"]),
            alias=str(entry["alias"]),
            label=str(entry.get("label", "")),
        )
        for entry in data.get("series", [])
    )
    snow = None
    if "snow" in data:
        raw = data["snow"]
        snow = SnowConfig(
            precipitation=raw["precipitation"],
            discharge=raw.get("discharge"),
            zones=tuple(
                SnowZoneConfig(str(zone["name"]), str(zone["temperature"]), float(zone["weight"]))
                for zone in raw.get("zones", [])
            ),
        )
    preparation = None
    if "preparation" in data:
        raw = data["preparation"]
        preparation = PreparationConfig(
            donors=tuple(
                (str(target), str(donor)) for target, donor in raw.get("donors", {}).items()
            ),
            max_interp_days=int(raw.get("max_interp_days", 3)),
            min_overlap_days=int(raw.get("min_overlap_days", 60)),
        )
    return Catalog(
        series=series,
        archive_refresh_days=int(settings.get("archive_refresh_days", 30)),
        snow=snow,
        preparation=preparation,
        forecasts=tuple(
            ForecastLocation(
                station_id=str(entry["station"]),
                name=str(entry["name"]),
                longitude=float(entry["longitude"]),
                latitude=float(entry["latitude"]),
            )
            for entry in data.get("forecasts", [])
        ),
    )


@dataclass(frozen=True)
class AppConfig:
    """Resolved locations for one project directory."""

    root: Path
    catalog: Catalog = field(compare=False)

    @property
    def data_dir(self) -> Path:
        return self.root / "data"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "kalix.duckdb"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"


def find_root(start: str | Path | None = None) -> Path:
    """Locate the project via $KALIX_ROOT or by searching upward for config/catalog.toml."""
    if start is None and os.environ.get("KALIX_ROOT"):
        start = os.environ["KALIX_ROOT"]
        candidate = Path(start).resolve()
        if (candidate / CATALOG_RELATIVE).is_file():
            return candidate
        raise FileNotFoundError(f"KALIX_ROOT has no {CATALOG_RELATIVE}: {candidate}")
    location = Path.cwd() if start is None else Path(start).resolve()
    for candidate in (location, *location.parents):
        if (candidate / CATALOG_RELATIVE).is_file():
            return candidate
    raise FileNotFoundError(
        f"No {CATALOG_RELATIVE} found from {location}. Run inside the project or set KALIX_ROOT."
    )


def load_config(root: str | Path | None = None) -> AppConfig:
    root_path = find_root(root)
    catalog = parse_catalog((root_path / CATALOG_RELATIVE).read_text(encoding="utf-8"))
    return AppConfig(root=root_path, catalog=catalog)
