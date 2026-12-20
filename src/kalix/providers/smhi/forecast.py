"""SMHI SNOW1g point forecasts, kept separate from daily observations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime

import pandas as pd

from kalix.core.config import ForecastLocation
from kalix.providers.base import ProviderError
from kalix.providers.smhi.client import SmhiClient

BASE_URL = "https://opendata-download-metfcst.smhi.se/api/category/snow1g/version/1"
PARAMETERS = (
    "air_temperature",
    "precipitation_amount_mean",
    "wind_speed",
    "wind_speed_of_gust",
)


@dataclass(frozen=True)
class ForecastSnapshot:
    created_at: datetime
    reference_at: datetime
    fetched_at: datetime
    longitude: float
    latitude: float
    frame: pd.DataFrame


def forecast_url(location: ForecastLocation) -> str:
    return (
        f"{BASE_URL}/geotype/point/lon/{location.longitude:.6f}"
        f"/lat/{location.latitude:.6f}/data.json"
    )


def _timestamp(value: str) -> datetime:
    stamp = pd.Timestamp(value)
    if pd.isna(stamp) or stamp.tzinfo is None:
        raise ValueError("Forecast timestamps must include a timezone.")
    return stamp.tz_convert("UTC").to_pydatetime()


def parse_forecast(data: dict, now: datetime) -> ForecastSnapshot:
    """Keep native UTC steps and interval totals; normalize SMHI missing values."""
    if not isinstance(data, dict) or not isinstance(data.get("timeSeries"), list):
        raise ValueError("Invalid forecast response structure.")
    created = _timestamp(data["createdTime"])
    reference = _timestamp(data["referenceTime"])
    longitude, latitude = map(float, data["geometry"]["coordinates"])
    if not (-180 <= longitude <= 180 and -90 <= latitude <= 90):
        raise ValueError("Invalid forecast grid coordinates.")
    rows = []
    for step in data["timeSeries"]:
        if not isinstance(step, dict) or not isinstance(step.get("data"), dict):
            raise ValueError("Invalid forecast step structure.")
        valid = _timestamp(step["time"])
        start = _timestamp(step["intervalParametersStartTime"])
        if start >= valid:
            raise ValueError("Invalid forecast interval.")
        values = {}
        for required in ("air_temperature", "precipitation_amount_mean"):
            if required not in step["data"]:
                raise ValueError(f"Forecast step is missing required parameter {required}.")
        for parameter in PARAMETERS:
            raw = step["data"].get(parameter)
            value = None if raw is None or raw == 9999 else float(raw)
            if value is not None and not math.isfinite(value):
                raise ValueError("Non-finite forecast value.")
            values[parameter] = value
        rows.append({"valid_at": valid, "interval_start": start, **values})
    if not rows:
        raise ValueError("Empty forecast response.")
    frame = pd.DataFrame(rows).sort_values("valid_at")
    if frame.valid_at.duplicated().any():
        raise ValueError("Duplicate forecast timestamps.")
    frame = frame.loc[frame.valid_at > now].reset_index(drop=True)
    if frame.empty:
        raise ValueError("Forecast contains no future timestamps.")
    return ForecastSnapshot(created, reference, now, longitude, latitude, frame)


class SmhiForecastProvider:
    def __init__(self, client: SmhiClient | None = None) -> None:
        self.client = client or SmhiClient()

    def fetch(self, location: ForecastLocation, now: datetime) -> ForecastSnapshot:
        # SMHI does not decode %2C in this parameter: httpx's params= would
        # silently return only the first requested field. Keep literal commas.
        response = self.client.get(forecast_url(location) + "?parameters=" + ",".join(PARAMETERS))
        try:
            return parse_forecast(response.json(), now)
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            raise ProviderError(f"Invalid SMHI forecast for {location.name}: {error}") from error
