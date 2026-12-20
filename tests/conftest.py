"""Shared test helpers: synthetic SMHI payloads and an offline SMHI provider."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import pytest

from kalix.core.config import load_config
from kalix.providers.smhi import SmhiProvider
from kalix.providers.smhi.client import SmhiClient
from kalix.providers.smhi.forecast import PARAMETERS, forecast_url

FIXTURES = Path(__file__).parent / "fixtures"
PROJECT_CATALOG = Path(__file__).resolve().parents[1] / "config" / "catalog.toml"


def fixture_bytes(name: str) -> bytes:
    return (FIXTURES / "smhi" / name).read_bytes()


def metobs_csv(
    station_id: str,
    station_name: str,
    column: str,
    rows: list[tuple[str, str, str]],
    *,
    window_end_hour: int = 0,
) -> bytes:
    """SMHI metobs CSV with preamble; rows are (label date, value text, quality code)."""
    lines = [
        "Stationsnamn;Stationsnummer;Stationsnät;Mäthöjd (meter över marken)",
        f"{station_name};{station_id};SMHIs stationsnät;2.0",
        "",
        "Parameternamn;Beskrivning;Enhet",
        f"{column};test;unit",
        "",
        "Tidsperiod (fr.o.m);Tidsperiod (t.o.m);Höjd (meter över havet);Latitud (decimalgrader);"
        "Longitud (decimalgrader)",
        "1995-11-01 00:00:00;2026-12-16 16:20:18;1143.653;67.9124;18.6101",
        "",
        f"Från Datum Tid (UTC);Till Datum Tid (UTC);Representativt dygn;{column};Kvalitet;;"
        "Tidsutsnitt:",
    ]
    for position, (label, value, quality) in enumerate(rows):
        day = date.fromisoformat(label)
        start = datetime(day.year, day.month, day.day, window_end_hour) + timedelta(seconds=1)
        end = datetime(day.year, day.month, day.day, window_end_hour) + timedelta(days=1)
        note = ";;Testnote" if position == 0 else ""
        lines.append(
            f"{start:%Y-%m-%d %H:%M:%S};{end:%Y-%m-%d %H:%M:%S};{label};{value};{quality}{note}"
        )
    lines += [";;;;;;Kvalitetskoderna:", ";;;;;;Grön (G) = Kontrollerade och godkända värden."]
    return ("﻿" + "\n".join(lines) + "\n").encode("utf-8")


def hydro_csv(station_id: str, rows: list[tuple[str, str, str]]) -> bytes:
    lines = [
        "Stationsnamn;StationsId;Stationsnät;Stationens latitud;Stationens longitud",
        f"KAALASJÄRVI;{station_id};SMHIs stationsnät;67.7445;20.0199",
        "",
        "Parameternamn;Enhet",
        "Vattenföring (Dygn);m³/s",
        "",
        "Datum (svensk sommartid);Vattenföring (Dygn);Kvalitet;;",
    ]
    lines += [f"{label};{value};{quality};;" for label, value, quality in rows]
    return ("﻿" + "\n".join(lines) + "\n").encode("utf-8")


def daily_rows(start: str, values: list[float | None], quality: str = "G"):
    first = date.fromisoformat(start)
    return [
        ((first + timedelta(days=i)).isoformat(), "" if v is None else f"{v}", quality)
        for i, v in enumerate(values)
    ]


def forecast_json(now: datetime | None = None) -> dict:
    """A synthetic run with past data and 1-, 3-, and 6-hour forecast intervals."""
    now = (now or datetime.now(UTC)).replace(minute=0, second=0, microsecond=0)
    return {
        "createdTime": (now - timedelta(minutes=10)).isoformat(),
        "referenceTime": (now - timedelta(hours=1)).isoformat(),
        "geometry": {"type": "Point", "coordinates": [19.04, 67.85]},
        "timeSeries": [
            {
                "time": (now + timedelta(hours=end)).isoformat(),
                "intervalParametersStartTime": (now + timedelta(hours=start)).isoformat(),
                "data": {
                    "air_temperature": -7 + end,
                    "precipitation_amount_mean": 1.5,
                    "wind_speed": 2.0,
                    "wind_speed_of_gust": 4.0,
                },
            }
            for start, end in [(-2, -1), (-1, 0), (0, 1), (1, 4), (4, 10)]
        ],
    }


def serve_forecasts(project, routes):
    for location in load_config(project).catalog.forecasts:
        url = forecast_url(location) + "?parameters=" + ",".join(PARAMETERS)
        routes[url] = json.dumps(forecast_json()).encode()


class Routes:
    """Mutable URL → response mapping for httpx.MockTransport, counting requests."""

    def __init__(self) -> None:
        self.responses: dict[str, bytes | int | Callable[[], httpx.Response]] = {}
        self.calls: list[str] = []

    def __setitem__(self, url_suffix: str, value) -> None:
        self.responses[url_suffix] = value

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.calls.append(url)
        for suffix, value in self.responses.items():
            if url.endswith(suffix):
                if callable(value):
                    return value()
                if isinstance(value, int):
                    return httpx.Response(value)
                return httpx.Response(200, content=value, headers={"content-type": "text/plain"})
        return httpx.Response(404)


class Clock:
    def __init__(self, now: datetime | None = None) -> None:
        self.now = now or datetime(2026, 12, 16, 12, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **kwargs) -> None:
        self.now += timedelta(**kwargs)


@pytest.fixture
def routes() -> Routes:
    return Routes()


@pytest.fixture
def clock() -> Clock:
    return Clock()


def make_smhi_provider(routes: Routes, clock: Clock) -> SmhiProvider:
    client = SmhiClient(
        httpx.Client(transport=httpx.MockTransport(routes.handler)), sleep=lambda _: None
    )
    return SmhiProvider(client=client, clock=clock)


@pytest.fixture
def smhi(routes: Routes, clock: Clock) -> SmhiProvider:
    return make_smhi_provider(routes, clock)


def copy_project_catalog(root: Path) -> Path:
    """A temporary project directory with the real catalog."""
    (root / "config").mkdir()
    shutil.copy(PROJECT_CATALOG, root / "config" / "catalog.toml")
    return root


@pytest.fixture
def project(tmp_path: Path) -> Path:
    return copy_project_catalog(tmp_path)
