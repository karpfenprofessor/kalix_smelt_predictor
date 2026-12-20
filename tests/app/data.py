import numpy as np
import pandas as pd
from conftest import (
    daily_rows,
    fixture_bytes,
    hydro_csv,
    metobs_csv,
    serve_forecasts,
)

START, END = "2024-05-01", "2025-08-31"


def seasonal(offset: float) -> list[float]:
    index = pd.date_range(START, END, freq="D")
    return list(np.round(3 - 14 * np.cos(2 * np.pi * (index.day_of_year - 15) / 365) + offset, 1))


def serve_app_data(project, routes):
    serve_forecasts(project, routes)
    n = len(pd.date_range(START, END))
    for station, name, offset in (("179960", "Nikkaluokta A", 0.0), ("178970", "Tarfala A", -6.0)):
        content = metobs_csv(
            station, name, "Lufttemperatur", daily_rows(START, seasonal(offset), "Y")
        )
        routes[f"2/station/{station}/period/corrected-archive/data.csv"] = content
        routes[f"2/station/{station}/period/latest-months/data.csv"] = content
    precip = metobs_csv(
        "179960",
        "Nikkaluokta A",
        "Nederbördsmängd",
        daily_rows(START, [1.5] * n, "G"),
        window_end_hour=6,
    )
    routes["5/station/179960/period/corrected-archive/data.csv"] = precip
    routes["5/station/179960/period/latest-months/data.csv"] = precip
    routes["1/station/1456/period/corrected-archive/data.csv"] = hydro_csv(
        "1456", daily_rows(START, [20.0] * n, "G")
    )
    routes["2/station/178970.json"] = fixture_bytes("station_metobs_tarfala_temperature.json")
    routes["1/station/1456.json"] = fixture_bytes("station_hydroobs_kaalasjarvi.json")


NIKKALUOKTA = "nikkaluokta_temperature_c"
TARFALA = "tarfala_temperature_c"


def _delete_days(context, alias: str, start: str, end: str) -> None:
    """Remove stored observations to create gaps; preparation is then rebuilt by hand."""
    series_id = context.catalog.by_alias(alias).series_id
    context.store._con.execute(
        "DELETE FROM observations WHERE series_id = ? AND label_date BETWEEN ? AND ?",
        [series_id, start, end],
    )
