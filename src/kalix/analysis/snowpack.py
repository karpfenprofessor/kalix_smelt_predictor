"""Elevation-band degree-day snowpack calculations, without I/O."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from kalix.analysis.forcing import build_forcing
from kalix.analysis.snow import SnowParameters, SnowZone, simulate_snow


@dataclass
class SnowpackResult:
    bands: pd.DataFrame
    daily: pd.DataFrame


def calculate_snowpack(
    bands: pd.DataFrame,
    precipitation: pd.Series,
    parameters: SnowParameters,
    *,
    start=None,
    end=None,
) -> SnowpackResult:
    """Run the requested preparation window, carrying storage across winter years.

    SWE is end-of-day storage; liquid water input is rain plus actual snowmelt,
    not river discharge. Initial storage is zero in every band. Missing precipitation
    is assumed zero in model forcing only; temperature gaps remain errors.
    Without explicit bounds, use the full band date range.
    """
    if bands.empty:
        raise ValueError("Prepared band temperatures are required.")
    bands = bands.copy()
    bands["label_date"] = pd.to_datetime(bands["label_date"])
    precipitation = precipitation.sort_index()
    start = pd.Timestamp(start) if start is not None else bands["label_date"].min()
    end = pd.Timestamp(end) if end is not None else bands["label_date"].max()
    if start > end:
        raise ValueError("Preparation start must not be after its end.")
    definitions = (
        bands[["lower_m", "upper_m", "area_fraction"]]
        .drop_duplicates()
        .sort_values("lower_m")
        .reset_index(drop=True)
    )
    if (
        not np.isfinite(definitions.to_numpy(dtype=float)).all()
        or (definitions["upper_m"] <= definitions["lower_m"]).any()
        or (definitions["area_fraction"] <= 0).any()
        or definitions["lower_m"].duplicated().any()
        or not np.isclose(definitions["area_fraction"].sum(), 1, atol=1e-9, rtol=0)
    ):
        raise ValueError("Band geometry and area fractions must be stable, positive, and sum to 1.")
    if bands.duplicated(["label_date", "lower_m"]).any():
        raise ValueError("Duplicate daily elevation bands.")
    wide = bands.pivot(index="label_date", columns="lower_m", values="temperature_c")
    zones = [
        SnowZone(f"band_{i}", f"temperature_{i}", float(row.area_fraction))
        for i, row in enumerate(definitions.itertuples())
    ]
    wide = wide.rename(
        columns={row.lower_m: f"temperature_{i}" for i, row in enumerate(definitions.itertuples())}
    )
    wide = wide.reindex(pd.date_range(start, end))
    wide["precipitation_mm"] = precipitation.reindex(wide.index).fillna(0.0)
    forcing = build_forcing(
        wide,
        precipitation="precipitation_mm",
        temperatures=[zone.temperature_column for zone in zones],
        start=start,
        end=end,
    )
    result = simulate_snow(forcing, zones, parameters=parameters)

    def values(prefix):
        frame = pd.DataFrame(
            {
                f"{flux}_mm": result[f"{prefix}_{flux}_mm"]
                for flux in ("snowfall", "rain", "melt", "swe")
            }
        )
        frame["liquid_water_input_mm"] = frame["rain_mm"] + frame["melt_mm"]
        frame["winter_start_year"] = frame.index.year - (frame.index.month < 8).astype(int)
        return frame.rename_axis("label_date").reset_index()

    daily = values("combined")
    output = []
    for zone, row in zip(zones, definitions.itertuples(), strict=True):
        output.append(
            values(zone.name).assign(
                lower_m=row.lower_m, upper_m=row.upper_m, area_fraction=row.area_fraction
            )
        )
    return SnowpackResult(pd.concat(output, ignore_index=True), daily)
