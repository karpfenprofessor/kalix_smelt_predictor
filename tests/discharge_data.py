"""Deterministic historical inputs, without store or network access."""

import numpy as np
import pandas as pd


def discharge_frame(start="2018-08-01", end="2022-07-31"):
    index = pd.date_range(start, end)
    rng = np.random.default_rng(42)
    rain = rng.gamma(1.5, 3, len(index)) * (rng.random(len(index)) < 0.3)
    melt = np.maximum(0, 4 * np.sin(2 * np.pi * (index.day_of_year.to_numpy() - 70) / 365))
    discharge = np.zeros(len(index))
    discharge[0] = 15
    for i in range(1, len(index)):
        discharge[i] = 1 + 0.8 * discharge[i - 1] + 0.7 * rain[i] + 1.2 * melt[i]
    return pd.DataFrame(
        {
            "rain_mm": rain,
            "melt_mm": melt,
            "swe_mm": np.maximum(
                0, 200 * np.cos(2 * np.pi * (index.day_of_year.to_numpy() - 50) / 365)
            ),
            "discharge_m3_s": discharge,
            "precipitation_missing": False,
        },
        index=index,
    )
