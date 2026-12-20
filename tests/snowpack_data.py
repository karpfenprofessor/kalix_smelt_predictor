import pandas as pd


def band_frame(start="2023-08-01", end="2024-08-02"):
    days = pd.date_range(start, end)
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "label_date": days,
                    "lower_m": lower,
                    "upper_m": lower + 50,
                    "area_fraction": weight,
                    "temperature_c": temperature,
                    "method": "interpolated",
                    "low_source": "observed",
                    "high_source": "regression",
                }
            )
            for lower, weight, temperature in [(0, 0.25, 2.0), (50, 0.75, -2.0)]
        ],
        ignore_index=True,
    )
