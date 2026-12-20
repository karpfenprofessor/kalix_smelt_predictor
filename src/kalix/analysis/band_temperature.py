"""Daily elevation-band temperatures. Pure computation; no observations are changed."""

import numpy as np
import pandas as pd


def band_temperatures(
    low: pd.DataFrame,
    high: pd.DataFrame,
    low_m: float,
    high_m: float,
    edges: list[float],
    fractions: list[float],
    min_pairs: int = 60,
) -> tuple[pd.DataFrame, dict]:
    """Interpolate daily station means; extrapolate using a seasonal gradient.

    Two annual harmonics are fitted only to paired observed days. Outside the
    stations, the nearer station anchors the seasonal gradient. No default
    lapse rate is substituted when the seasonal fit is unsupported.
    """
    if not np.isfinite([low_m, high_m]).all() or high_m <= low_m:
        raise ValueError("Temperature stations need distinct, finite elevations.")
    if (
        len(edges) != len(fractions) + 1
        or not np.isfinite(edges).all()
        or not np.isfinite(fractions).all()
        or np.any(np.diff(edges) <= 0)
        or np.any(np.asarray(fractions) < 0)
        or not np.isclose(sum(fractions), 1.0)
    ):
        raise ValueError("Invalid catchment elevation bands.")
    days = low.index.union(high.index).sort_values()
    a, b = low.reindex(days), high.reindex(days)
    phase = 2 * np.pi * days.day_of_year.to_numpy() / 365.25
    design = np.column_stack(
        [np.ones(len(days)), np.sin(phase), np.cos(phase), np.sin(2 * phase), np.cos(2 * phase)]
    )
    paired = (
        a["source"].eq("observed")
        & b["source"].eq("observed")
        & a["value"].notna()
        & b["value"].notna()
    ).to_numpy()
    coefficients = None
    if paired.sum() >= min_pairs and np.linalg.matrix_rank(design[paired]) == 5:
        coefficients = np.linalg.lstsq(
            design[paired],
            (b.loc[paired, "value"] - a.loc[paired, "value"]) / (high_m - low_m),
            rcond=None,
        )[0]
    seasonal = design @ coefficients if coefficients is not None else np.full(len(days), np.nan)
    complete = a["value"].notna() & b["value"].notna()
    frames = []
    for lower, upper, fraction in zip(edges[:-1], edges[1:], fractions, strict=True):
        if fraction <= 0:
            continue
        height = (lower + upper) / 2
        if height < low_m:
            values = a["value"] + seasonal * (height - low_m)
        elif height > high_m:
            values = b["value"] + seasonal * (height - high_m)
        else:
            values = a["value"] + (b["value"] - a["value"]) * ((height - low_m) / (high_m - low_m))
        frames.append(
            pd.DataFrame(
                {
                    "label_date": days,
                    "lower_m": lower,
                    "upper_m": upper,
                    "area_fraction": fraction,
                    "temperature_c": values.where(complete).to_numpy(),
                    "method": "interpolated" if low_m <= height <= high_m else "extrapolated",
                    "low_source": a["source"].fillna("missing").to_numpy(),
                    "high_source": b["source"].fillna("missing").to_numpy(),
                }
            )
        )
    if not frames:
        raise ValueError("No populated catchment elevation bands.")
    return pd.concat(frames, ignore_index=True), {
        "version": 1,
        "low_m": low_m,
        "high_m": high_m,
        "observed_pairs": int(paired.sum()),
        "seasonal_coefficients_c_per_m": coefficients.tolist()
        if coefficients is not None
        else None,
    }
