"""Use-case functions shared by the app and CLI: read views and run the snow model.

They combine store reads with pure analysis functions so UI callbacks stay thin.
"""

from __future__ import annotations

import json
import pickle
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
from importlib.metadata import version

import pandas as pd

from kalix.analysis.band_temperature import band_temperatures
from kalix.analysis.coverage import Gap, completeness, gap_window, gap_windows, summarize
from kalix.analysis.discharge import (
    MODEL_VERSION,
    ORIGINAL_TREE_FEATURES,
    DischargeResult,
    FittedDischargeModel,
    TreeFeatures,
    evaluate_discharge,
    fit_discharge,
)
from kalix.analysis.forcing import ForcingGapError, build_forcing, latest_complete_start
from kalix.analysis.preparation import (
    INTERPOLATED,
    MISSING,
    OBSERVED,
    REGRESSION,
    OffsetFit,
    PreparationSettings,
    gap_outcomes,
    prepare_temperature,
    source_counts,
)
from kalix.analysis.resample import resample
from kalix.analysis.snow import SnowParameters, SnowZone
from kalix.analysis.snow_scenarios import ScenarioConfig, ScenarioResult, run_scenarios
from kalix.analysis.snowpack import calculate_snowpack
from kalix.context import AppContext
from kalix.core.models import SeriesSpec
from kalix.sync.service import ForecastReport, SeriesReport


@dataclass(frozen=True)
class PreparationReport:
    alias: str
    donor_alias: str
    observed_days: int
    interpolated_days: int
    regression_days: int
    missing_days: int
    holdout_rmse: float | None
    holdout_bias: float | None
    holdout_pairs: int
    fit: OffsetFit
    band_summary: str = ""
    band_warning: bool = False

    def summary(self) -> str:
        error = (
            f", holdout RMSE {self.holdout_rmse:.2f} °C"
            if self.holdout_rmse is not None
            else ", no holdout comparison possible"
        )
        return (
            f"{self.alias} (Donor {self.donor_alias}): {self.observed_days} observed, "
            f"{self.interpolated_days} interpolated, "
            f"{self.regression_days} modeled from donor, "
            f"{self.missing_days} open{error}{self.band_summary}"
        )


def preparation_settings(context: AppContext) -> PreparationSettings | None:
    config = context.catalog.preparation
    if config is None:
        return None
    return PreparationSettings(
        max_interp_days=config.max_interp_days,
        min_overlap_days=config.min_overlap_days,
    )


def _daily_values(context: AppContext, spec: SeriesSpec) -> pd.Series:
    long = context.store.read_long([spec.series_id])
    index = pd.DatetimeIndex(long["label_date"], name="date")
    return pd.Series(long["value"].to_numpy(dtype="float64"), index=index)


def default_window(context: AppContext) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """Common overlap of all catalog series (latest first date, earliest last date).

    Falls back to the full span when the series do not overlap; None without any data.
    """
    table = context.store.series_table()
    aliases = {spec.alias for spec in context.catalog.series}
    table = table.loc[table["alias"].isin(aliases)].dropna(subset=["first_date", "last_date"])
    if table.empty:
        return None
    start, end = table["first_date"].max(), table["last_date"].min()
    if start > end:
        start, end = table["first_date"].min(), table["last_date"].max()
    return pd.Timestamp(start), pd.Timestamp(end)


def current_window(context: AppContext) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """The stored preparation window, else the default one."""
    return context.store.read_window() or default_window(context)


def _cut(series: pd.Series, window: tuple[pd.Timestamp, pd.Timestamp] | None) -> pd.Series:
    return series if window is None else series.loc[window[0] : window[1]]


def prepare_all(
    context: AppContext,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    *,
    progress: Callable[[str, str], None] | None = None,
) -> list[PreparationReport]:
    """Recompute every configured preparation from the stored observations.

    With ``start``/``end`` the period is stored as the preparation window; otherwise the
    stored window is reused, and without one the full observed span is prepared. Target
    and donor are cut to the window first, so fits and holdout use only data inside it.
    Observations themselves are never changed.
    """
    config, settings = context.catalog.preparation, preparation_settings(context)
    if config is None or settings is None:
        return []
    window = context.store.read_window()
    if start is not None or end is not None:
        base = window or default_window(context)
        first = pd.Timestamp(start) if start is not None else (base[0] if base else None)
        last = pd.Timestamp(end) if end is not None else (base[1] if base else None)
        if first is None or last is None:
            raise ValueError("No data available, the period cannot be determined.")
        if first > last:
            raise ValueError("The start of the period is after its end.")
        window = (first, last)

    computed = []
    for target_alias, donor_alias in config.donors:
        target = context.catalog.by_alias(target_alias)
        donor = context.catalog.by_alias(donor_alias)
        if progress:
            progress("temperatures", target.display_label)
        target_values = _cut(_daily_values(context, target), window)
        donor_values = _cut(_daily_values(context, donor), window)
        if target_values.dropna().empty:
            raise ValueError(f"{target.display_label}: no values in the chosen period.")
        computed.append((target, donor, prepare_temperature(target_values, donor_values, settings)))

    reports = []
    for target, donor, result in computed:
        counts = source_counts(result.frame["source"])
        holdout = result.holdout
        summary = {
            "observed_days": counts[OBSERVED],
            "interpolated_days": counts[INTERPOLATED],
            "regression_days": counts[REGRESSION],
            "missing_days": counts[MISSING],
            "holdout_pairs": holdout.pairs,
            "holdout_bias": holdout.bias,
            "holdout_rmse": holdout.rmse,
        }
        fit = pd.DataFrame([result.fit.as_dict()])
        context.store.write_preparation(
            target.series_id,
            donor.series_id,
            result.frame.rename_axis("label_date").reset_index(),
            fit,
            summary,
        )
        reports.append(
            PreparationReport(
                alias=target.alias,
                donor_alias=donor.alias,
                observed_days=counts[OBSERVED],
                interpolated_days=counts[INTERPOLATED],
                regression_days=counts[REGRESSION],
                missing_days=counts[MISSING],
                holdout_rmse=holdout.rmse,
                holdout_bias=holdout.bias,
                holdout_pairs=holdout.pairs,
                fit=result.fit,
            )
        )
    if window is not None and reports:
        context.store.write_window(window[0], window[1])
    if progress:
        progress("bands", "Using the saved catchment elevation bands.")
    band_summary, band_warning = _prepare_bands(context, computed)
    if reports:
        reports[0] = replace(
            reports[0], band_summary=f"\n{band_summary}", band_warning=band_warning
        )
    return reports


def _prepare_bands(context: AppContext, computed: list) -> tuple[str, bool]:
    """Use the two configured snow temperature stations and cached catchment bands."""
    snow = context.catalog.snow
    aliases = list(dict.fromkeys(zone.temperature for zone in snow.zones)) if snow else []
    prepared = {target.alias: (target, result.frame) for target, _, result in computed}
    results, messages = [], []
    warning = False
    if len(aliases) != 2 or any(alias not in prepared for alias in aliases):
        context.store.replace_band_temperatures([])
        return (
            "Band temperatures unavailable: configure two prepared snow temperature stations.",
            True,
        )
    stations = []
    for alias in aliases:
        spec, frame = prepared[alias]
        station = context.store.station(spec.provider, spec.station_id)
        if not station or pd.isna(station.get("elevation_m")):
            context.store.replace_band_temperatures([])
            return "Band temperatures unavailable: station elevations are missing.", True
        stations.append((station["elevation_m"], spec, frame))
    stations.sort(key=lambda item: item[0])
    (low_m, low_spec, low), (high_m, high_spec, high) = stations
    discharge = context.catalog.by_alias(snow.discharge) if snow.discharge else None
    for (provider, station_id), elevation in context.store.catchment_elevations().items():
        if discharge is None or (provider, station_id) != (
            discharge.provider,
            discharge.station_id,
        ):
            continue
        try:
            frame, metadata = band_temperatures(
                low,
                high,
                low_m,
                high_m,
                elevation["band_edges_m"],
                elevation["area_fractions"],
                context.catalog.preparation.min_overlap_days,
            )
        except ValueError as error:
            messages.append(f"Band temperatures unavailable: {error}")
            warning = True
            continue
        metadata.update(
            low_series=low_spec.series_id,
            high_series=high_spec.series_id,
            elevation_sha256=elevation["sha256"],
            catchment_sha256=elevation["catchment_sha256"],
            start=str(frame["label_date"].min().date()),
            end=str(frame["label_date"].max().date()),
        )
        results.append((provider, station_id, frame, metadata))
        missing = frame["temperature_c"].isna().sum()
        messages.append(
            f"Band temperatures {station_id}: {len(frame)} daily band values, {missing} missing."
        )
        if metadata["seasonal_coefficients_c_per_m"] is None:
            messages.append("Insufficient observed pairs for seasonal extrapolation.")
            warning = True
    context.store.replace_band_temperatures(results)
    summary = (
        "\n".join(messages) or "Band temperatures unavailable: load catchment elevations first."
    )
    return summary, warning or not results


def sync_and_prepare(
    context: AppContext,
    specs: list[SeriesSpec],
    *,
    force_full: bool = False,
    include_forecasts: bool = True,
) -> tuple[list[SeriesReport | ForecastReport], list[PreparationReport]]:
    """Sync observations and current forecasts, then rebuild observation preparation."""
    reports: list[SeriesReport | ForecastReport] = list(
        context.sync.sync(specs, force_full=force_full)
    )
    if include_forecasts:
        reports.extend(context.sync.sync_forecasts(context.catalog.forecasts))
    return reports, prepare_all(context)


def forecast_frame(context: AppContext, station_id: str, now=None) -> pd.DataFrame:
    """Forecasts bypass the historical preparation window and are never gap-filled."""
    frame = context.store.read_forecast(station_id, now or context.sync.clock())
    for column in ("valid_at", "interval_start", "created_at", "reference_at", "fetched_at"):
        frame[column] = pd.to_datetime(frame[column], utc=True)
    return frame


def band_temperature_frame(context: AppContext, start=None, end=None) -> pd.DataFrame:
    """Read persisted band estimates within the global preparation window."""
    window = context.store.read_window()
    if window is None:
        return context.store.read_band_temperatures().iloc[:0]
    first = max(pd.Timestamp(start), window[0]) if start else window[0]
    last = min(pd.Timestamp(end), window[1]) if end else window[1]
    return context.store.read_band_temperatures(first, last)


def preparation_source(context: AppContext, alias: str) -> pd.Series:
    """Daily source label (observed / interpolated / regression / missing) over the span.

    Series that are not preparation targets are never filled: their days are observed or
    missing, inside the observed span and the stored window.
    """
    spec = context.catalog.by_alias(alias)
    config = context.catalog.preparation
    if config is None or alias not in config.aliases:
        values = _cut(_daily_values(context, spec), context.store.read_window()).dropna()
        if values.empty:
            return pd.Series(dtype=object, index=pd.DatetimeIndex([], name="date"))
        calendar = pd.date_range(values.index.min(), values.index.max(), freq="D", name="date")
        observed = pd.Series(OBSERVED, index=values.index, dtype=object)
        return observed.reindex(calendar).fillna(MISSING)
    prepared = context.store.read_prepared([spec.series_id])
    if prepared.empty:
        return pd.Series(dtype=object, index=pd.DatetimeIndex([], name="date"))
    index = pd.DatetimeIndex(prepared["label_date"], name="date")
    calendar = pd.date_range(index.min(), index.max(), freq="D", name="date")
    source = pd.Series(prepared["source"].to_numpy(), index=index)
    return source.reindex(calendar).fillna(MISSING)


def preparation_gaps(context: AppContext, alias: str) -> pd.DataFrame:
    return gap_outcomes(preparation_source(context, alias))


def forcing_frame(
    context: AppContext,
    specs: list[SeriesSpec],
    start: str,
    end: str,
    *,
    use_prepared: bool,
) -> pd.DataFrame:
    """Store frame for the given window; prepared temperatures replace raw ones if asked.

    Prepared temperature columns carry a ``<alias>_source`` label per day.
    """
    frame = context.store.read_frame(specs, start, end)
    config = context.catalog.preparation
    if not use_prepared or config is None:
        return frame
    targets = [spec for spec in specs if spec.alias in config.aliases]
    if not targets:
        return frame
    prepared = context.store.read_prepared([spec.series_id for spec in targets], start, end)
    for spec in targets:
        part = prepared.loc[prepared["series_id"] == spec.series_id].set_index("label_date")
        part = part.reindex(frame.index)
        frame[spec.alias] = part["value"].astype("float64")
        frame[f"{spec.alias}_source"] = part["source"].where(part["value"].notna(), MISSING)
    return frame


def view_frame(
    context: AppContext,
    specs: list[SeriesSpec],
    start: str | None,
    end: str | None,
    resolution: str = "D",
) -> pd.DataFrame:
    """Values (and, for daily data, quality codes) of ``specs`` at ``resolution``."""
    frame = context.store.read_frame(specs, start, end)
    if resolution == "D" or frame.empty:
        return frame
    columns = {
        spec.alias: resample(frame[spec.alias], resolution, spec.info.aggregation) for spec in specs
    }
    return pd.DataFrame(columns)


def prepared_view_frame(
    context: AppContext, specs: list[SeriesSpec], start: str | None, end: str | None
) -> pd.DataFrame:
    """Frame for the chart viewer: only the prepared window, temperatures prepared.

    Empty if nothing has been prepared. ``start``/``end`` are clamped to the window.
    """
    window = context.store.read_window()
    if window is None:
        return pd.DataFrame()
    first = max(pd.Timestamp(start), window[0]) if start else window[0]
    last = min(pd.Timestamp(end), window[1]) if end else window[1]
    if first > last:
        return pd.DataFrame()
    frame = forcing_frame(
        context, specs, f"{first:%Y-%m-%d}", f"{last:%Y-%m-%d}", use_prepared=True
    )
    config = context.catalog.preparation
    if config is not None:
        # Filled days have no original quality code, so the raw one would mislabel them.
        frame = frame.drop(
            columns=[f"{alias}_quality" for alias in config.aliases], errors="ignore"
        )
    return frame


def _blank_outside_span(yearly: pd.DataFrame, frame: pd.DataFrame, aliases: list[str]) -> None:
    """Set years before the first / after the last value of each column to NaN (in place)."""
    for alias in aliases:
        first, last = frame[alias].first_valid_index(), frame[alias].last_valid_index()
        if first is None:
            yearly[alias] = float("nan")
            continue
        outside = (yearly.index.year < first.year) | (yearly.index.year > last.year)
        yearly.loc[outside, alias] = float("nan")


def coverage_tables(context: AppContext) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(summary per series, yearly completeness inside each series' observed span)."""
    specs = list(context.catalog.series)
    frame = context.store.read_frame(specs)
    if frame.empty:
        return pd.DataFrame(), pd.DataFrame()
    aliases = [spec.alias for spec in specs]
    summary = summarize(frame, aliases)
    yearly = completeness(frame, aliases, "YS")
    _blank_outside_span(yearly, frame, aliases)
    return summary, yearly


def windowed_coverage(context: AppContext) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(frame, yearly completeness) of the data kept for preparation.

    Raw columns are cut to the window; temperature targets carry the prepared values
    (filled days included). Empty frames when nothing has been prepared yet.
    """
    window = context.store.read_window()
    if window is None:
        return pd.DataFrame(), pd.DataFrame()
    specs = list(context.catalog.series)
    frame = forcing_frame(
        context, specs, f"{window[0]:%Y-%m-%d}", f"{window[1]:%Y-%m-%d}", use_prepared=True
    )
    if frame.empty:
        return pd.DataFrame(), pd.DataFrame()
    aliases = [spec.alias for spec in specs]
    yearly = completeness(frame, aliases, "YS")
    _blank_outside_span(yearly, frame, aliases)
    return frame, yearly


def gap_detail_frame(
    context: AppContext, alias: str, year: int, *, prepared: bool
) -> tuple[pd.DataFrame, list[tuple[pd.Timestamp, pd.Timestamp]], list[str]]:
    """(frame, windows around the gaps of ``alias`` in ``year``, aliases to chart).

    The charted aliases are all preparation temperature series (so both stations show
    even if only one has the gap) plus ``alias`` itself if it is something else.
    ``prepared`` uses the prepared values inside the stored window (filled days carry
    ``<alias>_source``); otherwise the raw stored values over their full span.
    """
    frame, aliases = _gap_frame(context, alias, prepared=prepared)
    if frame.empty:
        return pd.DataFrame(), [], aliases
    bounds = (frame.index.min(), frame.index.max())
    windows = gap_windows({alias: frame[alias]}, year, bounds=bounds)
    return frame, windows, aliases


def _gap_frame(
    context: AppContext, alias: str, *, prepared: bool
) -> tuple[pd.DataFrame, list[str]]:
    config = context.catalog.preparation
    aliases = list(config.aliases) if config is not None else []
    if alias not in aliases:
        aliases.append(alias)
    specs = [context.catalog.by_alias(name) for name in aliases]
    if prepared:
        window = context.store.read_window()
        if window is None:
            return pd.DataFrame(), aliases
        frame = forcing_frame(
            context, specs, f"{window[0]:%Y-%m-%d}", f"{window[1]:%Y-%m-%d}", use_prepared=True
        )
    else:
        frame = context.store.read_frame(specs)
    return frame, aliases


def gap_at_day(
    context: AppContext, alias: str, day: pd.Timestamp
) -> tuple[pd.DataFrame, tuple[pd.Timestamp, pd.Timestamp], list[str], Gap, str] | None:
    """Raw gap of ``alias`` containing ``day``: (frame, window, aliases, gap, outcome).

    A gap is a run of days that were not observed. ``None`` if ``day`` is observed or
    outside the prepared span. The frame holds prepared values (``<alias>_source`` marks
    filled days) so the chart shows how the gap was closed.
    """
    source = preparation_source(context, alias)
    if day not in source.index or source.loc[day] == OBSERVED:
        return None
    outcomes = gap_outcomes(source)
    row = outcomes.loc[(outcomes["start"] <= day) & (outcomes["end"] >= day)].iloc[0]
    gap = Gap(alias, row["start"], row["end"])
    outcome = row["outcome"]
    frame, aliases = _gap_frame(context, alias, prepared=True)
    if frame.empty:
        return None
    window = gap_window(gap, bounds=(frame.index.min(), frame.index.max()))
    return frame, window, aliases, gap, outcome


def snowpack_inputs(context: AppContext) -> tuple[pd.DataFrame, pd.Series]:
    """Prepared elevation bands and unchanged precipitation inside the preparation window."""
    snow = context.catalog.snow
    window = context.store.read_window()
    if snow is None or window is None:
        raise ValueError("Prepare data and catchment elevation bands before calculating snowpack.")
    if not snow.discharge:
        raise ValueError("Configure a discharge station to identify the catchment.")
    catchment = context.catalog.by_alias(snow.discharge)
    bands = band_temperature_frame(context)
    bands = bands.loc[
        bands["provider"].eq(catchment.provider) & bands["station_id"].eq(catchment.station_id)
    ].copy()
    spec = context.catalog.by_alias(snow.precipitation)
    frame = context.store.read_frame([spec], *window)
    if bands.empty:
        raise ValueError("Prepared band temperatures are required.")
    return bands, frame[spec.alias].reindex(pd.date_range(*window))


def _snowpack_input_hash(bands: pd.DataFrame, precipitation: pd.Series) -> str:
    data = bands.sort_values(["label_date", "lower_m"]).to_csv(index=False)
    data += precipitation.sort_index().to_csv()
    return sha256(data.encode("utf-8")).hexdigest()


def snowpack_input_summary(context: AppContext) -> dict:
    """Current coverage and whether a saved result uses different input data."""
    bands, precipitation = snowpack_inputs(context)
    start, end = context.store.read_window()
    calendar = pd.date_range(start, end)
    temperatures = bands.pivot(
        index="label_date", columns="lower_m", values="temperature_c"
    ).reindex(calendar)
    saved = context.store.snowpack_run()
    return {
        "start": f"{start:%Y-%m-%d}",
        "end": f"{end:%Y-%m-%d}",
        "bands": int(bands["lower_m"].nunique()),
        "missing_temperatures": int(temperatures.isna().sum().sum()),
        "missing_precipitation": int(precipitation.reindex(calendar).isna().sum()),
        "stale": saved is not None
        and (
            saved.get("version") != 2
            or saved.get("input_hash") != _snowpack_input_hash(bands, precipitation)
        ),
    }


def snowpack_winters(context: AppContext) -> list[int]:
    """Available August–July winter start years in the saved continuous calculation."""
    run = context.store.snowpack_run()
    if run is None:
        return []
    start, end = pd.Timestamp(run["start"]), pd.Timestamp(run["end"])
    first = start.year - (start.month < 8)
    last = end.year - (end.month < 8)
    return list(range(first, last + 1))


def snowpack_winter_frame(context: AppContext, year: int) -> tuple[pd.DataFrame, str | None]:
    """Saved SWE plus observed discharge, independent of the current preparation window."""
    start, end = pd.Timestamp(year, 8, 1), pd.Timestamp(year + 1, 7, 31)
    return snowpack_frame(context, start, end)


def snowpack_frame(context: AppContext, start, end) -> tuple[pd.DataFrame, str | None]:
    """Saved snowpack and matching raw discharge for an explicit, unfilled date range."""
    frame = context.store.read_snowpack(start, end).set_index("label_date")
    frame = frame.reindex(pd.date_range(start, end, name="date"))
    run = context.store.snowpack_run()
    snow = context.catalog.snow
    discharge_label = None
    if run and snow and snow.discharge:
        spec = context.catalog.by_alias(snow.discharge)
        if run["catchment"] == f"{spec.provider}:{spec.station_id}":
            observed = context.store.read_frame([spec], start, end)
            if spec.alias in observed:
                frame["discharge_m3_s"] = observed[spec.alias].reindex(frame.index)
                discharge_label = spec.display_label
    return frame, discharge_label


def recalculate_snowpack(context: AppContext, parameters: SnowParameters) -> dict:
    """Validate all forcing, calculate, then atomically replace the accepted dataset."""
    bands, precipitation = snowpack_inputs(context)
    start, end = context.store.read_window()
    result = calculate_snowpack(bands, precipitation, parameters, start=start, end=end)
    snow = context.catalog.snow
    catchment = context.catalog.by_alias(snow.discharge)
    metadata = {
        "model": "elevation-band-degree-day",
        "version": 2,
        "calibration_status": "provisional / not independently calibrated",
        "parameters": asdict(parameters),
        "catchment": f"{catchment.provider}:{catchment.station_id}",
        "precipitation_series": context.catalog.by_alias(snow.precipitation).series_id,
        "band_temperature_provenance": context.store.band_temperature_metadata(),
        "input_hash": _snowpack_input_hash(bands, precipitation),
        "start": str(result.daily["label_date"].min().date()),
        "end": str(result.daily["label_date"].max().date()),
        "days": len(result.daily),
        "bands": int(result.bands["lower_m"].nunique()),
        "winter_year": "August 1 to July 31; winter_start_year is the August calendar year",
        "initial_swe_mm": 0.0,
        "precipitation_zero_substitution_days": int(precipitation.isna().sum()),
        "precipitation_missing_policy": (
            "Assume 0 mm for model forcing only; observations unchanged."
        ),
        "initialization_warning": (
            f"Initial SWE is zero on {start:%Y-%m-%d}; existing snow at the start is unknown."
        ),
        "storage": "End-of-day SWE in mm water equivalent; storage carries across August 1.",
        "fluxes": "Daily mm; liquid water input = rain + actual melt, not river discharge.",
        "assumptions": (
            "Uniform precipitation, missing days assumed zero; "
            "no retention, refreezing, sublimation or routing."
        ),
    }
    context.store.replace_snowpack(result.bands, result.daily, metadata)
    return context.store.snowpack_run()


def discharge_training_inputs(context: AppContext) -> tuple[pd.DataFrame, dict]:
    """Read matched, current snowpack and raw observations without changing either.

    Missing-precipitation flags can only be reconstructed from current observations
    when the saved snowpack fingerprint still matches its forcing.
    """
    snow = context.catalog.snow
    run = context.store.snowpack_run()
    window = context.store.read_window()
    if snow is None or not snow.discharge or run is None or window is None:
        raise ValueError("Prepare catchment data and recalculate snowpack before training.")
    discharge = context.catalog.by_alias(snow.discharge)
    precipitation = context.catalog.by_alias(snow.precipitation)
    if run.get("catchment") != f"{discharge.provider}:{discharge.station_id}":
        raise ValueError("Saved snowpack belongs to a different discharge catchment.")
    if run.get("precipitation_series") != precipitation.series_id:
        raise ValueError("Saved snowpack uses a different precipitation series. Recalculate it.")
    if (
        pd.Timestamp(run["start"]) != window[0]
        or pd.Timestamp(run["end"]) != window[1]
        or snowpack_input_summary(context)["stale"]
    ):
        raise ValueError("Saved snowpack is stale. Recalculate it before training.")
    frame, _ = snowpack_frame(context, *window)
    observed_precipitation = context.store.read_frame([precipitation], *window)
    frame["precipitation_missing"] = (
        observed_precipitation[precipitation.alias].reindex(frame.index).isna()
    )
    frame = frame[["discharge_m3_s", "rain_mm", "melt_mm", "swe_mm", "precipitation_missing"]]
    source = {
        "version": MODEL_VERSION,
        "snowpack_run": run,
        "discharge_series": discharge.series_id,
        "precipitation_series": precipitation.series_id,
    }
    fingerprint = sha256(
        (frame.to_csv() + json.dumps(source, sort_keys=True)).encode("utf-8")
    ).hexdigest()
    return frame, {**source, "input_hash": fingerprint}


def _discharge_libraries() -> dict:
    return {name: version(name) for name in ("scikit-learn", "scipy", "numpy")}


def train_discharge_model(
    context: AppContext,
    *,
    test_years: int | None = 5,
    tree_features: TreeFeatures = ORIGINAL_TREE_FEATURES,
) -> DischargeResult:
    """Evaluate historical models only on explicit request; no database writes."""
    frame, source = discharge_training_inputs(context)
    result = evaluate_discharge(frame, test_years=test_years, tree_features=tree_features)
    result.metadata.update(
        {
            **source,
            "trained_at": pd.Timestamp.now(tz="UTC").isoformat(),
            "libraries": _discharge_libraries(),
            "validation": (
                "Expanding earlier-years training; complete August–July calendar test years. "
                "Daily estimates use yesterday's observed flow and today's historical rain/melt."
            ),
            "limitation": (
                "Conditional on the saved snowpack and prepared temperatures. Upstream "
                "preparation may use later observations; snow parameters are not refitted "
                "within folds. These are not end-to-end operational forecast scores. "
                "Do not tune snow settings on held-out discharge and treat these scores "
                "as independent validation. Rain/melt effects are associations, not causes."
            ),
        }
    )
    return result


def fit_final_discharge_model(
    context: AppContext,
    model: str,
    *,
    expected_input_hash: str | None = None,
    tree_features: TreeFeatures = ORIGINAL_TREE_FEATURES,
) -> dict:
    """Fit on all eligible data and atomically save locally generated fitted state.

    Serialization is intentionally separate from pure analysis and from the store.
    Pickle artifacts must only come from this trusted local database, never uploads.
    A failed validation, fit, serialization, or write preserves the saved model.
    """
    frame, source = discharge_training_inputs(context)
    if expected_input_hash is not None and source["input_hash"] != expected_input_hash:
        raise ValueError(
            "Inputs changed since evaluation. Run evaluation again before final fitting."
        )
    fitted = fit_discharge(frame, model, tree_features=tree_features)
    metadata = {
        **fitted.metadata,
        **source,
        "libraries": _discharge_libraries(),
        "artifact_format": "local-pickle-v1",
    }
    fitted.metadata = metadata.copy()
    artifact = pickle.dumps(fitted, protocol=5)
    metadata["artifact_sha256"] = sha256(artifact).hexdigest()
    context.store.replace_discharge_model(artifact, metadata)
    return context.store.discharge_model_metadata()


def load_discharge_model(context: AppContext) -> FittedDischargeModel:
    """Restore only the app's trusted local artifact, with strict compatibility checks.

    Never call on a database supplied by an untrusted party: pickle is not a safe
    interchange format. UI status reads metadata only and never deserializes a model.
    """
    saved = context.store.read_discharge_model()
    if saved is None:
        raise ValueError("No final discharge model saved. Fit on all available years first.")
    artifact, metadata = saved
    if (
        metadata.get("version") != MODEL_VERSION
        or metadata.get("libraries") != _discharge_libraries()
        or metadata.get("artifact_format") != "local-pickle-v1"
    ):
        raise ValueError("Saved model format or library versions changed. Refit the final model.")
    if metadata.get("artifact_sha256") != sha256(artifact).hexdigest():
        raise ValueError("Saved model artifact is damaged. Refit the final model.")
    fitted = pickle.loads(artifact)
    if (
        not isinstance(fitted, FittedDischargeModel)
        or fitted.model != metadata.get("model")
        or list(fitted.features) != metadata.get("features")
    ):
        raise ValueError("Saved model does not match its provenance. Refit the final model.")
    fitted.metadata = metadata
    return fitted


def discharge_model_summary(context: AppContext) -> dict | None:
    """Inspect saved final-model provenance and staleness without deserialization."""
    metadata = context.store.discharge_model_metadata()
    if metadata is None:
        return None
    reason = ""
    if (
        metadata.get("version") != MODEL_VERSION
        or metadata.get("libraries") != _discharge_libraries()
        or metadata.get("artifact_format") != "local-pickle-v1"
    ):
        reason = "Model format or library versions changed. Refit the final model."
    else:
        try:
            _, source = discharge_training_inputs(context)
            if source["input_hash"] != metadata.get("input_hash"):
                reason = "Inputs changed since fitting. Evaluate and fit again to update the model."
        except ValueError as error:
            reason = str(error)
    return {"metadata": metadata, "stale": bool(reason), "reason": reason}


@dataclass
class SnowRequest:
    warmup_start: str
    display_start: str
    display_end: str
    zone_weights: dict[str, float]
    central_factor: float = 3.0
    scenario_factors: tuple[float, ...] = (2.0, 3.0, 5.0)
    scenario_weight_sets: tuple[tuple[float, ...], ...] = (
        (0.75, 0.25),
        (0.5, 0.5),
        (0.25, 0.75),
    )
    snow_temperature_c: float = -1.0
    rain_temperature_c: float = 1.0
    melt_temperature_c: float = 0.0
    use_prepared: bool = True  # temperatures from the preparation; False = raw observations


@dataclass
class SnowOutcome:
    result: ScenarioResult | None
    discharge: pd.Series | None
    zone_labels: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    notices: list[str] = field(default_factory=list)


def default_snow_period(context: AppContext) -> tuple[str, str, str]:
    """Latest complete hydrological year (Sep–Aug) with data, and a warm-up from 1 May."""
    snow = context.catalog.snow
    end_limit = pd.Timestamp.today().normalize()
    if snow:
        table = context.store.series_table().set_index("alias")
        aliases = [snow.precipitation, *(zone.temperature for zone in snow.zones)]
        watermarks = [table.at[a, "watermark"] for a in aliases if a in table.index]
        if watermarks and all(pd.notna(w) for w in watermarks):
            end_limit = min(pd.Timestamp(w) for w in watermarks)
    window = context.store.read_window()
    if window is not None:
        end_limit = min(end_limit, window[1])
    year = (
        end_limit.year if end_limit >= pd.Timestamp(end_limit.year, 8, 31) else end_limit.year - 1
    )
    warmup = pd.Timestamp(year - 1, 5, 1)
    display_start, display_end = pd.Timestamp(year - 1, 9, 1), pd.Timestamp(year, 8, 31)
    if window is not None:
        warmup = max(warmup, window[0])
        display_start = max(display_start, warmup)
        display_end = min(display_end, window[1])
    return (f"{warmup:%Y-%m-%d}", f"{display_start:%Y-%m-%d}", f"{display_end:%Y-%m-%d}")


def _forcing_provenance(
    context: AppContext, frame: pd.DataFrame, zone_configs, request: SnowRequest
) -> dict:
    """Which source each temperature day came from over the warm-up and display window."""
    window = frame.loc[request.warmup_start : request.display_end]
    sources: dict[str, dict[str, int]] = {}
    notices: list[str] = []
    for zone in zone_configs:
        column = f"{zone.temperature}_source"
        if column not in window:
            continue
        counts = source_counts(window[column])
        sources[zone.temperature] = counts
        filled = counts[INTERPOLATED] + counts[REGRESSION]
        if filled:
            label = context.catalog.by_alias(zone.temperature).display_label
            notices.append(
                f"{label}: {counts[INTERPOLATED]} days interpolated, "
                f"{counts[REGRESSION]} days modeled from donor (warm-up to end)."
            )
    return {
        "temperature_source": "prepared" if sources else "observed",
        "sources": sources,
        "notices": notices,
    }


def run_snow_model(context: AppContext, request: SnowRequest) -> SnowOutcome:
    snow = context.catalog.snow
    if snow is None:
        return SnowOutcome(None, None, error="No [snow] section in config/catalog.toml.")
    zone_configs = list(snow.zones)
    labels = {
        zone.name: context.catalog.by_alias(zone.temperature).display_label for zone in zone_configs
    }
    notices: list[str] = []

    window = context.store.read_window()
    if window is not None and (
        pd.Timestamp(request.warmup_start) < window[0]
        or pd.Timestamp(request.display_end) > window[1]
    ):
        return SnowOutcome(
            None,
            None,
            labels,
            error=(
                f"Period outside the data preparation: allowed is {window[0]:%Y-%m-%d} "
                f"to {window[1]:%Y-%m-%d} (warm-up start to display end)."
            ),
        )

    weights = [max(float(request.zone_weights.get(zone.name, 0.0)), 0.0) for zone in zone_configs]
    if sum(weights) <= 0:
        return SnowOutcome(None, None, labels, error="Zone weights must not all be zero.")
    if abs(sum(weights) - 1.0) > 1e-9:
        notices.append(f"Zone weights normalized from sum {sum(weights):g} to 1.")
        weights = [weight / sum(weights) for weight in weights]

    specs = [context.catalog.by_alias(snow.precipitation)]
    specs += [context.catalog.by_alias(zone.temperature) for zone in zone_configs]
    if snow.discharge:
        specs.append(context.catalog.by_alias(snow.discharge))
    frame = forcing_frame(
        context,
        specs,
        request.warmup_start,
        request.display_end,
        use_prepared=request.use_prepared,
    )
    temperatures = [zone.temperature for zone in zone_configs]
    try:
        forcing = build_forcing(
            frame,
            precipitation=snow.precipitation,
            temperatures=temperatures,
            start=request.warmup_start,
            end=request.display_end,
        )
        config = ScenarioConfig(
            warmup_start=request.warmup_start,
            display_start=request.display_start,
            display_end=request.display_end,
            degree_day_factors=tuple(request.scenario_factors),
            weight_sets=tuple(tuple(ws) for ws in request.scenario_weight_sets),
            central_factor=request.central_factor,
            central_weights=tuple(weights),
        )
        parameters = SnowParameters(
            degree_day_factor=request.central_factor,
            snow_temperature_c=request.snow_temperature_c,
            rain_temperature_c=request.rain_temperature_c,
            melt_temperature_c=request.melt_temperature_c,
        )
        zones = [
            SnowZone(zone.name, zone.temperature, weight)
            for zone, weight in zip(zone_configs, weights, strict=True)
        ]
        result = run_scenarios(forcing, zones, config, base_parameters=parameters)
    except ForcingGapError as error:
        start = latest_complete_start(
            frame, [snow.precipitation, *temperatures], request.display_end
        )
        hint = f" Complete forcing is available from {start:%Y-%m-%d}." if start is not None else ""
        return SnowOutcome(None, None, labels, error=str(error) + hint)
    except ValueError as error:
        return SnowOutcome(None, None, labels, error=str(error))

    provenance = _forcing_provenance(context, frame, zone_configs, request)
    notices += provenance.pop("notices")
    result.metadata["forcing"] = provenance
    discharge = None
    if snow.discharge:
        discharge = frame[snow.discharge].loc[request.display_start : request.display_end]
        result.frame[snow.discharge] = discharge
        result.metadata["discharge_column"] = snow.discharge
    result.metadata["series"] = {spec.alias: spec.series_id for spec in specs}
    return SnowOutcome(result, discharge, labels, notices=notices + result.warnings)
