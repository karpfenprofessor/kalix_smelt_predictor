# Kalix Smelt Predictor

A local Dash app for exploring weather, river discharge, and snow water equivalent (SWE) in
the Kalix River catchment in northern Sweden. It fetches SMHI Open Data and stores daily
observations and their original quality codes in DuckDB.

## Quick start

From the project root in PowerShell:

```powershell
.\.tools\uv.exe sync --locked
.\.tools\uv.exe run kalix init
.\.tools\uv.exe run kalix sync
.\.tools\uv.exe run kalix app
```

Open [http://127.0.0.1:8050](http://127.0.0.1:8050). The first sync downloads the full
observation history. If `uv` is on your `PATH`, use it in place of `.\.tools\uv.exe`.
While the app is running, use **Run refresh** in the header or the individual in-app actions:
DuckDB allows one writing process.

## What you can do

- **Chart Viewer:** Browse prepared time series, catchment temperature charts, and SMHI
  forecasts for Nikkaluokta A and Tarfala A. Source Data and Models share date controls and
  August–July winter presets; Forecast has its own **Reload forecasts** button.
  **Models** shows the saved **Catchment SWE (modeled)** curve below the band-temperature
  chart, in mm water equivalent on the left axis. Stacked daily rain and snowmelt bars use
  the right axis (mm/day); their total is liquid water input. Hover shows each component and
  the total. Observed station discharge is a separate line on an independent hidden scale;
  hover shows m³/s. Compare timing rather than line/bar heights. Missing discharge stays
  blank; no filling or recalculation is performed. Snowfall is not included. The chart follows
  the shared date controls. Browsing never recalculates; modeled values outside the saved run
  stay blank.
- **Catchment Snowpack:** Configure a degree-day snow model for the prepared elevation bands.
  Explicitly recalculate and replace daily snow storage and liquid water input in DuckDB.
- **Data:** Update data and inspect station details in **Stations**, view the catchment map and
  elevation distribution in **Catchment**, and inspect observation coverage in **Quality**.
  In **Preparation**, choose a date window, inspect temperature gaps and how they were filled, and
  review model error from leave-one-year-out validation.

## Updating and exporting data

| In the app | What it does |
| --- | --- |
| **Run refresh** (header) | Syncs observations and forecasts, prepares station and elevation-band temperatures for the common observation period, and recalculates snowpack with the last saved settings (defaults on the first run). |
| **Stations → Sync station data** | Updates observations, station details, and forecasts. |
| **Stations → Reload station archives** | Downloads the full observation archives and updates station details and forecasts. Existing records are retained. |
| **Catchment → Reload catchment sources** | Fetches a fresh SMHI SVAR 2022 boundary and Copernicus GLO-30 elevation data, then rebuilds the map and elevation bands. Use this for the first catchment load. |
| **Catchment → Rebuild from saved data** | Rebuilds the boundary and elevation layers offline from the saved source files. Both catchment actions keep the previous results if they fail. |
| **Preparation → Prepare** | Recomputes prepared temperatures and elevation-band temperatures from the stored raw observations. The date pickers are limited to the common span of the raw observation series. |

The header refresh replaces the preparation window with the overlap of all configured observation
series. It uses saved catchment elevation bands; load these once under **Data → Catchment**.
Individual Stations and Catchment updates leave preparation for the **Prepare** action. Each job
shows its current step and continues if you switch tabs. The OpenTopoMap basemap requires internet
access.

Other commands (prefix with `.\.tools\uv.exe run`):

- `kalix status` — show observation coverage and recent syncs.
- `kalix sync` — update observations, station details, and forecasts, then rerun preparation.
- `kalix sync --archive` — also force full observation archives and reload catchment sources.
- `kalix sync --series a,b` — update only the selected observation series, without forecasts.
- `kalix rebuild-catchments` — rebuild the catchment from saved files offline.
- `kalix prepare` — rerun preparation; use `--from` and `--to` to change the stored date window.
- `kalix reparse` — reprocess locally archived observations, for example after a parser fix.
- `kalix export out.csv` or `kalix export out.parquet` — export a wide daily table of observations.
  Use `--series`, `--start`, and `--end` to subset it.

## Interpreting the charts and model

### Observations and prepared temperatures

Stored observations keep their original values, quality codes, and gaps. Preparation fills
temperature gaps first from the other station's observed readings using a seasonal offset
model, then interpolates remaining gaps of up to three days. Precipitation and discharge are
never filled. The stored preparation window limits source series in the historical chart viewer
and new snowpack calculations. Saved SWE remains browsable independently of later window changes.

The **Models** charts estimate daily mean temperatures for 50 m elevation bands. Estimates
interpolate between the two stations and use a fitted seasonal gradient beyond their elevations,
where uncertainty is greater. Each candle spans the coldest to warmest band daily means and
marks the area-weighted catchment mean. It represents variation across the catchment rather
than daily highs and lows.

### Forecasts

SMHI [SNOW1g v1](https://opendata.smhi.se/metfcst/snow1gv1) provides roughly ten days of
forecasts from nearby grid points. The charts show future times in UTC and precipitation totals
in mm per forecast interval. Only the latest successful forecast per station is kept.
Forecasts are displayed separately and are not inputs to preparation or the snowpack model.

### Catchment Snowpack

The provisional degree-day model runs independently for each prepared elevation band.
All bands receive unchanged precipitation from Nikkaluokta A; their temperatures determine
the snow/rain split and actual melt. Catchment results use the measured band area fractions.
Configure one shared melt factor and the snow, rain, and melt temperature thresholds.
Between the snow/rain thresholds, the snow fraction changes linearly. Melt is limited to
available snow, including today's snowfall.

**Recalculate Snowpack** uses the exact start and end dates selected in **Data → Preparation**,
without trimming to summer or to precipitation availability. Winter labels run August 1–July 31;
partial winters are included. Initial SWE is zero on the preparation start date, so the initial
period is sensitive to unknown existing snow. Storage carries across August 1 without resetting.
Every elevation band must have a valid temperature on every day in that window. Temperature
gaps block the run and identify affected dates. Missing precipitation is assumed **0 mm only
in the model forcing**, including days outside the station's observed span. Stored observations
remain unchanged. The tab shows the substitution count, which is also saved in run metadata.

A successful run atomically overwrites `snowpack_bands`, `snowpack_daily`, and `snowpack_runs`.
Failed runs leave the previous calculation intact. Daily results store end-of-day SWE and
daily snowfall, rain, actual melt, and **liquid water input = rain + melt**, in mm water
equivalent. Liquid water input is not river discharge. Run metadata includes saved settings,
catchment and precipitation identity, band preparation provenance, and an input fingerprint.
Changed inputs are flagged in the tab. Snowpack is recalculated by **Run refresh** or
**Recalculate Snowpack**.

The settings panel combines a melt-factor slider with a synchronized numeric input and
grouped temperature thresholds. Editing settings does not change saved results.
**Reset to defaults** restores a melt factor of 3 mm/(°C·day), all-snow threshold
of −1 °C, all-rain threshold of +1 °C, and melt threshold of 0 °C. It only changes
the controls; click **Recalculate Snowpack** to calculate and save with those settings.
The chart reads saved catchment SWE and compares it with observed river discharge (right
axis), where available. An aligned daily water flux panel shows snowfall beside stacked rain
and actual snowmelt bars, in mm/day across the catchment. Rain + melt is liquid water input
(also shown in hover details), not routed river outflow. Snowfall is water equivalent
added to the snowpack, not liquid water input. Tooltips show each component separately
from the liquid total. Both panels use saved results,
so no recalculation is needed to display them.
The chart opens on the latest saved winter; **Previous winter** and
**Next winter** browse August 1–July 31 views without recalculating. Dates outside the saved
calculation stay blank, including partial first/last winters. Recalculation preserves the
selected winter when still available, otherwise selects the latest saved winter.
There is no scenario envelope for this single-run model.

Parameters are not independently calibrated. The model omits liquid-water retention,
refreezing, sublimation, glaciers, and runoff routing.

## Development

Configure series and model defaults in [`config/catalog.toml`](config/catalog.toml). See
[`AGENTS.md`](AGENTS.md) for the code layout, data rules, and development guidance.

```powershell
.\.tools\uv.exe run python -m pytest -m 'not integration and not network'  # fast offline checks
.\.tools\uv.exe run python -m pytest tests/test_snowpack_integration.py     # focused integration checks
.\.tools\uv.exe run python -m pytest                                      # full offline suite
.\.tools\uv.exe run python -m pytest -m network                           # live SMHI and Copernicus checks
.\.tools\uv.exe run ruff check .
.\.tools\uv.exe run ruff format --check .
```

For routine edits, run the affected test file or start with the fast selection. Add the relevant
integration tests when changing persistence, callbacks, or CLI behavior. Run the full offline suite
before merging.

Copernicus DEM data © DLR e.V. and © Airbus Defence and Space GmbH, provided under the
Copernicus licence.
