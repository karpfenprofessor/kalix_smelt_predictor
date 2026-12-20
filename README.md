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
While the app is running, use **Data & Sync** for updates: DuckDB allows one writing process.

## What you can do

- **Chart Viewer:** Browse prepared time series, catchment temperature charts, and SMHI
  forecasts for Nikkaluokta A and Tarfala A. Source Data and Models share date controls and
  August–July winter presets; Forecast has its own **Reload forecasts** button.
- **Data preparation:** Choose a date window, inspect temperature gaps and how they were filled,
  and review model error from leave-one-year-out validation.
- **SWE model:** Set zone weights, melt factors, and a warm-up period. Compare the central
  estimate, scenario range, and observed discharge, or download results as CSV and JSON.
- **Data & Sync:** Update data, inspect station details and observation coverage, and view the
  catchment map and elevation distribution.

## Updating and exporting data

| In the app | CLI equivalent | What it does |
| --- | --- | --- |
| **Sync station data** | `kalix sync` | Updates observations, station details, and forecasts; reruns preparation. |
| **Reload all source data** | `kalix sync --archive` | Also reloads the full observation archives and fetches catchment boundaries and elevation data. Existing records are retained. |
| **Rebuild catchment from saved data** | `kalix rebuild-catchments` | Rebuilds the boundary and elevation layers offline; keeps the previous results if the rebuild fails. Rerun preparation afterward to update band temperatures. |

Use **Reload all source data** to load the catchment map and elevation data for the first time.
Normal sync leaves them unchanged. Catchment boundaries come from SMHI SVAR 2022 and elevation
from the Copernicus GLO-30 DEM. The OpenTopoMap basemap requires internet access.

Other commands (prefix with `.\.tools\uv.exe run`):

- `kalix status` — show observation coverage and recent syncs.
- `kalix sync --series a,b` — update only the selected observation series, without forecasts.
- `kalix prepare` — rerun preparation; use `--from` and `--to` to change the stored date window.
- `kalix reparse` — reprocess locally archived observations, for example after a parser fix.
- `kalix export out.csv` or `kalix export out.parquet` — export a wide daily table of observations.
  Use `--series`, `--start`, and `--end` to subset it.

## Interpreting the charts and model

### Observations and prepared temperatures

Stored observations keep their original values, quality codes, and gaps. Preparation fills
temperature gaps first from the other station's observed readings using a seasonal offset
model, then interpolates remaining gaps of up to three days. Precipitation and discharge are
never filled. The stored preparation window limits the historical chart viewer and SWE model.

The **Models** charts estimate daily mean temperatures for 50 m elevation bands. Estimates
interpolate between the two stations and use a fitted seasonal gradient beyond their elevations,
where uncertainty is greater. Each candle spans the coldest to warmest band daily means and
marks the area-weighted catchment mean. It represents variation across the catchment rather
than daily highs and lows.

### Forecasts

SMHI [SNOW1g v1](https://opendata.smhi.se/metfcst/snow1gv1) provides roughly ten days of
forecasts from nearby grid points. The charts show future times in UTC and precipitation totals
in mm per forecast interval. Only the latest successful forecast per station is kept.
Forecasts are displayed separately and are not inputs to preparation or the SWE model.

### SWE model

The uncalibrated degree-day model tracks snow in weighted zones using each zone's temperature
and shared precipitation from Nikkaluokta. It uses prepared temperatures by default, with a
raw-data option. Missing inputs are reported as gaps. The warm-up check compares simulations
starting with 0 and 1,000 mm of SWE to see whether they converge before the display period.

Zone weights are assumptions, and the scenario range shows sensitivity to those weights and
melt factors. It is not a confidence interval. The current model does not use the elevation-band
temperatures or simulate runoff.

## Development

Configure series and model defaults in [`config/catalog.toml`](config/catalog.toml). See
[`AGENTS.md`](AGENTS.md) for the code layout, data rules, and development guidance.

```powershell
.\.tools\uv.exe run pytest              # offline
.\.tools\uv.exe run pytest -m network   # live SMHI requests
.\.tools\uv.exe run ruff check .
.\.tools\uv.exe run ruff format --check .
```

Copernicus DEM data © DLR e.V. and © Airbus Defence and Space GmbH, provided under the
Copernicus licence.
