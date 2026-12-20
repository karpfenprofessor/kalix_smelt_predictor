# Kalix Smelt Predictor

Local application for weather and discharge time series in the Kalix river catchment:
data is fetched incrementally through pluggable providers (currently **SMHI Open Data**),
stored in **DuckDB** with original values and quality codes, and shown in a
**Dash/Plotly** interface. An uncalibrated degree-day snow model (SWE) can be run
interactively with parameters and scenarios.

## Quick start (PowerShell, project root)

```powershell
.\.tools\uv.exe sync --locked
.\.tools\uv.exe run kalix init      # create the database, register series from config/catalog.toml
.\.tools\uv.exe run kalix sync      # first sync: full history (~61,000 daily values)
.\.tools\uv.exe run kalix app       # http://127.0.0.1:8050
```

If `uv` is on the `PATH`, it can replace `.\.tools\uv.exe`.

| Command | Purpose |
| --- | --- |
| `kalix sync [--series a,b] [--archive]` | Fetch station data; `--archive` also reloads observation archives, catchment boundaries, and elevation data |
| `kalix status` | Coverage, sync state, latest fetches |
| `kalix prepare` | Re-prepare the temperature series (runs automatically after `sync`) |
| `kalix reparse` | Re-read archived raw data (e.g. after a parser fix) |
| `kalix rebuild-catchments` | Rebuild catchment boundary, elevation statistics and map bands offline from saved archives |
| `kalix export out.csv\|out.parquet [--series …] [--start …] [--end …]` | Export a wide daily table |
| `kalix app [--port 8050]` | Web interface |

DuckDB allows only one writing process: while the app is running, the CLI reports
"Database … is in use". Syncing is then done from the **Data & Sync** page.

## Interface

- **Chart Viewer** – two sub-tabs: *Source Data* contains the existing chart controls;
  *Models* shows a weather forecast chart for Nikkaluokta A and Tarfala A, each combining
  a temperature line (left axis, °C) and precipitation bars (right axis, mm per interval).
  Its sidebar matches Source Data: an observation-series checklist, date range, August–July
   winter presets and a **Full prepared period** button. Dates are shared between the
   two tabs and filter the new catchment temperature candle chart and elevation heatmap
   below the forecasts; the series checklist does not alter these band estimates.
  The weather forecasts are independent of these filters: both stations always show their
  full available future period. Each forecast has a top-right **Reload forecast** button,
  which fetches and redraws only that station, with a success/error message beside it.
  The button is disabled while loading and remains available when no forecast is saved.
  In *Source Data*, choose series and
  period, plus winter presets
  (each 1 August to 31 July of the following year: the current winter and the five before it).
  One chart per unit; gaps stay visible as breaks; the original quality code is shown in
  the tooltip. Source Data shows only prepared data (period and prepared temperatures from the data
  preparation); the "Full prepared period" button sets the period to the stored window.
- **Data preparation** – gaps in the temperature series: source per day as a calendar, gap
  list with outcome, height-offset model (coefficients, offset curve, residual deviation),
  holdout error. "Prepare" recomputes.
- **SWE model** – set warm-up, display period, zone weights, degree-day factor, phase
  thresholds, scenario grid and temperature source (prepared / raw data). Result: central
  curve, scenario range, per-zone SWE and discharge; download as CSV and JSON (metadata).
- **Data & Sync** – three sub-tabs: *Stations* (table with coordinates, elevation, measuring
  height, operator, network, active status, observation period, catchment; refresh actions with
  log and fetch history), *Catchment* (station and catchment map on OpenTopoMap with contours
  and hillshade; requires internet; color per category: weather, discharge, mixed; the upstream
   catchment of discharge stations is shaded, with a toggle for derived 50 m elevation bands)
   next to the elevation distribution of that catchment
  (area per 50 m band, hypsometric curve, station heights, min/mean/median/max) and *Quality*
  (per-series coverage/gaps and yearly completeness).

## Architecture

```
src/kalix/
  core/        domain model (SeriesSpec, Station, observation schema, quality classes), configuration
  providers/   DataProvider protocol + registry; smhi/ (HTTP client, CSV parser, parameter catalog)
  storage/     TimeSeriesStore (DuckDB, schema.sql), RawArchive (raw data, content-addressed)
  sync/        SyncService (incremental, idempotent, transactional)
  analysis/    time-series and geospatial calculations – pure computation, no I/O
  services.py  use cases for app/CLI (read store + analysis)
  app/         Dash pages; figures.py = pure Plotly builders
  cli.py       console command `kalix`
config/catalog.toml   series (provider, station, parameter, alias) and default snow model
data/                 kalix.duckdb and raw/<provider>/<sha256>.csv (not versioned)
```

### Data model

Each series has the ID `provider:station:parameter` and an `alias` that serves as the
column name. Canonical parameters: `air_temperature_daily_mean` (°C),
`precipitation_daily_sum` (mm), `discharge_daily_mean` (m³/s).

`observations` stores, per series and day label: the value (NULL if the source provides
none), the original quality code, the normalized class (`verified`/`suspect`/
`unverified`/`unknown`), the UTC measurement window (if available), the priority and the
ingest ID. `TimeSeriesStore.read_frame()` returns a wide table on a gapless daily
calendar with `<alias>`, `<alias>_quality` and `<alias>_missing`.

Data is stored without interpolation, zero-filling or quality filtering. The daily
windows are not synchronous (temperature ends at 00 UTC, precipitation at 06 UTC,
discharge: date in Swedish local time).

### Synchronization

The following archive and revision rules apply to **observations**, not forecasts.

1. Download the payload and compute its SHA-256; unchanged compared with the last
   successful fetch of the same URL → do nothing.
2. Store the raw data unchanged under `data/raw/`.
3. Parse and upsert in **one transaction**. A delivery replaces a value only at equal or
   higher priority (`corrected-archive` 20 > `latest-months` 10); replaced values end up
   in `observation_revisions`. Error → rollback, entry `failed` in `ingests`.
4. SMHI metobs: the first sync and every `archive_refresh_days` (default 30) fetch
   `corrected-archive` + `latest-months`, otherwise only `latest-months`. SMHI hydroobs
   offers only `corrected-archive` (reaches up to yesterday) and is fetched every time.

The Data tab has source-sync actions:

- **Sync station data** updates observations and station details and recalculates prepared
  temperatures. It also refreshes weather forecasts. Persisted catchment boundaries and
  elevation data stay untouched, even if
  missing or station metadata changes. No SMHI catchment or Copernicus requests are made.
- **Reload all source data** additionally requests the full observation archives and reloads
  catchment boundaries and elevation data (`kalix sync --archive` in the CLI). Use it to load
  catchment data initially or retry a failed refresh. This is not a database reset: unchanged
  observation files are skipped, changes are merged, and existing records are retained.

### Weather forecasts

SMHI's [SNOW1g v1 API](https://opendata.smhi.se/metfcst/snow1gv1) provides point forecasts
about ten days ahead, without an API key. The older PMP3g v2 API was retired in March 2026.
Forecast locations are explicit `[[forecasts]]` entries in `config/catalog.toml`, using
the current station coordinates from SMHI metadata. The API returns the nearest grid
point (approximately 2.5 km grid); this is not a station measurement, and mountain
topography, especially at Tarfala, may differ from the model grid.

The parameter list is sent with literal commas: SMHI does not correctly handle
percent-encoded commas (`%2C`) and may silently return only temperature. Every step
must contain the requested temperature and precipitation fields before a snapshot can
replace saved data; explicit missing values are still preserved as NULL.

Both source-sync buttons and an unfiltered `kalix sync` fetch the full available forecast
for each configured location, requesting temperature, mean precipitation, wind and gusts.
`kalix sync --series …` remains observation-only; `kalix prepare`, `reparse` and catchment
rebuilds do not fetch forecasts. Fetch failures appear in the sync output and cause a
nonzero CLI exit status without discarding successful observation updates.

`forecast_snapshots` and `forecast_steps` store only the latest successful forecast per
station, atomically replaced on refresh. Only valid times strictly after the sync time
are saved; expired steps are pruned on sync and hidden on every read. No historical
forecast runs, raw forecast files or forecast revisions are archived. A failed or malformed
response preserves the previous snapshot's future steps; older issues cannot replace newer
ones. An expired forecast displays an empty-state message until the next successful sync.

The Models charts use native forecast timestamps in **UTC**, independent of the historical
preparation window. Each chart shows issue/fetch times and the actual grid coordinates.
Steps become coarser later in the forecast. Precipitation (`kg/m²`, equivalent to mm of
water) is a total from `intervalParametersStartTime` to the valid time, **not mm/hour**.
Bars span that interval and hover text shows both endpoints; a first interval overlapping
the current time is retained in full, not prorated. SMHI's missing sentinel `9999` becomes
NULL, never zero or an interpolated value. Forecasts do not feed the SWE model or preparation.

### Station data

Station information comes from two sources that do not overwrite each other:

- **Data file** (CSV header on every data fetch): name, latitude/longitude, elevation
  above sea level, measuring height above ground (metobs only), position history
  (`station_periods`).
- **Station description** (`…/station/<id>.json`, one additional small request per series
  on every sync): operator, station network (`CORE`/`ADDITIONAL`), active status,
  observation period and – hydroobs only – catchment, area (km²), region.

If the description fails, the data is still stored completely; the sync log then shows a
"note". Null fields in the response do not overwrite stored values. The description is
per station; metobs stations with two parameters are queried twice, the last fetch wins.

**Catchment outline** (hydroobs stations with a catchment number and size): **Reload all source data**
downloads the real upstream area from SMHI's SVAR 2022 sub-catchments (WFS
`opendata-view.smhi.se`, one layer per water district). The station is linked by main
catchment number (`HARO` = the station's catchment number) and upstream area (within 5 % of
the station's catchment size); a point-in-polygon lookup is not used because gauges sit on
polygon borders. The catchment is the matching outlet polygon plus every sub-catchment that
drains into it (`MAINDOWN` links). The full response is archived under
`data/raw/smhi/<sha256>.json`. Original polygons are dissolved with Shapely into a
full-resolution GeoJSON MultiPolygon, removing shared internal borders while retaining
holes and disconnected areas (invalid input geometry is repaired before union).
The database (`station_catchments`) stores this boundary with area, source polygon count,
SVAR version and geometry method. No simplification or coordinate rounding is applied.
It is fetched only with **Reload all source data**, never during normal sync, and is used
for elevation analysis and mapping – the snow model does not use it.
Failures or a missing match only add a note to the sync log.

**Catchment elevation and map bands** (also used for prepared band temperatures): sync reads the
Copernicus GLO-30 DEM (30 m, COG tiles on AWS Open Data, `copernicus-dem-30m.s3.amazonaws.com`)
inside the catchment's bounding box, archives that window as a GeoTIFF under
`data/raw/copernicus/<sha256>.tif`. This rectangular window is masked with the
full-resolution catchment boundary. The chart and map bands use the same mask: cells whose
centers fall inside the catchment, weighted by `cos(latitude)` for area statistics.
Void cells are excluded and counted, never filled. `station_catchment_elevation` keeps
50 m band edges and area fractions plus min/mean/median/max, linked to the boundary archive
by `catchment_sha256`. `station_catchment_maps` caches polygonized 50 m band regions,
clipped to the exact boundary, with both archive hashes and the generation method.
Each band's hover shows the same cell-area fraction as the chart. The vector shapes are
a raster-cell representation, not interpolated contours; their clipped geometric areas
can differ slightly from the cell-center statistics near the boundary. Missing DEM cells
have no elevation band. No smoothing, simplification or small-patch filtering is applied.

The map uses OpenTopoMap. Its native Plotly dropdown at the top right offers
**OpenTopoMap with catchment area** (default) and **OpenTopoMap with catchment height bands**.
Weather stations are red and discharge stations purple. Both views keep the catchment
perimeter and station markers visible. Catchments without cached bands retain their
area shading. Switching views happens locally and preserves the map view; it does not
read the raster or recalculate the polygons.

**Rebuild catchment from saved data** (Catchment tab), or `kalix rebuild-catchments`, upgrades
existing catchments entirely offline from the archived SMHI JSON and Copernicus GeoTIFF.
It also recalculates the chart, so map and chart stay consistent. The existing outline and
chart remain available until a successful rebuild. Missing/corrupt archives, missing DEM
references or insufficient DEM coverage leave the existing results intact; use
**Reload all source data** (`kalix sync --archive`) to fetch fresh inputs in those cases.
Normal station sync never changes catchment results. Schema migration alone does not
recompute or download anything.
Rebuilding replaces the legacy outline in place; no separate simplified GeoJSON copy is
kept in the database. The legacy method label remains only to identify older databases
that have not been rebuilt yet.

The boundary, elevation statistics and map bands are replaced together in one transaction
after success; failed processing keeps the last working set and reports the error.
Source reload needs internet, `rasterio` and `shapely`.
Data © DLR e.V. and © Airbus Defence and Space GmbH, provided under the
Copernicus licence.

The schema version is 10. Existing databases are upgraded automatically when opened.

### Adding a new provider

1. Implement a class with `name`, `describe_series`, `list_stations`, `fetch` (returns
   `RawPayload` with priority) and `parse` (returns `ParsedBatch` with the columns from
   `kalix.core.models.OBSERVATION_COLUMNS`).
2. Register it in `kalix/providers/__init__.py` with `register_provider()`.
3. Add series to `config/catalog.toml` with `provider = "<name>"`.

New parameters are defined in `kalix.core.models.PARAMETERS`.

### Data preparation

Observations are never modified. The "Data preparation" tab and `kalix prepare` derive a
table `prepared_observations` from them, with the source per day
(`observed`, `interpolated`, `regression`) and, for `regression`, donor and residual
deviation. For the two temperature series the following applies (configuration
`[preparation]` in `config/catalog.toml`), in this order:

1. **Donor model** (the other temperature station, no new stations): on every day on which
   the series is missing and the donor has an *observed* value – regardless of gap
   length – `target = donor + offset(day of year) + γ · donor` applies. The height offset
   is learned from all common days as a smooth annual curve (two harmonics, no monthly
   step); γ allows a dependence on the donor temperature (inversions). At least 60 common
   days are required; there is no R² criterion. The residual deviation is the uncertainty;
   the holdout shows the quality. The union of the observed spans of both stations is
   filled, i.e. also before the first and after the last own value. Filled donor values are
   never reused as input.
2. **Interpolation** over days on which both stations are missing. Anchors are observed
   days and days filled by the donor model; only gaps of at most 3 days
   (`max_interp_days`).
3. Otherwise the day stays open.

The period is chosen at the top of the tab (from–to, default: common overlap of all
series) and stored when "Prepare" is pressed (table `preparation_window`). There is one
global period for all series. Model and holdout use only data inside the period; days
outside are missing in `prepared_observations`. The raw data stays unchanged. The stored
period also applies to `kalix prepare` (optionally `--from`/`--to`), the sync and the SWE
model, which rejects periods outside it. The tab shows the current data and the prepared
data as yearly completeness (all series; only temperatures are filled). Clicking a year
below 100 % opens a window with the gaps of that series (at least one month of
surroundings) and both temperature stations – in both heatmaps, before and after
preparation.

Precipitation is not prepared. Quality codes play no role: every stored measurement is
used. The preparation is recomputed after every successful sync. The quality of the donor
model is estimated by leave-one-year-out (holdout): bias and RMSE per series are shown in
the overview.

The SWE model uses the prepared temperatures by default; "Raw data" switches back.
Precipitation and discharge stay unchanged.

### Catchment temperature by elevation

Preparation also estimates a daily mean temperature at the midpoint of each populated
50 m elevation band in the configured discharge station's catchment. It uses the two
temperature stations assigned to the snow zones and their recorded station elevations.
Between the stations, temperatures are interpolated from that day's prepared readings,
preserving inversions. Outside them, the nearer station's daily reading anchors a smooth
seasonal elevation gradient (intercept plus two annual harmonics), fitted to differences
on days when **both station values were observed**, inside the preparation window.
At least `min_overlap_days` (normally 60) observed pairs and a full-rank fit are required.
Otherwise extrapolated bands remain missing; no default lapse rate is substituted.
If either prepared station value is missing, all bands for that day remain missing.

`band_temperatures` stores date, band bounds, area fraction, estimated temperature,
interpolation/extrapolation method and both input source flags. `band_temperature_runs`
stores station identities/elevations, seasonal coefficients, observed pair count, period
and catchment/DEM hashes. Each preparation replaces the entire derived band dataset
atomically, removing obsolete dates and bands. Missing geometry/elevations are reported
without preventing station preparation. After rebuilding catchment elevations, run
preparation again to regenerate temperatures.

Below the forecasts in **Chart Viewer → Models**, a candle shows the coldest and warmest
**band daily means**, with a tick for the area-weighted catchment mean. This is a spatial
range, **not** overnight minimum/afternoon maximum or a confidence interval. If any band
is missing, that day's candle is omitted; the heatmap still shows available bands.
The heatmap shows each band's daily estimate and its input sources on hover. Models and
Source Data share the selected dates and winter/full-period presets; forecasts remain
independent and continue showing the full available future period.

These are approximate elevation-based estimates, especially outside the station heights.
Two stations cannot separate elevation effects from local weather, valley inversions,
aspect or wind; short preparation windows can poorly constrain the seasonal cycle.
The estimates use the recorded station elevations, not a reconstruction of historical
station moves. They are stored for future elevation-band snow modeling; the current SWE
model remains unchanged.

## SWE model

Each zone (temperature series + weight) has its own snow store; all zones receive the
precipitation from Nikkaluokta. The snow fraction is linear between −1 °C (all snow) and
+1 °C (all rain); melt = degree-day factor × (T − 0 °C), limited to the available snow.
The scenario grid combines factors 2/3/5 with weights 0.75/0.25 … 0.25/0.75. Whether the
warm-up is sufficient is checked: initial states 0 and 1000 mm must agree before the
display start. Missing forcing data is reported with exact gaps, never filled.

The weights are assumptions, not measured area fractions; the range is not a confidence
interval. Not modeled: water retention in snow, refreezing, sublimation, glaciers and
runoff concentration.

## AI coding agents

OpenCode and Claude Code are both supported. Shared project guidance lives in
`AGENTS.md` at the project root; `CLAUDE.md` only points to it. Machine-local
OpenCode settings (AI Hub provider config, formatter, permissions) live in the
gitignored `opencode.json`, project slash commands in `.opencode/commands/`.

## Checks

```powershell
.\.tools\uv.exe run pytest              # offline, with recorded SMHI responses
.\.tools\uv.exe run pytest -m network   # live test against SMHI Open Data
.\.tools\uv.exe run ruff check .
.\.tools\uv.exe run ruff format --check .
```
