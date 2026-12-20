# AGENTS.md

This file provides guidance to AI coding agents (OpenCode, Claude Code) when working with code in this repository.

## Project

Local Dash/Plotly application for daily weather and discharge time series (Kalix river, northern Sweden). Data is fetched from providers (currently SMHI Open Data), stored in DuckDB with original values and quality codes, and shown in a chart viewer plus an interactive degree-day snow (SWE) model. README.md documents usage, data model, and sync semantics in detail. Everything (UI text, README, code, docstrings, errors) is English; only the SMHI source strings are Swedish.

## Commands

Python 3.12 via uv. On this Windows machine use the project-local `.\.tools\uv.exe` (bare `uv` may not be on PATH).

```powershell
.\.tools\uv.exe sync --locked
.\.tools\uv.exe run python -m pytest -m 'not integration and not network'  # fast offline checks
.\.tools\uv.exe run python -m pytest tests/test_sync.py::test_second_sync_is_incremental_noop
.\.tools\uv.exe run python -m pytest                                      # full offline suite
.\.tools\uv.exe run python -m pytest -m network                           # live SMHI and Copernicus checks
.\.tools\uv.exe run ruff check . ; .\.tools\uv.exe run ruff format --check .
.\.tools\uv.exe run kalix init | sync | status | prepare | reparse | export <file> | app
```

For routine changes, run the smallest relevant test selection. For example, run
`tests/test_snowpack.py` for calculation or figure changes and
`tests/test_snowpack_integration.py` for persistence or callback changes. Use the full offline
suite before merging or after changes that affect several features. Mark tests that exercise
DuckDB, archive or raster I/O, Dash callback wiring, or CLI workflows with `integration`;
mocked HTTP alone does not require the marker. When combining markers, include `not network`
explicitly because command-line `-m` replaces the default selection.

DuckDB permits one writer process: CLI commands fail with `StoreLockedError` while `kalix app` is running.

## Architecture

Layering (keep it): `providers` (fetch + parse, no store/UI) → `sync.SyncService` → `storage.TimeSeriesStore` (only module touching DuckDB) ← `services.py` (use cases combining store reads with analysis) ← `app/` and `cli.py`. `analysis/` is pure computation (pandas and geospatial arrays/geometries), with no I/O. `app/figures.py` contains pure Plotly builders; page modules expose plain functions (`update_viewer`, `update_snow`, `run_sync`, `refresh`) that callbacks wrap, so tests call them directly.

- **Series identity**: `SeriesSpec.series_id = provider:station:parameter`; `alias` is the column name in wide frames (`<alias>`, `<alias>_quality`, `<alias>_missing`). Series and the default snow-model assignment are declared in `config/catalog.toml`; canonical parameters live in `kalix.core.models.PARAMETERS`.
- **Provider contract** (`providers/base.py`): `fetch()` returns `RawPayload`s (raw bytes + period + priority), `parse()` returns observations with `OBSERVATION_COLUMNS`. Fetch and parse are separate so payloads are archived (`data/raw/<provider>/<sha256>`) before parsing and can be re-applied with `kalix reparse`.
- **Idempotency**: an unchanged payload hash for the same URL is a no-op. `apply_batch` runs in one transaction; a row is replaced only by equal-or-higher priority (SMHI `corrected-archive` 20 > `latest-months` 10), and replaced rows go to `observation_revisions`. Sync mode is FULL on first sync, after a failed full sync, or after `archive_refresh_days`.
- **SMHI specifics** (`providers/smhi/`): metobs CSVs carry UTC windows and a "Representativt dygn" label; hydroobs has only a local date and no `latest-months` period. Footnotes sit right of the quality column, also on otherwise empty rows. The quality code `Y` means "suspect" in metobs but "coarsely checked" in hydroobs (mapping in `catalog.py`).
- **Catchment geometry and elevation** (band areas also weight the snowpack model): explicit source reload fetches SVAR 2022 sub-catchments via SMHI WFS. Link: `HARO` = `catchmentNumber`, `AREA_UPSTREAM` within 5 % of `catchmentSize` (gauges sit on borders); upstream via `MAINDOWN`. `analysis/catchment_geometry.py` dissolves original polygons with Shapely, retaining holes and disconnected areas, without simplification. `station_catchments` stores the full boundary; legacy simplified rows remain until rebuilt. Original SMHI JSON and rectangular Copernicus DEM GeoTIFF remain archived. One cell-center mask drives chart statistics and polygonized 50 m map bands; voids are excluded, never filled. `station_catchment_maps` caches bands with input hashes/method; boundary, statistics and bands are replaced atomically. `kalix rebuild-catchments` / Catchment tab rebuild action uses archives offline, keeping old results on missing inputs/insufficient DEM coverage/failure; normal sync never changes catchment data. WFS verified only for Kalix (4000), uses `srsName=EPSG:4326` and POST for long filters.
- **Preparation** (`analysis/preparation.py`): donor height-offset model (`target = donor + seasonal offset(day of year) + γ·donor`, fitted on all common days, no R² gate) fills every day the donor has an *observed* value, then interpolation bridges both-missing runs of ≤ 3 days using observed and donor-filled days as anchors; fill range is the union of both stations' spans; leave-one-year-out holdout error; `services.prepare_all` writes the derived tables; the snow model reads prepared temperatures by default (`forcing_frame`). One global preparation window (`preparation_window`, set via `prepare_all(start, end)` / `kalix prepare --from/--to`) cuts the data before preparation; model, holdout, snow model and chart viewer only use data inside it (`windowed_coverage`, `prepared_view_frame`, `run_snow_model` rejects dates outside).
- **Snow model** (`analysis/snow.py`, `snow_scenarios.py`): N zones (temperature column + weight summing to 1) with shared precipitation; the scenario grid is melt factors × weight sets with a warm-up convergence check (initial 0 vs 1000 mm). Missing forcing raises `ForcingGapError` listing the gaps.
- **Catchment Snowpack tab** (`analysis/snowpack.py`): explicitly runs the degree-day core for every prepared elevation band, weighted by catchment area fractions, with precipitation shared across bands. Uses the exact preparation window without seasonal trimming, initial SWE 0 on its first day; August–July winter labels do not reset storage. All daily band temperatures must be complete. Missing precipitation is assumed 0 only in model forcing (never in stored observations); substitution counts are shown and saved in run metadata. `services.recalculate_snowpack` atomically replaces `snowpack_bands`, `snowpack_daily`, and `snowpack_runs` only after successful validation/computation. Liquid water input is rain + actual melt, not river discharge. No automatic recalculation on sync/preparation; changed-input fingerprints and model versions mark saved results stale. Legacy scenario functions remain callable but are not the tab workflow.

## Data rules

- **Snowpack chart/settings:** `snow_page.update_snowpack_chart` browses saved winters without recalculating. `services.snowpack_winter_frame` reads saved SWE and raw observed discharge independent of the current preparation window; `figures.snowpack_figure` fixes the axis to August 1–July 31 and leaves uncovered dates blank. Recalculation preserves the selected winter when available; navigation clamps to saved years. Melt slider and numeric input are synchronized, thresholds are grouped, and only the Recalculate button writes results.

- Never interpolate, zero-fill, or quality-filter stored observations; missing stays NULL/NaN. Do not filter to SMHI code `G`: all temperature values are `Y`. The only fills live in the derived `prepared_observations` table (`analysis/preparation.py`): temperatures only, donor height-offset model (needs ≥ 60 common days; donor input is always an observed value) then interpolation of both-missing runs ≤ 3 days, each day flagged with its source. Precipitation is never prepared. Quality codes are ignored for selection.
- Aggregation (`analysis/resample.py`) yields a value only for complete periods.
- Tests run offline: use `httpx.MockTransport` via the `routes`/`smhi` fixtures in `tests/conftest.py`, which also builds synthetic SMHI CSVs (`metobs_csv`, `hydro_csv`). `tests/fixtures/smhi/` holds trimmed real responses for parser tests.
