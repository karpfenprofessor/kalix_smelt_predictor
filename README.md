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
- **Discharge Model:** Evaluate historical discharge models on the latest five eligible
  August–July years (or all eligible years), then separately fit and save the selected model
  on all eligible data. Inspect held-out flow, seasonal and flow-level scores, and fitted
  responses to rain and melt. Weather forecasts are not used.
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

### Historical discharge models

After preparing catchment data and calculating snowpack, open **Discharge Model** and click
**Run evaluation**. It uses saved, catchment-weighted daily rain and melt and raw observed
Kaalasjärvi discharge. Stale snowpack, changed preparation windows, and mismatched catchment or
precipitation sources block training until snowpack is recalculated.

The original estimates remain available, with an optional selected-feature tree model:

| Model | Inputs and interpretation |
| --- | --- |
| Yesterday's flow | Persistence benchmark: today's discharge equals yesterday's measurement. |
| Rain/melt routing | Nonnegative distributed-lag regression: a fitted baseline, yesterday's measured flow (coefficient constrained to 0–1), and separate rain/melt lag weights. |
| Trees: original | Shallow histogram gradient-boosted trees using yesterday's measured flow, season, and rain/melt lag features. |
| Trees: flow + season | The same tree settings without rain/melt: compare against the full tree model to assess the extra inputs' predictive value. |
| Trees: selected features | Original tree inputs plus the extra inputs enabled for this evaluation. |

Use the two checkboxes under **Extra tree inputs**, then click **Run evaluation**:

- **Extra discharge history:** Add measured discharge **2, 3, and 7 days ago**.
  Yesterday's measured discharge is already included.
- **Remaining snow (SWE):** Add **yesterday's end-of-day, area-weighted catchment SWE**
  from the saved snowpack calculation, representing snow remaining at the start of today.

Both options are checked initially. Try either, both, or neither; with neither checked only
the original models run. The chart and score table label the selected configuration
(`Trees: history`, `Trees: SWE`, or `Trees: history + SWE`). Changing checkboxes does not
retrain or relabel existing results. No discharge-change features, saturation model, or
snowpack calibration are added.

Water features are means for lag bins **0, 1–2, 3–6, 7–13, and 14–29 days**. Routing response
plots show the fitted response to a 1 mm rain or melt input, including its autoregressive tail,
through day 89. These are empirical associations, not causal attributions, physical runoff
fractions, or a mass-conserving catchment model. Tree settings are fixed (100 iterations,
depth 3, at most 8 leaves, minimum 20 samples per leaf, L2 regularization 1, seed 0);
there is no random early-stopping split or tuning against held-out years.

Evaluation defaults to the **latest five eligible test years**; **All eligible years** is
also available. If fewer than five qualify, the UI shows the actual count. Changing the
selector alone does not run evaluation; click **Run evaluation** to apply it.
Each fold trains on **all eligible earlier days**, not just the selected five years, and
tests the next complete **August 1–July 31 calendar year**, requiring at least
**600 eligible earlier training days**. Earlier test years enter the training set for later
folds, as they would have been available then. The scores are labeled
**One-day estimates using observed weather**.
Partial first/last calendar years are not tested. Missing discharge is never filled; dates
without today's and yesterday's discharge or complete 30-day rain/melt inputs are excluded
from **every** model's scoring. Calendar gaps are preserved before lagging. Test years can
still contain missing days: the coverage table reports eligible and excluded days per fold.
Enabled extra inputs also determine eligibility: missing historical flow or yesterday's SWE
is never filled. All models in a run use the same eligible training and test days, including
the original trees and persistence, so comparisons are paired. Disabling an extra input
removes its missing-data restriction. Different configurations can therefore have different
coverage; compare day counts when comparing separate runs.

The page starts with **What is this model doing?**, a plain-language introduction to river
flow, decision trees, discharge history, and the difference between stored snow (SWE) and
daily melt. **Meet the models** gives each model a one-line explanation.

**Did the extra inputs help?** summarizes the recorded run: tested inputs, actual test dates
and day count, error changes, yearly consistency, and whether yesterday's flow still wins
at low flow. It names different winners when MAE and RMSE disagree. The summary describes
the whole run, regardless of the selected chart year or score breakdown; it never infers
separate effects of history and SWE from a run that enables both.

The main table shows **Average daily error (MAE)** and **Large-error score (RMSE)** in m³/s,
plus **Average error reduction vs. yesterday (%)** and **vs. original (%)**. These percentages
are `100 × (1 − model MAE / reference MAE)`: +20% means 20% less average error, not a 20%
chance of a correct prediction. Negative percentages mean worse; self-comparisons and
undefined percentages are shown as a dash. Lower MAE and RMSE are better; RMSE emphasizes
large misses but is not the maximum miss. Neither gives a bound on individual errors.

**More about these scores** explains the terms and contains signed bias (estimated minus
observed), NSE, and precipitation-substitution counts. The routing chart is under **Routing
response (technical)** and explicitly describes the routing model, not the boosted trees.
Choose overall, yearly, seasonal, or flow-level scores. Low/medium/high
flow classes use each fold's earlier training-discharge tertiles. Seasonal and flow-level
breakdowns should be reviewed alongside overall scores so spring peaks do not hide low-flow
errors. The chart and routing response selector browse only held-out results; browsing never
re-trains.

Days with missing precipitation assumed zero in any of the 30 lag days are retained but flagged
in the chart and counted in scores. This flag cannot capture longer-lasting effects on modeled
snow storage. Precipitation remains missing in stored observations. Evaluation results, source
fingerprints, library versions, snow settings, and training windows live in **browser memory
only** until page reload. Evaluation does not write to DuckDB, replace the saved final model,
or recalculate snowpack; failed evaluation preserves previous browser results. Data updates
flag previous results stale rather than retraining.

#### Final model: fit on all available years

After evaluating current inputs, select **Rain/melt routing**, **Trees: original**, or
**Trees: selected features** under
**Final model**, then click **Fit on all available years**. This separate fit uses **every
eligible day**, including former test years and partial first/last years; it does not reserve
years or shorten training to the evaluation period. At least 600 eligible days are required.
Changed inputs require a fresh evaluation before fitting through the UI.
Selected-feature trees use the feature settings recorded in the last successful evaluation,
not any checkbox edits made afterward. Selecting them requires an evaluation with at least
one extra input enabled. The saved model records the exact feature list and settings;
the final fit uses every day eligible for that selected model.

The fitted model and provenance are saved together in DuckDB's `discharge_models` table.
A successful fit replaces the previous final model; failures leave it intact. The UI shows
the saved model type, fitting time, eligible training date range, day counts, and whether it
is current or stale. It remains visible after a page reload or app restart. No observed data
or snowpack values are changed, and saving never replaces the held-out scores with training
scores. There are deliberately no independent accuracy scores for this all-data fit.

Artifacts are **trusted local Python pickle objects**, not an upload/export format.
Only restore models generated by this app from a trusted local database. Model format and
library-version compatibility are checked before loading; refit after incompatible upgrades.
Forecast generation, forecast archiving, and multi-day replay are not part of this workflow.

**These are retrospective daily estimates, not live forecasts.** Each tested day receives
yesterday's actual measured flow and today's historical rain/melt. Validation is conditional
on the saved snowpack inputs: upstream temperature preparation can use later observations,
and snow settings are not refitted inside the folds. Tuning snow settings against held-out
discharge invalidates score independence. Full end-to-end operational validation and
weather-driven multi-day forecasting are separate future work.
Because the recent five years have already been inspected, repeated feature comparisons
on them are exploratory, not a new independent test. Use **All eligible years** for a broader
check before choosing a configuration to fit on all data.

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
