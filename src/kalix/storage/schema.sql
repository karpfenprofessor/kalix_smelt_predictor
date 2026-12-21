-- Schema version 11. Applied by kalix.storage.store.TimeSeriesStore.
-- Statements are idempotent; version 2 adds the station detail columns, version 3 the preparation tables, version 4 the preparation window, version 6 the station catchments, version 7 their elevation distribution.

CREATE TABLE IF NOT EXISTS schema_version (version INTEGER NOT NULL);

-- Version 9: one current forecast per station, with no revision/raw archive.
CREATE TABLE IF NOT EXISTS forecast_snapshots (
    station_id VARCHAR PRIMARY KEY,
    created_at TIMESTAMP NOT NULL,
    reference_at TIMESTAMP NOT NULL,
    fetched_at TIMESTAMP NOT NULL,
    longitude DOUBLE NOT NULL,
    latitude DOUBLE NOT NULL
);
CREATE TABLE IF NOT EXISTS forecast_steps (
    station_id VARCHAR NOT NULL,
    valid_at TIMESTAMP NOT NULL,
    interval_start TIMESTAMP NOT NULL,
    air_temperature DOUBLE,
    precipitation_amount_mean DOUBLE,
    wind_speed DOUBLE,
    wind_speed_of_gust DOUBLE,
    PRIMARY KEY (station_id, valid_at)
);

CREATE TABLE IF NOT EXISTS stations (
    provider VARCHAR NOT NULL,
    station_id VARCHAR NOT NULL,
    name VARCHAR NOT NULL,
    latitude DOUBLE,
    longitude DOUBLE,
    elevation_m DOUBLE,
    raw_metadata JSON,
    updated_at TIMESTAMP NOT NULL,
    PRIMARY KEY (provider, station_id)
);

-- Version 2: station details. Position/height come from the data files
-- (stations table above); the rest from the provider's station description.
ALTER TABLE stations ADD COLUMN IF NOT EXISTS measuring_height_m DOUBLE;
ALTER TABLE stations ADD COLUMN IF NOT EXISTS owner VARCHAR;
ALTER TABLE stations ADD COLUMN IF NOT EXISTS network VARCHAR;
ALTER TABLE stations ADD COLUMN IF NOT EXISTS active BOOLEAN;
ALTER TABLE stations ADD COLUMN IF NOT EXISTS first_observation TIMESTAMP;
ALTER TABLE stations ADD COLUMN IF NOT EXISTS last_observation TIMESTAMP;
ALTER TABLE stations ADD COLUMN IF NOT EXISTS catchment_name VARCHAR;
ALTER TABLE stations ADD COLUMN IF NOT EXISTS catchment_number INTEGER;
ALTER TABLE stations ADD COLUMN IF NOT EXISTS catchment_area_km2 DOUBLE;
ALTER TABLE stations ADD COLUMN IF NOT EXISTS region INTEGER;

CREATE TABLE IF NOT EXISTS station_periods (
    provider VARCHAR NOT NULL,
    station_id VARCHAR NOT NULL,
    valid_from TIMESTAMP,
    valid_to TIMESTAMP,
    elevation_m DOUBLE,
    latitude DOUBLE,
    longitude DOUBLE
);

CREATE TABLE IF NOT EXISTS series (
    series_id VARCHAR PRIMARY KEY,
    provider VARCHAR NOT NULL,
    station_id VARCHAR NOT NULL,
    parameter VARCHAR NOT NULL,
    alias VARCHAR NOT NULL,
    label VARCHAR NOT NULL,
    unit VARCHAR NOT NULL,
    resolution VARCHAR NOT NULL,
    time_convention VARCHAR NOT NULL,
    source_parameter VARCHAR NOT NULL
);

CREATE SEQUENCE IF NOT EXISTS ingest_seq START 1;

CREATE TABLE IF NOT EXISTS ingests (
    ingest_id BIGINT PRIMARY KEY,
    series_id VARCHAR NOT NULL,
    provider VARCHAR NOT NULL,
    url VARCHAR NOT NULL,
    period VARCHAR NOT NULL,
    priority INTEGER NOT NULL,
    fetched_at TIMESTAMP NOT NULL,
    sha256 VARCHAR NOT NULL,
    raw_path VARCHAR,
    status VARCHAR NOT NULL,          -- ok | failed
    inserted INTEGER NOT NULL DEFAULT 0,
    updated INTEGER NOT NULL DEFAULT 0,
    unchanged INTEGER NOT NULL DEFAULT 0,
    error VARCHAR
);

CREATE TABLE IF NOT EXISTS observations (
    series_id VARCHAR NOT NULL,
    label_date DATE NOT NULL,
    value DOUBLE,                     -- NULL: source row without measurement
    quality_raw VARCHAR,              -- provider's original code
    quality_class VARCHAR NOT NULL,
    period_start_utc TIMESTAMP,
    period_end_utc TIMESTAMP,
    priority INTEGER NOT NULL,
    ingest_id BIGINT NOT NULL,
    PRIMARY KEY (series_id, label_date)
);

CREATE TABLE IF NOT EXISTS observation_revisions (
    series_id VARCHAR NOT NULL,
    label_date DATE NOT NULL,
    value DOUBLE,
    quality_raw VARCHAR,
    quality_class VARCHAR NOT NULL,
    period_start_utc TIMESTAMP,
    period_end_utc TIMESTAMP,
    priority INTEGER NOT NULL,
    ingest_id BIGINT NOT NULL,        -- ingest that delivered the superseded row
    replaced_by_ingest_id BIGINT NOT NULL,
    replaced_at TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS sync_state (
    series_id VARCHAR PRIMARY KEY,
    watermark DATE,                   -- latest date with a measurement
    last_full_sync TIMESTAMP,
    last_checked TIMESTAMP,
    last_error VARCHAR
);

-- Version 3: prepared (derived) temperature series. Observations are never changed;
-- these tables hold the filled daily values with their source and fit statistics.
CREATE TABLE IF NOT EXISTS prepared_observations (
    series_id VARCHAR NOT NULL,
    label_date DATE NOT NULL,
    value DOUBLE NOT NULL,
    source VARCHAR NOT NULL,          -- observed | interpolated | regression
    donor_series_id VARCHAR,          -- regression days only: the donor used
    uncertainty DOUBLE,               -- regression days only: residual SD of the donor model
    PRIMARY KEY (series_id, label_date)
);

-- Version 5 replaced the monthly fits by one daily offset model per series.
DROP TABLE IF EXISTS preparation_fits;

CREATE TABLE IF NOT EXISTS preparation_models (
    series_id VARCHAR PRIMARY KEY,
    donor_series_id VARCHAR NOT NULL,
    pairs INTEGER NOT NULL,
    intercept DOUBLE,
    sin1 DOUBLE,
    cos1 DOUBLE,
    sin2 DOUBLE,
    cos2 DOUBLE,
    gamma DOUBLE,
    residual_sd DOUBLE,
    r2 DOUBLE,
    fitted BOOLEAN NOT NULL,
    reason VARCHAR
);

CREATE TABLE IF NOT EXISTS preparation_summary (
    series_id VARCHAR PRIMARY KEY,
    donor_series_id VARCHAR NOT NULL,
    prepared_at TIMESTAMP NOT NULL,
    observed_days INTEGER NOT NULL,
    interpolated_days INTEGER NOT NULL,
    regression_days INTEGER NOT NULL,
    missing_days INTEGER NOT NULL,
    holdout_pairs INTEGER NOT NULL,
    holdout_bias DOUBLE,
    holdout_rmse DOUBLE
);

-- Version 4: the period kept for preparation (single row, id = 1).
CREATE TABLE IF NOT EXISTS preparation_window (
    id INTEGER PRIMARY KEY,
    start_date DATE NOT NULL,
    end_date DATE NOT NULL,
    prepared_at TIMESTAMP NOT NULL
);

-- Version 6: upstream catchment outline of river stations (GeoJSON MultiPolygon in lon/lat).
-- Version 8 writes a full-resolution dissolved boundary; original responses stay archived.
CREATE TABLE IF NOT EXISTS station_catchments (
    provider VARCHAR NOT NULL,
    station_id VARCHAR NOT NULL,
    aro_id VARCHAR NOT NULL,
    name VARCHAR,
    area_km2 DOUBLE,
    upstream_area_km2 DOUBLE NOT NULL,
    polygon_count INTEGER NOT NULL,
    geometry JSON NOT NULL,
    source VARCHAR NOT NULL,
    sha256 VARCHAR NOT NULL,
    fetched_at TIMESTAMP NOT NULL,
    PRIMARY KEY (provider, station_id)
);

-- Version 7: elevation distribution of a stored catchment (display only; computed from the
-- archived DEM window, band edges/fractions as JSON arrays).
CREATE TABLE IF NOT EXISTS station_catchment_elevation (
    provider VARCHAR NOT NULL,
    station_id VARCHAR NOT NULL,
    band_edges_m JSON NOT NULL,
    area_fractions JSON NOT NULL,
    min_m DOUBLE NOT NULL,
    mean_m DOUBLE NOT NULL,
    median_m DOUBLE NOT NULL,
    max_m DOUBLE NOT NULL,
    area_km2 DOUBLE NOT NULL,
    cell_count INTEGER NOT NULL,
    void_cells INTEGER NOT NULL,
    source VARCHAR NOT NULL,
    sha256 VARCHAR NOT NULL,
    catchment_sha256 VARCHAR NOT NULL,
    fetched_at TIMESTAMP NOT NULL,
    PRIMARY KEY (provider, station_id)
);

-- Version 8: legacy rows retain their simplified outline until a successful rebuild.
ALTER TABLE station_catchments
    ADD COLUMN IF NOT EXISTS geometry_method VARCHAR DEFAULT 'simplified-v1';

CREATE TABLE IF NOT EXISTS station_catchment_maps (
    provider VARCHAR NOT NULL,
    station_id VARCHAR NOT NULL,
    bands JSON NOT NULL,
    catchment_sha256 VARCHAR NOT NULL,
    dem_sha256 VARCHAR NOT NULL,
    method VARCHAR NOT NULL,
    created_at TIMESTAMP NOT NULL,
    PRIMARY KEY (provider, station_id)
);
CREATE TABLE IF NOT EXISTS band_temperature_runs (
    provider VARCHAR NOT NULL,
    station_id VARCHAR NOT NULL,
    prepared_at TIMESTAMP NOT NULL,
    metadata VARCHAR NOT NULL,
    PRIMARY KEY (provider, station_id)
);

CREATE TABLE IF NOT EXISTS band_temperatures (
    provider VARCHAR NOT NULL,
    station_id VARCHAR NOT NULL,
    label_date DATE NOT NULL,
    lower_m DOUBLE NOT NULL,
    upper_m DOUBLE NOT NULL,
    area_fraction DOUBLE NOT NULL,
    temperature_c DOUBLE,
    method VARCHAR NOT NULL,
    low_source VARCHAR NOT NULL,
    high_source VARCHAR NOT NULL,
    PRIMARY KEY (provider, station_id, label_date, lower_m)
);

-- Version 11: latest accepted catchment snowpack calculation, replaced atomically.
CREATE TABLE IF NOT EXISTS snowpack_runs (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    calculated_at TIMESTAMP NOT NULL,
    metadata VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS snowpack_daily (
    label_date DATE PRIMARY KEY,
    winter_start_year INTEGER NOT NULL,
    snowfall_mm DOUBLE NOT NULL,
    rain_mm DOUBLE NOT NULL,
    melt_mm DOUBLE NOT NULL,
    swe_mm DOUBLE NOT NULL,
    liquid_water_input_mm DOUBLE NOT NULL
);
CREATE TABLE IF NOT EXISTS snowpack_bands (
    label_date DATE NOT NULL,
    lower_m DOUBLE NOT NULL,
    upper_m DOUBLE NOT NULL,
    area_fraction DOUBLE NOT NULL,
    winter_start_year INTEGER NOT NULL,
    snowfall_mm DOUBLE NOT NULL,
    rain_mm DOUBLE NOT NULL,
    melt_mm DOUBLE NOT NULL,
    swe_mm DOUBLE NOT NULL,
    liquid_water_input_mm DOUBLE NOT NULL,
    PRIMARY KEY (label_date, lower_m)
);

-- Version 12: latest explicitly accepted all-data discharge model and its provenance.
-- Artifact is produced locally by services; metadata can be read without deserializing it.
CREATE TABLE IF NOT EXISTS discharge_models (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    fitted_at TIMESTAMP NOT NULL,
    metadata VARCHAR NOT NULL,
    artifact BLOB NOT NULL
);
