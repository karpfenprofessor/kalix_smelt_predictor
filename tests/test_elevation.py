"""Catchment elevation: DEM tiles, hypsometry statistics, sync step, store and panel."""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from test_smhi_catchment import FLOW, GEOMETRY, OUTLET, UP1, UP2, Wfs, make_provider

from kalix.analysis.hypsometry import compute_hypsometry, fraction_above, geometry_bounds
from kalix.app import data_page
from kalix.app.figures import catchment_elevation_figure
from kalix.providers.base import ProviderError
from kalix.providers.copernicus.dem import (
    NODATA,
    decode_window,
    fetch_dem_window,
    tile_name,
    tile_url,
    tiles_for_bounds,
)
from kalix.storage import RawArchive, TimeSeriesStore
from kalix.sync import SyncService

SQUARE = {
    "type": "Polygon",
    "coordinates": [[[20.0, 67.0], [21.0, 67.0], [21.0, 68.0], [20.0, 68.0], [20.0, 67.0]]],
}


def ramp(height: int = 100, width: int = 100, west=20.0, north=68.0, size=0.01):
    """Elevation 100 m at the western edge rising 1 m per column; transform in lon/lat."""
    data = np.tile(100 + np.arange(width, dtype="float32"), (height, 1))
    return data, from_origin(west, north, size, size)


def write_tile(path, data, transform):
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=data.shape[0],
        width=data.shape[1],
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=NODATA,
    ) as target:
        target.write(data, 1)


@pytest.fixture
def tiles(tmp_path):
    """Opener serving synthetic GLO-30 tiles N67/N68 E019/E020 from local files."""
    files = {}
    for south in (67, 68):
        for west in (19, 20):
            data, transform = ramp(west=float(west), north=south + 1.0)
            path = tmp_path / f"{tile_name(south, west)}.tif"
            write_tile(path, data, transform)
            files[tile_url(south, west)] = path
    opened = []

    def opener(url):
        opened.append(url)
        if url not in files:
            raise rasterio.errors.RasterioIOError(f"{url} not found")
        return rasterio.open(files[url])

    opener.opened = opened
    return opener


# -- pure functions ----------------------------------------------------------------


def test_tile_naming_and_selection():
    assert tile_name(67, 20) == "Copernicus_DSM_COG_10_N67_00_E020_00_DEM"
    assert tile_url(-3, -5).endswith(
        "S03_00_W005_00_DEM/Copernicus_DSM_COG_10_S03_00_W005_00_DEM.tif"
    )
    assert tiles_for_bounds((19.5, 67.2, 20.5, 67.8)) == [(67, 19), (67, 20)]
    assert tiles_for_bounds((20.0, 67.0, 21.0, 68.0)) == [(67, 20)]
    with pytest.raises(ValueError):
        tiles_for_bounds((21.0, 67.0, 20.0, 68.0))


def test_geometry_bounds_pads_the_bounding_box():
    assert geometry_bounds(SQUARE, padding=0.5) == (19.5, 66.5, 21.5, 68.5)
    multi = {"type": "MultiPolygon", "coordinates": [SQUARE["coordinates"]]}
    assert geometry_bounds(multi, padding=0) == (20.0, 67.0, 21.0, 68.0)


def test_hypsometry_statistics_and_bands():
    data, transform = ramp(west=20.0, north=68.0)  # only covers lon 20-21, lat 67-68
    result = compute_hypsometry(data, transform, SQUARE, band_m=50)
    assert result.min_m == 100 and result.max_m == 199
    assert result.band_edges_m == (100.0, 150.0, 200.0)
    assert sum(result.area_fractions) == pytest.approx(1.0)
    assert result.area_fractions[0] == pytest.approx(0.5, abs=1e-9)
    assert result.mean_m == pytest.approx(149.5, abs=0.01)
    assert result.median_m == pytest.approx(149, abs=1)
    assert result.void_cells == 0 and result.cell_count == 100 * 100
    # 1° x 1° at 67.5°N: 111.195² · cos(67.5°) km²
    assert result.area_km2 == pytest.approx(111.195**2 * np.cos(np.radians(67.5)), rel=0.01)


def test_hypsometry_weights_rows_by_latitude_and_skips_voids():
    data = np.zeros((100, 100), dtype="float32")
    data[:50] = 1000.0  # northern half is high ground
    data[50:] = 0.0
    transform = from_origin(20.0, 80.0, 0.01, 0.01)
    polygon = {
        "type": "Polygon",
        "coordinates": [[[20.0, 79.0], [21.0, 79.0], [21.0, 80.0], [20.0, 80.0], [20.0, 79.0]]],
    }
    result = compute_hypsometry(data, transform, polygon, band_m=500)
    # the northern rows are shorter on the ground (cos latitude), so they weigh slightly less
    assert result.area_fractions[0] > result.area_fractions[-1] > 0.4
    data[:10, :] = np.nan
    voids = compute_hypsometry(data, transform, polygon, band_m=500)
    assert voids.void_cells == 1000 and voids.cell_count == 9000
    assert np.isfinite(voids.mean_m)  # never filled


def test_hypsometry_without_valid_cells_raises():
    data, transform = ramp()
    with pytest.raises(ValueError, match="No valid DEM cells"):
        compute_hypsometry(np.full_like(data, np.nan), transform, SQUARE)


def test_fraction_above_interpolates_within_a_band():
    edges, fractions = [0.0, 100.0, 200.0], [0.25, 0.75]
    assert fraction_above(edges, fractions, -10) == pytest.approx(1.0)
    assert fraction_above(edges, fractions, 100) == pytest.approx(0.75)
    assert fraction_above(edges, fractions, 150) == pytest.approx(0.375)
    assert fraction_above(edges, fractions, 250) == 0.0


# -- DEM window --------------------------------------------------------------------


@pytest.mark.integration
def test_fetch_dem_window_mosaics_tiles_and_round_trips_the_archive(tiles):
    window = fetch_dem_window((19.5, 67.5, 20.5, 67.9), opener=tiles)
    assert sorted(tiles.opened) == sorted([tile_url(67, 19), tile_url(67, 20)])
    assert window.elevation.shape == (40, 100)
    assert np.nanmin(window.elevation) == 100 and np.nanmax(window.elevation) == 199
    data, transform = decode_window(window.raw)
    np.testing.assert_array_equal(data, window.elevation)
    assert transform.almost_equals(window.transform)


@pytest.mark.integration
def test_fetch_dem_window_maps_failures_to_provider_errors(tiles):
    with pytest.raises(ProviderError, match="not readable"):
        fetch_dem_window((22.5, 67.5, 22.9, 67.9), opener=tiles)  # no such tile
    with pytest.raises(ProviderError, match="limit"):
        fetch_dem_window((0.5, 60.5, 20.5, 67.9), opener=tiles)


# -- sync, store, panel -------------------------------------------------------------


@pytest.fixture
def elevation_service(tmp_path, clock, tiles):
    calls = []

    def dem_fetch(bounds):
        calls.append(bounds)
        return fetch_dem_window(bounds, opener=tiles)

    store = TimeSeriesStore(tmp_path / "e.duckdb")
    service = SyncService(
        store,
        {"smhi": make_provider(Wfs(), clock)},
        RawArchive(tmp_path / "raw"),
        dem_fetch=dem_fetch,
        clock=clock,
    )
    service.calls = calls
    yield service
    store.close()


@pytest.mark.integration
def test_sync_stores_elevation_once_per_outline(elevation_service, tmp_path):
    service = elevation_service
    service.sync([FLOW])
    assert service.calls == []
    assert service.store.catchments() == {}
    assert service.store.catchment_elevations() == {}
    report = service.sync([FLOW], force_full=True)[0]
    assert report.ok and report.notes == ["Catchment boundary and elevation reloaded."]
    stored = service.store.catchment_elevations()[("smhi", "1456")]
    catchment = service.store.catchments()[("smhi", "1456")]
    assert stored["catchment_sha256"] == catchment["sha256"]
    assert sum(stored["area_fractions"]) == pytest.approx(1.0)
    assert len(stored["band_edges_m"]) == len(stored["area_fractions"]) + 1
    assert 100 <= stored["min_m"] <= stored["mean_m"] <= stored["max_m"] <= 199
    assert (tmp_path / "raw" / "copernicus" / f"{stored['sha256']}.tif").exists()

    assert len(service.calls) == 1
    service.sync([FLOW])
    assert len(service.calls) == 1  # same outline: no DEM request
    service.sync([FLOW], force_full=True)
    assert len(service.calls) == 2  # archive reload recomputes


@pytest.mark.integration
def test_dem_failure_only_adds_a_note(tmp_path, clock):
    def failing(_bounds):
        raise ProviderError("DEM unreachable")

    store = TimeSeriesStore(tmp_path / "f.duckdb")
    service = SyncService(
        store,
        {"smhi": make_provider(Wfs(), clock)},
        RawArchive(tmp_path / "raw"),
        dem_fetch=failing,
        clock=clock,
    )
    report = service.sync([FLOW], force_full=True)[0]
    assert report.ok and any("Catchment elevation not updated" in n for n in report.notes)
    assert store.catchment_elevations() == {}
    assert store.catchments() == {}
    store.close()


@pytest.mark.integration
def test_failed_reload_preserves_previous_boundary_and_elevation(elevation_service, monkeypatch):
    service = elevation_service
    stages = []

    def progress(step, _detail):
        stages.append(step)

    assert service.reload_catchment(FLOW, progress).error is None
    assert stages == ["boundary", "elevation", "build", "save"]
    assert service.store.read_long([FLOW.series_id]).empty
    before_boundary = service.store.catchments()
    before_elevation = service.store.catchment_elevations()
    before_maps = service.store.catchment_maps()

    def failing(*_):
        raise ProviderError("DEM unreachable")

    monkeypatch.setattr(service, "dem_fetch", failing)
    stages.clear()
    report = service.reload_catchment(FLOW, progress)
    assert "DEM unreachable" in report.error
    assert stages == ["boundary", "elevation"]
    assert service.store.catchments() == before_boundary
    assert service.store.catchment_elevations() == before_elevation
    assert service.store.catchment_maps() == before_maps

    monkeypatch.setattr(service.provider_for(FLOW), "fetch_catchment", failing)
    stages.clear()
    assert service.rebuild_catchments(progress)[0].error is None
    assert stages == ["archives", "build", "save"]


@pytest.mark.integration
def test_catchment_pair_save_rolls_back_on_failure(elevation_service, monkeypatch):
    from dataclasses import replace

    service = elevation_service
    service.sync([FLOW], force_full=True)
    before = service.store.catchments()
    before_elevation = service.store.catchment_elevations()
    fresh = service.provider_for(FLOW).fetch_catchment("1456", 4000, 1472.5).catchment

    def failing(_elevation):
        raise ValueError("save failed")

    monkeypatch.setattr(service.store, "save_catchment_elevation", failing)
    with pytest.raises(ValueError, match="save failed"):
        service.store.save_catchment_data(replace(fresh, name="Changed"), object())
    assert service.store.catchments() == before
    assert service.store.catchment_elevations() == before_elevation


@pytest.mark.integration
def test_without_dem_source_no_elevation_is_computed(tmp_path, clock):
    store = TimeSeriesStore(tmp_path / "n.duckdb")
    service = SyncService(
        store, {"smhi": make_provider(Wfs(), clock)}, RawArchive(tmp_path / "raw"), clock=clock
    )
    assert service.sync([FLOW], force_full=True)[0].ok
    assert store.catchment_elevations() == {}
    store.close()


@pytest.mark.integration
def test_figure_and_summary_rows(elevation_service):
    service = elevation_service
    service.sync([FLOW], force_full=True)
    elevation = service.store.catchment_elevations()[("smhi", "1456")]
    stations = [
        {"name": "Tarfala", "elevation_m": 150.0},
        {"name": "Elsewhere", "elevation_m": None},
    ]
    figure = catchment_elevation_figure(elevation, stations)
    assert [trace.name for trace in figure.data] == ["Area per band", "Area above"]
    assert len(figure.layout.shapes) == 1  # only stations with an elevation
    assert catchment_elevation_figure(None).layout.annotations[0].text.startswith("No elevation")

    keys = dict(
        data_page.elevation_summary_rows(
            elevation, [{"name": "Tarfala", "elevation_m": 150.0, "category": "weather"}]
        )
    )
    assert keys["Lowest point"].endswith("m a.s.l.")
    assert "Above Tarfala (150 m)" in keys and keys["Above Tarfala (150 m)"].endswith(
        "% of the area"
    )
    assert OUTLET and UP1 and UP2 and GEOMETRY  # shared fixtures are importable


@pytest.mark.integration
def test_refresh_elevation_panel_states(elevation_service, project):
    from kalix.context import open_context

    context = open_context(
        project, providers={"smhi": make_provider(Wfs(), elevation_service.clock)}
    )
    try:
        figure, summary = data_page.refresh_elevation(context)
        assert "No elevation data" in figure.layout.annotations[0].text
        assert "Reload catchment sources" in summary.children
    finally:
        context.close()
