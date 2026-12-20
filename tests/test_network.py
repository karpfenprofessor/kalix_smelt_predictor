"""Live checks against SMHI Open Data. Run explicitly with: pytest -m network"""

import pytest
from shapely.geometry import shape

from kalix.core.models import SeriesSpec, validate_observations
from kalix.providers import FetchMode
from kalix.providers.smhi import SmhiProvider

pytestmark = pytest.mark.network

SERIES = [
    SeriesSpec("smhi", "178970", "air_temperature_daily_mean", "t"),
    SeriesSpec("smhi", "179960", "precipitation_daily_sum", "p"),
    SeriesSpec("smhi", "1456", "discharge_daily_mean", "q"),
]


@pytest.mark.parametrize("spec", SERIES, ids=lambda spec: spec.parameter)
def test_live_incremental_payload_parses(spec):
    provider = SmhiProvider()
    payloads = provider.fetch(spec, FetchMode.INCREMENTAL)
    assert payloads
    observations = validate_observations(provider.parse(payloads[-1], spec).observations)
    assert len(observations) > 0


def test_live_kaalasjarvi_catchment_geometry():
    result = SmhiProvider().fetch_catchment("1456", 4000, 1472.5)
    assert result is not None and result.notes == []
    catchment = result.catchment
    assert catchment.upstream_area_km2 == pytest.approx(1472.5, rel=0.05)
    assert 60 <= catchment.polygon_count <= 75
    geometry = shape(catchment.geometry)
    assert geometry.geom_type == "MultiPolygon"
    assert not geometry.is_empty
    assert geometry.is_valid
    assert catchment.geometry_method == "full-resolution-v1"
    longitudes = [x for poly in catchment.geometry["coordinates"] for x, _ in poly[0]]
    assert 17 < min(longitudes) and max(longitudes) < 21


def test_live_glo30_tile_covers_the_kalix_area():
    import numpy as np

    from kalix.providers.copernicus import fetch_dem_window

    window = fetch_dem_window((19.0, 67.5, 19.2, 67.6))
    assert window.elevation.shape[0] > 100
    assert 300 < np.nanmin(window.elevation) < np.nanmax(window.elevation) < 2200
