"""Catchment geometry: simplification, upstream walk, outlet matching, sync and map."""

import json
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
from conftest import daily_rows, fixture_bytes, hydro_csv

from kalix.app import data_page
from kalix.app.figures import station_map_figure
from kalix.core.models import SeriesSpec
from kalix.providers.base import ProviderError
from kalix.providers.smhi import SmhiProvider
from kalix.providers.smhi.catchment import (
    simplified_multipolygon,
    simplify_ring,
    upstream_ids,
)
from kalix.providers.smhi.client import SmhiClient
from kalix.storage import RawArchive, TimeSeriesStore
from kalix.sync import SyncService

FLOW = SeriesSpec("smhi", "1456", "discharge_daily_mean", "kaalasjarvi_discharge_m3_s")
OUTLET, UP1, UP2, OTHER = "AAA-outlet", "BBB-up1", "CCC-up2", "DDD-other"

# main catchment 4000: OUTLET <- UP1 <- UP2, plus an unrelated polygon
ROWS = [
    {"ARO_UUID": OUTLET, "MAINDOWN": "sea", "NAME": "Utloppet av Gálásjávri", "AREA": 90e6},
    {"ARO_UUID": UP1, "MAINDOWN": OUTLET, "NAME": "Up 1", "AREA": 700e6},
    {"ARO_UUID": UP2, "MAINDOWN": UP1, "NAME": "Up 2", "AREA": 686.42e6},
    {"ARO_UUID": OTHER, "MAINDOWN": "sea", "NAME": "Other", "AREA": 5e6},
]
UPSTREAM_M2 = 1476.42e6


def square(x: float, y: float, size: float = 0.1, extra: int = 20) -> dict:
    """Closed square ring with many collinear points on the bottom edge."""
    bottom = [[x + size * i / extra, y] for i in range(extra)]
    ring = [*bottom, [x + size, y], [x + size, y + size], [x, y + size], [x, y]]
    return {"type": "Polygon", "coordinates": [ring]}


GEOMETRY = {OUTLET: square(20.0, 67.7), UP1: square(19.9, 67.8), UP2: square(19.8, 67.9)}


class Wfs:
    """Mock of the SMHI WFS plus the station endpoints, counting WFS request kinds."""

    def __init__(self, districts=("SE1_INT",), outlet_area=UPSTREAM_M2):
        self.districts = districts
        self.outlet_area = outlet_area
        self.kinds: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.endswith("1/station/1456.json"):
            return httpx.Response(200, content=fixture_bytes("station_hydroobs_kaalasjarvi.json"))
        if url.endswith("1456/period/corrected-archive/data.csv"):
            return httpx.Response(200, content=hydro_csv("1456", daily_rows("2026-01-01", [1.0])))
        if "/period/" in url or "station/" in url:
            return httpx.Response(404)
        assert "Delavrinningsomraden_2022_" in url
        district = url.split("Delavrinningsomraden_2022_")[1].split("/")[0]
        params = parse_qs(urlparse(url).query)
        if request.method == "POST":
            params = parse_qs(request.content.decode())
        cql = params["cql_filter"][0]
        if district not in self.districts:
            self.kinds.append("empty")
            return self._features([])
        if "AREA_UPSTREAM BETWEEN" in cql:
            self.kinds.append("outlet")
            low, high = (float(v) for v in cql.split("BETWEEN")[1].split(" AND "))
            hit = low <= self.outlet_area <= high
            row = {**ROWS[0], "AREA_UPSTREAM": self.outlet_area, "VERSION_SVAR": "2022_1_2"}
            return self._features([{"properties": row}] if hit else [])
        if cql.startswith("HARO="):
            self.kinds.append("rows")
            return self._features([{"properties": row} for row in ROWS])
        assert request.method == "POST" and "ARO_UUID IN" in cql
        assert params["srsName"] == ["EPSG:4326"]
        self.kinds.append("geometry")
        wanted = [i for i in GEOMETRY if f"'{i}'" in cql]
        return self._features(
            [{"properties": {"ARO_UUID": i}, "geometry": GEOMETRY[i]} for i in wanted]
        )

    @staticmethod
    def _features(features: list[dict]) -> httpx.Response:
        body = json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False)
        return httpx.Response(200, content=body.encode("utf-8"))


@pytest.fixture
def wfs():
    return Wfs()


def make_provider(wfs, clock) -> SmhiProvider:
    client = SmhiClient(httpx.Client(transport=httpx.MockTransport(wfs)), sleep=lambda _: None)
    return SmhiProvider(client=client, clock=clock)


@pytest.fixture
def provider(wfs, clock):
    return make_provider(wfs, clock)


# -- pure functions --------------------------------------------------------------


def test_simplify_ring_drops_collinear_points_and_stays_closed():
    ring = square(20.0, 67.7)["coordinates"][0]
    simplified = simplify_ring(ring, tolerance=0.0005)
    assert len(simplified) < len(ring)
    assert {tuple(p) for p in simplified} == {
        (20.0, 67.7),
        (20.1, 67.7),
        (20.1, 67.8),
        (20.0, 67.8),
    }
    assert simplify_ring(ring, 0.0005) == simplify_ring(simplified + [simplified[0]], 0.0005)


def test_simplify_ring_keeps_features_larger_than_the_tolerance():
    # A 0.01° spike on a straight edge must survive a 0.0005° tolerance
    ring = [
        [0, 60],
        [0.05, 60],
        [0.05, 60.01],
        [0.06, 60],
        [0.1, 60],
        [0.1, 60.1],
        [0, 60.1],
        [0, 60],
    ]
    assert [0.05, 60.01] in simplify_ring(ring, 0.0005)
    assert [0.05, 60.01] not in simplify_ring(ring, 0.05)


def test_simplify_ring_handles_degenerate_input():
    assert simplify_ring([[1, 2], [3, 4]]) == [[1.0, 2.0], [3.0, 4.0]]
    long_ring = [[i * 1e-6, 60.0 + (i % 2) * 1e-7] for i in range(5000)]
    assert len(simplify_ring(long_ring + [long_ring[0]], 0.0005)) < 10  # no recursion limit


def test_simplified_multipolygon_keeps_outer_rings_only():
    hole = [[20.02, 67.72], [20.04, 67.72], [20.04, 67.74], [20.02, 67.72]]
    polygon = {"type": "Polygon", "coordinates": [*square(20.0, 67.7)["coordinates"], hole]}
    multi = {"type": "MultiPolygon", "coordinates": [polygon["coordinates"]]}
    result = simplified_multipolygon(
        [{"geometry": polygon}, {"geometry": multi}, {"geometry": None}]
    )
    assert result["type"] == "MultiPolygon" and len(result["coordinates"]) == 2
    assert all(len(poly) == 1 for poly in result["coordinates"])
    with pytest.raises(ProviderError):
        simplified_multipolygon([{"geometry": None}])


def test_upstream_walk_collects_tree_and_survives_cycles():
    ids, area = upstream_ids(ROWS, OUTLET)
    assert set(ids) == {OUTLET, UP1, UP2}
    assert area == pytest.approx(UPSTREAM_M2)
    cyclic = [
        {"ARO_UUID": "a", "MAINDOWN": "b", "AREA": 1.0},
        {"ARO_UUID": "b", "MAINDOWN": "a", "AREA": 2.0},
    ]
    assert sorted(upstream_ids(cyclic, "a")[0]) == ["a", "b"]
    with pytest.raises(ProviderError):
        upstream_ids(ROWS, "missing")


# -- provider ----------------------------------------------------------------------


def test_fetch_catchment_builds_simplified_geometry(provider, wfs):
    result = provider.fetch_catchment("1456", 4000, 1472.5)
    catchment = result.catchment
    assert catchment.aro_id == OUTLET and catchment.name == "Utloppet av Gálásjávri"
    assert catchment.polygon_count == 3
    assert catchment.upstream_area_km2 == pytest.approx(1476.42)
    assert catchment.area_km2 == pytest.approx(90.0)
    assert catchment.source == "SMHI SVAR 2022_1_2, SE1_INT"
    assert len(catchment.geometry["coordinates"]) == 3
    assert all(len(poly[0]) == 5 for poly in catchment.geometry["coordinates"])  # simplified
    assert json.loads(result.raw)["features"] and result.notes == []
    assert wfs.kinds == ["outlet", "rows", "geometry"]


def test_fetch_catchment_other_district_and_no_match(wfs, clock):
    elsewhere = Wfs(districts=("SE3",))
    result = make_provider(elsewhere, clock).fetch_catchment("1456", 4000, 1472.5)
    assert result is not None and result.catchment.source.endswith("SE3")
    assert elsewhere.kinds[:3] == ["empty", "empty", "outlet"]  # SE1, SE2 miss, SE3 hits

    too_small = make_provider(Wfs(outlet_area=900e6), clock)
    assert too_small.fetch_catchment("1456", 4000, 1472.5) is None  # 5 % tolerance exceeded


def test_fetch_catchment_notes_inconsistent_areas(clock):
    wfs = Wfs(outlet_area=1500e6)  # within 5 % of the station but not equal to the polygon sum
    result = make_provider(wfs, clock).fetch_catchment("1456", 4000, 1500)
    assert result.notes and "sum to 1476.4" in result.notes[0]


# -- sync and storage ------------------------------------------------------------


@pytest.fixture
def service(tmp_path, wfs, clock):
    store = TimeSeriesStore(tmp_path / "db.duckdb")
    service = SyncService(
        store,
        {"smhi": make_provider(wfs, clock)},
        RawArchive(tmp_path / "raw"),
        clock=clock,
    )
    yield service
    store.close()


def test_sync_stores_catchment_once_and_archives_the_response(service, wfs, tmp_path):
    service.sync([FLOW])
    assert wfs.kinds == [] and service.store.catchments() == {}
    report = service.sync([FLOW], force_full=True)[0]
    assert report.ok and any("reloaded" in note for note in report.notes)
    stored = service.store.catchments()[("smhi", "1456")]
    assert stored["polygon_count"] == 3 and stored["geometry"]["type"] == "MultiPolygon"
    assert stored["upstream_area_km2"] == pytest.approx(1476.42)
    archived = list((tmp_path / "raw" / "smhi").glob(f"{stored['sha256']}.json"))
    assert len(archived) == 1

    first_requests = len(wfs.kinds)
    service.sync([FLOW])
    assert len(wfs.kinds) == first_requests  # no further catchment requests
    service.sync([FLOW], force_full=True)
    assert len(wfs.kinds) == 2 * first_requests  # archive reload refreshes the outline


def test_normal_sync_preserves_catchment_even_when_station_size_no_longer_matches(service, wfs):
    service.sync([FLOW], force_full=True)
    service.store._con.execute("UPDATE station_catchments SET upstream_area_km2 = 900")
    before = len(wfs.kinds)
    service.sync([FLOW])
    assert len(wfs.kinds) == before
    assert service.store.catchments()[("smhi", "1456")]["upstream_area_km2"] == 900


def test_sync_without_match_or_with_errors_only_adds_notes(tmp_path, clock):
    for wfs, expected in (
        (Wfs(outlet_area=900e6), "No matching"),
        (Wfs(districts=()), "No matching"),
    ):
        store = TimeSeriesStore(tmp_path / f"{expected}{id(wfs)}.duckdb")
        service = SyncService(
            store, {"smhi": make_provider(wfs, clock)}, RawArchive(tmp_path / "raw"), clock=clock
        )
        report = service.sync([FLOW], force_full=True)[0]
        assert report.ok and any(expected in note for note in report.notes)
        assert store.catchments() == {}
        store.close()

    def broken(request: httpx.Request) -> httpx.Response:
        if "Delavrinningsomraden" in str(request.url):
            return httpx.Response(500)
        return Wfs()(request)

    client = SmhiClient(httpx.Client(transport=httpx.MockTransport(broken)), sleep=lambda _: None)
    store = TimeSeriesStore(tmp_path / "broken.duckdb")
    service = SyncService(
        store, {"smhi": SmhiProvider(client=client, clock=clock)}, RawArchive(tmp_path / "raw")
    )
    report = service.sync([FLOW], force_full=True)[0]
    assert report.ok and any("Catchment geometry not updated" in note for note in report.notes)
    store.close()


def test_weather_stations_get_no_catchment_request(tmp_path, wfs, clock):
    weather = SeriesSpec("smhi", "178970", "air_temperature_daily_mean", "t")
    store = TimeSeriesStore(tmp_path / "w.duckdb")
    service = SyncService(
        store, {"smhi": make_provider(wfs, clock)}, RawArchive(tmp_path / "raw"), clock=clock
    )
    service.sync([weather], force_full=True)
    assert wfs.kinds == [] and store.catchments() == {}
    store.close()


# -- map -----------------------------------------------------------------------


def _record(name, station_id, lat, lon, category):
    return {
        "station_id": station_id,
        "name": name,
        "latitude": lat,
        "longitude": lon,
        "category": category,
        "parameters": "x",
    }


def test_map_draws_catchment_below_markers_and_fits_the_view():
    catchment = {
        "station_id": "1456",
        "name": "Utloppet av Gálásjávri",
        "upstream_area_km2": 1476.4,
        "polygon_count": 3,
        "source": "SMHI SVAR 2022_1_2, SE1_INT",
        "geometry": {
            "type": "MultiPolygon",
            "coordinates": [[[[18.0, 67.0], [20.0, 67.0], [20.0, 68.0], [18.0, 67.0]]]],
        },
    }
    records = [_record("Kaalasjärvi", "1456", 67.7, 20.0, "river")]
    figure = station_map_figure(records, [catchment])
    assert [trace.type for trace in figure.data] == ["choroplethmap", "scattermap"]
    assert "1,476 km²" in figure.data[0].name
    assert figure.layout.map.center.lon == pytest.approx(19.0)
    assert 3 <= figure.layout.map.zoom <= 9

    plain = station_map_figure(records)
    assert [trace.type for trace in plain.data] == ["scattermap"]


def test_refresh_stations_uses_stored_catchments(wfs, clock, project):
    from kalix.context import open_context

    context = open_context(project, providers={"smhi": make_provider(wfs, clock)})
    try:
        _, figure = data_page.refresh_stations(context)
        assert "choroplethmap" not in [trace.type for trace in figure.data]
        context.sync.sync(context.catalog.series, force_full=True)
        _, figure = data_page.refresh_stations(context)
        assert figure.data[0].type == "choroplethmap"
    finally:
        context.close()


def test_station_map_uses_opentopomap():
    records = [_record("Kaalasjärvi", "1456", 67.7, 20.0, "river")]
    figure = station_map_figure(records)
    assert figure.layout.map.style == "white-bg"
    assert "opentopomap.org" in figure.layout.map.layers[0].source[0]
