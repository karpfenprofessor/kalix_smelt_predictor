"""Catchment geometry for SMHI hydroobs stations (SVAR 2022 sub-catchments via WFS).

SMHI publishes the sub-catchments (delavrinningsområden) as one GeoServer WFS per water
district. A river station is linked to its catchment by main catchment number (``HARO`` =
the station's ``catchmentNumber``) and upstream area (``AREA_UPSTREAM`` ≈ ``catchmentSize``);
a point-in-polygon lookup does not work because gauges sit on polygon borders. The upstream
catchment is the outlet polygon plus every polygon that drains into it (``MAINDOWN`` links).

Request functions only use the injected client. Full-resolution geometry is dissolved in
``analysis.catchment_geometry`` for elevation statistics and mapping, not for the snow model.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from kalix.providers.base import ProviderError
from kalix.providers.smhi.client import SmhiClient

WFS_BASE = "https://opendata-view.smhi.se/SMHI_vatten/Delavrinningsomraden_2022_{district}/wfs"
WFS_TYPE = "SMHI_vatten:Delavrinningsomraden_2022_{district}"
DISTRICTS = ("SE1_INT", "SE2_INT", "SE3", "SE4", "SE5_INT")

AREA_TOLERANCE = 0.05  # station catchmentSize vs. SVAR upstream area, relative
SUM_TOLERANCE = 0.01  # summed polygon areas vs. upstream area, relative
_ATTRIBUTES = "ARO_UUID,MAINDOWN,NAME,AREA,AREA_UPSTREAM,VERSION_SVAR"


@dataclass(frozen=True)
class Outlet:
    district: str
    main_catchment: int
    aro_id: str
    name: str
    area_m2: float
    upstream_area_m2: float
    svar_version: str


def wfs_url(district: str) -> str:
    return WFS_BASE.format(district=district)


def _params(district: str, cql_filter: str, properties: str, **extra: str) -> dict[str, str]:
    params = {
        "service": "WFS",
        "version": "2.0.0",
        "request": "GetFeature",
        "typeNames": WFS_TYPE.format(district=district),
        "outputFormat": "application/json",
        "propertyName": properties,
        "cql_filter": cql_filter,
    }
    params.update(extra)
    return params


def _features(response, url: str) -> list[dict]:
    try:
        features = response.json()["features"]
    except (ValueError, KeyError, TypeError) as error:
        raise ProviderError(f"Unexpected WFS response from {url}") from error
    return features


def find_outlet(client: SmhiClient, main_catchment: int, area_km2: float) -> Outlet | None:
    """The sub-catchment whose upstream area matches the station's catchment size, if any."""
    low = area_km2 * 1e6 * (1 - AREA_TOLERANCE)
    high = area_km2 * 1e6 * (1 + AREA_TOLERANCE)
    best: Outlet | None = None
    best_error = math.inf
    for district in DISTRICTS:
        url = wfs_url(district)
        cql = f"HARO={int(main_catchment)} AND AREA_UPSTREAM BETWEEN {low:.0f} AND {high:.0f}"
        for feature in _features(client.get(url, _params(district, cql, _ATTRIBUTES)), url):
            properties = feature["properties"]
            error = abs(properties["AREA_UPSTREAM"] - area_km2 * 1e6) / (area_km2 * 1e6)
            if error < best_error:
                best_error = error
                best = Outlet(
                    district=district,
                    main_catchment=int(main_catchment),
                    aro_id=properties["ARO_UUID"],
                    name=properties.get("NAME") or "",
                    area_m2=float(properties["AREA"]),
                    upstream_area_m2=float(properties["AREA_UPSTREAM"]),
                    svar_version=properties.get("VERSION_SVAR") or "",
                )
        if best is not None:
            break  # a main catchment number belongs to one district
    return best


def main_catchment_rows(client: SmhiClient, outlet: Outlet) -> list[dict]:
    """Attributes (no geometry) of every sub-catchment of the outlet's main catchment."""
    url = wfs_url(outlet.district)
    params = _params(outlet.district, f"HARO={outlet.main_catchment}", _ATTRIBUTES)
    return [f["properties"] for f in _features(client.get(url, params), url)]


def upstream_ids(rows: Iterable[Mapping], outlet_id: str) -> tuple[list[str], float]:
    """Outlet plus all polygons draining into it, and their summed area in m².

    Walks the ``MAINDOWN`` links downstream→upstream; a polygon is only visited once, so a
    malformed cycle cannot loop.
    """
    areas: dict[str, float] = {}
    children: dict[str, list[str]] = {}
    for row in rows:
        areas[row["ARO_UUID"]] = float(row.get("AREA") or 0.0)
        children.setdefault(row.get("MAINDOWN"), []).append(row["ARO_UUID"])
    if outlet_id not in areas:
        raise ProviderError(f"Outlet {outlet_id} is missing from its main catchment.")
    ids = [outlet_id]
    seen = {outlet_id}
    stack = [outlet_id]
    while stack:
        for child in children.get(stack.pop(), []):
            if child not in seen:
                seen.add(child)
                ids.append(child)
                stack.append(child)
    return ids, sum(areas[i] for i in ids)


def geometry_request(client: SmhiClient, outlet: Outlet, ids: Sequence[str]):
    """POST for the polygons ``ids`` in WGS84 (lon/lat); returns the HTTP response."""
    listed = ",".join(f"'{aro_id}'" for aro_id in ids)
    params = _params(
        outlet.district,
        f"ARO_UUID IN ({listed})",
        "ARO_UUID,geom",
        srsName="EPSG:4326",
    )
    return client.post(wfs_url(outlet.district), params)
