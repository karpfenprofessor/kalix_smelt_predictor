"""Full-resolution catchment boundaries and raster-derived display bands (no I/O)."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from rasterio.features import shapes
from rasterio.transform import Affine
from shapely import make_valid, union_all
from shapely.geometry import MultiPolygon, mapping, shape

GEOMETRY_METHOD = "full-resolution-v1"
LAYER_METHOD = "cell-center-50m-v1"


def _polygon_parts(geometry):
    if geometry.geom_type == "Polygon":
        yield geometry
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from _polygon_parts(part)


def full_catchment_geometry(features: Iterable[dict]) -> dict:
    """Dissolve original polygons, preserving holes and disconnected polygon parts."""
    parts = []
    for feature in features:
        geometry = feature.get("geometry")
        if geometry:
            parts.extend(_polygon_parts(make_valid(shape(geometry))))
    if not parts:
        raise ValueError("The catchment response contains no polygons.")
    merged = union_all(parts)
    return mapping(MultiPolygon(list(_polygon_parts(merged))))


def elevation_band_features(
    elevation: np.ndarray,
    transform: Affine,
    geometry: dict,
    valid: np.ndarray,
    edges: np.ndarray,
    fractions: tuple[float, ...],
) -> dict:
    """Polygonize the chart's cell classes and clip their edges to the exact boundary.

    No smoothing, simplification, filling of voids, or removal of small patches.
    Fractions are cell-area statistics, not areas measured from the clipped vectors.
    """
    count = len(edges) - 1
    labels = np.zeros(elevation.shape, dtype="int32")
    labels[valid] = np.clip(
        np.searchsorted(edges, elevation[valid], side="right") - 1, 0, count - 1
    )
    grouped: dict[int, list] = {}
    for polygon, band in shapes(labels, mask=valid, transform=transform):
        grouped.setdefault(int(band), []).append(shape(polygon))
    boundary = shape(geometry)
    features = []
    for band, polygons in sorted(grouped.items()):
        clipped = union_all(polygons).intersection(boundary)
        parts = list(_polygon_parts(clipped))
        if not parts:
            continue
        features.append(
            {
                "type": "Feature",
                "id": str(band),
                "properties": {
                    "low_m": float(edges[band]),
                    "high_m": float(edges[band + 1]),
                    "area_fraction": fractions[band],
                },
                "geometry": mapping(MultiPolygon(parts)),
            }
        )
    return {"type": "FeatureCollection", "features": features}
