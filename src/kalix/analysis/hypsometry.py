"""Elevation distribution (hypsometry) of a catchment polygon on a lon/lat DEM grid.

Pure computation: cells whose centre lies in the polygon are weighted by their true area
(``cos(latitude)``); void (NaN) cells are excluded and counted, never filled.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from rasterio.features import geometry_mask
from rasterio.transform import Affine

from kalix.analysis.catchment_geometry import elevation_band_features

KM_PER_DEGREE = 111.195


@dataclass(frozen=True)
class Hypsometry:
    band_edges_m: tuple[float, ...]
    area_fractions: tuple[float, ...]
    min_m: float
    mean_m: float
    median_m: float
    max_m: float
    area_km2: float  # area of the valid cells inside the polygon
    cell_count: int
    void_cells: int


def geometry_bounds(geometry: dict, padding: float = 0.01) -> tuple[float, float, float, float]:
    """(west, south, east, north) of a Polygon/MultiPolygon, padded by ``padding`` degrees."""
    polygons = (
        [geometry["coordinates"]] if geometry["type"] == "Polygon" else geometry["coordinates"]
    )
    points = [(x, y) for polygon in polygons for ring in polygon for x, y, *_ in ring]
    xs, ys = zip(*points, strict=True)
    return min(xs) - padding, min(ys) - padding, max(xs) + padding, max(ys) + padding


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    index = int(np.searchsorted(cumulative, q * cumulative[-1]))
    return float(values[order][min(index, len(values) - 1)])


def compute_hypsometry(
    elevation: np.ndarray, transform: Affine, geometry: dict, band_m: float = 50.0
) -> Hypsometry:
    """Area-weighted statistics and ``band_m`` wide elevation bands inside ``geometry``."""
    inside = ~geometry_mask([geometry], out_shape=elevation.shape, transform=transform)
    return _hypsometry(elevation, transform, inside, band_m)


def compute_elevation_layers(
    elevation: np.ndarray, transform: Affine, geometry: dict
) -> tuple[Hypsometry, dict]:
    """Build statistics and map bands from one shared full-resolution catchment mask."""
    inside = ~geometry_mask([geometry], out_shape=elevation.shape, transform=transform)
    stats = _hypsometry(elevation, transform, inside, 50.0)
    bands = elevation_band_features(
        elevation,
        transform,
        geometry,
        inside & np.isfinite(elevation),
        np.asarray(stats.band_edges_m),
        stats.area_fractions,
    )
    return stats, bands


def _hypsometry(
    elevation: np.ndarray, transform: Affine, inside: np.ndarray, band_m: float
) -> Hypsometry:
    valid = inside & np.isfinite(elevation)
    void_cells = int((inside & ~np.isfinite(elevation)).sum())
    if not valid.any():
        raise ValueError("No valid DEM cells inside the catchment.")
    rows = np.nonzero(valid)[0]
    latitudes = transform.f + (rows + 0.5) * transform.e
    cell_km2 = abs(transform.a * transform.e) * KM_PER_DEGREE**2 * np.cos(np.radians(latitudes))
    heights = elevation[valid].astype("float64")
    low = math.floor(heights.min() / band_m) * band_m
    high = max(math.ceil(heights.max() / band_m) * band_m, low + band_m)
    edges = np.arange(low, high + band_m / 2, band_m)
    area_per_band, _ = np.histogram(heights, bins=edges, weights=cell_km2)
    total = float(cell_km2.sum())
    return Hypsometry(
        band_edges_m=tuple(float(e) for e in edges),
        area_fractions=tuple(float(a / total) for a in area_per_band),
        min_m=float(heights.min()),
        mean_m=float(np.average(heights, weights=cell_km2)),
        median_m=_weighted_quantile(heights, cell_km2, 0.5),
        max_m=float(heights.max()),
        area_km2=total,
        cell_count=int(valid.sum()),
        void_cells=void_cells,
    )


def fraction_above(
    band_edges: Sequence[float], area_fractions: Sequence[float], height_m: float
) -> float:
    """Share of the catchment above ``height_m`` (linear within a band)."""
    share = 0.0
    for low, high, fraction in zip(band_edges[:-1], band_edges[1:], area_fractions, strict=True):
        if height_m <= low:
            share += fraction
        elif height_m < high:
            share += fraction * (high - height_m) / (high - low)
    return share
