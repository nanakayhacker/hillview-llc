"""
Module 6 -- GIS mapping support.

Two deliberately separate code paths, not one:

1. **Pure-Python UTM -> WGS84** (`utm_to_wgs84`), used by the live pit-
   location map (`webapp/app.py`'s `/map` route). It depends on nothing
   beyond the standard library, so it runs on Android too -- Chaquopy
   has no prebuilt wheels for the GDAL/GEOS/PROJ-based stack below (no
   network path in this project's own build sandbox to confirm that
   against Chaquopy's actual package list, so this is a documented
   engineering judgment, not a verified fact -- see docs/GIS_MAPPING.md),
   and the live map needs nothing more precise than this: the standard
   Redfearn/Snyder inverse transverse Mercator series, verified here
   against `pyproj`'s own PROJ-backed transform to within ~1e-9 degrees
   for real Puruni and Asunafu coordinates (sub-millimetre on the
   ground) -- see tests/test_gis.py.
2. **geopandas/rasterio/shapely/fiona/pyproj** (`inspect_vector_file`,
   `inspect_raster_file`, `reproject_vector`), used by the static map-
   generation module (`core/mapping.py`), which is Desktop-only for the
   same Chaquopy reason.

Both projects on file need DIFFERENT UTM zones for this -- Puruni
(Guyana, ~59.4 W) is EPSG:32621 (zone 21N); Asunafu (Ghana, ~0.7 W) is
EPSG:32630 (zone 30N) -- confirmed by reprojecting each project's own
real coordinates with pyproj and recognising the resulting longitude as
each country's real location, not assumed from the coordinate
magnitudes alone. `KNOWN_PROJECT_EPSG` below offers these two as
pre-fillable suggestions in the UI; `projects.epsg_code` is still never
set without the geologist's own confirmation (schema.sql's own
comment), and every function here raises rather than guessing one.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

WGS84_SEMI_MAJOR_M = 6378137.0
WGS84_FLATTENING = 1 / 298.257223563
UTM_SCALE_FACTOR = 0.9996

# Suggestions only -- confirmed against each project's own real coordinates
# (see this module's docstring), never applied without the geologist
# setting projects.epsg_code explicitly.
KNOWN_PROJECT_EPSG: dict[str, int] = {
    "Puruni 3 Blocks": 32621,  # WGS 84 / UTM zone 21N (Guyana)
    "ASUNAFU": 32630,  # WGS 84 / UTM zone 30N (Ghana)
}


class GisError(Exception):
    """Raised for anything this module refuses to guess past -- a
    missing/unreadable CRS, an unreadable file, an unsupported geometry
    type. Never silently defaulted."""


def utm_to_wgs84(easting: float, northing: float, utm_zone: int, northern_hemisphere: bool) -> tuple[float, float]:
    """WGS84 UTM (easting, northing) -> (longitude, latitude) in degrees.
    Pure Python, no PROJ/GDAL dependency -- see module docstring. The
    standard inverse transverse Mercator series (Snyder 1987 / the
    widely published "UTM to lat/lon" formulas), not a shortcut
    approximation: verified against pyproj's own PROJ-backed transform
    for real project coordinates to ~1e-9 degrees (tests/test_gis.py)."""
    e2 = WGS84_FLATTENING * (2 - WGS84_FLATTENING)
    e_prime2 = e2 / (1 - e2)
    e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))

    x = easting - 500_000.0
    y = northing if northern_hemisphere else northing - 10_000_000.0

    m = y / UTM_SCALE_FACTOR
    mu = m / (WGS84_SEMI_MAJOR_M * (1 - e2 / 4 - 3 * e2**2 / 64 - 5 * e2**3 / 256))

    phi1 = (
        mu
        + (3 * e1 / 2 - 27 * e1**3 / 32) * math.sin(2 * mu)
        + (21 * e1**2 / 16 - 55 * e1**4 / 32) * math.sin(4 * mu)
        + (151 * e1**3 / 96) * math.sin(6 * mu)
        + (1097 * e1**4 / 512) * math.sin(8 * mu)
    )

    sin_phi1 = math.sin(phi1)
    cos_phi1 = math.cos(phi1)
    tan_phi1 = math.tan(phi1)

    c1 = e_prime2 * cos_phi1**2
    t1 = tan_phi1**2
    n1 = WGS84_SEMI_MAJOR_M / math.sqrt(1 - e2 * sin_phi1**2)
    r1 = WGS84_SEMI_MAJOR_M * (1 - e2) / (1 - e2 * sin_phi1**2) ** 1.5
    d = x / (n1 * UTM_SCALE_FACTOR)

    phi = phi1 - (n1 * tan_phi1 / r1) * (
        d**2 / 2
        - (5 + 3 * t1 + 10 * c1 - 4 * c1**2 - 9 * e_prime2) * d**4 / 24
        + (61 + 90 * t1 + 298 * c1 + 45 * t1**2 - 252 * e_prime2 - 3 * c1**2) * d**6 / 720
    )
    lam = (
        d
        - (1 + 2 * t1 + c1) * d**3 / 6
        + (5 - 2 * c1 + 28 * t1 - 3 * c1**2 + 8 * e_prime2 + 24 * t1**2) * d**5 / 120
    ) / cos_phi1

    central_meridian = math.radians((utm_zone - 1) * 6 - 180 + 3)
    return math.degrees(central_meridian + lam), math.degrees(phi)


def epsg_to_utm_zone(epsg_code: int) -> tuple[int, bool]:
    """Only the narrow slice this app needs: a WGS84 UTM EPSG code
    (326xx northern, 327xx southern) -> (zone, is_northern). Raises for
    anything else rather than guessing -- a project surveyed in a
    non-UTM or non-WGS84 CRS needs pyproj (Desktop-only), not this
    pure-Python path."""
    if 32601 <= epsg_code <= 32660:
        return epsg_code - 32600, True
    if 32701 <= epsg_code <= 32760:
        return epsg_code - 32700, False
    raise GisError(
        f"EPSG:{epsg_code} is not a WGS84 UTM code this pure-Python path supports "
        "(expected 326xx northern or 327xx southern hemisphere)"
    )


@dataclass(frozen=True)
class VectorLayerInfo:
    epsg_code: int
    geometry_type: str
    feature_count: int
    bounds: tuple[float, float, float, float]  # minx, miny, maxx, maxy, in the file's own CRS


@dataclass(frozen=True)
class RasterLayerInfo:
    epsg_code: int
    band_count: int
    width: int
    height: int
    bounds: tuple[float, float, float, float]


def inspect_vector_file(path: str | Path) -> VectorLayerInfo:
    """Reads a vector file's own CRS/geometry metadata -- never assumes
    one. Desktop-only (geopandas/fiona/pyproj; see module docstring)."""
    import geopandas as gpd

    gdf = gpd.read_file(path)
    if gdf.crs is None:
        raise GisError(f"{path}: no coordinate reference system found (missing/invalid .prj)")
    epsg = gdf.crs.to_epsg()
    if epsg is None:
        raise GisError(f"{path}: CRS {gdf.crs.to_wkt()[:80]}... has no EPSG code; reproject it to a known CRS first")
    if gdf.empty:
        raise GisError(f"{path}: contains no features")
    geometry_types = set(gdf.geometry.geom_type.unique())
    if len(geometry_types) > 1:
        raise GisError(f"{path}: mixed geometry types {geometry_types} -- not supported, split into separate files")
    return VectorLayerInfo(
        epsg_code=epsg,
        geometry_type=next(iter(geometry_types)),
        feature_count=len(gdf),
        bounds=tuple(gdf.total_bounds),
    )


def inspect_raster_file(path: str | Path) -> RasterLayerInfo:
    """Reads a raster file's own CRS/extent metadata. Desktop-only."""
    import rasterio

    with rasterio.open(path) as src:
        if src.crs is None:
            raise GisError(f"{path}: no coordinate reference system found")
        epsg = src.crs.to_epsg()
        if epsg is None:
            raise GisError(f"{path}: CRS has no EPSG code; reproject it to a known CRS first")
        return RasterLayerInfo(
            epsg_code=epsg, band_count=src.count, width=src.width, height=src.height, bounds=tuple(src.bounds)
        )


def reproject_vector(gdf, target_epsg: int):
    """Returns a NEW GeoDataFrame reprojected to `target_epsg` -- never
    mutates the input, and never touches the file on disk (schema.sql's
    own comment: uploaded layers are kept exactly as surveyed)."""
    return gdf.to_crs(epsg=target_epsg)
