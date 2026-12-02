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


# Approximate (lon_min, lon_max, lat_min, lat_max) bounding boxes for the
# countries this app has real projects in, or is most likely to next
# (alluvial-gold-bearing jurisdictions), PLUS a handful of other large,
# commonly-used countries -- not every country on earth. Deliberately
# partial: `detect_epsg_for_project` raises a clear GisError for any
# country not listed here rather than silently guessing a zone, exactly
# the same "never guess past what's verifiable" rule every other
# function in this module already follows. Extend this table as real
# new-project countries are added.
_COUNTRY_BBOX_DEG: dict[str, tuple[float, float, float, float]] = {
    "Guyana": (-61.4, -56.5, 1.2, 8.6),
    "Ghana": (-3.3, 1.2, 4.7, 11.2),
    "Mali": (-12.3, 4.3, 10.0, 25.0),
    "Burkina Faso": (-5.6, 2.4, 9.4, 15.1),
    "Côte D'ivoire": (-8.6, -2.5, 4.3, 10.8),
    "Cote D'ivoire": (-8.6, -2.5, 4.3, 10.8),
    "Sierra Leone": (-13.3, -10.2, 6.9, 10.0),
    "Liberia": (-11.5, -7.4, 4.3, 8.6),
    "Senegal": (-17.6, -11.3, 12.3, 16.7),
    "Mauritania": (-17.1, -4.8, 14.7, 27.3),
    "Tanzania": (29.3, 40.5, -11.8, -0.9),
    "South Africa": (16.4, 32.9, -34.9, -22.1),
    "Zimbabwe": (25.2, 33.1, -22.4, -15.6),
    "Zambia": (21.9, 33.7, -18.1, -8.2),
    "Democratic Republic Of The Congo": (12.2, 31.3, -13.5, 5.4),
    "Sudan": (21.8, 39.0, 8.6, 22.2),
    "Ethiopia": (33.0, 48.0, 3.4, 14.9),
    "Namibia": (11.7, 25.3, -29.0, -16.9),
    "Botswana": (19.9, 29.4, -26.9, -17.8),
    "Suriname": (-58.1, -53.9, 1.8, 6.0),
    "French Guiana": (-54.6, -51.6, 2.1, 5.8),
    "Peru": (-81.4, -68.7, -18.4, -0.0),
    "Brazil": (-74.0, -34.8, -33.8, 5.3),
    "Indonesia": (95.0, 141.0, -11.0, 6.1),
    "Papua New Guinea": (140.8, 155.6, -11.7, -0.9),
    "Philippines": (116.9, 126.6, 4.6, 21.1),
    "Mongolia": (87.7, 119.9, 41.6, 52.2),
    "Australia": (112.9, 153.6, -43.7, -10.1),
    "Canada": (-141.0, -52.6, 41.7, 83.1),
    "United States": (-124.8, -66.9, 24.4, 49.4),
    "China": (73.5, 135.1, 18.2, 53.6),
    "India": (68.1, 97.4, 6.5, 35.5),
    "Russia": (19.6, 180.0, 41.2, 81.9),
    "Kazakhstan": (46.5, 87.3, 40.6, 55.4),
}


def detect_epsg_for_project(
    project_country: str | None,
    sample_easting: float,
    sample_northing: float,
    known_epsg_by_name: dict[str, int] | None = None,
    project_name: str | None = None,
) -> int:
    """Automatic CRS detection for the live map / portfolio views, used
    only when a project has not had its EPSG code set explicitly. Tries,
    in order:

    1. `known_epsg_by_name` (`KNOWN_PROJECT_EPSG` by default) by the
       project's own name -- the two real projects already confirmed
       this way.
    2. The project's own `country` (set at project initialisation --
       core/project_setup.py): every UTM zone/hemisphere combination the
       country's bounding box touches is tried against one of the
       project's own real logged coordinates (`sample_easting`/
       `sample_northing`), via the pure-Python `utm_to_wgs84` -- the
       zone whose decoded (lon, lat) actually falls inside the country's
       bounding box is returned. If more than one zone decodes inside
       the box (can happen for a country spanning several zones, near a
       shared border), the first match in ascending zone order is used
       and this is NOT treated as fully certain -- callers should still
       let the user confirm/override it, same as the two hard-coded
       suggestions always have been.

    Raises GisError -- never guesses -- if the country isn't in
    `_COUNTRY_BBOX_DEG`, or if no candidate zone decodes inside it."""
    known = known_epsg_by_name if known_epsg_by_name is not None else KNOWN_PROJECT_EPSG
    if project_name and project_name in known:
        return known[project_name]

    if not project_country:
        raise GisError("No country set for this project -- cannot auto-detect its CRS without one.")
    bbox = _COUNTRY_BBOX_DEG.get(project_country)
    if bbox is None:
        raise GisError(
            f"{project_country!r} is not in this app's known-country table yet -- set the EPSG code manually."
        )
    lon_min, lon_max, lat_min, lat_max = bbox
    zone_min = int((lon_min + 180) // 6) + 1
    zone_max = int((lon_max + 180) // 6) + 1
    northern = lat_max > 0
    southern = lat_min < 0

    for zone in range(zone_min, zone_max + 1):
        for is_northern in ([True] if northern and not southern else [False] if southern and not northern else [True, False]):
            try:
                lon, lat = utm_to_wgs84(sample_easting, sample_northing, zone, is_northern)
            except Exception:
                continue
            if lon_min - 1 <= lon <= lon_max + 1 and lat_min - 1 <= lat <= lat_max + 1:
                return (32600 if is_northern else 32700) + zone

    raise GisError(
        f"Could not detect a UTM zone for {project_country!r} that places this project's own "
        "coordinates inside the country -- set the EPSG code manually."
    )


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
    one. Desktop-only (geopandas/fiona/pyproj; see module docstring).

    This function IS the validation boundary every upload route relies
    on to turn "this file is unusable" into a clean, flashed message
    instead of a raw 500 -- confirmed as a real gap, not a hypothetical
    one, by actually clicking the real Upload button in a real browser
    against a malformed file and watching it crash uncaught. A corrupt,
    truncated, or otherwise unreadable file raises a driver-specific
    exception (fiona/pyogrio's own `DataSourceError`/`DriverError`,
    etc.) that a caller has no reason to know the name of; this catches
    anything the read itself throws and reports it as the one error
    type (`GisError`) every upload route already handles."""
    import geopandas as gpd

    try:
        gdf = gpd.read_file(path)
    except GisError:
        raise
    except Exception as exc:
        raise GisError(f"{path}: could not be read as a valid vector file ({exc})") from exc
    if gdf.crs is None:
        raise GisError(f"{path}: no coordinate reference system found (missing/invalid .prj)")
    epsg = gdf.crs.to_epsg()
    if epsg is None:
        raise GisError(f"{path}: CRS {gdf.crs.to_wkt()[:80]}... has no EPSG code; reproject it to a known CRS first")
    if gdf.empty:
        raise GisError(f"{path}: contains no features")
    geometry_types = set(gdf.geometry.geom_type.unique())
    family = _geometry_family(geometry_types)
    if family is None:
        raise GisError(f"{path}: mixed geometry types {geometry_types} -- not supported, split into separate files")
    return VectorLayerInfo(
        epsg_code=epsg,
        geometry_type=family,
        feature_count=len(gdf),
        bounds=tuple(gdf.total_bounds),
    )


# A shapefile (or MapInfo file) legitimately mixes a geometry's single-
# and multi-part forms within one layer -- a tenement boundary with a
# disjoint exclusion area is an ordinary real-world MultiPolygon next to
# plain Polygon features in the very same file, not a data error.
# Confirmed directly: a real geopandas-written shapefile with one
# Polygon feature and one MultiPolygon feature round-trips as
# `{"Polygon", "MultiPolygon"}` from `gdf.geometry.geom_type`, which the
# OLD strict "any mix at all is invalid" check wrongly rejected. Only a
# genuinely incompatible mix (e.g. Point next to Polygon) still is.
_GEOMETRY_FAMILIES: tuple[frozenset[str], ...] = (
    frozenset({"Polygon", "MultiPolygon"}),
    frozenset({"LineString", "MultiLineString"}),
    frozenset({"Point", "MultiPoint"}),
)


def _geometry_family(geometry_types: set[str]) -> str | None:
    """`None` means genuinely incompatible -- caller raises. Otherwise
    returns the single-part name of the matching family (what every
    existing caller of `inspect_vector_file`/`GisLayer.geometry_type`
    already expects, e.g. `"Polygon"`, not `"MultiPolygon"`), even when
    the file's own features are MultiPolygon, a mix of both, or (same
    family, already unambiguous) just MultiPolygon alone."""
    if len(geometry_types) == 1:
        return next(iter(geometry_types))
    for family in _GEOMETRY_FAMILIES:
        if geometry_types <= family:
            return min(family, key=len)  # the single-part name, e.g. "Polygon"
    return None


def inspect_raster_file(path: str | Path) -> RasterLayerInfo:
    """Reads a raster file's own CRS/extent metadata. Desktop-only.
    Same reasoning as `inspect_vector_file` for the broad `except
    Exception` below: this is the one validation boundary that turns a
    corrupt/unreadable raster into a clean `GisError` instead of a raw
    rasterio exception escaping to a 500."""
    import rasterio

    try:
        with rasterio.open(path) as src:
            if src.crs is None:
                raise GisError(f"{path}: no coordinate reference system found")
            epsg = src.crs.to_epsg()
            if epsg is None:
                raise GisError(f"{path}: CRS has no EPSG code; reproject it to a known CRS first")
            return RasterLayerInfo(
                epsg_code=epsg, band_count=src.count, width=src.width, height=src.height, bounds=tuple(src.bounds)
            )
    except GisError:
        raise
    except Exception as exc:
        raise GisError(f"{path}: could not be read as a valid raster file ({exc})") from exc


def reproject_vector(gdf, target_epsg: int):
    """Returns a NEW GeoDataFrame reprojected to `target_epsg` -- never
    mutates the input, and never touches the file on disk (schema.sql's
    own comment: uploaded layers are kept exactly as surveyed)."""
    return gdf.to_crs(epsg=target_epsg)
