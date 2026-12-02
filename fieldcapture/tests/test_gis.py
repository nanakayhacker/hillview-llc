"""
Module 6's pure-Python path (the one that also has to be correct on
Android, where pyproj/GDAL aren't available -- see core/gis.py's own
docstring) is checked against pyproj's real PROJ-backed transform, not
just against itself.
"""
import pytest

from core.gis import (
    GisError,
    KNOWN_PROJECT_EPSG,
    detect_epsg_for_project,
    epsg_to_utm_zone,
    inspect_raster_file,
    inspect_vector_file,
    utm_to_wgs84,
)


@pytest.mark.parametrize(
    "easting,northing,epsg",
    [
        (230279, 696988, 32621),  # PRN001, Puruni (Guyana) -- zone 21N
        (230303, 697100, 32621),  # PRN002
        (752993, 704590, 32630),  # AS013, Asunafu (Ghana) -- zone 30N
    ],
)
def test_utm_to_wgs84_matches_pyproj(easting, northing, epsg):
    pyproj = pytest.importorskip("pyproj")
    zone, northern = epsg_to_utm_zone(epsg)
    lon, lat = utm_to_wgs84(easting, northing, zone, northern)

    transformer = pyproj.Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    expected_lon, expected_lat = transformer.transform(easting, northing)

    assert lon == pytest.approx(expected_lon, abs=1e-7)
    assert lat == pytest.approx(expected_lat, abs=1e-7)


def test_utm_to_wgs84_recovers_each_real_projects_own_country():
    """Not just numerically close to pyproj -- the actual point: Puruni's
    real coordinates resolve to Guyana (~59.4 W, ~6.3 N) and Asunafu's to
    Ghana (~0.7 W, ~6.4 N), confirming KNOWN_PROJECT_EPSG's two zones are
    right, not merely self-consistent."""
    lon, lat = utm_to_wgs84(230279, 696988, 21, True)
    assert -60 < lon < -59
    assert 6 < lat < 7

    lon, lat = utm_to_wgs84(752993, 704590, 30, True)
    assert -1 < lon < 0
    assert 6 < lat < 7


def test_known_project_epsg_has_both_real_projects():
    assert KNOWN_PROJECT_EPSG["Puruni 3 Blocks"] == 32621
    assert KNOWN_PROJECT_EPSG["ASUNAFU"] == 32630


@pytest.mark.parametrize("epsg,zone,northern", [(32621, 21, True), (32630, 30, True), (32760, 60, False)])
def test_epsg_to_utm_zone(epsg, zone, northern):
    assert epsg_to_utm_zone(epsg) == (zone, northern)


def test_epsg_to_utm_zone_rejects_non_utm_codes():
    with pytest.raises(GisError):
        epsg_to_utm_zone(4326)  # plain WGS84 lon/lat, not a UTM zone


def test_inspect_vector_file_reads_real_crs_and_geometry(tmp_path):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Polygon

    boundary = Polygon([(229200, 699500), (231700, 700100), (232100, 697600), (229000, 696900)])
    path = tmp_path / "boundary.shp"
    gpd.GeoDataFrame({"name": ["b"]}, geometry=[boundary], crs="EPSG:32621").to_file(path)

    info = inspect_vector_file(path)
    assert info.epsg_code == 32621
    assert info.geometry_type == "Polygon"
    assert info.feature_count == 1


def test_inspect_vector_file_rejects_missing_crs(tmp_path):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Point

    path = tmp_path / "nocrs.shp"
    gpd.GeoDataFrame({"name": ["x"]}, geometry=[Point(0, 0)]).to_file(path)

    with pytest.raises(GisError, match="no coordinate reference system"):
        inspect_vector_file(path)


def test_inspect_vector_file_rejects_mixed_geometry_types(tmp_path):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import LineString, Point

    # The shapefile format itself forbids mixing geometry types in one
    # file (real .shp writes of mixed geometry fail outright) -- GeoPackage
    # allows it, so it's what actually exercises this check.
    path = tmp_path / "mixed.gpkg"
    gpd.GeoDataFrame(
        {"name": ["a", "b"]}, geometry=[Point(0, 0), LineString([(0, 0), (1, 1)])], crs="EPSG:32621"
    ).to_file(path, driver="GPKG")

    with pytest.raises(GisError, match="mixed geometry types"):
        inspect_vector_file(path)


def test_inspect_vector_file_accepts_a_mix_of_polygon_and_multipolygon(tmp_path):
    """Real bug, confirmed directly: Polygon and MultiPolygon are the
    SAME geometry's single- and multi-part forms, not an incompatible
    mix -- a real-world shapefile with both (e.g. a tenement boundary
    with a disjoint exclusion area) used to be wrongly rejected by the
    same "mixed geometry types" check the test above correctly exercises
    for a genuinely incompatible mix (Point next to LineString)."""
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import MultiPolygon, Polygon

    single = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])
    multi = MultiPolygon([
        Polygon([(10, 10), (11, 10), (11, 11), (10, 11)]),
        Polygon([(20, 20), (21, 20), (21, 21), (20, 21)]),
    ])
    path = tmp_path / "mixed_polygon.shp"
    gpd.GeoDataFrame({"name": ["a", "b"]}, geometry=[single, multi], crs="EPSG:32621").to_file(path)

    info = inspect_vector_file(path)
    assert info.feature_count == 2
    assert info.geometry_type == "Polygon"  # the single-part family name, per every existing caller's expectation


def test_inspect_vector_file_accepts_pure_multipolygon(tmp_path):
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import MultiPolygon, Polygon

    multi = MultiPolygon([
        Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
        Polygon([(10, 10), (11, 10), (11, 11), (10, 11)]),
    ])
    path = tmp_path / "pure_multi.shp"
    gpd.GeoDataFrame({"name": ["a"]}, geometry=[multi], crs="EPSG:32621").to_file(path)

    info = inspect_vector_file(path)
    assert info.geometry_type == "MultiPolygon"


@pytest.mark.parametrize("ext,driver", [("tab", "MapInfo File"), ("mif", "MapInfo File")])
def test_inspect_vector_file_reads_mapinfo_files(tmp_path, ext, driver):
    """GDAL's own "MapInfo File" OGR driver handles both the native TAB
    bundle and the plain-text MIF/MID interchange pair -- confirmed
    directly that `inspect_vector_file` already reads both correctly
    with zero code changes needed here; this is a real regression test
    for that, not a fix."""
    gpd = pytest.importorskip("geopandas")
    from shapely.geometry import Polygon

    boundary = Polygon([(229200, 699500), (231700, 700100), (232100, 697600), (229000, 696900)])
    path = tmp_path / f"boundary.{ext}"
    gpd.GeoDataFrame({"name": ["b"]}, geometry=[boundary], crs="EPSG:32621").to_file(path, driver=driver)

    info = inspect_vector_file(path)
    assert info.epsg_code == 32621
    assert info.geometry_type == "Polygon"
    assert info.feature_count == 1


def test_inspect_raster_file_reads_real_crs_and_extent(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    import numpy as np
    from rasterio.transform import from_bounds

    path = tmp_path / "raster.tif"
    arr = np.zeros((1, 10, 10), dtype="uint8")
    transform = from_bounds(229000, 696900, 232100, 700100, 10, 10)
    with rasterio.open(
        path, "w", driver="GTiff", height=10, width=10, count=1, dtype="uint8", crs="EPSG:32621", transform=transform
    ) as dst:
        dst.write(arr)

    info = inspect_raster_file(path)
    assert info.epsg_code == 32621
    assert info.band_count == 1
    assert info.width == 10 and info.height == 10


def test_detect_epsg_for_project_by_known_name_short_circuits_country():
    # a project name in KNOWN_PROJECT_EPSG wins even with no/garbage country
    epsg = detect_epsg_for_project(None, 0, 0, project_name="Puruni 3 Blocks")
    assert epsg == KNOWN_PROJECT_EPSG["Puruni 3 Blocks"]


def test_detect_epsg_for_project_by_country_and_real_coordinates():
    # the real PRN001 coordinates, with the name-based shortcut disabled
    epsg = detect_epsg_for_project("Guyana", 230279, 696988, known_epsg_by_name={})
    assert epsg == 32621


def test_detect_epsg_for_project_by_country_ghana():
    epsg = detect_epsg_for_project("Ghana", 752993, 704590, known_epsg_by_name={})
    assert epsg == 32630


def test_detect_epsg_for_project_raises_for_an_unknown_country():
    with pytest.raises(GisError, match="not in this app's known-country table"):
        detect_epsg_for_project("Narnia", 1, 1, known_epsg_by_name={})


def test_detect_epsg_for_project_raises_with_no_country_at_all():
    with pytest.raises(GisError, match="No country set"):
        detect_epsg_for_project(None, 1, 1, known_epsg_by_name={})


def test_inspect_vector_file_wraps_an_unreadable_file_as_gis_error(tmp_path):
    """A shapefile missing its companion .dbf/.shx files (or any other
    reason the driver can't open it) must raise GisError, not let a
    raw fiona/pyogrio exception escape -- the real gap that let the
    real Upload button crash with a 500 on a genuinely bad file."""
    path = tmp_path / "broken.shp"
    path.write_bytes(b"not a real shapefile")
    with pytest.raises(GisError, match="could not be read as a valid vector file"):
        inspect_vector_file(path)


def test_inspect_raster_file_wraps_an_unreadable_file_as_gis_error(tmp_path):
    path = tmp_path / "broken.tif"
    path.write_bytes(b"not a real raster file")
    with pytest.raises(GisError, match="could not be read as a valid raster file"):
        inspect_raster_file(path)
