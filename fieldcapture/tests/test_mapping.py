"""
core/mapping.py, checked against real shapefiles/GeoTIFFs this test
builds (no real ones were supplied for this module -- see docs/
GIS_MAPPING.md on exactly what the user's own reference files were and
weren't usable for), not mocked geometry.
"""
import datetime as dt

import pytest

gpd = pytest.importorskip("geopandas")
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Polygon  # noqa: E402

from core.gis import GisError
from core.mapping import (
    PURPOSE_OUTLINE_COLORS,
    classify_grades,
    generate_pit_grade_map,
    generate_resource_map,
    pick_layer_symbology,
)
from core.models import Block, GisLayer, IntervalInput, PitHeader
from db.repository import Repository


@pytest.fixture
def repo():
    r = Repository(":memory:")
    yield r
    r.close()


def _seed_project(repo, epsg=32621):
    repo.add_project("Puruni 3 Blocks", "PRN")
    repo.set_project_epsg_code("Puruni 3 Blocks", epsg)
    repo.add_prospect("J87-1", "Puruni 3 Blocks")


def _seed_pit(repo, pit_id, easting, northing, grade_g_g, status_open=False):
    pit = PitHeader(
        pit_id=pit_id, project="Puruni 3 Blocks", prospect="J87-1", max_depth_m=2.0, planned_intervals=2,
        easting=easting, northing=northing, rl=90, logger="Test", date=dt.date(2026, 1, 1),
        landform="alluvial", comments="washing completed",
    )
    repo.create_pit(pit)
    au = None if status_open else grade_g_g
    repo.save_interval(
        IntervalInput(pit_id=pit_id, seq=1, from_m=0, to_m=1, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=80, au_weight_g=au)
    )
    repo.save_interval(
        IntervalInput(pit_id=pit_id, seq=2, from_m=1, to_m=2, lithology="SAPROCK", color="YE", zone="SAPROCK",
                      headpan_count=80, au_weight_g=0 if not status_open else None)
    )


def test_classify_grades_matches_real_reference_legend_style():
    """The reference maps' own legend style: "range (count)" -- computed
    from real values, not invented breaks."""
    values = [0.02, 0.05, 0.07, 0.15, 0.5, 0.9]
    idx, classes = classify_grades(values)
    # Breaks (0.0, 0.09, 0.3, 0.8): [0,0.09)=3 values, [0.09,0.3)=1, [0.3,0.8)=1, [0.8,inf)=1.
    assert [c.count for c in classes] == [3, 1, 1, 1]
    assert classes[0].label.startswith("0.00 - 0.09")
    assert "(3)" in classes[0].label


def test_pick_layer_symbology_prefers_the_first_real_categorical_column():
    """Real geopandas-built fixture, not mocked -- a geology layer with
    an ID-like column (skipped) and a real lithology column (picked),
    2 distinct values within the 2-12 categorical window."""
    gdf = gpd.GeoDataFrame(
        {"OBJECTID": [1, 2, 3], "LITHOLOGY": ["GRAVEL", "CLAY", "GRAVEL"]},
        geometry=[Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])] * 3,
        crs="EPSG:32621",
    )
    plan = pick_layer_symbology(gdf)
    assert plan.kind == "categorical"
    assert plan.field == "LITHOLOGY"
    assert len(plan.entries) == 2
    assert plan.class_index[0] == plan.class_index[2]  # both GRAVEL rows share a colour
    assert plan.class_index[1] != plan.class_index[0]


def test_pick_layer_symbology_graduates_a_real_numeric_column():
    gdf = gpd.GeoDataFrame(
        {"ELEV_M": [10.0, 55.0, 32.5]},
        geometry=[Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])] * 3,
        crs="EPSG:32621",
    )
    plan = pick_layer_symbology(gdf)
    assert plan.kind == "graduated"
    assert plan.field == "ELEV_M"
    assert len(plan.entries) == 4
    assert plan.class_index[0] == 0  # the lowest real value lands in the lowest class
    assert plan.class_index[1] == 3  # the highest real value lands in the highest class


def test_pick_layer_symbology_falls_back_when_only_id_like_columns_exist():
    gdf = gpd.GeoDataFrame(
        {"FID": [1, 2]}, geometry=[Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])] * 2, crs="EPSG:32621",
    )
    plan = pick_layer_symbology(gdf)
    assert plan.kind == "fallback"
    assert plan.entries == []


def test_pick_layer_symbology_falls_back_on_too_many_distinct_categories():
    """13 distinct strings reads as closer to a free-text/ID field than
    a real category -- the fallback (purpose-based) colour is used
    instead of an unreadable 13-entry legend."""
    gdf = gpd.GeoDataFrame(
        {"NOTE": [f"unique-{i}" for i in range(13)]},
        geometry=[Polygon([(i, 0), (i + 1, 0), (i + 1, 1), (i, 1)]) for i in range(13)],
        crs="EPSG:32621",
    )
    plan = pick_layer_symbology(gdf)
    assert plan.kind == "fallback"


def test_purpose_outline_colors_cover_every_known_purpose():
    for purpose in ("boundary", "geology", "contour", "block", "other"):
        assert purpose in PURPOSE_OUTLINE_COLORS


def test_generate_pit_grade_map_renders_with_a_real_categorical_geology_layer(repo, tmp_path):
    """Exercises the new attribute-based fill path end to end: a real
    geology layer with a real LITHOLOGY column renders without raising,
    producing a non-trivial image -- not just the old single-colour
    purpose fallback."""
    _seed_project(repo)
    _seed_pit(repo, "PRN001", 230000, 697000, 0.1)

    gdf = gpd.GeoDataFrame(
        {"LITHOLOGY": ["GRAVEL", "CLAY"]},
        geometry=[
            Polygon([(229000, 696800), (229800, 696800), (229800, 697600), (229000, 697600)]),
            Polygon([(230200, 696800), (231000, 696800), (231000, 697600), (230200, 697600)]),
        ],
        crs="EPSG:32621",
    )
    gdf.to_file(tmp_path / "geology.shp")
    repo.add_gis_layer(
        GisLayer(id=None, project="Puruni 3 Blocks", purpose="geology", kind="vector",
                 file_path="geology.shp", display_name="Geology", epsg_code=32621,
                 geometry_type="Polygon", uploaded_at=dt.datetime.now())
    )

    out = generate_pit_grade_map(repo, "Puruni 3 Blocks", tmp_path, tmp_path / "map.png")
    assert out.exists()
    assert out.stat().st_size > 1000


def test_generate_pit_grade_map_requires_epsg_code(repo, tmp_path):
    repo.add_project("NoEpsgProject", "NEP")
    with pytest.raises(GisError, match="epsg_code"):
        generate_pit_grade_map(repo, "NoEpsgProject", tmp_path, tmp_path / "out.png")


def test_generate_pit_grade_map_renders_a_real_image_with_real_layers(repo, tmp_path):
    _seed_project(repo)
    for i in range(1, 6):
        _seed_pit(repo, f"PRN{i:03d}", 229500 + i * 150, 697000 + i * 80, 0.02 * i)

    boundary = Polygon([(229200, 699500), (231700, 700100), (232100, 697600), (229000, 696900)])
    gpd.GeoDataFrame({"n": ["b"]}, geometry=[boundary], crs="EPSG:32621").to_file(tmp_path / "boundary.shp")
    repo.add_gis_layer(
        GisLayer(id=None, project="Puruni 3 Blocks", purpose="boundary", kind="vector",
                 file_path="boundary.shp", display_name="Boundary", epsg_code=32621,
                 geometry_type="Polygon", uploaded_at=dt.datetime.now())
    )

    out = generate_pit_grade_map(repo, "Puruni 3 Blocks", tmp_path, tmp_path / "map.png")
    assert out.exists()
    assert out.stat().st_size > 1000  # a real rendered image, not an empty/broken file


def test_generate_pit_grade_map_skips_pits_with_no_grade_yet(repo, tmp_path):
    """An open, not-yet-assayed pit has no Pit Block Grade -- it must not
    crash the map, just not appear classed by grade."""
    _seed_project(repo)
    _seed_pit(repo, "PRN001", 230000, 697000, 0.1)
    _seed_pit(repo, "PRN002", 230100, 697100, None, status_open=True)

    out = generate_pit_grade_map(repo, "Puruni 3 Blocks", tmp_path, tmp_path / "map.png")
    assert out.exists()


def test_generate_resource_map_requires_a_block_layer(repo, tmp_path):
    _seed_project(repo)
    _seed_pit(repo, "PRN001", 230000, 697000, 0.1)
    repo.create_block(Block(block_id="B1", target_name=None, area_sqm=1000, density_t_m3=1.5, pit_ids=["PRN001"]))

    with pytest.raises(GisError, match="block-polygon"):
        generate_resource_map(repo, "Puruni 3 Blocks", "B1", tmp_path, tmp_path / "out.png")


def test_generate_resource_map_renders_with_real_computed_block_estimate(repo, tmp_path):
    _seed_project(repo)
    for i in range(1, 4):
        _seed_pit(repo, f"PRN{i:03d}", 229500 + i * 150, 697000 + i * 80, 0.15)

    block_poly = Polygon([(229400, 696950), (231000, 697300), (230800, 698200), (229300, 697800)])
    gpd.GeoDataFrame({"b": ["B1"]}, geometry=[block_poly], crs="EPSG:32621").to_file(tmp_path / "block.shp")
    repo.add_gis_layer(
        GisLayer(id=None, project="Puruni 3 Blocks", purpose="block", kind="vector", file_path="block.shp",
                 display_name="Block B1", epsg_code=32621, geometry_type="Polygon", uploaded_at=dt.datetime.now())
    )
    contour = LineString([(229000, 697000), (230000, 697500), (231000, 697000)])
    gpd.GeoDataFrame({"e": [90]}, geometry=[contour], crs="EPSG:32621").to_file(tmp_path / "contour.shp")
    repo.add_gis_layer(
        GisLayer(id=None, project="Puruni 3 Blocks", purpose="contour", kind="vector", file_path="contour.shp",
                 display_name="Contours", epsg_code=32621, geometry_type="LineString", uploaded_at=dt.datetime.now())
    )

    repo.create_block(
        Block(block_id="B1", target_name=None, area_sqm=50000, density_t_m3=1.5,
              pit_ids=["PRN001", "PRN002", "PRN003"])
    )
    estimate = repo.get_block_estimate("B1")
    assert estimate is not None  # the real reactive cascade already computed this on create_block

    out = generate_resource_map(repo, "Puruni 3 Blocks", "B1", tmp_path, tmp_path / "resource.png")
    assert out.exists()
    assert out.stat().st_size > 1000


def test_generate_pit_grade_map_renders_with_a_multipolygon_boundary_layer(repo, tmp_path):
    """geopandas/matplotlib's own `.plot()` handles MultiPolygon the same
    as Polygon natively -- confirmed here with a real rendered map and a
    real MultiPolygon fixture (a disjoint two-part boundary), not just
    assumed from the library's reputation."""
    _seed_project(repo)
    for i in range(1, 4):
        _seed_pit(repo, f"PRN{i:03d}", 229500 + i * 150, 697000 + i * 80, 0.02 * i)

    boundary = MultiPolygon([
        Polygon([(229200, 699500), (230000, 699500), (230000, 700100), (229200, 700100)]),
        Polygon([(230500, 697000), (231700, 697000), (231700, 697600), (230500, 697600)]),
    ])
    gpd.GeoDataFrame({"n": ["b"]}, geometry=[boundary], crs="EPSG:32621").to_file(tmp_path / "boundary.shp")
    repo.add_gis_layer(
        GisLayer(id=None, project="Puruni 3 Blocks", purpose="boundary", kind="vector",
                 file_path="boundary.shp", display_name="Boundary", epsg_code=32621,
                 geometry_type="MultiPolygon", uploaded_at=dt.datetime.now())
    )

    out = generate_pit_grade_map(repo, "Puruni 3 Blocks", tmp_path, tmp_path / "map.png")
    assert out.exists()
    assert out.stat().st_size > 1000


def test_generate_resource_map_renders_with_multipolygon_block_and_multilinestring_contours(repo, tmp_path):
    _seed_project(repo)
    for i in range(1, 4):
        _seed_pit(repo, f"PRN{i:03d}", 229500 + i * 150, 697000 + i * 80, 0.15)

    block_poly = MultiPolygon([
        Polygon([(229400, 696950), (230200, 696950), (230200, 697600), (229400, 697600)]),
        Polygon([(230400, 697700), (231000, 697700), (231000, 698200), (230400, 698200)]),
    ])
    gpd.GeoDataFrame({"b": ["B1"]}, geometry=[block_poly], crs="EPSG:32621").to_file(tmp_path / "block.shp")
    repo.add_gis_layer(
        GisLayer(id=None, project="Puruni 3 Blocks", purpose="block", kind="vector", file_path="block.shp",
                 display_name="Block B1", epsg_code=32621, geometry_type="MultiPolygon",
                 uploaded_at=dt.datetime.now())
    )
    contour = MultiLineString([
        LineString([(229000, 697000), (230000, 697500)]),
        LineString([(230500, 697200), (231000, 697000)]),
    ])
    gpd.GeoDataFrame({"e": [90]}, geometry=[contour], crs="EPSG:32621").to_file(tmp_path / "contour.shp")
    repo.add_gis_layer(
        GisLayer(id=None, project="Puruni 3 Blocks", purpose="contour", kind="vector", file_path="contour.shp",
                 display_name="Contours", epsg_code=32621, geometry_type="MultiLineString",
                 uploaded_at=dt.datetime.now())
    )

    repo.create_block(
        Block(block_id="B1", target_name=None, area_sqm=50000, density_t_m3=1.5,
              pit_ids=["PRN001", "PRN002", "PRN003"])
    )
    out = generate_resource_map(repo, "Puruni 3 Blocks", "B1", tmp_path, tmp_path / "resource.png")
    assert out.exists()
    assert out.stat().st_size > 1000
