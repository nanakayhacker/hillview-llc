"""
core/filtering.py -- Feature 3's shape/grade-scoped Analytics filter.
Block-membership and grade-range cases need no geospatial libraries;
the gis_layer case is checked against a real, on-disk shapefile the
same way tests/test_mre_geospatial.py already holds
core.mre_geospatial.pits_in_boundary to that standard.
"""
import datetime as dt

import pytest

from core.filtering import AnalyticsFilter, filter_pits
from core.models import Block, IntervalInput, PitHeader
from db.repository import Repository


@pytest.fixture
def repo():
    r = Repository(":memory:")
    r.add_project("FL", "FL", country="Guyana")
    r.set_project_epsg_code("FL", 32621)
    r.add_prospect("P", "FL")
    yield r
    r.close()


def _pit(repo, pit_id, easting, northing, date, au_weight_g=0.1, headpan=80):
    repo.create_pit(PitHeader(
        pit_id=pit_id, project="FL", prospect="P", max_depth_m=2.0, planned_intervals=1,
        easting=easting, northing=northing, rl=100.0, logger="T", date=date,
        landform="alluvial", comments="washing completed",
    ))
    repo.save_interval(IntervalInput(
        pit_id=pit_id, seq=1, from_m=0, to_m=1, lithology="GRAVEL", color="BR", zone="ORE",
        headpan_count=headpan, au_weight_g=au_weight_g,
    ))


def test_filter_pits_with_no_filter_returns_the_whole_project(repo):
    _pit(repo, "FL001", 100, 200, dt.date(2026, 1, 1))
    _pit(repo, "FL002", 150, 250, dt.date(2026, 2, 1))
    kept = filter_pits(repo, "FL", AnalyticsFilter())
    assert {p.pit_id for p in kept} == {"FL001", "FL002"}


def test_filter_pits_date_range_narrows_the_same_way_time_series_does(repo):
    _pit(repo, "FL001", 100, 200, dt.date(2026, 1, 1))
    _pit(repo, "FL002", 150, 250, dt.date(2026, 3, 1))
    kept = filter_pits(repo, "FL", AnalyticsFilter(date_from=dt.date(2026, 2, 1)))
    assert [p.pit_id for p in kept] == ["FL002"]


def test_filter_pits_block_membership_narrows_to_just_that_blocks_pits(repo):
    _pit(repo, "FL001", 100, 200, dt.date(2026, 1, 1))
    _pit(repo, "FL002", 150, 250, dt.date(2026, 1, 1))
    _pit(repo, "FL003", 160, 260, dt.date(2026, 1, 1))
    repo.create_block(Block(block_id="B1", target_name=None, area_sqm=100.0, density_t_m3=1.5,
                             pit_ids=["FL001", "FL002"]))
    kept = filter_pits(repo, "FL", AnalyticsFilter(shape_kind="block", shape_id="B1"))
    assert {p.pit_id for p in kept} == {"FL001", "FL002"}


def test_filter_pits_unknown_block_id_returns_nothing_not_an_error(repo):
    _pit(repo, "FL001", 100, 200, dt.date(2026, 1, 1))
    kept = filter_pits(repo, "FL", AnalyticsFilter(shape_kind="block", shape_id="NOPE"))
    assert kept == []


def test_filter_pits_grade_range_excludes_out_of_range_and_unassayed_pits(repo):
    _pit(repo, "FL001", 100, 200, dt.date(2026, 1, 1), au_weight_g=0.1)   # box_vol=1.0 -> grade=0.12
    _pit(repo, "FL002", 150, 250, dt.date(2026, 1, 1), au_weight_g=0.5)   # box_vol=1.0 -> grade=0.6
    # A third, unassayed pit -- must never count as "in range" for either bound.
    repo.create_pit(PitHeader(
        pit_id="FL003", project="FL", prospect="P", max_depth_m=2.0, planned_intervals=1,
        easting=160, northing=260, rl=100.0, logger="T", date=dt.date(2026, 1, 1),
        landform="alluvial", comments="washing completed",
    ))
    repo.save_interval(IntervalInput(
        pit_id="FL003", seq=1, from_m=0, to_m=1, lithology="GRAVEL", color="BR", zone="ORE",
        headpan_count=80, au_weight_g=None,
    ))

    kept = filter_pits(repo, "FL", AnalyticsFilter(grade_min=0.3))
    assert [p.pit_id for p in kept] == ["FL002"]

    kept = filter_pits(repo, "FL", AnalyticsFilter(grade_max=0.3))
    assert [p.pit_id for p in kept] == ["FL001"]


def test_filter_pits_combines_date_shape_and_grade_filters(repo):
    _pit(repo, "FL001", 100, 200, dt.date(2026, 1, 1), au_weight_g=0.5)
    _pit(repo, "FL002", 150, 250, dt.date(2026, 1, 1), au_weight_g=0.1)
    _pit(repo, "FL003", 160, 260, dt.date(2026, 6, 1), au_weight_g=0.5)
    repo.create_block(Block(block_id="B1", target_name=None, area_sqm=100.0, density_t_m3=1.5,
                             pit_ids=["FL001", "FL002"]))
    kept = filter_pits(repo, "FL", AnalyticsFilter(
        date_to=dt.date(2026, 3, 1), shape_kind="block", shape_id="B1", grade_min=0.3,
    ))
    assert [p.pit_id for p in kept] == ["FL001"]  # FL002 fails grade, FL003 fails both date and block


gpd = pytest.importorskip("geopandas")
from shapely.geometry import Polygon  # noqa: E402

from core.models import GisLayer, MreTarget  # noqa: E402

GIS_EPSG = 32621
GIS_BOUNDARY = Polygon([(500000, 6000000), (500100, 6000000), (500100, 6000100), (500000, 6000100)])


def _boundary_layer(tmp_path, project="FL") -> GisLayer:
    shp_dir = tmp_path / "boundary_shp"
    shp_dir.mkdir()
    gpd.GeoDataFrame({"n": ["target"]}, geometry=[GIS_BOUNDARY], crs=f"EPSG:{GIS_EPSG}").to_file(shp_dir / "boundary.shp")
    return GisLayer(
        id=None, project=project, purpose="block", kind="vector",
        file_path="boundary_shp/boundary.shp", display_name="Target boundary",
        epsg_code=GIS_EPSG, geometry_type="Polygon", uploaded_at=dt.datetime.now(),
    )


def test_filter_pits_gis_layer_boundary_narrows_to_pits_inside_the_polygon(repo, tmp_path):
    _pit(repo, "FL001", 500050, 6000050, dt.date(2026, 1, 1))  # inside the boundary
    _pit(repo, "FL002", 600000, 6100000, dt.date(2026, 1, 1))  # well outside
    layer = _boundary_layer(tmp_path)
    layer_id = repo.add_gis_layer(layer)

    kept = filter_pits(repo, "FL", AnalyticsFilter(shape_kind="gis_layer", shape_id=str(layer_id)), layers_dir=tmp_path)
    assert [p.pit_id for p in kept] == ["FL001"]


def test_filter_pits_gis_layer_with_no_layers_dir_returns_nothing_not_an_error(repo, tmp_path):
    _pit(repo, "FL001", 500050, 6000050, dt.date(2026, 1, 1))
    layer = _boundary_layer(tmp_path)
    layer_id = repo.add_gis_layer(layer)

    kept = filter_pits(repo, "FL", AnalyticsFilter(shape_kind="gis_layer", shape_id=str(layer_id)), layers_dir=None)
    assert kept == []


def _target_with_shell(repo, tmp_path, cutoff_g_m3=0.1):
    layer = _boundary_layer(tmp_path)
    layer_id = repo.add_gis_layer(layer)
    repo.create_mre_target(MreTarget(
        target_id="TGT1", project="FL", boundary_layer_id=layer_id,
        dilution_pct=10.0, specific_gravity=1.35, created_at=dt.datetime.now(),
    ))
    repo.add_mre_target_shell("TGT1", cutoff_g_m3=cutoff_g_m3, colour_hex="#ffcc00", label="Low grade")
    return repo.list_mre_target_shells("TGT1")[0].id


def test_filter_pits_shell_narrows_to_pits_inside_the_shells_own_geometry(repo, tmp_path, monkeypatch):
    """Feature 6 -- `build_target_shells` itself is already fully tested
    in tests/test_mre_shells.py; this only checks `filter_pits`'s own
    plumbing (shell id -> target -> live geometry -> point-in-polygon
    against real pit coordinates), so the dissolve itself is stubbed
    with a known box."""
    from core.mre_geospatial import ShellResult
    from shapely.geometry import box

    _pit(repo, "FL001", 50, 50, dt.date(2026, 1, 1))     # inside the stubbed shell box
    _pit(repo, "FL002", 5000, 5000, dt.date(2026, 1, 1))  # well outside it
    shell_id = _target_with_shell(repo, tmp_path)

    fake_shell = ShellResult(
        cutoff_g_m3=0.1, label="Low grade", colour_hex="#ffcc00",
        geometry=box(0, 0, 100, 100), floor_rl=90.0, n_blocks=4, tonnage_t=100.0, avg_grade_g_m3=0.2,
    )
    monkeypatch.setattr("core.mre_geospatial.build_target_shells", lambda repo, target, shells_config: [fake_shell])

    kept = filter_pits(repo, "FL", AnalyticsFilter(shape_kind="shell", shape_id=str(shell_id)))
    assert [p.pit_id for p in kept] == ["FL001"]


def test_filter_pits_shell_with_no_qualifying_blocks_returns_nothing_not_an_error(repo, tmp_path, monkeypatch):
    _pit(repo, "FL001", 50, 50, dt.date(2026, 1, 1))
    shell_id = _target_with_shell(repo, tmp_path)
    monkeypatch.setattr("core.mre_geospatial.build_target_shells", lambda repo, target, shells_config: [])

    kept = filter_pits(repo, "FL", AnalyticsFilter(shape_kind="shell", shape_id=str(shell_id)))
    assert kept == []


def test_filter_pits_unknown_shell_id_returns_nothing_not_an_error(repo):
    kept = filter_pits(repo, "FL", AnalyticsFilter(shape_kind="shell", shape_id="99999"))
    assert kept == []
