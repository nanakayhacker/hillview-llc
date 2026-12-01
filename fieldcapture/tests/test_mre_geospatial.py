"""
Module 4B orchestration layer (core/mre_geospatial.py) -- end-to-end
through a real Repository and a real boundary shapefile written to
disk, the same standard tests/test_webapp_gis.py already holds Module 6
to, rather than mocking the geospatial read.
"""
import datetime as dt

import pytest

gpd = pytest.importorskip("geopandas")
from shapely.geometry import MultiPolygon, Point, Polygon  # noqa: E402

from core.gis import GisError
from core.models import GisLayer, IntervalInput, MreTarget, PitHeader
from core.mre_geospatial import (
    BLOCK_SIZE_M,
    estimate_target,
    generate_block_grid,
    pits_in_boundary,
    samples_from_pits,
    validate_dilution_pct,
    validate_specific_gravity,
)
from db.repository import Repository

EPSG = 32621
# A 100m x 100m square: 500000-500100 easting, 6000000-6000100 northing --
# realistic UTM magnitudes, exactly 5x5 20m blocks.
BOUNDARY = Polygon([(500000, 6000000), (500100, 6000000), (500100, 6000100), (500000, 6000100)])


def _boundary_layer(tmp_path, project="Puruni 3 Blocks") -> GisLayer:
    shp_dir = tmp_path / "boundary_shp"
    shp_dir.mkdir()
    gpd.GeoDataFrame({"n": ["target"]}, geometry=[BOUNDARY], crs=f"EPSG:{EPSG}").to_file(shp_dir / "boundary.shp")
    return GisLayer(
        id=None, project=project, purpose="block", kind="vector",
        file_path="boundary_shp/boundary.shp", display_name="Target boundary",
        epsg_code=EPSG, geometry_type="Polygon", uploaded_at=dt.datetime.now(),
    )


def _repo_with_pits(tmp_path, pit_coords: list[tuple[str, float, float]]) -> Repository:
    """Each pit gets one fully-assayed interval inside its own Module-3
    significant intercept (grade well above the 0.09 g/m3 cutoff) plus
    one overburden interval below cutoff -- so the depth-constraint
    rule (only interval-of-significance samples count) is exercised by
    every pit, not assumed trivially true."""
    repo = Repository(":memory:")
    repo.add_project("Puruni 3 Blocks", "PRN")
    repo.set_project_epsg_code("Puruni 3 Blocks", EPSG)
    repo.add_prospect("J87-1", "Puruni 3 Blocks")
    for pit_id, easting, northing in pit_coords:
        repo.create_pit(
            PitHeader(
                pit_id=pit_id, project="Puruni 3 Blocks", prospect="J87-1", max_depth_m=2.0, planned_intervals=2,
                easting=easting, northing=northing, rl=100.0, logger="Test", date=dt.date(2026, 1, 1),
                landform="alluvial", comments="washing completed",
            )
        )
        # Overburden: below cutoff, must never enter a sample.
        repo.save_interval(IntervalInput(
            pit_id=pit_id, seq=1, from_m=0, to_m=1, lithology="TOPSOIL", color="BR", zone="OVERBURDEN",
            headpan_count=80, au_weight_g=0.0,
        ))
        # Ore: well above cutoff -- qualifies as the pit's own significant intercept.
        repo.save_interval(IntervalInput(
            pit_id=pit_id, seq=2, from_m=1, to_m=2, lithology="GRAVEL", color="YE", zone="ORE",
            headpan_count=80, au_weight_g=0.5,
        ))
    return repo


def test_pits_in_boundary_keeps_only_pits_inside_the_polygon(tmp_path):
    repo = _repo_with_pits(tmp_path, [("PRN001", 500050, 6000050), ("PRN002", 600000, 6100000)])
    layer = _boundary_layer(tmp_path)
    kept = pits_in_boundary(repo, "Puruni 3 Blocks", layer, tmp_path)
    assert [p.pit_id for p in kept] == ["PRN001"]


def test_pits_in_boundary_and_block_grid_work_with_a_real_multipolygon_boundary(tmp_path):
    """Module 4B's own most safety-critical geometry use -- deciding
    which pits a resource estimate is scoped to -- must work correctly
    for a disjoint, multi-part target boundary (e.g. two separate
    alluvial splays reported as one target), not just a single simple
    Polygon. shapely's `.contains()` on a MultiPolygon (and on the
    `union_all()` of several Polygon/MultiPolygon features together)
    already handles this correctly by construction; this proves it with
    a real two-part boundary rather than assuming it."""
    part_a = Polygon([(500000, 6000000), (500100, 6000000), (500100, 6000100), (500000, 6000100)])
    part_b = Polygon([(501000, 6001000), (501100, 6001000), (501100, 6001100), (501000, 6001100)])
    multi_boundary = MultiPolygon([part_a, part_b])

    shp_dir = tmp_path / "multi_boundary_shp"
    shp_dir.mkdir()
    gpd.GeoDataFrame({"n": ["target"]}, geometry=[multi_boundary], crs=f"EPSG:{EPSG}").to_file(
        shp_dir / "boundary.shp"
    )
    layer = GisLayer(
        id=None, project="Puruni 3 Blocks", purpose="block", kind="vector",
        file_path="multi_boundary_shp/boundary.shp", display_name="Multi-part target boundary",
        epsg_code=EPSG, geometry_type="MultiPolygon", uploaded_at=dt.datetime.now(),
    )
    repo = _repo_with_pits(tmp_path, [
        ("PRN001", 500050, 6000050),  # inside part A
        ("PRN002", 501050, 6001050),  # inside part B
        ("PRN003", 502000, 6002000),  # in neither part -- must be excluded
        ("PRN004", 500550, 6000550),  # in the gap BETWEEN the two parts -- must be excluded
    ])

    kept = pits_in_boundary(repo, "Puruni 3 Blocks", layer, tmp_path)
    assert sorted(p.pit_id for p in kept) == ["PRN001", "PRN002"]

    centers = generate_block_grid(layer, tmp_path, target_epsg=EPSG, block_size_m=BLOCK_SIZE_M)
    assert len(centers) == 2 * 25  # 100m/20m = 5x5 blocks in EACH of the two disjoint 100m x 100m parts
    # no block center falls in the empty gap between the two parts
    assert all((500000 <= x <= 500100 and 6000000 <= y <= 6000100) or
               (501000 <= x <= 501100 and 6001000 <= y <= 6001100) for x, y in centers)


def test_samples_from_pits_excludes_overburden_and_keeps_only_significant_interval(tmp_path):
    repo = _repo_with_pits(tmp_path, [("PRN001", 500050, 6000050)])
    pit = repo.get_pit("PRN001")
    samples = samples_from_pits(repo, [pit])
    assert len(samples) == 1
    s = samples[0]
    assert s.pit_id == "PRN001"
    assert s.grade_g_m3 == pytest.approx(0.5)  # au_weight(0.5) / box_volume(80*0.1/8 = 1.0)


def test_generate_block_grid_stays_inside_the_boundary_and_is_20m_spaced(tmp_path):
    layer = _boundary_layer(tmp_path)
    centers = generate_block_grid(layer, tmp_path, target_epsg=EPSG, block_size_m=BLOCK_SIZE_M)
    assert len(centers) == 25  # 100m / 20m = 5, 5x5 grid
    xs = sorted({round(x, 3) for x, _ in centers})
    assert xs[1] - xs[0] == pytest.approx(BLOCK_SIZE_M)


def test_estimate_target_end_to_end_produces_a_classified_block_model(tmp_path):
    # A denser cluster of pits so the GA has real structure to fit and
    # several blocks get >= 2 samples within the 25m search radius.
    coords = [
        (f"PRN{i:03d}", 500010 + (i % 5) * 20, 6000010 + (i // 5) * 20)
        for i in range(1, 16)
    ]
    repo = _repo_with_pits(tmp_path, coords)
    layer = _boundary_layer(tmp_path)
    layer_id = repo.add_gis_layer(layer)
    repo.create_mre_target(target := MreTarget(
        target_id="TGT1", project="Puruni 3 Blocks", boundary_layer_id=layer_id,
        dilution_pct=10.0, specific_gravity=1.35, created_at=dt.datetime.now(),
    ))

    result = estimate_target(repo, target, layer, tmp_path)
    assert result.n_pits == 15
    assert result.n_samples == 15
    assert len(result.blocks) > 0
    for b in result.blocks:
        assert b.classification in ("Measured", "Indicated", "Inferred")
        assert b.diluted_grade_g_m3 < b.grade_g_m3  # dilution always reduces grade
        assert b.volume_m3 > 0
        assert b.tonnage_t > 0
        assert b.resource_oz >= 0

    repo.save_target_estimation("TGT1", result.variogram, result.blocks)
    stored = repo.get_mre_target("TGT1")
    assert stored.estimated_at is not None
    assert stored.variogram_model == result.variogram.model
    assert len(repo.get_mre_target_blocks("TGT1")) == len(result.blocks)


def test_estimate_target_raises_when_too_few_samples_fall_in_the_boundary(tmp_path):
    repo = _repo_with_pits(tmp_path, [("PRN001", 500050, 6000050)])
    layer = _boundary_layer(tmp_path)
    layer_id = repo.add_gis_layer(layer)
    repo.create_mre_target(target := MreTarget(
        target_id="TGT1", project="Puruni 3 Blocks", boundary_layer_id=layer_id,
        dilution_pct=10.0, specific_gravity=1.35, created_at=dt.datetime.now(),
    ))
    with pytest.raises(GisError, match="only 1 enriched interval sample"):
        estimate_target(repo, target, layer, tmp_path)


@pytest.mark.parametrize("value", [7.9, 12.1])
def test_validate_dilution_pct_rejects_outside_8_to_12_percent(value):
    with pytest.raises(ValueError, match="8-12%"):
        validate_dilution_pct(value)


@pytest.mark.parametrize("value", [1.19, 1.51])
def test_validate_specific_gravity_rejects_outside_1_2_to_1_5(value):
    with pytest.raises(ValueError, match="1.2-1.5"):
        validate_specific_gravity(value)
