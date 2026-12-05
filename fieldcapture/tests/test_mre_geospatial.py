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
from core.geomodel_3d import OreZoneWireframe
from core.models import GisLayer, IntervalInput, MreTarget, PitHeader
from core.mre_geospatial import (
    BLOCK_SIZE_M,
    SUB_BLOCK_RELIEF_THRESHOLD_M,
    SUB_BLOCK_SIZE_M,
    _expand_block_centers_with_subblocking,
    _top_ore_relief_m,
    estimate_target,
    export_target_blocks_shapefile,
    generate_block_grid,
    pits_in_boundary,
    samples_from_pits,
    validate_block_size_m,
    validate_dilution_pct,
    validate_ga_config,
    validate_max_search_radius_m,
    validate_specific_gravity,
    validate_variogram_model_choice,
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


def test_samples_from_pits_composites_sub_length_intervals_within_one_intercept(tmp_path):
    """Hand-verified compositing: three 0.5m intervals of grade 0.10,
    0.20, 0.30 g/m3 (all well above the 0.09 cutoff, so they form a
    single 1.5m significant intercept) composited at the default 1.0m
    length -- the first two (0.5+0.5=1.0m, hitting the target length
    exactly) combine to (0.10*0.5 + 0.20*0.5) / 1.0 = 0.15 g/m3; the
    third (0.5m, the run's own leftover) stands alone at 0.30 g/m3.
    Au Weight is reverse-engineered from the desired grade via
    `grade = au_weight / box_volume`, box_volume = headpans*0.1/8 =
    80*0.1/8 = 1.0 m3, so au_weight_g == grade_g_m3 directly here."""
    repo = Repository(":memory:")
    repo.add_project("Puruni 3 Blocks", "PRN")
    repo.set_project_epsg_code("Puruni 3 Blocks", EPSG)
    repo.add_prospect("J87-1", "Puruni 3 Blocks")
    repo.create_pit(PitHeader(
        pit_id="PRN900", project="Puruni 3 Blocks", prospect="J87-1", max_depth_m=1.5, planned_intervals=3,
        easting=500050, northing=6000050, rl=100.0, logger="Test", date=dt.date(2026, 1, 1),
        landform="alluvial", comments="washing completed",
    ))
    for seq, (from_m, to_m, grade) in enumerate([(0.0, 0.5, 0.10), (0.5, 1.0, 0.20), (1.0, 1.5, 0.30)], start=1):
        repo.save_interval(IntervalInput(
            pit_id="PRN900", seq=seq, from_m=from_m, to_m=to_m, lithology="GRAVEL", color="YE", zone="ORE",
            headpan_count=80, au_weight_g=grade,
        ))

    pit = repo.get_pit("PRN900")
    samples = samples_from_pits(repo, [pit])
    assert len(samples) == 2
    grades = sorted(s.grade_g_m3 for s in samples)
    assert grades[0] == pytest.approx(0.15)
    assert grades[1] == pytest.approx(0.30)
    thicknesses = sorted(s.thickness_m for s in samples)
    assert thicknesses == pytest.approx([0.5, 1.0])


def test_samples_from_pits_never_composites_across_two_disjoint_intercepts(tmp_path):
    """Two separate significant intercepts in the same pit (a barren
    gap in between, below cutoff) must never have their own intervals
    combined into one composite that bridges the gap -- compositing
    only ever runs within one intercept's own contiguous run."""
    repo = Repository(":memory:")
    repo.add_project("Puruni 3 Blocks", "PRN")
    repo.set_project_epsg_code("Puruni 3 Blocks", EPSG)
    repo.add_prospect("J87-1", "Puruni 3 Blocks")
    repo.create_pit(PitHeader(
        pit_id="PRN901", project="Puruni 3 Blocks", prospect="J87-1", max_depth_m=4.0, planned_intervals=3,
        easting=500050, northing=6000050, rl=100.0, logger="Test", date=dt.date(2026, 1, 1),
        landform="alluvial", comments="washing completed",
    ))
    # First intercept: one 0.5m ore interval, grade 0.5 (above cutoff).
    repo.save_interval(IntervalInput(
        pit_id="PRN901", seq=1, from_m=0.0, to_m=0.5, lithology="GRAVEL", color="YE", zone="ORE",
        headpan_count=80, au_weight_g=0.5,
    ))
    # A barren saprock interval (its own zone, well below cutoff) separates the two intercepts.
    repo.save_interval(IntervalInput(
        pit_id="PRN901", seq=2, from_m=0.5, to_m=3.0, lithology="SAPROCK", color="GY", zone="SAPROCK",
        headpan_count=80, au_weight_g=0.0,
    ))
    # Second intercept: one 0.5m ore interval, grade 0.6 (above cutoff).
    repo.save_interval(IntervalInput(
        pit_id="PRN901", seq=3, from_m=3.0, to_m=3.5, lithology="GRAVEL", color="YE", zone="ORE",
        headpan_count=80, au_weight_g=0.6,
    ))

    pit = repo.get_pit("PRN901")
    intercepts = repo.get_intercepts("PRN901")
    assert len(intercepts) == 2  # confirms the fixture itself produced two disjoint intercepts, not one

    samples = samples_from_pits(repo, [pit])
    # Each 0.5m interval stays its own composite (below the 1.0m default length,
    # but with nothing else in its own intercept to combine with) -- never merged
    # with the other intercept's own interval despite both being 0.5m.
    assert len(samples) == 2
    grades = sorted(s.grade_g_m3 for s in samples)
    assert grades == pytest.approx([0.5, 0.6])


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


def test_estimate_target_with_secondary_analytes_distance_weights_them_onto_every_block(tmp_path):
    """Feature 1: `secondary_analytes`/`factors` are additive/optional --
    every block still gets a real kriged Au grade exactly as before,
    plus an IDW-distance-weighted secondary grade (NOT independently
    kriged -- a documented simplification, see `estimate_target`'s own
    docstring) and, with factors configured, a real AuEq."""
    coords = [
        (f"PRN{i:03d}", 500010 + (i % 5) * 20, 6000010 + (i // 5) * 20)
        for i in range(1, 16)
    ]
    repo = _repo_with_pits(tmp_path, coords)
    for pit_id, _, _ in coords:
        # seq=2 is each pit's own ORE interval (see _repo_with_pits) --
        # the one inside its significant intercept.
        repo.save_interval_secondary_grades(pit_id, seq=2, grades={"Ag": 8.0})
    layer = _boundary_layer(tmp_path)
    layer_id = repo.add_gis_layer(layer)
    repo.create_mre_target(target := MreTarget(
        target_id="TGT1", project="Puruni 3 Blocks", boundary_layer_id=layer_id,
        dilution_pct=10.0, specific_gravity=1.35, created_at=dt.datetime.now(),
    ))

    from core.metal_equivalent import MetalEquivalentFactor

    factors = [MetalEquivalentFactor(analyte="Ag", price_ratio_to_au=0.02, recovery_ratio_to_au=0.9)]
    result = estimate_target(repo, target, layer, tmp_path, secondary_analytes=["Ag"], factors=factors)
    assert len(result.blocks) > 0
    for b in result.blocks:
        assert "Ag" in b.secondary_grades_g_m3
        assert b.secondary_grades_g_m3["Ag"] == pytest.approx(8.0)
        assert b.au_eq_grade_g_m3 is not None
        assert b.au_eq_grade_g_m3 == pytest.approx(b.diluted_grade_g_m3 + 8.0 * 0.02 * 0.9)

    repo.save_target_estimation("TGT1", result.variogram, result.blocks)
    stored_blocks = repo.get_mre_target_blocks("TGT1")
    assert len(stored_blocks) == len(result.blocks)
    for b in stored_blocks:
        assert b.secondary_grades_g_m3 == pytest.approx({"Ag": 8.0})
        assert b.au_eq_grade_g_m3 is not None


def test_estimate_target_without_secondary_analytes_leaves_the_new_fields_at_their_defaults(tmp_path):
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
    for b in result.blocks:
        assert b.secondary_grades_g_m3 == {}
        assert b.au_eq_grade_g_m3 is None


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


def test_validate_variogram_model_choice_rejects_an_unknown_model():
    validate_variogram_model_choice("exponential")  # a real choice does not raise
    with pytest.raises(ValueError, match="spherical"):
        validate_variogram_model_choice("linear")


@pytest.mark.parametrize("value", [4.9, 100.1])
def test_validate_block_size_m_rejects_outside_its_sane_bound(value):
    with pytest.raises(ValueError, match="5-100"):
        validate_block_size_m(value)


@pytest.mark.parametrize("value", [4.9, 200.1])
def test_validate_max_search_radius_m_rejects_outside_its_sane_bound(value):
    with pytest.raises(ValueError, match="5-200"):
        validate_max_search_radius_m(value)


def test_validate_ga_config_rejects_an_unreasonable_population_or_generations():
    validate_ga_config(40, 60)  # the real default does not raise
    with pytest.raises(ValueError, match="10-500"):
        validate_ga_config(5, 60)
    with pytest.raises(ValueError, match="10-500"):
        validate_ga_config(40, 5000)


def _dense_pit_coords(n: int = 15) -> list[tuple[str, float, float]]:
    return [(f"PRN{i:03d}", 500010 + (i % 5) * 20, 6000010 + (i // 5) * 20) for i in range(1, n + 1)]


def test_estimate_target_uses_the_targets_own_stored_parameters_by_default(tmp_path):
    """The whole point of making these editable: a target's own stored
    `variogram_model_choice`/`block_size_m`/etc are what actually gets
    used when `estimate_target` is called with no explicit overrides --
    exactly how the real webapp route calls it."""
    repo = _repo_with_pits(tmp_path, _dense_pit_coords())
    layer = _boundary_layer(tmp_path)
    layer_id = repo.add_gis_layer(layer)
    repo.create_mre_target(target := MreTarget(
        target_id="TGT1", project="Puruni 3 Blocks", boundary_layer_id=layer_id,
        dilution_pct=10.0, specific_gravity=1.35, created_at=dt.datetime.now(),
        variogram_model_choice="exponential", block_size_m=50.0, max_search_radius_m=25.0,
    ))

    result = estimate_target(repo, target, layer, tmp_path)
    assert result.variogram.model == "exponential"
    # 100m boundary / 50m blocks -> a 2x2 grid of candidate centres (<= 4 blocks),
    # a real, observably different outcome from the 20m default's up-to-25 blocks.
    assert len(result.blocks) <= 4


def test_estimate_target_explicit_overrides_win_over_the_targets_own_stored_parameters(tmp_path):
    repo = _repo_with_pits(tmp_path, _dense_pit_coords())
    layer = _boundary_layer(tmp_path)
    layer_id = repo.add_gis_layer(layer)
    repo.create_mre_target(target := MreTarget(
        target_id="TGT1", project="Puruni 3 Blocks", boundary_layer_id=layer_id,
        dilution_pct=10.0, specific_gravity=1.35, created_at=dt.datetime.now(),
        variogram_model_choice="spherical", block_size_m=20.0, max_search_radius_m=25.0,
    ))

    result = estimate_target(repo, target, layer, tmp_path, model_name="gaussian", block_size_m=50.0)
    assert result.variogram.model == "gaussian"
    assert len(result.blocks) <= 4


def test_export_target_blocks_shapefile_round_trips_a_real_square_polygon_block_model(tmp_path):
    repo = _repo_with_pits(tmp_path, _dense_pit_coords())
    layer = _boundary_layer(tmp_path)
    layer_id = repo.add_gis_layer(layer)
    repo.create_mre_target(target := MreTarget(
        target_id="TGT1", project="Puruni 3 Blocks", boundary_layer_id=layer_id,
        dilution_pct=10.0, specific_gravity=1.35, created_at=dt.datetime.now(),
    ))
    result = estimate_target(repo, target, layer, tmp_path)
    repo.save_target_estimation("TGT1", result.variogram, result.blocks)
    stored_target = repo.get_mre_target("TGT1")

    zip_path = export_target_blocks_shapefile(repo, stored_target, tmp_path, tmp_path / "out")
    assert zip_path.exists()
    assert zip_path.suffix == ".zip"

    import zipfile

    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        assert any(n.endswith(".shp") for n in names)
        assert any(n.endswith(".shx") for n in names)
        assert any(n.endswith(".dbf") for n in names)
        assert any(n.endswith(".prj") for n in names)
        zf.extractall(tmp_path / "extracted")

    shp_files = list((tmp_path / "extracted").glob("*.shp"))
    assert len(shp_files) == 1
    read_back = gpd.read_file(shp_files[0])
    expected_blocks = repo.get_mre_target_blocks("TGT1")
    assert len(read_back) == len(expected_blocks)
    assert read_back.crs.to_epsg() == EPSG

    # every feature is a real BLOCK_SIZE_M x BLOCK_SIZE_M square.
    for geom in read_back.geometry:
        assert geom.geom_type == "Polygon"
        assert geom.area == pytest.approx(BLOCK_SIZE_M ** 2, rel=1e-6)

    # attributes round-trip real values, not placeholders.
    first = expected_blocks[0]
    match = read_back[read_back["target_id"] == "TGT1"].iloc[0]
    assert match["n_samples"] in {b.n_samples_used for b in expected_blocks}
    assert match["class"] in {"Measured", "Indicated", "Inferred"}


def test_mre_targets_table_migrates_cleanly_from_the_old_pre_editable_params_schema(tmp_path):
    """A real on-disk database created BEFORE this feature existed has
    an `mre_targets` table with none of the five new editable-parameter
    columns. `Repository.__init__`'s own `_migrate_existing_tables`
    must add them (with the same defaults a fresh database gets from
    schema.sql) without losing any existing row, never raising on an
    old on-device database."""
    import sqlite3

    db_path = tmp_path / "old_style.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """CREATE TABLE mre_targets (
               target_id         TEXT PRIMARY KEY,
               project           TEXT NOT NULL,
               boundary_layer_id INTEGER NOT NULL,
               dilution_pct      REAL NOT NULL,
               specific_gravity  REAL NOT NULL,
               variogram_model   TEXT,
               nugget            REAL,
               sill              REAL,
               range_m           REAL,
               anisotropy_ratio  REAL,
               azimuth_deg       REAL,
               created_at        TEXT NOT NULL,
               estimated_at      TEXT
           )"""
    )
    conn.execute(
        "INSERT INTO mre_targets (target_id, project, boundary_layer_id, dilution_pct, specific_gravity, created_at) "
        "VALUES ('OLD1', 'Some Project', 1, 10.0, 1.35, '2026-01-01T00:00:00')"
    )
    conn.commit()
    conn.close()

    repo = Repository(str(db_path))
    target = repo.get_mre_target("OLD1")
    assert target is not None  # the pre-existing row survived the migration
    assert target.target_id == "OLD1"
    assert target.variogram_model_choice == "spherical"
    assert target.block_size_m == 20.0
    assert target.max_search_radius_m == 25.0
    assert target.ga_population_size == 40
    assert target.ga_generations == 60


def test_export_target_blocks_shapefile_raises_when_the_target_has_not_been_estimated(tmp_path):
    repo = _repo_with_pits(tmp_path, [("PRN001", 500050, 6000050)])
    layer = _boundary_layer(tmp_path)
    layer_id = repo.add_gis_layer(layer)
    repo.create_mre_target(target := MreTarget(
        target_id="TGT1", project="Puruni 3 Blocks", boundary_layer_id=layer_id,
        dilution_pct=10.0, specific_gravity=1.35, created_at=dt.datetime.now(),
    ))
    with pytest.raises(GisError, match="not been estimated yet"):
        export_target_blocks_shapefile(repo, target, tmp_path, tmp_path / "out")


def test_estimate_target_falls_back_to_plain_block_size_without_a_wireframe(tmp_path):
    """Every pit in `_repo_with_pits` logs ORE but never any bedrock
    zone below it (no SAPROLITE/SAPROCK interval) -- so
    `core.geomodel_3d.build_ore_zone_wireframe` can never fit a
    base-of-ore surface here, and `estimate_target` must fall back to
    today's plain, uniform BLOCK_SIZE_M for every block -- the real,
    by-construction no-op the directive asked for when gempy/the
    wireframe is unavailable, not a separate, possibly-divergent code
    path."""
    coords = [(f"PRN{i:03d}", 500010 + (i % 5) * 20, 6000010 + (i // 5) * 20) for i in range(1, 16)]
    repo = _repo_with_pits(tmp_path, coords)
    layer = _boundary_layer(tmp_path)
    layer_id = repo.add_gis_layer(layer)
    repo.create_mre_target(target := MreTarget(
        target_id="TGT2", project="Puruni 3 Blocks", boundary_layer_id=layer_id,
        dilution_pct=10.0, specific_gravity=1.35, created_at=dt.datetime.now(),
    ))

    result = estimate_target(repo, target, layer, tmp_path)
    assert len(result.blocks) > 0
    assert all(b.block_size_m == pytest.approx(BLOCK_SIZE_M) for b in result.blocks)


def test_mre_target_blocks_table_migrates_cleanly_with_block_top_rl_column(tmp_path):
    """A real on-disk database created before `block_top_rl` existed --
    even one already past the sub-blocking-era `block_size_m` column --
    must gain `block_top_rl` (defaulted to 0.0, an explicit migration
    placeholder, never a real elevation) without losing any existing
    row, the same standard the pre-editable-params `mre_targets`
    migration test above already holds this database to."""
    import sqlite3

    db_path = tmp_path / "pre_block_top_rl.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE mre_targets (
            target_id TEXT PRIMARY KEY, project TEXT NOT NULL, boundary_layer_id INTEGER NOT NULL,
            dilution_pct REAL NOT NULL, specific_gravity REAL NOT NULL, created_at TEXT NOT NULL
        );
        CREATE TABLE mre_target_blocks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            target_id TEXT NOT NULL, block_x REAL NOT NULL, block_y REAL NOT NULL,
            block_size_m REAL NOT NULL DEFAULT 20.0, grade_g_m3 REAL NOT NULL, diluted_grade_g_m3 REAL NOT NULL,
            kriging_variance REAL NOT NULL, n_samples_used INTEGER NOT NULL, thickness_m REAL NOT NULL,
            volume_m3 REAL NOT NULL, tonnage_t REAL NOT NULL, resource_oz REAL NOT NULL, classification TEXT NOT NULL
        );
        """
    )
    conn.execute(
        "INSERT INTO mre_targets (target_id, project, boundary_layer_id, dilution_pct, specific_gravity, created_at) "
        "VALUES ('OLD1', 'Some Project', 1, 10.0, 1.35, '2026-01-01T00:00:00')"
    )
    conn.execute(
        "INSERT INTO mre_target_blocks (target_id, block_x, block_y, block_size_m, grade_g_m3, diluted_grade_g_m3, "
        "kriging_variance, n_samples_used, thickness_m, volume_m3, tonnage_t, resource_oz, classification) "
        "VALUES ('OLD1', 500010.0, 6000010.0, 20.0, 0.4, 0.36, 0.01, 5, 3.0, 1200.0, 1600.0, 13.8, 'Inferred')"
    )
    conn.commit()
    conn.close()

    repo = Repository(str(db_path))
    blocks = repo.get_mre_target_blocks("OLD1")
    assert len(blocks) == 1
    assert blocks[0].block_top_rl == 0.0  # the documented migration placeholder, not a fabricated elevation
    assert blocks[0].block_x == pytest.approx(500010.0)  # the pre-existing row itself survived intact


def test_estimate_target_falls_back_to_pit_collar_rl_without_a_wireframe(tmp_path):
    """The same no-bedrock-logged fixture as the sub-blocking fallback
    test above, but checking the OTHER real fallback this gap-fix
    added: with no gempy wireframe to sample, every block's own
    `block_top_rl` must come from IDW-ing its own nearby pit collars'
    real RL (every pit here is `rl=100.0`) -- never a fabricated
    elevation, and never silently 0.0."""
    coords = [(f"PRN{i:03d}", 500010 + (i % 5) * 20, 6000010 + (i // 5) * 20) for i in range(1, 16)]
    repo = _repo_with_pits(tmp_path, coords)
    layer = _boundary_layer(tmp_path)
    layer_id = repo.add_gis_layer(layer)
    repo.create_mre_target(target := MreTarget(
        target_id="TGT5", project="Puruni 3 Blocks", boundary_layer_id=layer_id,
        dilution_pct=10.0, specific_gravity=1.35, created_at=dt.datetime.now(),
    ))

    result = estimate_target(repo, target, layer, tmp_path)
    assert len(result.blocks) > 0
    assert all(b.block_top_rl == pytest.approx(100.0) for b in result.blocks)


def _repo_with_pits_and_bedrock(tmp_path, pit_coords: list[tuple[str, float, float]]) -> Repository:
    """Like `_repo_with_pits`, but every pit also logs a real SAPROCK
    interval below its own ORE -- enough real top-of-ore/base-of-ore
    contact data (see core/geomodel_3d.py) for a real gempy wireframe
    to fit from, which `_repo_with_pits` on its own deliberately never
    gives."""
    repo = Repository(":memory:")
    repo.add_project("Puruni 3 Blocks", "PRN")
    repo.set_project_epsg_code("Puruni 3 Blocks", EPSG)
    repo.add_prospect("J87-1", "Puruni 3 Blocks")
    for pit_id, easting, northing in pit_coords:
        repo.create_pit(PitHeader(
            pit_id=pit_id, project="Puruni 3 Blocks", prospect="J87-1", max_depth_m=6.0, planned_intervals=3,
            easting=easting, northing=northing, rl=100.0, logger="Test", date=dt.date(2026, 1, 1),
            landform="alluvial", comments="washing completed",
        ))
        repo.save_interval(IntervalInput(
            pit_id=pit_id, seq=1, from_m=0, to_m=2, lithology="TOPSOIL", color="BR", zone="OVERBURDEN",
            headpan_count=80, au_weight_g=0.0,
        ))
        repo.save_interval(IntervalInput(
            pit_id=pit_id, seq=2, from_m=2, to_m=5, lithology="GRAVEL", color="YE", zone="ORE",
            headpan_count=80, au_weight_g=1.5,
        ))
        repo.save_interval(IntervalInput(
            pit_id=pit_id, seq=3, from_m=5, to_m=6, lithology="SAPROCK", color="GR", zone="SAPROCK",
            headpan_count=80, au_weight_g=0.0,
        ))
    return repo


def test_estimate_target_samples_block_top_rl_from_a_real_gempy_wireframe_when_one_fits():
    """With real top-of-ore (depth 2.0m, collar RL 100 -> RL 98) and
    base-of-ore (depth 5.0m -> RL 95) contacts logged at every pit on a
    3x4 grid (the same known-geology construction
    `tests/test_geomodel_3d.py`'s own 3x3 grid test hand-verifies), a
    real gempy wireframe fits, and every block's own `block_top_rl`
    must come from SAMPLING that wireframe's own top-of-ore surface --
    close to the known real RL 98, not the raw pit collar RL 100 the
    no-wireframe fallback above would have used instead."""
    pytest.importorskip("gempy")
    import tempfile
    from pathlib import Path

    tmp_path = Path(tempfile.mkdtemp())
    coords = [(f"PRN{i:03d}", 500010 + (i % 4) * 20, 6000010 + (i // 4) * 20) for i in range(1, 13)]
    repo = _repo_with_pits_and_bedrock(tmp_path, coords)
    layer = _boundary_layer(tmp_path)
    layer_id = repo.add_gis_layer(layer)
    repo.create_mre_target(target := MreTarget(
        target_id="TGT6", project="Puruni 3 Blocks", boundary_layer_id=layer_id,
        dilution_pct=10.0, specific_gravity=1.35, created_at=dt.datetime.now(),
    ))

    result = estimate_target(repo, target, layer, tmp_path)
    assert len(result.blocks) > 0
    mean_top_rl = sum(b.block_top_rl for b in result.blocks) / len(result.blocks)
    # Within gempy's own real interpolation tolerance for this coarse a
    # grid (see test_geomodel_3d.py's own identical tolerance) -- never
    # asserted bit-exact, and clearly distinguishable from the raw
    # collar RL (100.0) the no-wireframe fallback would give instead.
    assert mean_top_rl == pytest.approx(98.0, abs=3.0)
    assert mean_top_rl != pytest.approx(100.0, abs=0.5)


# --- Item 6 (sub-blocking) -- pure, deterministic unit tests of the real
# sub-blocking math itself, independent of gempy/geopandas, against a
# hand-built OreZoneWireframe (never requiring a real gempy fit just to
# verify the geometry/thresholding logic is correct). ---


def _fake_wireframe(high_relief_block_center: tuple[float, float], low_relief_block_center: tuple[float, float]) -> OreZoneWireframe:
    hx, hy = high_relief_block_center
    lx, ly = low_relief_block_center
    top_vertices = [
        # High-relief block: top-of-ore z spans 90.0 -> 92.6 (2.6m, over threshold).
        (hx - 5, hy - 5, 90.0), (hx + 5, hy - 5, 91.3), (hx - 5, hy + 5, 91.9), (hx + 5, hy + 5, 92.6),
        # Low-relief block: top-of-ore z spans 88.0 -> 88.2 (0.2m, under threshold).
        (lx - 5, ly - 5, 88.0), (lx + 5, ly - 5, 88.1), (lx - 5, ly + 5, 88.15), (lx + 5, ly + 5, 88.2),
    ]
    return OreZoneWireframe(
        top_ore_vertices=top_vertices, top_ore_faces=[(0, 1, 2), (4, 5, 6)],
        base_ore_vertices=[(hx, hy, 80.0), (lx, ly, 80.0)], base_ore_faces=[(0, 1, 0)],
        n_pits_used=4,
    )


def test_top_ore_relief_m_measures_the_real_z_range_under_one_blocks_footprint():
    wireframe = _fake_wireframe(high_relief_block_center=(500010, 6000010), low_relief_block_center=(500050, 6000010))
    assert _top_ore_relief_m(wireframe, 500010, 6000010, half=10.0) == pytest.approx(2.6)
    assert _top_ore_relief_m(wireframe, 500050, 6000010, half=10.0) == pytest.approx(0.2)
    # Nothing nearby at all -- too few real vertices to judge relief from.
    assert _top_ore_relief_m(wireframe, 600000, 6100000, half=10.0) is None


def test_expand_block_centers_with_subblocking_splits_only_the_high_relief_block():
    high = (500010.0, 6000010.0)
    low = (500050.0, 6000010.0)
    wireframe = _fake_wireframe(high_relief_block_center=high, low_relief_block_center=low)

    out = _expand_block_centers_with_subblocking([high, low], wireframe)
    high_entries = [(x, y, s) for x, y, s in out if abs(x - high[0]) < BLOCK_SIZE_M and abs(y - high[1]) < BLOCK_SIZE_M]
    low_entries = [(x, y, s) for x, y, s in out if abs(x - low[0]) < BLOCK_SIZE_M and abs(y - low[1]) < BLOCK_SIZE_M]

    n_per_axis = int(BLOCK_SIZE_M / SUB_BLOCK_SIZE_M)
    assert len(high_entries) == n_per_axis * n_per_axis  # split into sub-blocks
    assert all(s == pytest.approx(SUB_BLOCK_SIZE_M) for _, _, s in high_entries)
    assert len(low_entries) == 1  # stayed one plain block
    assert low_entries[0][2] == pytest.approx(BLOCK_SIZE_M)

    # Real area conservation: the sub-blocked footprint covers EXACTLY
    # the same real ground area as the one parent block it replaced --
    # sub-blocking refines resolution, it never changes what ground the
    # estimate covers.
    total_sub_area = len(high_entries) * SUB_BLOCK_SIZE_M * SUB_BLOCK_SIZE_M
    assert total_sub_area == pytest.approx(BLOCK_SIZE_M * BLOCK_SIZE_M)

    # And the sub-block centres really do tile the parent block's own
    # footprint edge-to-edge, hand-verified against its own corner.
    xs = sorted({round(x, 6) for x, _, _ in high_entries})
    assert xs[0] == pytest.approx(high[0] - BLOCK_SIZE_M / 2 + SUB_BLOCK_SIZE_M / 2)
    assert xs[-1] == pytest.approx(high[0] + BLOCK_SIZE_M / 2 - SUB_BLOCK_SIZE_M / 2)


def test_expand_block_centers_with_subblocking_is_a_pure_no_op_without_a_wireframe():
    """The directive's own explicit fallback requirement: with no real
    wireframe (gempy unavailable, or too little real data to fit one),
    every block stays exactly its plain BLOCK_SIZE_M -- today's
    existing behaviour, unchanged."""
    centers = [(500010.0, 6000010.0), (500030.0, 6000010.0)]
    out = _expand_block_centers_with_subblocking(centers, wireframe=None)
    assert out == [(x, y, BLOCK_SIZE_M) for x, y in centers]


def test_expand_block_centers_with_subblocking_ignores_relief_at_or_below_threshold():
    """Relief exactly at `SUB_BLOCK_RELIEF_THRESHOLD_M` must NOT
    trigger sub-blocking (the real threshold is a strict `>`, a
    boundary a geologist reviewing this module's own real behaviour
    would want stated and tested, not left ambiguous)."""
    center = (500010.0, 6000010.0)
    wireframe = OreZoneWireframe(
        top_ore_vertices=[
            (center[0] - 5, center[1] - 5, 90.0), (center[0] + 5, center[1] + 5, 90.0 + SUB_BLOCK_RELIEF_THRESHOLD_M),
            (center[0] - 5, center[1] + 5, 90.5),
        ],
        top_ore_faces=[(0, 1, 2)], base_ore_vertices=[(center[0], center[1], 80.0)], base_ore_faces=[(0, 0, 0)],
        n_pits_used=2,
    )
    out = _expand_block_centers_with_subblocking([center], wireframe)
    assert out == [(center[0], center[1], BLOCK_SIZE_M)]
