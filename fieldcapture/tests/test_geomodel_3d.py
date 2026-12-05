"""
Item 5 of the gempy-based 3D drillhole overhaul (core/geomodel_3d.py),
plus the real 3D block-model "buildup" view added afterwards to close
the actual gap the user reported (a flat 2D block map and a 3D
wireframe with no blocks in it had never been combined).

`extract_ore_zone_surface_points` is tested with a real Repository and
real IntervalInput rows -- no gempy involved, so these also run on
Android-shaped environments. `build_ore_zone_wireframe` is tested
end-to-end against a real, small, synthetic 3x3 pit grid with a known
top-of-ore / base-of-ore depth, through the real gempy library -- the
one the directive supplied -- not a mock. `sample_mesh_z` and
`build_block_model_figure` are pure-Python/Plotly and need neither
gempy nor geopandas, so they are tested against hand-built meshes/
blocks, independent of either.
"""
import datetime as dt

import pytest

from core.geomodel_3d import (
    BLOCK_MODEL_CLASSIFICATION_COLORS,
    MIN_PITS_PER_SURFACE,
    OreZoneWireframe,
    build_block_model_figure,
    build_ore_zone_wireframe,
    extract_ore_zone_surface_points,
    sample_mesh_z,
    sample_wireframe_base_rl,
    sample_wireframe_top_rl,
)
from core.models import IntervalInput, MreTargetBlock, MreTargetShell, PitHeader
from db.repository import Repository


def _repo() -> Repository:
    repo = Repository(":memory:")
    repo.add_project("Puruni 3 Blocks", "PRN")
    repo.add_prospect("J87-1", "Puruni 3 Blocks")
    return repo


def _make_pit(
    repo: Repository, pit_id: str, easting: float, northing: float, rl: float = 100.0,
    dip_deg: float = -90.0, azimuth_deg: float = 0.0,
) -> None:
    repo.create_pit(PitHeader(
        pit_id=pit_id, project="Puruni 3 Blocks", prospect="J87-1", max_depth_m=6.0, planned_intervals=3,
        easting=easting, northing=northing, rl=rl, logger="Test", date=dt.date(2026, 1, 1),
        landform="alluvial", comments="washing completed", dip_deg=dip_deg, azimuth_deg=azimuth_deg,
    ))


def test_extract_ore_zone_surface_points_picks_the_first_ore_and_last_bedrock_contact():
    """Hand-verified: OVERBURDEN 0-2m, ORE 2-4m, CLAY (still above
    cutoff lithology but NOT a bedrock zone) 4-4.5m, ORE again
    4.5-5m, SAPROCK 5-6m. The top contact is the FIRST ore interval's
    own `from_m` (2.0), and the base contact is the LAST real
    ORE->bedrock transition's own `from_m` (5.0) -- the CLAY interval
    in between must not be mistaken for the unconformity."""
    repo = _repo()
    _make_pit(repo, "PRN001", easting=500010, northing=6000010)
    rows = [
        (1, 0.0, 2.0, "OVERBURDEN"), (2, 2.0, 4.0, "ORE"), (3, 4.0, 4.5, "CLAY"),
        (4, 4.5, 5.0, "ORE"), (5, 5.0, 6.0, "SAPROCK"),
    ]
    for seq, from_m, to_m, zone in rows:
        repo.save_interval(IntervalInput(
            pit_id="PRN001", seq=seq, from_m=from_m, to_m=to_m, lithology="GRAVEL", color="YE", zone=zone,
            headpan_count=80, au_weight_g=0.0 if zone != "ORE" else 0.4,
        ))

    top_points, base_points = extract_ore_zone_surface_points(repo, ["PRN001"])
    assert len(top_points) == 1
    assert len(base_points) == 1
    assert top_points[0].z == pytest.approx(100.0 - 2.0)  # RL 100, dip -90 (vertical) -> straight depth subtraction
    assert base_points[0].z == pytest.approx(100.0 - 5.0)


def test_extract_ore_zone_surface_points_excludes_a_pit_that_never_reached_bedrock():
    """A pit whose logging stops inside the ore (no SAPROLITE/SAPROCK
    interval below it) must contribute a top point but NO base point
    -- claiming an unconformity depth this pit's own field log never
    recorded would be dishonest, not a harmless approximation."""
    repo = _repo()
    _make_pit(repo, "PRN002", easting=500030, northing=6000030)
    repo.save_interval(IntervalInput(
        pit_id="PRN002", seq=1, from_m=0.0, to_m=2.0, lithology="TOPSOIL", color="BR", zone="OVERBURDEN",
        headpan_count=80, au_weight_g=0.0,
    ))
    repo.save_interval(IntervalInput(
        pit_id="PRN002", seq=2, from_m=2.0, to_m=4.0, lithology="GRAVEL", color="YE", zone="ORE",
        headpan_count=80, au_weight_g=0.4,
    ))

    top_points, base_points = extract_ore_zone_surface_points(repo, ["PRN002"])
    assert len(top_points) == 1
    assert len(base_points) == 0


def test_build_ore_zone_wireframe_returns_none_with_too_few_pits():
    """Fewer than `MIN_PITS_PER_SURFACE` pits contributing a contact
    point must return `None`, never a degenerate/fabricated surface --
    verified without importing gempy at all, since this must short-
    circuit before gempy is even touched."""
    repo = _repo()
    _make_pit(repo, "PRN001", easting=500010, northing=6000010)
    for seq, from_m, to_m, zone in [(1, 0.0, 2.0, "OVERBURDEN"), (2, 2.0, 4.0, "ORE"), (3, 4.0, 5.0, "SAPROCK")]:
        repo.save_interval(IntervalInput(
            pit_id="PRN001", seq=seq, from_m=from_m, to_m=to_m, lithology="GRAVEL", color="YE", zone=zone,
            headpan_count=80, au_weight_g=0.0 if zone != "ORE" else 0.4,
        ))
    assert MIN_PITS_PER_SURFACE >= 2
    assert build_ore_zone_wireframe(repo, ["PRN001"]) is None


def _nine_pit_grid_repo() -> Repository:
    """A real 3x3 grid of synthetic pits, 20m apart (this project's own
    real block spacing, core/mre_geospatial.py's BLOCK_SIZE_M), every
    one logging the SAME known geology: OVERBURDEN 0-2m, ORE 2-5m
    (top-of-ore depth 2.0m, known exactly), SAPROCK 5-6m (base-of-ore
    /unconformity depth 5.0m, known exactly) -- so a correctly-fitted
    gempy wireframe's own top/base surfaces must come back close to
    RL 98 and RL 95 respectively (collar RL 100, vertical holes)."""
    repo = _repo()
    pit_id = 0
    for gx in range(3):
        for gy in range(3):
            pit_id += 1
            _make_pit(repo, f"PRN{pit_id:03d}", easting=500000 + gx * 20, northing=6000000 + gy * 20)
            for seq, from_m, to_m, zone, grade in [
                (1, 0.0, 2.0, "OVERBURDEN", 0.0), (2, 2.0, 5.0, "ORE", 0.4), (3, 5.0, 6.0, "SAPROCK", 0.0),
            ]:
                repo.save_interval(IntervalInput(
                    pit_id=f"PRN{pit_id:03d}", seq=seq, from_m=from_m, to_m=to_m, lithology="GRAVEL", color="YE",
                    zone=zone, headpan_count=80, au_weight_g=grade,
                ))
    return repo


def test_build_ore_zone_wireframe_end_to_end_with_real_gempy():
    pytest.importorskip("gempy")
    repo = _nine_pit_grid_repo()
    pit_ids = [f"PRN{i:03d}" for i in range(1, 10)]

    wireframe = build_ore_zone_wireframe(repo, pit_ids)
    assert wireframe is not None
    assert wireframe.n_pits_used == 9
    assert len(wireframe.top_ore_vertices) > 0
    assert len(wireframe.base_ore_vertices) > 0
    assert len(wireframe.top_ore_faces) > 0
    assert len(wireframe.base_ore_faces) > 0

    # Every real face index must be a valid index into that surface's
    # own vertex list -- a real, checkable mesh, not just a vertex cloud.
    for faces, vertices in (
        (wireframe.top_ore_faces, wireframe.top_ore_vertices),
        (wireframe.base_ore_faces, wireframe.base_ore_vertices),
    ):
        max_index = max(i for face in faces for i in face)
        assert max_index < len(vertices)

    # The top surface must sit, on average, clearly above the base
    # surface -- and both near their own known real depths (top-of-ore
    # at collar RL 100 minus 2m = RL 98; base/unconformity at RL 95),
    # within gempy's own real interpolation tolerance for this coarse a
    # grid -- not asserting bit-exact equality, since an implicit
    # potential-field fit is not an exact interpolator away from its
    # own conditioning points' immediate neighbourhood.
    top_mean_z = sum(v[2] for v in wireframe.top_ore_vertices) / len(wireframe.top_ore_vertices)
    base_mean_z = sum(v[2] for v in wireframe.base_ore_vertices) / len(wireframe.base_ore_vertices)
    assert base_mean_z < top_mean_z
    assert top_mean_z == pytest.approx(98.0, abs=3.0)
    assert base_mean_z == pytest.approx(95.0, abs=3.0)

    # Every real vertex must fall within the pits' own bounding box
    # plus the module's own stated padding -- never wildly outside the
    # real drillhole data that constrained the fit.
    for vertices in (wireframe.top_ore_vertices, wireframe.base_ore_vertices):
        for x, y, _z in vertices:
            assert 500000 - 25 <= x <= 500040 + 25
            assert 6000000 - 25 <= y <= 6000040 + 25


# ----------------------------------------------------------------------
# The real 3D block-model "buildup" view: sample_mesh_z (pure barycentric
# interpolation, hand-verified against a known tilted plane) and
# build_block_model_figure (a real go.Figure, checked for the right
# number of Mesh3d traces/vertices for a known small block set). Needs
# neither gempy nor geopandas, so it is tested fully independently of
# both.
# ----------------------------------------------------------------------

# A single tilted triangle, hand-chosen so its own z at an interior
# point can be worked out independently of the function under test:
# vertices at (0,0,10), (10,0,10), (0,10,20) -- flat along the x-axis
# (both z=10) and rising along y (0 -> 20 over 10m).
_TILTED_TRIANGLE_VERTICES = [(0.0, 0.0, 10.0), (10.0, 0.0, 10.0), (0.0, 10.0, 20.0)]
_TILTED_TRIANGLE_FACES = [(0, 1, 2)]


def test_sample_mesh_z_barycentric_interpolation_matches_a_hand_worked_point():
    """At (2, 2): barycentric weights work out to w0=0.6, w1=0.2, w2=0.2
    (hand-derived from the real 2D barycentric formula, independently
    of `sample_mesh_z`'s own implementation) -> z = 0.6*10 + 0.2*10 +
    0.2*20 = 12.0 exactly."""
    z = sample_mesh_z(_TILTED_TRIANGLE_VERTICES, _TILTED_TRIANGLE_FACES, 2.0, 2.0)
    assert z == pytest.approx(12.0)


def test_sample_mesh_z_matches_vertices_at_the_vertices_themselves():
    for x, y, expected_z in _TILTED_TRIANGLE_VERTICES:
        assert sample_mesh_z(_TILTED_TRIANGLE_VERTICES, _TILTED_TRIANGLE_FACES, x, y) == pytest.approx(expected_z)


def test_sample_mesh_z_returns_none_outside_the_meshs_own_real_footprint():
    """A real, honest `None` -- never extrapolated or nearest-vertex
    guessed -- for a point the mesh's own triangle(s) do not cover."""
    assert sample_mesh_z(_TILTED_TRIANGLE_VERTICES, _TILTED_TRIANGLE_FACES, 100.0, 100.0) is None


def test_sample_wireframe_top_and_base_rl_dispatch_to_their_own_real_surface():
    wireframe = OreZoneWireframe(
        top_ore_vertices=_TILTED_TRIANGLE_VERTICES, top_ore_faces=_TILTED_TRIANGLE_FACES,
        base_ore_vertices=[(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (0.0, 10.0, 0.0)], base_ore_faces=[(0, 1, 2)],
        n_pits_used=2,
    )
    assert sample_wireframe_top_rl(wireframe, 2.0, 2.0) == pytest.approx(12.0)
    assert sample_wireframe_base_rl(wireframe, 2.0, 2.0) == pytest.approx(0.0)
    assert sample_wireframe_top_rl(wireframe, 1000.0, 1000.0) is None


def _block(block_x, block_y, block_top_rl, thickness_m=5.0, block_size_m=20.0,
           diluted_grade_g_m3=0.3, classification="Measured") -> MreTargetBlock:
    return MreTargetBlock(
        target_id="TGT1", block_x=block_x, block_y=block_y, grade_g_m3=diluted_grade_g_m3 * 1.1,
        diluted_grade_g_m3=diluted_grade_g_m3, kriging_variance=0.01, n_samples_used=5,
        thickness_m=thickness_m, volume_m3=block_size_m * block_size_m * thickness_m,
        tonnage_t=1000.0, resource_oz=10.0, classification=classification, block_size_m=block_size_m,
        block_top_rl=block_top_rl,
    )


def test_build_block_model_figure_with_no_blocks_is_a_real_empty_labelled_scene():
    fig = build_block_model_figure([], wireframe=None)
    assert len(fig.data) == 0
    assert "No blocks yet" in fig.layout.title.text


def test_build_block_model_figure_grade_mode_batches_every_block_into_one_mesh3d_trace():
    blocks = [_block(500010.0, 6000010.0, 98.0), _block(500030.0, 6000010.0, 97.0)]
    fig = build_block_model_figure(blocks, wireframe=None, color_by="grade")
    assert len(fig.data) == 1
    trace = fig.data[0]
    assert trace.type == "mesh3d"
    assert len(trace.x) == 8 * len(blocks)  # 8 real vertices per cuboid
    assert len(trace.i) == 12 * len(blocks)  # 12 real triangular faces per cuboid
    assert trace.intensitymode == "cell"
    assert len(trace.intensity) == len(trace.i)
    assert list(trace.intensity[:12]) == [blocks[0].diluted_grade_g_m3] * 12

    # Real geometry, not placeholder coordinates: block 0's own top face
    # sits at its own real block_top_rl, and its own real footprint half-
    # width around block_x/block_y.
    half = blocks[0].block_size_m / 2.0
    assert max(trace.z[0:8]) == pytest.approx(blocks[0].block_top_rl)
    assert min(trace.z[0:8]) == pytest.approx(blocks[0].block_top_rl - blocks[0].thickness_m)
    assert max(trace.x[0:8]) == pytest.approx(blocks[0].block_x + half)
    assert min(trace.x[0:8]) == pytest.approx(blocks[0].block_x - half)


def test_build_block_model_figure_classification_mode_groups_blocks_by_class():
    blocks = [
        _block(500010.0, 6000010.0, 98.0, classification="Measured"),
        _block(500030.0, 6000010.0, 97.0, classification="Measured"),
        _block(500050.0, 6000010.0, 96.0, classification="Inferred"),
    ]
    fig = build_block_model_figure(blocks, wireframe=None, color_by="classification")
    assert len(fig.data) == 2  # one trace per REAL classification present -- never one for "Indicated" (0 blocks)
    names = {trace.name for trace in fig.data}
    assert any(name.startswith("Measured") for name in names)
    assert any(name.startswith("Inferred") for name in names)
    measured_trace = next(t for t in fig.data if t.name.startswith("Measured"))
    assert measured_trace.color == BLOCK_MODEL_CLASSIFICATION_COLORS["Measured"]
    assert len(measured_trace.x) == 8 * 2  # the 2 real Measured blocks only


def test_build_block_model_figure_shell_mode_with_no_shells_configured_is_an_honest_empty_scene():
    blocks = [_block(500010.0, 6000010.0, 98.0, diluted_grade_g_m3=0.3)]
    fig = build_block_model_figure(blocks, wireframe=None, color_by="shell", shells=None)
    assert len(fig.data) == 0
    assert "No shells configured" in fig.layout.title.text


def test_build_block_model_figure_shell_mode_colours_each_block_by_its_highest_qualifying_shell():
    low_block = _block(500010.0, 6000010.0, 98.0, diluted_grade_g_m3=0.06)
    high_block = _block(500030.0, 6000010.0, 97.0, diluted_grade_g_m3=0.20)
    waste_block = _block(500050.0, 6000010.0, 96.0, diluted_grade_g_m3=0.01)
    shells = [
        MreTargetShell(id=1, target_id="TGT1", cutoff_g_m3=0.05, colour_hex="#ffcc00", label="Low grade"),
        MreTargetShell(id=2, target_id="TGT1", cutoff_g_m3=0.15, colour_hex="#cc0000", label="High grade"),
    ]
    fig = build_block_model_figure([low_block, high_block, waste_block], wireframe=None, color_by="shell", shells=shells)

    # One trace per shell that actually has qualifying blocks -- the waste
    # block (below even the lowest cutoff) is honestly left uncoloured,
    # never assigned a fabricated shell.
    assert len(fig.data) == 2
    high_trace = next(t for t in fig.data if t.name.startswith("High grade"))
    low_trace = next(t for t in fig.data if t.name.startswith("Low grade"))
    assert high_trace.color == "#cc0000"
    assert low_trace.color == "#ffcc00"
    # high_block clears BOTH cutoffs but is only counted once, under the
    # highest one it qualifies for.
    assert len(high_trace.x) == 8 * 1
    assert len(low_trace.x) == 8 * 1
    total_cuboids = (len(high_trace.x) + len(low_trace.x)) // 8
    assert total_cuboids == 2  # waste_block never appears in either trace


def test_build_block_model_figure_overlays_a_real_wireframe_when_given_one():
    blocks = [_block(500010.0, 6000010.0, 98.0)]
    wireframe = OreZoneWireframe(
        top_ore_vertices=_TILTED_TRIANGLE_VERTICES, top_ore_faces=_TILTED_TRIANGLE_FACES,
        base_ore_vertices=[(0.0, 0.0, 0.0), (10.0, 0.0, 0.0), (0.0, 10.0, 0.0)], base_ore_faces=[(0, 1, 2)],
        n_pits_used=2,
    )
    fig_without = build_block_model_figure(blocks, wireframe=None)
    fig_with = build_block_model_figure(blocks, wireframe=wireframe)
    assert len(fig_with.data) == len(fig_without.data) + 2  # the wireframe's own top + base surfaces
