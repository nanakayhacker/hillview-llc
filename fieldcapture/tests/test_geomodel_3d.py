"""
Item 5 of the gempy-based 3D drillhole overhaul (core/geomodel_3d.py).

`extract_ore_zone_surface_points` is tested with a real Repository and
real IntervalInput rows -- no gempy involved, so these also run on
Android-shaped environments. `build_ore_zone_wireframe` is tested
end-to-end against a real, small, synthetic 3x3 pit grid with a known
top-of-ore / base-of-ore depth, through the real gempy library -- the
one the directive supplied -- not a mock.
"""
import datetime as dt

import pytest

from core.geomodel_3d import (
    MIN_PITS_PER_SURFACE,
    build_ore_zone_wireframe,
    extract_ore_zone_surface_points,
)
from core.models import IntervalInput, PitHeader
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
