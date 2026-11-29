import pytest

from core.intercepts import compute_pit_intercepts
from core.models import IntervalInput


def _to_interval(row: dict, seq: int) -> IntervalInput:
    return IntervalInput(
        pit_id=row["PIT ID"],
        seq=seq,
        from_m=row["FROM"],
        to_m=row["TO"],
        lithology=row["LITHOLOGY"],
        color=row["COLOR"],
        zone=row["ZONE"],
        headpan_count=row["No. of Headpan"],
        au_weight_g=row["Au WEIGHT (g)"],
    )


def test_prn001_composite_stops_at_the_ore_saprock_boundary(pits_data_for_pit):
    """On Module 1's own grades (headpan-derived Box Volume -- see the
    intercepts.py docstring for why this deliberately does not chase
    `13072026_Significant_Intersections.xlsx`'s own numbers, which use a
    different, flat "Measured Volume" convention for the same physical
    interval): PRN001's real rows are
      0.6-1.2  ORE  grade 0.040976  (below 0.09)
      1.2-1.85 ORE  grade 0.069091  (below 0.09)
      1.85-2.5 ORE  grade 0.140909  (the seed, above 0.09)
      2.5-3.0  SAPROCK grade 0.048  (below 0.09, AND a different zone)
    Composite must grow from the seed into 1.2-1.85 (two-row average
    0.105, still >= cutoff), but stop before 0.6-1.2 (three-row average
    0.0787, below cutoff and the 0.6 m gap is too wide to bridge), and
    must never cross into the SAPROCK row regardless of volume.
    """
    rows = pits_data_for_pit("PRN001")
    intervals = [_to_interval(r, i) for i, r in enumerate(rows, start=1)]

    intercepts = compute_pit_intercepts("PRN001", intervals, cutoff_g_m3=0.09)

    assert len(intercepts) == 1
    intercept = intercepts[0]
    assert intercept.from_m == pytest.approx(1.2)
    assert intercept.to_m == pytest.approx(2.5)
    assert intercept.total_thickness_m == pytest.approx(1.3)
    assert intercept.average_grade_g_m3 == pytest.approx(0.105, abs=1e-9)


def test_prn002_does_not_qualify_under_the_new_0_09_cutoff(pits_data_for_pit):
    """Honesty check: PRN002's historical "2 m @ 0.04 g/m3" entry was
    produced under a different (lower) cutoff than the one now specified.
    None of its interval grades reach 0.09, so the new automatic engine
    correctly reports no significant intercept for it -- this is the
    expected, documented divergence, not a bug."""
    rows = pits_data_for_pit("PRN002")
    intervals = [_to_interval(r, i) for i, r in enumerate(rows, start=1)]

    intercepts = compute_pit_intercepts("PRN002", intervals, cutoff_g_m3=0.09)
    assert intercepts == []


def test_no_qualifying_interval_returns_empty_list():
    intervals = [
        IntervalInput(
            pit_id="X", seq=1, from_m=0, to_m=1, lithology="GRAVEL", color="BR", zone="ORE",
            headpan_count=10, au_weight_g=0.001,
        )
    ]
    assert compute_pit_intercepts("X", intervals) == []


def test_fully_barren_interval_is_bridged_over_when_short_enough():
    """Synthetic case mirroring PRN002's real shape, but recalibrated so
    the flanking groups DO clear the 0.09 cutoff -- confirms the bridging
    mechanism itself (not just the cutoff test) actually works."""
    intervals = [
        IntervalInput(pit_id="X", seq=1, from_m=0.0, to_m=0.5, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=100, au_weight_g=0.1125),  # grade 0.1125*8/... -> box_vol=100*0.1/8=1.25, grade=0.09
        IntervalInput(pit_id="X", seq=2, from_m=0.5, to_m=1.0, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=8, au_weight_g=0.00001),  # barren bridge, thickness 0.5m
        IntervalInput(pit_id="X", seq=3, from_m=1.0, to_m=1.5, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=100, au_weight_g=0.1125),
    ]
    intercepts = compute_pit_intercepts("X", intervals, cutoff_g_m3=0.09, max_bridge_m=0.5)
    assert len(intercepts) == 1
    intercept = intercepts[0]
    # the bridged interval's thickness must NOT appear in the total
    assert intercept.total_thickness_m == pytest.approx(1.0)
    assert intercept.from_m == pytest.approx(0.0)
    assert intercept.to_m == pytest.approx(1.5)
