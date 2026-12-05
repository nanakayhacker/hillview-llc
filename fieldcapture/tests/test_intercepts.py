import pytest

from core.intercepts import _pit_windows, compute_pit_intercepts, compute_secondary_intercept_grades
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
    """Honesty check: PRN002's historical "2 m @ 0.04 g/m³" entry was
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


def test_one_barren_horizon_is_bridged_over():
    """Synthetic case mirroring PRN002's real shape, but recalibrated so
    the flanking groups DO clear the 0.09 cutoff -- confirms the bridging
    mechanism itself (not just the cutoff test) actually works. One
    barren horizon bridged is the 1-horizon case of the user's own "up to
    two horizons" rule."""
    intervals = [
        IntervalInput(pit_id="X", seq=1, from_m=0.0, to_m=0.5, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=100, au_weight_g=0.1125),  # box_vol=100*0.1/8=1.25, grade=0.1125/1.25=0.09
        IntervalInput(pit_id="X", seq=2, from_m=0.5, to_m=1.0, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=8, au_weight_g=0.00001),  # barren bridge horizon
        IntervalInput(pit_id="X", seq=3, from_m=1.0, to_m=1.5, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=100, au_weight_g=0.1125),
    ]
    intercepts = compute_pit_intercepts("X", intervals, cutoff_g_m3=0.09)
    assert len(intercepts) == 1
    intercept = intercepts[0]
    # the bridged interval's thickness must NOT appear in the total
    assert intercept.total_thickness_m == pytest.approx(1.0)
    assert intercept.from_m == pytest.approx(0.0)
    assert intercept.to_m == pytest.approx(1.5)


def test_two_consecutive_barren_horizons_are_bridged():
    """The user's own stated limit: "internal waste within two horizons"
    is allowed -- two consecutive barren intervals, however thick, must
    still be bridged (excluded from the window's weight) to connect two
    qualifying groups either side of them."""
    intervals = [
        IntervalInput(pit_id="X", seq=1, from_m=0.0, to_m=0.5, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=100, au_weight_g=0.1125),
        IntervalInput(pit_id="X", seq=2, from_m=0.5, to_m=2.0, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=8, au_weight_g=0.00001),  # barren horizon 1 -- deliberately thick
        IntervalInput(pit_id="X", seq=3, from_m=2.0, to_m=3.5, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=8, au_weight_g=0.00001),  # barren horizon 2 -- deliberately thick
        IntervalInput(pit_id="X", seq=4, from_m=3.5, to_m=4.0, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=100, au_weight_g=0.1125),
    ]
    intercepts = compute_pit_intercepts("X", intervals, cutoff_g_m3=0.09)
    assert len(intercepts) == 1
    intercept = intercepts[0]
    # both barren horizons' thickness must be excluded from the total,
    # regardless of how thick each one physically is
    assert intercept.total_thickness_m == pytest.approx(1.0)
    assert intercept.from_m == pytest.approx(0.0)
    assert intercept.to_m == pytest.approx(4.0)
    assert intercept.average_grade_g_m3 == pytest.approx(0.09, abs=1e-9)


def test_three_consecutive_barren_horizons_cannot_be_bridged():
    """One horizon past the user's stated limit: three consecutive
    barren intervals must NOT be bridged -- growth stops at the seed."""
    intervals = [
        IntervalInput(pit_id="X", seq=1, from_m=0.0, to_m=0.5, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=100, au_weight_g=0.1125),
        IntervalInput(pit_id="X", seq=2, from_m=0.5, to_m=1.0, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=8, au_weight_g=0.00001),
        IntervalInput(pit_id="X", seq=3, from_m=1.0, to_m=1.5, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=8, au_weight_g=0.00001),
        IntervalInput(pit_id="X", seq=4, from_m=1.5, to_m=2.0, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=8, au_weight_g=0.00001),
        IntervalInput(pit_id="X", seq=5, from_m=2.0, to_m=2.5, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=100, au_weight_g=0.1125),
    ]
    intercepts = compute_pit_intercepts("X", intervals, cutoff_g_m3=0.09)
    # Both groups independently qualify as their own seeds, but the
    # 3-horizon barren gap between them is one horizon too wide to
    # bridge -- two disjoint intercepts, not one merged composite.
    assert len(intercepts) == 2
    assert intercepts[0].from_m == pytest.approx(0.0)
    assert intercepts[0].to_m == pytest.approx(0.5)
    assert intercepts[1].from_m == pytest.approx(2.0)
    assert intercepts[1].to_m == pytest.approx(2.5)


def test_non_mineralized_overburden_never_enters_a_different_zones_window():
    """The user's own instruction: when OVERBURDEN is not mineralized at
    or above the cutoff, it must be ignored entirely -- never included in
    an ORE window's weight. The zone-lock already enforces this: an
    OVERBURDEN interval below cutoff can never be bridged into, or seed,
    an ORE window, no matter how thin or how close it sits."""
    intervals = [
        IntervalInput(pit_id="X", seq=1, from_m=0.0, to_m=0.3, lithology="TOPSOIL", color="BR", zone="OVERBURDEN",
                      headpan_count=8, au_weight_g=0.00001),  # barren overburden, directly above the ORE seed
        IntervalInput(pit_id="X", seq=2, from_m=0.3, to_m=0.8, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=100, au_weight_g=0.1125),
    ]
    intercepts = compute_pit_intercepts("X", intervals, cutoff_g_m3=0.09)
    assert len(intercepts) == 1
    intercept = intercepts[0]
    assert intercept.from_m == pytest.approx(0.3)  # the OVERBURDEN row's thickness never enters the result
    assert intercept.to_m == pytest.approx(0.8)
    assert intercept.total_thickness_m == pytest.approx(0.5)


def test_pit_windows_agrees_with_compute_pit_intercepts_window_count_and_bounds():
    """Feature 1's extracted `_pit_windows` must produce the exact same
    windows `compute_pit_intercepts` itself now builds from -- this is
    a regression guard for the refactor, not a new behaviour."""
    intervals = [
        IntervalInput(pit_id="X", seq=1, from_m=0.0, to_m=0.5, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=100, au_weight_g=0.1125),
        IntervalInput(pit_id="X", seq=2, from_m=0.5, to_m=1.0, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=8, au_weight_g=0.00001),
        IntervalInput(pit_id="X", seq=3, from_m=1.0, to_m=1.5, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=100, au_weight_g=0.1125),
    ]
    windows = _pit_windows("X", intervals, cutoff_g_m3=0.09)
    intercepts = compute_pit_intercepts("X", intervals, cutoff_g_m3=0.09)
    assert len(windows) == len(intercepts) == 1
    (window, rows), intercept = windows[0], intercepts[0]
    assert rows[min(window)].from_m == pytest.approx(intercept.from_m)
    assert rows[max(window)].to_m == pytest.approx(intercept.to_m)


def test_compute_secondary_intercept_grades_volume_weights_a_second_analyte():
    intervals = [
        IntervalInput(pit_id="X", seq=1, from_m=0.0, to_m=0.5, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=100, au_weight_g=0.1125),  # box_vol = 100*0.1/8 = 1.25
        IntervalInput(pit_id="X", seq=2, from_m=0.5, to_m=1.0, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=100, au_weight_g=0.1125),  # box_vol = 1.25, same volume -> plain average
    ]
    windows = _pit_windows("X", intervals, cutoff_g_m3=0.09)
    # seq1 Ag weight 1.25 -> grade 1.0; seq2 Ag weight 2.5 -> grade 2.0; equal volumes -> avg 1.5
    secondary_weights = {1: {"Ag": 1.25}, 2: {"Ag": 2.5}}
    result = compute_secondary_intercept_grades("X", intervals, windows, secondary_weights)
    assert result["Ag"] == [pytest.approx(1.5)]


def test_compute_secondary_intercept_grades_is_none_for_a_window_with_no_logged_analyte():
    """Two disjoint intercepts (mirrors the 3-barren-horizon test above);
    the secondary analyte is logged for only the first one's own seq --
    the second window's own entry must be `None`, never a fabricated 0,
    and both entries must stay positionally aligned with
    compute_pit_intercepts' own two-intercept result."""
    intervals = [
        IntervalInput(pit_id="X", seq=1, from_m=0.0, to_m=0.5, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=100, au_weight_g=0.1125),
        IntervalInput(pit_id="X", seq=2, from_m=0.5, to_m=1.0, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=8, au_weight_g=0.00001),
        IntervalInput(pit_id="X", seq=3, from_m=1.0, to_m=1.5, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=8, au_weight_g=0.00001),
        IntervalInput(pit_id="X", seq=4, from_m=1.5, to_m=2.0, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=8, au_weight_g=0.00001),
        IntervalInput(pit_id="X", seq=5, from_m=2.0, to_m=2.5, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=100, au_weight_g=0.1125),
    ]
    windows = _pit_windows("X", intervals, cutoff_g_m3=0.09)
    intercepts = compute_pit_intercepts("X", intervals, cutoff_g_m3=0.09)
    assert len(intercepts) == 2
    secondary_weights = {1: {"Ag": 1.25}}  # only the FIRST intercept's own seq has a logged Ag weight
    result = compute_secondary_intercept_grades("X", intervals, windows, secondary_weights)
    assert len(result["Ag"]) == 2
    assert result["Ag"][0] == pytest.approx(1.0)
    assert result["Ag"][1] is None


def test_compute_secondary_intercept_grades_with_no_secondary_data_returns_empty_dict():
    intervals = [
        IntervalInput(pit_id="X", seq=1, from_m=0.0, to_m=0.5, lithology="GRAVEL", color="BR", zone="ORE",
                      headpan_count=100, au_weight_g=0.1125),
    ]
    windows = _pit_windows("X", intervals, cutoff_g_m3=0.09)
    assert compute_secondary_intercept_grades("X", intervals, windows, {}) == {}
