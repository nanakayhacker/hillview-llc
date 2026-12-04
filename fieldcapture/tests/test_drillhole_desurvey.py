"""
core/drillhole_desurvey.py -- verified against hand-computed worked
examples, the same standard core/computations.py's own tests hold
themselves to, rather than just checking the function runs.
"""
import math

import pytest

from core.drillhole_desurvey import (
    Point3D,
    SurveyStation,
    minimum_curvature_segment,
    position_along_straight_hole,
    unit_direction,
)


def test_vertical_hole_reduces_to_todays_existing_simple_rl_minus_depth_formula():
    """Regression-safety: every real pit on file is dip=-90, azimuth=0
    (straight down) -- this MUST reduce to exactly the plain `pit.rl -
    depth`, same (easting, northing) formula core/drillhole_3d.py
    already uses, or every existing 3D drillhole plot silently moves."""
    collar = Point3D(easting=500000.0, northing=6000000.0, rl=100.0)
    for depth in (0.0, 1.0, 2.5, 10.0):
        p = position_along_straight_hole(collar, dip_deg=-90.0, azimuth_deg=0.0, depth_m=depth)
        assert p.easting == pytest.approx(collar.easting)
        assert p.northing == pytest.approx(collar.northing)
        assert p.rl == pytest.approx(collar.rl - depth)


def test_horizontal_hole_pointing_east_has_no_elevation_change():
    collar = Point3D(easting=0.0, northing=0.0, rl=50.0)
    p = position_along_straight_hole(collar, dip_deg=0.0, azimuth_deg=90.0, depth_m=10.0)
    assert p.easting == pytest.approx(10.0)
    assert p.northing == pytest.approx(0.0)
    assert p.rl == pytest.approx(50.0)


def test_hand_computed_inclined_hole_example():
    """collar (1000, 2000, 50), dip=-60, azimuth=90, depth=10:
    horizontal = cos(-60deg) = 0.5
    dE = 0.5 * sin(90deg) = 0.5
    dN = 0.5 * cos(90deg) = 0.0
    dZ = sin(-60deg) = -0.8660254037844387
    position = (1000 + 5.0, 2000 + 0.0, 50 - 8.660254037844387)
             = (1005.0, 2000.0, 41.339745962155616)
    Computed independently here with math.* (not by calling the
    function under test) to keep this a real, hand-worked check."""
    dip_rad = math.radians(-60.0)
    az_rad = math.radians(90.0)
    expected_easting = 1000.0 + 10.0 * math.cos(dip_rad) * math.sin(az_rad)
    expected_northing = 2000.0 + 10.0 * math.cos(dip_rad) * math.cos(az_rad)
    expected_rl = 50.0 + 10.0 * math.sin(dip_rad)
    assert expected_easting == pytest.approx(1005.0)
    assert expected_northing == pytest.approx(2000.0, abs=1e-9)
    assert expected_rl == pytest.approx(41.339745962155616)

    collar = Point3D(easting=1000.0, northing=2000.0, rl=50.0)
    p = position_along_straight_hole(collar, dip_deg=-60.0, azimuth_deg=90.0, depth_m=10.0)
    assert p.easting == pytest.approx(expected_easting)
    assert p.northing == pytest.approx(expected_northing, abs=1e-9)
    assert p.rl == pytest.approx(expected_rl)


def test_unit_direction_is_a_real_unit_vector():
    for dip, az in [(-90, 0), (0, 90), (-60, 90), (-45, 225), (-30, 10)]:
        d_e, d_n, d_z = unit_direction(dip, az)
        magnitude = math.sqrt(d_e**2 + d_n**2 + d_z**2)
        assert magnitude == pytest.approx(1.0)


def test_minimum_curvature_with_identical_stations_reduces_to_straight_line():
    """Two survey stations with the SAME dip/azimuth (no real change in
    orientation) must give the same answer as the straight-line
    formula -- the degenerate case where the dogleg angle is zero."""
    start = Point3D(easting=100.0, northing=200.0, rl=50.0)
    station_a = SurveyStation(depth_m=0.0, dip_deg=-90.0, azimuth_deg=0.0)
    station_b = SurveyStation(depth_m=5.0, dip_deg=-90.0, azimuth_deg=0.0)
    result = minimum_curvature_segment(start, station_a, station_b)
    expected = position_along_straight_hole(start, dip_deg=-90.0, azimuth_deg=0.0, depth_m=5.0)
    assert result.easting == pytest.approx(expected.easting)
    assert result.northing == pytest.approx(expected.northing)
    assert result.rl == pytest.approx(expected.rl)


def test_minimum_curvature_with_a_real_dogleg_curves_between_the_two_orientations():
    """A hole that starts vertical and ends up dipping 45 degrees east
    over a 10m course must land somewhere between "straight down the
    whole way" and "dipping 45 degrees the whole way" -- the whole
    point of fitting a smooth arc instead of a sharp kink."""
    start = Point3D(easting=0.0, northing=0.0, rl=0.0)
    station_a = SurveyStation(depth_m=0.0, dip_deg=-90.0, azimuth_deg=0.0)
    station_b = SurveyStation(depth_m=10.0, dip_deg=-45.0, azimuth_deg=90.0)
    result = minimum_curvature_segment(start, station_a, station_b)

    straight_down_only = position_along_straight_hole(start, dip_deg=-90.0, azimuth_deg=0.0, depth_m=10.0)
    dipping_45_only = position_along_straight_hole(start, dip_deg=-45.0, azimuth_deg=90.0, depth_m=10.0)

    # dipping_45_only.rl = -7.07 (shallowest: dips away from vertical immediately);
    # straight_down_only.rl = -10.0 (deepest: vertical the whole course); the real
    # curved path starts vertical and curves TOWARD 45 degrees, so it must land
    # strictly between the two straight-line extremes, not at either one.
    assert straight_down_only.rl < result.rl < dipping_45_only.rl
    assert 0.0 < result.easting < dipping_45_only.easting  # some real eastward drift, but less than the endpoint-only case


def test_minimum_curvature_rejects_a_non_increasing_depth():
    start = Point3D(easting=0.0, northing=0.0, rl=0.0)
    station_a = SurveyStation(depth_m=10.0, dip_deg=-90.0, azimuth_deg=0.0)
    station_b = SurveyStation(depth_m=10.0, dip_deg=-90.0, azimuth_deg=0.0)
    with pytest.raises(ValueError, match="greater than"):
        minimum_curvature_segment(start, station_a, station_b)
