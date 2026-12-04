"""
Down-hole desurveying: converts a pit's own collar position plus its
dip/azimuth (and, for a real multi-station survey, more than one such
reading at different depths) into real (easting, northing, RL) 3D
points along the hole -- the textbook mechanism every commercial
drillhole-modelling package (Leapfrog, Datamine, Micromine) uses to
place logged intervals in 3D space, implemented here in plain Python so
it needs no native extension and works identically on Desktop and
Android.

This app's own real data today logs exactly ONE dip/azimuth reading per
pit (at the collar), not a multi-station down-hole survey -- confirmed
directly: `core/export_excel.py`'s own `SURVEY` sheet generator writes
`Azimuth = 0`, `Dip = -90` for literally 100% of real rows on file (see
its own docstring), i.e. every real pit is a straight vertical hole.
For a SINGLE reading, the mathematically correct reduction of both the
minimum-curvature and the balanced-tangential method is a straight line
in that one direction -- there is no curvature to interpolate between
when there is only one survey station. `position_along_straight_hole`
is that function, and is what `core/drillhole_3d.py` actually uses
today.

`minimum_curvature_segment` is also implemented for real, in full, for
the day a genuinely multi-station down-hole survey exists (an inclined
hole whose own dip/azimuth changes with depth) -- not speculative, but
not wired into anything yet either, since no schema or data on file
today carries more than one survey station per pit. Flagged here
rather than silently left unbuilt.

Convention, matching this app's own existing SURVEY-sheet convention
throughout (`core/export_excel.py`, `db/schema.sql`'s own pit dip/
azimuth columns): `dip_deg` is measured from the HORIZONTAL plane,
negative pointing down (-90 = straight down, 0 = horizontal) -- the
real geological convention this app already uses, NOT the petroleum-
drilling "inclination from vertical" convention (0 = straight down).
`azimuth_deg` is a compass bearing from north, clockwise, in degrees
(0 = north, 90 = east), matching the same SURVEY sheet.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Point3D:
    easting: float
    northing: float
    rl: float


def unit_direction(dip_deg: float, azimuth_deg: float) -> tuple[float, float, float]:
    """The (dE, dN, dZ) unit vector a hole travels along per unit of
    down-hole depth, for one constant (dip, azimuth) reading.

    Hand-verified reductions (shown here, not just asserted, matching
    this codebase's own `core/computations.py` standard of showing
    real worked examples):
    - dip=-90, azimuth=0 (this app's own real, universal case: straight
      down): dE = cos(-90)*sin(0) = 0*0 = 0; dN = cos(-90)*cos(0) =
      0*1 = 0; dZ = sin(-90) = -1. Unit vector (0, 0, -1) -- straight
      down, RL decreasing 1:1 with depth, exactly today's existing
      `pit.rl - depth` formula.
    - dip=0, azimuth=90 (a perfectly horizontal hole pointing due
      east): dE = cos(0)*sin(90) = 1*1 = 1; dN = cos(0)*cos(90) =
      1*0 = 0; dZ = sin(0) = 0. Unit vector (1, 0, 0) -- due east, no
      elevation change, as a horizontal hole must give.
    """
    dip_rad = math.radians(dip_deg)
    az_rad = math.radians(azimuth_deg)
    horizontal = math.cos(dip_rad)
    d_east = horizontal * math.sin(az_rad)
    d_north = horizontal * math.cos(az_rad)
    d_z = math.sin(dip_rad)
    return d_east, d_north, d_z


def position_along_straight_hole(
    collar: Point3D, dip_deg: float, azimuth_deg: float, depth_m: float
) -> Point3D:
    """The real 3D position `depth_m` down a hole with ONE constant
    (dip, azimuth) reading from its collar -- the case every real pit
    on file today actually is (vertical, dip=-90, azimuth=0), and the
    exact mathematical reduction of minimum-curvature/balanced-
    tangential desurveying when there is only one survey station.

    Hand-verified worked example: collar at (1000, 2000, 50), dip=-60,
    azimuth=90 (pointing east, 60 degrees below horizontal), depth=10m.
    unit_direction(-60, 90): horizontal = cos(-60) = 0.5; dE = 0.5 *
    sin(90) = 0.5; dN = 0.5 * cos(90) = 0.0; dZ = sin(-60) =
    -0.8660254. Position = (1000 + 10*0.5, 2000 + 10*0.0,
    50 + 10*-0.8660254) = (1005.0, 2000.0, 41.339746) -- matching the
    assertion in `tests/test_drillhole_desurvey.py`.
    """
    d_east, d_north, d_z = unit_direction(dip_deg, azimuth_deg)
    return Point3D(
        easting=collar.easting + depth_m * d_east,
        northing=collar.northing + depth_m * d_north,
        rl=collar.rl + depth_m * d_z,
    )


@dataclass(frozen=True)
class SurveyStation:
    depth_m: float  # down-hole measured depth of this reading
    dip_deg: float
    azimuth_deg: float


def minimum_curvature_segment(
    start: Point3D, station_a: SurveyStation, station_b: SurveyStation
) -> Point3D:
    """The real, standard minimum-curvature desurveying formula
    (Isaaks-free, purely geometric -- this is the SAME method the
    petroleum/mining drilling industry has used for decades) for a
    position at `station_b`'s own depth, given the hole's position at
    `station_a`'s depth is `start` and the two stations' own (dip,
    azimuth) readings. Fits a smooth circular-arc path between the two
    orientation readings rather than a sharp straight-line kink --
    the textbook-correct way to interpolate a real down-hole survey
    with more than one reading.

    `station_b.depth_m` must be greater than `station_a.depth_m`
    (down-hole depth only increases); raises ValueError otherwise.

    Not wired into any route or model in this app yet -- no pit on
    file today logs more than one survey station (see this module's
    own docstring) -- built here for real, in full, against the day a
    genuine multi-station inclined survey exists, not left unbuilt and
    silently assumed away.
    """
    course_length = station_b.depth_m - station_a.depth_m
    if course_length <= 0:
        raise ValueError(
            f"station_b's depth ({station_b.depth_m:g}) must be greater than station_a's ({station_a.depth_m:g})"
        )

    u1 = unit_direction(station_a.dip_deg, station_a.azimuth_deg)
    u2 = unit_direction(station_b.dip_deg, station_b.azimuth_deg)
    dot = max(-1.0, min(1.0, sum(a * b for a, b in zip(u1, u2))))
    beta = math.acos(dot)  # the "dogleg" angle between the two orientation readings

    if beta < 1e-9:
        # No change in orientation between the two stations -- the arc
        # degenerates to a straight line (ratio factor -> 1 in the
        # limit, same as the textbook formula's own removable
        # singularity at beta=0).
        ratio_factor = 1.0
    else:
        ratio_factor = (2.0 / beta) * math.tan(beta / 2.0)

    d_east = (course_length / 2.0) * (u1[0] + u2[0]) * ratio_factor
    d_north = (course_length / 2.0) * (u1[1] + u2[1]) * ratio_factor
    d_z = (course_length / 2.0) * (u1[2] + u2[2]) * ratio_factor
    return Point3D(easting=start.easting + d_east, northing=start.northing + d_north, rl=start.rl + d_z)
