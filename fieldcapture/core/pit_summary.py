"""
Module 2 -- Pit Summary (per-pit rollup report).

Reverse-engineered from `UPDATED_25_JULY_SUMMARY_ALLUVIAL_PROJECT_
Report.xlsx!UPDATED SUMMARY`'s real formulas (`SUMIFS`/`COUNTIFS` over
the interval log, `INDEX/MATCH` back to the collar). Nothing here is
captured input -- it is entirely a generated view over Module 1's
`PitHeader` + `IntervalInput`/`IntervalComputed` data.
"""
from __future__ import annotations

from dataclasses import dataclass

from core.models import IntervalComputed, IntervalInput, PitHeader
from core.remarks_classifier import NIL, TRACES_INSIGNIFICANT, TRACES_SIGNIFICANT, classify

# The source report buckets Zone into exactly three categories. Real
# Puruni data also has CLAY/SAPROLITE zones the source report's narrower
# Asunafu-shaped assumption never anticipated; rather than silently drop
# that thickness out of the Total Depth roll-up (which would then disagree
# with the Round-2 `TOTAL DEPTH/m` validation rule), it is kept in `other_m`
# instead of being lost.
_OVERBURDEN_ZONES = {"OVERBURDEN"}
_GRAVEL_ORE_ZONES = {"ORE"}
_BEDROCK_ZONES = {"SAPROCK"}


@dataclass(frozen=True)
class PitSummary:
    pit_id: str
    ob_m: float
    gr_m: float
    bdrk_m: float
    other_m: float  # not in the source report; keeps TD/m honest for zones it didn't anticipate
    td_m: float
    pit_grade_g_m3: float | None
    traces_in_gravels: int
    nil_in_gravels: int
    traces_in_saprock: int
    nil_in_saprock: int
    easting: float
    northing: float
    rl: float
    date_completed: object


def _sum_thickness(intervals: list[IntervalInput], computed: list[IntervalComputed], zones: set[str]) -> float:
    return sum(c.thickness_m for iv, c in zip(intervals, computed) if iv.zone in zones)


def _count_significance(intervals: list[IntervalInput], zones: set[str], significances: set[str]) -> int:
    count = 0
    for iv in intervals:
        if iv.zone not in zones:
            continue
        if iv.recovery_remarks and classify(iv.recovery_remarks).significance in significances:
            count += 1
    return count


def compute_pit_summary(
    pit: PitHeader,
    intervals: list[IntervalInput],
    computed: list[IntervalComputed],
    pit_grade_g_m3: float | None,
) -> PitSummary:
    ob_m = _sum_thickness(intervals, computed, _OVERBURDEN_ZONES)
    gr_m = _sum_thickness(intervals, computed, _GRAVEL_ORE_ZONES)
    bdrk_m = _sum_thickness(intervals, computed, _BEDROCK_ZONES)
    known_zones = _OVERBURDEN_ZONES | _GRAVEL_ORE_ZONES | _BEDROCK_ZONES
    other_m = sum(c.thickness_m for iv, c in zip(intervals, computed) if iv.zone not in known_zones)

    traces_sig = {TRACES_INSIGNIFICANT, TRACES_SIGNIFICANT}

    return PitSummary(
        pit_id=pit.pit_id,
        ob_m=ob_m,
        gr_m=gr_m,
        bdrk_m=bdrk_m,
        other_m=other_m,
        td_m=ob_m + gr_m + bdrk_m + other_m,
        pit_grade_g_m3=pit_grade_g_m3,
        traces_in_gravels=_count_significance(intervals, _GRAVEL_ORE_ZONES, traces_sig),
        # Fixing, not reproducing, the source workbook's "Nil in Gravels" bug: the real
        # formula filters material = "Nil" (never true) and the gold-flag column for
        # "Traces" instead of "Nil" -- so it silently always evaluates to 0. This is the
        # clearly-intended logic: Gravel-zone intervals classified as Nil.
        nil_in_gravels=_count_significance(intervals, _GRAVEL_ORE_ZONES, {NIL}),
        traces_in_saprock=_count_significance(intervals, _BEDROCK_ZONES, traces_sig),
        nil_in_saprock=_count_significance(intervals, _BEDROCK_ZONES, {NIL}),
        easting=pit.easting,
        northing=pit.northing,
        rl=pit.rl,
        date_completed=pit.date,
    )
