import datetime as dt

import pytest

from core.computations import compute_interval
from core.models import IntervalInput, PitHeader
from core.pit_summary import compute_pit_summary


def _to_interval(row: dict, seq: int) -> IntervalInput:
    return IntervalInput(
        pit_id=row["PIT ID"],
        seq=seq,
        from_m=row["FROM"],
        to_m=row["TO"],
        lithology=row["LITHOLOGY"],
        color=row["COLOR"],
        zone=row["ZONE"],
        description=row["DESCRIPTION"],
        headpan_count=row["No. of Headpan"],
        au_weight_g=row["Au WEIGHT (g)"],
        recovery_remarks=row["Recovery REMARKS"],
    )


def test_prn001_total_depth_matches_bucket_sum(pits_data_for_pit):
    rows = pits_data_for_pit("PRN001")
    intervals = [_to_interval(r, i) for i, r in enumerate(rows, start=1)]
    computed = [compute_interval(iv) for iv in intervals]

    pit = PitHeader(
        pit_id="PRN001",
        project=rows[0]["Project"],
        prospect=rows[0]["Prospect"],
        max_depth_m=rows[0]["TOTAL DEPTH/m"],
        planned_intervals=len(rows),
        easting=rows[0]["EASTING"],
        northing=rows[0]["NORTHING"],
        rl=rows[0]["RL"],
        logger=rows[0]["Logger/Geologist"],
        date=rows[0]["Date"].date() if hasattr(rows[0]["Date"], "date") else rows[0]["Date"],
        landform="alluvial",
        comments="Logging completed and pit rehabed",
    )

    summary = compute_pit_summary(pit, intervals, computed, pit_grade_g_m3=0.05)

    assert summary.td_m == pytest.approx(pit.max_depth_m)
    assert summary.ob_m > 0  # TOPSOIL + SOIL
    assert summary.gr_m > 0  # GRAVEL/ORE intervals
    assert summary.bdrk_m >= 0
    assert summary.other_m == 0  # every PRN001 interval falls in a known bucket


def test_nil_in_gravels_is_not_the_source_workbook_bug():
    pit = PitHeader(
        pit_id="X", project="P", prospect="Q", max_depth_m=1.0, planned_intervals=1,
        easting=0, northing=0, rl=0, logger="L", date=dt.date(2026, 1, 1),
        landform="alluvial", comments="Logging completed and pit rehabed",
    )
    nil_interval = IntervalInput(
        pit_id="X", seq=1, from_m=0, to_m=1, lithology="GRAVEL", color="BR", zone="ORE",
        headpan_count=10, au_weight_g=0.0, recovery_remarks="Nil",
    )
    computed = [compute_interval(nil_interval)]
    summary = compute_pit_summary(pit, [nil_interval], computed, pit_grade_g_m3=0.0)
    # the fixed logic finds the real Nil-in-Gravel interval; the source workbook's own
    # buggy formula would always report 0 here regardless of the data
    assert summary.nil_in_gravels == 1
