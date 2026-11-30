"""
A full-dataset audit (every one of the 137 real Puruni pits, not just the
handful already covered by the other golden tests) turned up a handful of
genuine historical defects in `LOGGING_DATA_PURUNI_29NOV_Project.xlsx`
itself -- real spreadsheet mistakes, not engine bugs -- plus a few real
Recovery REMARKS values the classifier was still missing. Same house rule
as `docs/DATA_ISSUES.md`: each is documented here as a permanent
regression guard, not silently fixed or silently reproduced.
"""
import datetime as dt

from core.computations import compute_interval
from core.models import IntervalInput, PitHeader
from core.remarks_classifier import classify
from core.validation import check_total_depth_consistency, validate_interval_chain


def _to_interval(row: dict, seq: int) -> IntervalInput:
    return IntervalInput(
        pit_id=row["PIT ID"], seq=seq, from_m=row["FROM"], to_m=row["TO"],
        lithology=row["LITHOLOGY"], color=row["COLOR"], zone=row["ZONE"],
        headpan_count=row["No. of Headpan"], au_weight_g=row["Au WEIGHT (g)"],
    )


def test_prn089_every_from_is_logged_as_zero_not_chained(pits_data_for_pit):
    """PRN089's 4 rows all have FROM = 0 (0-0.3, 0-0.8, 0-1.3, 0-1.7)
    instead of chaining FROM[i] = TO[i-1] -- a real data-entry defect, the
    exact failure mode `validate_interval_chain` exists to catch. Confirms
    it actually catches a real historical example, not just synthetic
    ones."""
    rows = pits_data_for_pit("PRN089")
    assert [r["FROM"] for r in rows] == [0, 0, 0, 0]
    intervals = [_to_interval(r, i) for i, r in enumerate(rows, start=1)]
    errors = validate_interval_chain(intervals)
    assert len(errors) >= len(rows) - 1, "the chaining break should be flagged for every row after the first"


def test_prn071_box_volume_mismatch_is_the_workbooks_own_row_drag_error(pits_data_for_pit):
    """Rows 5-6 of PRN071 (FROM 1.5-2, 2-2.5) have cached Box Volume cells
    that match the FOLLOWING row's headpan count, not their own (classic
    spreadsheet row-insert drag error: row 7, FROM 2.5-2.8, is the one
    that's correct). `compute_interval` always uses each row's own headpan
    count, so it deliberately does not reproduce the workbook's buggy
    cached values for these two rows."""
    rows = pits_data_for_pit("PRN071")
    assert len(rows) == 7
    row5, row6, row7 = rows[4], rows[5], rows[6]
    assert row5["No. of Headpan"] == 80 and row5["Box Volume (m³)"] == 1.2000000000000002
    assert row6["No. of Headpan"] == 96 and row6["Box Volume (m³)"] == 0.6000000000000001
    assert row7["No. of Headpan"] == 48 and row7["Box Volume (m³)"] == 0.6000000000000001

    computed5 = compute_interval(_to_interval(row5, 5))
    computed6 = compute_interval(_to_interval(row6, 6))
    computed7 = compute_interval(_to_interval(row7, 7))
    # Correct, self-consistent values (headpan * 0.1 / 8), NOT the workbook's buggy cached ones.
    assert computed5.box_volume_m3 == 1.0
    assert computed6.box_volume_m3 == 1.2000000000000002
    assert computed7.box_volume_m3 == 0.6000000000000001  # row 7 happens to already be correct


def test_prn093_thickness_mismatch_is_the_workbooks_own_anchored_formula(pits_data_for_pit):
    """Rows 3-5 of PRN093 have cached THICKNESS values that equal (this
    row's TO) minus (row 2's TO, 1.3) -- an anchored-instead-of-relative
    formula drag, giving a cumulative-since-the-gravel-zone-started figure
    instead of each row's own thickness. `compute_interval` always uses
    TO - FROM for the row itself."""
    rows = pits_data_for_pit("PRN093")
    row3, row4, row5 = rows[2], rows[3], rows[4]
    assert (row3["FROM"], row3["TO"], row3["THICKNESS"]) == (1.8, 2.3, 0.9999999999999998)
    assert (row4["FROM"], row4["TO"], row4["THICKNESS"]) == (2.3, 2.6, 1.3)
    assert (row5["FROM"], row5["TO"], row5["THICKNESS"]) == (2.6, 2.8, 1.4999999999999998)

    for seq, row in ((3, row3), (4, row4), (5, row5)):
        computed = compute_interval(_to_interval(row, seq))
        assert computed.thickness_m == row["TO"] - row["FROM"]
        assert computed.thickness_m != row["THICKNESS"]


def test_total_depth_mismatches_real_pits(pits_data_rows):
    """Three real pits where the declared TOTAL DEPTH/m does not tally
    with max(TO) across the pit's own logged intervals -- exactly the
    Round-2 rule `check_total_depth_consistency` exists to catch, found by
    sweeping all 137 pits rather than assuming the rule always holds in
    practice."""
    by_pit: dict[str, list[dict]] = {}
    for row in pits_data_rows:
        by_pit.setdefault(row["PIT ID"], []).append(row)

    expected_mismatches = {"PRN006": (1.2, 1.9), "PRN039": (3.0, 3.4), "PRN071": (2.5, 2.8)}
    for pit_id, (declared, actual_max_to) in expected_mismatches.items():
        rows = by_pit[pit_id]
        declared_values = {r["TOTAL DEPTH/m"] for r in rows if r["TOTAL DEPTH/m"] is not None}
        assert declared_values == {declared}
        assert max(r["TO"] for r in rows) == actual_max_to

        intervals = [_to_interval(r, i) for i, r in enumerate(rows, start=1)]
        pit = PitHeader(
            pit_id=pit_id, project="Puruni 3 Blocks", prospect="J87-1", max_depth_m=declared,
            planned_intervals=len(rows), easting=0, northing=0, rl=0, logger="x",
            date=dt.date.today(), landform="alluvial", comments="pit caving",
        )
        errors = check_total_depth_consistency(pit, intervals)
        assert len(errors) == 1


def test_dam1_pit_id_does_not_follow_the_prn_prefix_convention(pits_data_rows):
    """The Puruni dataset has one real pit, DAM1 (a water-dam excavation
    sample, not a standard pit -- Landform 'Dam', COMMENTS 'Active dam
    excavation'), whose Pit ID prefix is not the project's usual 'PRN'.
    Confirms real data already breaks the "prefix always matches the
    project" assumption flagged as unconfirmed in the original plan, so
    the UI/import path must not hard-code a single prefix per project."""
    dam_rows = [r for r in pits_data_rows if r["PIT ID"] == "DAM1"]
    assert dam_rows, "DAM1 should exist in the real dataset"
    assert not dam_rows[0]["PIT ID"].startswith("PRN")
    assert dam_rows[0]["Project"] == "Puruni 3 Blocks"  # same project as every PRN-prefixed pit


def test_remarks_classifier_handles_real_truncated_and_transposed_typos():
    """Five real Recovery REMARKS values (found by classifying all 201
    distinct real strings, not just the ones already in the taxonomy doc)
    were falling through to the default 'Recovered' significance purely
    because of a missing first letter or a letter transposition --
    'elics'/'elic'/'relcis' for 'relics', 'races' for 'traces', 'ver
    fined' for 'over fine'. Fixed as explicit, auditable typo corrections
    in `remarks_classifier._TYPO_FIXES`, the same way the five previously-
    known typos were handled."""
    assert classify("elics of Au particles observed").significance == "Relics"
    assert classify("elic of fine grained Au observed").significance == "Relics"
    assert classify("relcis of fine grained Au particles observed").significance == "Relics"
    assert classify("races of Au particles observed- Insignificant mass").significance == "Traces (insignificant mass)"
    remark = classify("ver fined grained Au observed")
    assert remark.significance == "Recovered"  # no explicit significance word in this one
    assert 3 in remark.size_classes  # but "fine" IS now detected, after "ver fined" -> "over fine"


def test_three_genuinely_novel_remarks_are_left_to_the_default_not_guessed(pits_data_rows):
    """'Auriferrous molten material', 'gold in laterite', and 'nugget gold
    grains' describe the MATERIAL, not a significance-of-recovery
    statement -- genuinely outside the two-axis taxonomy, not a typo.
    Left at the deliberate 'Recovered' default (same as any other
    unqualified observation) rather than invented a third axis to force a
    fit; flagged here so a reviewer with domain knowledge can reclassify
    them explicitly if a different significance was actually intended."""
    for raw in ("Auriferrous  molten material", "gold in laterite", "nugget gold grains"):
        remark = classify(raw)
        assert remark.significance == "Recovered"
        assert remark.size_classes == frozenset()
