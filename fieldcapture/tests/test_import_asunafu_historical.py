"""
Runs the real historical importer against the real workbook, into a
throwaway in-memory database -- the same kind of real end-to-end check
`test_real_pyinstaller_build.py` does for the Windows build: not a mock
of the importer's pieces, but the importer itself, against real data.
"""
from db.repository import Repository
from scripts.import_asunafu_historical import (
    COLOR_PLACEHOLDER,
    LITHOLOGY_PLACEHOLDER,
    RL_SENTINEL,
    import_asunafu_historical,
)


def test_full_import_against_the_real_workbook():
    repo = Repository(":memory:")
    try:
        report = import_asunafu_historical(repo)

        # Every one of the 145 real Asunafu pits creates successfully --
        # no silent partial run.
        assert len(report.pits) == 145
        assert report.pits_created == 145
        assert len(repo.list_pits()) == 145

        # 477 real interval rows total; 4 are genuinely rejected by real
        # validation (not swallowed, not worked around), the rest land.
        assert report.total_intervals_imported == 473
        assert report.total_intervals_rejected == 4
        assert report.total_intervals_imported + report.total_intervals_rejected == 477

        assert repo.list_projects()
        assert any(dict(r)["name"] == "ASUNAFU" and dict(r)["pit_prefix"] == "AS" for r in repo.list_projects())
        assert any(dict(r)["name"] == "AKROFUFU" for r in repo.list_prospects("ASUNAFU"))
    finally:
        repo.close()


def test_as012_as116_rejected_for_exceeding_the_declared_depth():
    """AS012 (declared DEPTH 6.5, logged to 6.6) and AS116 (declared 5.0,
    logged to 5.5) both have their final interval correctly rejected by
    `would_exceed_max_depth` -- the same real DEPTH-vs-logged-depth
    mismatch already documented for 3 Puruni pits (docs/DATA_ISSUES.md
    item 11), now also real for Asunafu (item 14)."""
    repo = Repository(":memory:")
    try:
        report = import_asunafu_historical(repo)
        by_id = {p.pit_id: p for p in report.pits}

        for pit_id, declared, overshoot in (("AS012", 6.5, 6.6), ("AS116", 5.0, 5.5)):
            result = by_id[pit_id]
            assert result.created
            assert result.total_intervals - result.imported_intervals == 1
            seq, message = result.rejected_intervals[0]
            assert f"TO ({overshoot:g})" in message or f"TO ({overshoot})" in message
            assert f"Max Depth ({declared:g})" in message or f"Max Depth ({declared})" in message

            pit = repo.get_pit(pit_id)
            assert pit.max_depth_m == declared  # the declared value, not silently substituted
    finally:
        repo.close()


def test_as021_rejected_for_the_same_from_always_zero_defect_as_prn089():
    """AS021's two rows both log FROM = 0 (0-2.5 Overburden, 0-2.7
    saprock) instead of chaining -- validate_interval_chain correctly
    rejects the second row."""
    repo = Repository(":memory:")
    try:
        report = import_asunafu_historical(repo)
        result = next(p for p in report.pits if p.pit_id == "AS021")
        assert result.imported_intervals == 1
        assert len(result.rejected_intervals) == 1
        _, message = result.rejected_intervals[0]
        assert "FROM must equal 2.5" in message
    finally:
        repo.close()


def test_as103_rows_are_resequenced_by_from_not_sheet_order():
    """AS103's 4 rows are stored in the sheet out of depth order (the
    1.9-2.0 m row is physically first). The importer sorts by FROM
    before assigning seq, so the first 3 (0-0.9, 0.9-1.4, 1.4-1.9) chain
    and import cleanly; only the 4th (1.9-2.0, which overshoots the
    declared 1.9 m DEPTH) is rejected -- not a chaining failure, which is
    what a naive sheet-row-order seq assignment would have produced."""
    repo = Repository(":memory:")
    try:
        import_asunafu_historical(repo)
        intervals = repo.get_intervals("AS103")
        assert [(iv.from_m, iv.to_m) for iv in intervals] == [(0.0, 0.9), (0.9, 1.4), (1.4, 1.9)]
        assert [iv.seq for iv in intervals] == [1, 2, 3]
    finally:
        repo.close()


def test_as054_text_formatted_depth_is_coerced_not_rejected():
    """AS054's DEPTH cell is the text "2.60", not a number (a real
    Excel "number entered as text" slip) -- the importer casts it rather
    than crashing or silently dropping the pit."""
    repo = Repository(":memory:")
    try:
        import_asunafu_historical(repo)
        pit = repo.get_pit("AS054")
        assert pit is not None
        assert pit.max_depth_m == 2.6
    finally:
        repo.close()


def test_qualitative_au_values_become_recovery_remarks_not_a_fabricated_number():
    """AS013's interval 2 has Au (g) = "Traces" in the real sheet -- a
    qualitative call, not a lab number. au_weight_g must stay None
    (distinct from 0.0, "assayed, nil") and the qualitative value must
    land in recovery_remarks instead, not get silently coerced to 0 or
    dropped."""
    repo = Repository(":memory:")
    try:
        import_asunafu_historical(repo)
        intervals = {iv.seq: iv for iv in repo.get_intervals("AS013")}
        traces_interval = next(iv for iv in intervals.values() if iv.from_m == 4.6 and iv.to_m == 5.1)
        assert traces_interval.au_weight_g is None
        assert traces_interval.recovery_remarks is not None
        assert "Traces" in traces_interval.recovery_remarks

        numeric_interval = next(iv for iv in intervals.values() if iv.from_m == 5.1 and iv.to_m == 5.6)
        assert numeric_interval.au_weight_g == 0.007
    finally:
        repo.close()


def test_missing_lithology_color_rl_and_comment_use_loud_placeholders_not_guesses():
    """Asunafu's historical log has no LITHOLOGY/COLOR columns at all
    (every interval gets the same unmistakable placeholder, never a
    guessed geological observation); 31 pits have no ELEVATION (RL gets
    the -9999 sentinel, never a plausible-looking 0); AS116/AS118/AS121
    have no Comment at all."""
    repo = Repository(":memory:")
    try:
        import_asunafu_historical(repo)
        for iv in repo.get_intervals("AS013"):
            assert iv.lithology == LITHOLOGY_PLACEHOLDER
            assert iv.color == COLOR_PLACEHOLDER

        pit_with_missing_rl = repo.get_pit("AS022")  # confirmed missing ELEVATION in the real sheet
        assert pit_with_missing_rl.rl == RL_SENTINEL

        for pit_id in ("AS116", "AS118", "AS121"):
            pit = repo.get_pit(pit_id)
            assert pit.comments == "No comment recorded (historical Asunafu import)"
    finally:
        repo.close()


def test_no_asunafu_pit_is_fully_assayed_so_module_3_never_fires_for_this_import():
    """Every one of the 145 real pits has at least one never-washed
    Overburden interval with no Au Weight recorded at all (STATUS "No
    Washing") -- `is_fully_assayed` is correctly False for all of them,
    so Module 3 (significant intercepts) never fires for any pit from
    this import. Real field practice (overburden is never assayed), not
    an importer defect -- documented so a future reader doesn't mistake
    an empty `significant_intercepts` table for a broken cascade."""
    repo = Repository(":memory:")
    try:
        import_asunafu_historical(repo)
        for pit in repo.list_pits():
            assert repo.get_intercepts(pit.pit_id) == []
    finally:
        repo.close()


def test_landform_is_normalised_into_the_extended_fixed_enum():
    """"Aluvial" (a typo) normalises to "alluvial"; "Floodplain" (a real,
    distinct landform Puruni's data never produced) is now itself a
    valid core.validation.LANDFORM_OPTIONS entry, not a special case."""
    from core.validation import LANDFORM_OPTIONS

    assert "floodplain" in LANDFORM_OPTIONS
    repo = Repository(":memory:")
    try:
        import_asunafu_historical(repo)
        landforms = {p.landform for p in repo.list_pits()}
        assert landforms <= set(LANDFORM_OPTIONS)
        assert "floodplain" in landforms
    finally:
        repo.close()
