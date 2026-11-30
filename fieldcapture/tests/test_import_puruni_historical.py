"""
Runs the real historical importer against the real workbooks, into a
throwaway in-memory database -- the same real end-to-end approach
`test_import_asunafu_historical.py` uses, not a mock of the importer's
pieces.
"""
from db.repository import Repository
from scripts.import_puruni_historical import import_puruni_historical


def test_full_import_against_the_real_workbooks():
    repo = Repository(":memory:")
    try:
        report = import_puruni_historical(repo)

        assert len(report.pits) == 137
        assert report.pits_created == 137
        assert len(repo.list_pits()) == 137

        # 642 real interval rows total; 6 are genuinely rejected by real
        # validation, the rest land.
        assert report.total_intervals_imported == 636
        assert report.total_intervals_rejected == 6
        assert report.total_intervals_imported + report.total_intervals_rejected == 642

        projects = {dict(r)["name"]: dict(r)["pit_prefix"] for r in repo.list_projects()}
        assert projects["Puruni 3 Blocks"] == "PRN"
    finally:
        repo.close()


def test_prn089_rejected_every_row_after_the_first_same_as_the_audit():
    """PRN089 logs every FROM as 0 (docs/DATA_ISSUES.md item 8). Once
    row 2 is rejected, row 3's candidate chain no longer includes it, so
    row 3 is ALSO rejected against row 1 directly -- and the same for
    row 4. Only the first row ever lands."""
    repo = Repository(":memory:")
    try:
        report = import_puruni_historical(repo)
        result = next(p for p in report.pits if p.pit_id == "PRN089")
        assert result.imported_intervals == 1
        assert len(result.rejected_intervals) == 3
        for _, message in result.rejected_intervals:
            assert "FROM must equal 0.3" in message
    finally:
        repo.close()


def test_prn006_prn039_prn071_rejected_for_exceeding_the_declared_depth():
    """3 real pits (docs/DATA_ISSUES.md item 11) have a declared TOTAL
    DEPTH/m that doesn't tally with their own logged max(TO) -- imported
    with the sheet's own declared value, verbatim, so the final interval
    is correctly rejected for overshooting it."""
    repo = Repository(":memory:")
    try:
        report = import_puruni_historical(repo)
        by_id = {p.pit_id: p for p in report.pits}

        for pit_id, declared, overshoot in (("PRN006", 1.2, 1.9), ("PRN039", 3.0, 3.4), ("PRN071", 2.5, 2.8)):
            result = by_id[pit_id]
            assert result.total_intervals - result.imported_intervals == 1
            _, message = result.rejected_intervals[0]
            assert f"TO ({overshoot:g})" in message
            assert f"Max Depth ({declared:g})" in message
            assert repo.get_pit(pit_id).max_depth_m == declared
    finally:
        repo.close()


def test_pit_header_fields_split_across_rows_are_recovered():
    """PRN007 has Prospect/Logger/Date on its SECOND row, not its first
    (which has Easting/Northing/RL/Total Depth/Project/Landform/
    Comments instead); PRN101 has everything on its first row except
    Easting, which is on its second. Scanning every row for the first
    non-null value per field recovers both completely."""
    repo = Repository(":memory:")
    try:
        import_puruni_historical(repo)

        prn007 = repo.get_pit("PRN007")
        assert prn007.prospect == "J87-1"
        assert prn007.logger == "John Owusu Konduah"
        assert prn007.date is not None

        prn101 = repo.get_pit("PRN101")
        assert prn101.easting == 230125.0
    finally:
        repo.close()


def test_prn074_missing_landform_everywhere_uses_a_placeholder():
    """PRN074 is the one real pit left with a genuinely missing header
    field (Landform) even after scanning every one of its rows."""
    repo = Repository(":memory:")
    try:
        import_puruni_historical(repo)
        pit = repo.get_pit("PRN074")
        assert pit.landform == "Not recorded (historical Puruni import)"
    finally:
        repo.close()


def test_excel_serial_dates_are_converted_not_left_as_raw_numbers():
    """5 real rows (PRN015/016/017/018/023) have their Date cell
    formatted as a plain number in the source workbook, so openpyxl
    returns the raw Excel serial day count instead of a datetime."""
    import datetime as dt

    repo = Repository(":memory:")
    try:
        import_puruni_historical(repo)
        assert repo.get_pit("PRN015").date == dt.date(2026, 4, 21)
        assert repo.get_pit("PRN016").date == dt.date(2024, 4, 29)
    finally:
        repo.close()


def test_collar_pit_condition_and_type_are_joined_in_excluding_contamination():
    """COLLAR's Pit Condition column holds the logger's name instead of
    a real condition in 95 of 137 rows (docs/DATA_ISSUES.md item 4) --
    those must stay None, never written as a fabricated condition. A
    genuine condition (PRN001) and Type (trailing-space-normalised) do
    come through."""
    repo = Repository(":memory:")
    try:
        import_puruni_historical(repo)
        prn001 = repo.get_pit("PRN001")
        assert prn001.pit_condition == "Gravely unit realised"
        assert prn001.pit_type == "Bulk Sampling"

        contaminated_pit = repo.get_pit("PRN071")  # real COLLAR value is "John Owusu Konduah"
        assert contaminated_pit.pit_condition is None
    finally:
        repo.close()


def test_collars_own_rl_and_total_depth_corruption_is_never_used():
    """PRN081-086's COLLAR row has its own RL/TOTAL DEPTH/m columns
    corrupted (RL holds what should be TOTAL DEPTH's value) -- the
    importer never reads COLLAR for these fields at all, only PITS
    DATA's own (correct, already-verified) values."""
    repo = Repository(":memory:")
    try:
        import_puruni_historical(repo)
        pit = repo.get_pit("PRN081")
        assert pit.rl == 82.0
        assert pit.max_depth_m == 2.7
    finally:
        repo.close()


def test_landform_typos_normalise_dam1_and_hillside_stay_outside_the_enum():
    """"Alluvium"/"Colluvium" normalise to the existing enum entries;
    "Masrshy swamp" and "Marshy Land" (in all its spelling variants)
    normalise to the new "marshy land" entry; a compound value's extra
    clause is appended to comments, not dropped; genuinely one-off
    values ("Hillside", "Dam", "Bounding Hill Loop") are written
    verbatim, not forced into the enum."""
    from core.validation import LANDFORM_OPTIONS

    repo = Repository(":memory:")
    try:
        import_puruni_historical(repo)
        assert "marshy land" in LANDFORM_OPTIONS

        prn056 = repo.get_pit("PRN056")
        assert prn056.landform == "marshy land"
        assert "sources possibly tailings" in prn056.comments

        dam1 = repo.get_pit("DAM1")
        assert dam1.landform == "Dam"
        assert dam1.landform not in LANDFORM_OPTIONS
    finally:
        repo.close()


def test_missing_color_on_four_real_rows_uses_a_placeholder_not_a_guess():
    """4 real rows across the whole dataset (PRN002, PRN093, PRN094,
    PRN110) have no COLOR recorded at all, unlike every other row --
    LITHOLOGY and ZONE are always present (read straight off the real
    sheet, already verified by the rest of this test suite)."""
    repo = Repository(":memory:")
    try:
        import_puruni_historical(repo)
        intervals = repo.get_intervals("PRN093")
        topsoil = next(iv for iv in intervals if iv.lithology == "SOIL")
        assert topsoil.color == "Not recorded (historical Puruni import)"
    finally:
        repo.close()


def test_reactive_cascade_matches_the_independent_full_dataset_audit():
    """Cross-checks the DB-driven import against the direct-computation
    full-dataset audit this importer's design is based on: 43/137 pits
    fully assayed, 18 with zero significant intercepts, 2 with more than
    one disjoint intercept -- the same numbers either way confirms the
    importer's reactive recompute cascade reproduces the real engine
    faithfully, not just the row-level write path."""
    from core.computations import is_fully_assayed

    repo = Repository(":memory:")
    try:
        import_puruni_historical(repo)
        pits = repo.list_pits()
        fully_assayed = [p for p in pits if is_fully_assayed(repo.get_intervals(p.pit_id))]
        assert len(fully_assayed) == 43

        zero_intercept = sum(1 for p in fully_assayed if not repo.get_intercepts(p.pit_id))
        multi_intercept = sum(1 for p in fully_assayed if len(repo.get_intercepts(p.pit_id)) > 1)
        assert zero_intercept == 18
        assert multi_intercept == 2
    finally:
        repo.close()
