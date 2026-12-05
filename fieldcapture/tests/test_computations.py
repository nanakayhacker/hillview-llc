"""
Golden tests: replays real rows from `LOGGING_DATA_PURUNI_29NOV_
Project.xlsx!PITS DATA` through `core.computations` and asserts the
engine's output matches the workbook's own cached values bit-for-bit
(within float tolerance) -- the same verification standard `amop/`
already holds itself to.
"""
import pytest

from core.computations import compute_interval, compute_pit_aggregates, compute_secondary_grade_g_m3, is_fully_assayed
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
        description=row["DESCRIPTION"],
        headpan_count=row["No. of Headpan"],
        au_weight_g=row["Au WEIGHT (g)"],
    )


def test_prn001_row_level_computations_match_workbook(pits_data_for_pit):
    rows = pits_data_for_pit("PRN001")
    assert len(rows) >= 6

    for seq, row in enumerate(rows, start=1):
        interval = _to_interval(row, seq)
        computed = compute_interval(interval)

        assert computed.thickness_m == pytest.approx(row["THICKNESS"])
        assert computed.sample_type == row["SAMPLE TYPE"]
        assert computed.horizon_m == pytest.approx(row["HORIZON (m)"])

        if row["No. of Headpan"] is not None:
            assert computed.box_volume_m3 == pytest.approx(row["Box Volume (m³)"])
            assert computed.calc_bank_vol_m3 == pytest.approx(row["Calc. Bank Vol (m³)"])
        else:
            assert computed.box_volume_m3 is None
            assert row["Box Volume (m³)"] is None

        assert computed.theoretical_bank_vol_m3 == pytest.approx(row["Theoretical Bank Volume(m³)"])

        if row["Au WEIGHT (g)"] is not None and row["No. of Headpan"] is not None:
            assert computed.block_au_calc_g == pytest.approx(row["Block Au (g) Calc."])
            assert computed.washed_sect_grade_g_m3 == pytest.approx(row["Washed Sect. Grade Au (g/m³)"])
            assert computed.section_grade_adj_g_m3 == pytest.approx(row["SECTION GRADE (g/m³)-Adj."])


def test_prn001_pit_aggregates_match_workbook(pits_data_for_pit):
    rows = pits_data_for_pit("PRN001")
    intervals = [_to_interval(r, i) for i, r in enumerate(rows, start=1)]
    computed = [compute_interval(iv) for iv in intervals]
    agg = compute_pit_aggregates(intervals, computed)

    # The three pit-level aggregates live on the pit's first row in the
    # source workbook (confirmed from its own formulas: all three refer to
    # row 2, PRN001's first/TOPSOIL row).
    first_row = rows[0]
    assert agg.pit_washed_grade_g_m3 == pytest.approx(first_row["Pit Washed Grade (g/m³)"])
    assert agg.pit_block_grade_g_m3 == pytest.approx(first_row["Pit Block Grade (g/m³)"])
    assert agg.bulk_block_grade_g_t == pytest.approx(first_row["Bulk Block Grade (g/Tonnage)"])


def test_is_fully_assayed(pits_data_for_pit):
    rows = pits_data_for_pit("PRN001")
    intervals = [_to_interval(r, i) for i, r in enumerate(rows, start=1)]
    # Real PRN001 data has at least one un-assayed interval (TOPSOIL/SOIL
    # rows carry no Au Weight at all in the source), so this must be False.
    assert is_fully_assayed(intervals) is False

    fully = [
        IntervalInput(
            pit_id="X", seq=i, from_m=0, to_m=1, lithology="GRAVEL", color="BR", zone="ORE", au_weight_g=0.0
        )
        for i in range(1, 4)
    ]
    assert is_fully_assayed(fully) is True


def test_compute_secondary_grade_g_m3_matches_au_s_own_washed_grade_formula():
    # 2.0 g over 1.25 m3 -- the exact weight/box_volume formula
    # washed_sect_grade_g_m3 already uses for Au.
    assert compute_secondary_grade_g_m3(2.0, 1.25) == pytest.approx(1.6)


def test_compute_secondary_grade_g_m3_is_none_without_a_weight_or_a_volume():
    assert compute_secondary_grade_g_m3(None, 1.25) is None
    assert compute_secondary_grade_g_m3(2.0, None) is None
    assert compute_secondary_grade_g_m3(2.0, 0.0) is None


@pytest.mark.parametrize("pit_id", ["PRN001", "PRN002", "PRN003"])
def test_multiple_pits_row_level(pits_data_for_pit, pit_id):
    rows = pits_data_for_pit(pit_id)
    assert rows, f"no rows found for {pit_id}"
    for seq, row in enumerate(rows, start=1):
        interval = _to_interval(row, seq)
        computed = compute_interval(interval)
        assert computed.thickness_m == pytest.approx(row["THICKNESS"])
        if row["Au WEIGHT (g)"] is not None and row["No. of Headpan"] is not None:
            assert computed.section_grade_adj_g_m3 == pytest.approx(row["SECTION GRADE (g/m³)-Adj."])
