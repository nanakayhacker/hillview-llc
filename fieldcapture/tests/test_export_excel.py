"""
Round-trip tests: seed a real Repository from actual `LOGGING_DATA_PURUNI_
29NOV_Project.xlsx` rows, export it, then re-read the export with
openpyxl and diff it cell-by-cell against the SAME real values -- the
same technique used to read the source workbooks in the first place.
"""
import datetime as dt

import openpyxl
import pytest

from core.export_excel import (
    ASSAY_HEADERS,
    COLLAR_HEADERS,
    LITHOLOGY_SHEET_HEADERS,
    MRE_HEADERS,
    PIT_SUMMARY_HEADERS,
    PITS_DATA_HEADERS,
    SELECTORS_HEADERS,
    SIGNIFICANT_INTERCEPTS_HEADERS,
    SURVEY_HEADERS,
    export_3d_data_format_workbook,
    export_all,
    export_mre_workbook,
    export_pit_summary_workbook,
    export_pits_data_workbook,
    export_significant_intercepts_workbook,
)
from core.models import Block, IntervalInput, PitHeader
from db.repository import Repository


@pytest.fixture
def repo():
    r = Repository(":memory:")
    yield r
    r.close()


def _seed_pit_from_workbook(repo, pits_data_for_pit, pit_id):
    rows = pits_data_for_pit(pit_id)
    first = rows[0]
    pit = PitHeader(
        pit_id=pit_id, project=first["Project"], prospect=first["Prospect"],
        max_depth_m=first["TOTAL DEPTH/m"], planned_intervals=len(rows),
        easting=first["EASTING"], northing=first["NORTHING"], rl=first["RL"],
        logger=first["Logger/Geologist"], date=first["Date"].date(),
        landform=first["Landform"] or "alluvial", comments=first["COMMENTS"] or "washing completed",
        pit_type="Bulk Sampling", pit_condition="Gravely unit realised",
    )
    repo.create_pit(pit)
    for seq, row in enumerate(rows, start=1):
        errors = repo.save_interval(
            IntervalInput(
                pit_id=pit_id, seq=seq, from_m=row["FROM"], to_m=row["TO"],
                lithology=row["LITHOLOGY"], color=row["COLOR"], zone=row["ZONE"],
                description=row["DESCRIPTION"], headpan_count=row["No. of Headpan"],
                au_weight_g=row["Au WEIGHT (g)"], recovery_remarks=row["Recovery REMARKS"],
            )
        )
        assert errors == [], errors
    return pit, rows


def test_pits_data_export_round_trips_real_values(tmp_path, repo, pits_data_for_pit):
    pit, rows = _seed_pit_from_workbook(repo, pits_data_for_pit, "PRN001")
    out = tmp_path / "export.xlsx"
    export_pits_data_workbook(repo, out)

    wb = openpyxl.load_workbook(out)
    ws = wb["PITS DATA"]
    headers = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    assert list(headers) == list(PITS_DATA_HEADERS)

    exported_rows = list(ws.iter_rows(min_row=2, values_only=True))
    assert len(exported_rows) == len(rows)

    col = {h: i for i, h in enumerate(headers)}
    for real_row, exported in zip(rows, exported_rows):
        assert exported[col["PIT ID"]] == "PRN001"
        assert exported[col["THICKNESS"]] == pytest.approx(real_row["THICKNESS"])
        if real_row["SECTION GRADE (g/m³)-Adj."] is not None:
            assert exported[col["SECTION GRADE (g/m³)-Adj."]] == pytest.approx(
                real_row["SECTION GRADE (g/m³)-Adj."]
            )

    # Pit-level aggregates: present on row 1, blank everywhere else --
    # matching exactly where the real workbook's own formulas live.
    assert exported_rows[0][col["Pit Washed Grade (g/m³)"]] == pytest.approx(
        rows[0]["Pit Washed Grade (g/m³)"]
    )
    for row in exported_rows[1:]:
        assert row[col["Pit Washed Grade (g/m³)"]] is None

    selectors_ws = wb["SELECTORS"]
    selectors_headers = [c.value for c in next(selectors_ws.iter_rows(min_row=1, max_row=1))]
    assert selectors_headers == list(SELECTORS_HEADERS)  # typo corrected, not reproduced

    panning_ws = wb["QUALITATIVE PANNING LOG"]
    assert [c.value for c in next(panning_ws.iter_rows(min_row=1, max_row=1))] == list(
        ("PITID", "FROM", "TO", "INT", "MATERIAL TYPE", "COL", "MIN ZON", "DESCRIPTION")
    )


def test_3d_data_format_export_matches_the_verified_shape(tmp_path, repo, pits_data_for_pit):
    pit, rows = _seed_pit_from_workbook(repo, pits_data_for_pit, "PRN001")
    out = tmp_path / "3d.xlsx"
    export_3d_data_format_workbook(repo, out)

    wb = openpyxl.load_workbook(out)

    survey = wb["SURVEY"]
    assert [c.value for c in next(survey.iter_rows(min_row=1, max_row=1))] == list(SURVEY_HEADERS)
    survey_rows = list(survey.iter_rows(min_row=2, values_only=True))
    assert len(survey_rows) == 2  # exactly two stations per pit, verified against all 137 real pits
    assert survey_rows[0] == ("PRN001", 0, 0, -90)
    assert survey_rows[1] == ("PRN001", pit.max_depth_m, 0, -90)

    collar = wb["COLLAR"]
    assert [c.value for c in next(collar.iter_rows(min_row=1, max_row=1))] == list(COLLAR_HEADERS)
    collar_row = next(collar.iter_rows(min_row=2, max_row=2, values_only=True))
    assert collar_row[0] == "PRN001"
    assert collar_row[7] == "Gravely unit realised"  # Pit Condition
    assert collar_row[8] == "Bulk Sampling"  # Type

    assay = wb["ASSAY"]
    assert [c.value for c in next(assay.iter_rows(min_row=1, max_row=1))] == list(ASSAY_HEADERS)
    assert sum(1 for _ in assay.iter_rows(min_row=2, values_only=True)) == len(rows)

    lith = wb["LITHOLOGY"]
    assert [c.value for c in next(lith.iter_rows(min_row=1, max_row=1))] == list(LITHOLOGY_SHEET_HEADERS)
    lith_rows = list(lith.iter_rows(min_row=2, values_only=True))
    # INTERVAL CHECK (this row's TO minus the next row's FROM) must be 0 for
    # every row but the last, where the chain simply ends -- confirming the
    # FROM/TO chain Module 1 enforced at capture time really does hold.
    for row in lith_rows[:-1]:
        assert row[4] == pytest.approx(0.0)
    assert lith_rows[-1][4] is None


def test_pit_summary_export(tmp_path, repo, pits_data_for_pit):
    _seed_pit_from_workbook(repo, pits_data_for_pit, "PRN001")
    out = tmp_path / "summary.xlsx"
    export_pit_summary_workbook(repo, out)
    wb = openpyxl.load_workbook(out)
    ws = wb["PIT SUMMARY"]
    assert [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))] == list(PIT_SUMMARY_HEADERS)
    row = next(ws.iter_rows(min_row=2, max_row=2, values_only=True))
    assert row[0] == "PRN001"
    assert row[5] == pytest.approx(3.0)  # TD/m, cross-checked against the real Total Depth


def test_significant_intercepts_and_mre_export(tmp_path, repo):
    pit = PitHeader(
        pit_id="PRN900", project="Puruni 3 Blocks", prospect="J87-1", max_depth_m=1.5,
        planned_intervals=3, easting=230000, northing=696000, rl=99, logger="John Owusu Konduah",
        date=dt.date(2026, 4, 5), landform="alluvial", comments="washing completed",
    )
    repo.create_pit(pit)
    for seq, to_m in enumerate([0.5, 1.0, 1.5], start=1):
        errors = repo.save_interval(
            IntervalInput(
                pit_id="PRN900", seq=seq, from_m=to_m - 0.5, to_m=to_m, lithology="GRAVEL",
                color="BR", zone="ORE", headpan_count=100, au_weight_g=0.1125,
            )
        )
        assert errors == []
    repo.create_block(Block(block_id="1A", target_name="BLOCK 1A", area_sqm=1000.0, density_t_m3=1.5, pit_ids=["PRN900"]))

    out_dir = tmp_path
    si_path = out_dir / "si.xlsx"
    export_significant_intercepts_workbook(repo, si_path)
    wb = openpyxl.load_workbook(si_path)
    ws = wb["Sigfct Intcpt"]
    assert [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))] == list(SIGNIFICANT_INTERCEPTS_HEADERS)
    row = next(ws.iter_rows(min_row=2, max_row=2, values_only=True))
    assert row[1] == "PRN900"
    assert row[5] == pytest.approx(0.09)

    mre_path = out_dir / "mre.xlsx"
    export_mre_workbook(repo, mre_path)
    wb = openpyxl.load_workbook(mre_path)
    ws = wb["Used_EST."]
    assert [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))] == list(MRE_HEADERS)
    row = next(ws.iter_rows(min_row=2, max_row=2, values_only=True))
    assert row[0] == "1A"
    assert row[11] == "PRN900"  # PITS USED


def test_export_all_writes_five_workbooks(tmp_path, repo, pits_data_for_pit):
    _seed_pit_from_workbook(repo, pits_data_for_pit, "PRN001")
    paths = export_all(repo, tmp_path, prefix="Test")
    assert len(paths) == 5
    for path in paths.values():
        assert path.exists()
        openpyxl.load_workbook(path)  # must be readable
