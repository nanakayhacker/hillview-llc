"""
docs/DATA_ISSUES.md item 16: `UPDATED_25_JULY_SUMMARY_ALLUVIAL_PROJECT_
REPORT.xlsx!UPDATED SUMMARY`'s own `EASTING`/`NORTHING`/`RL`/`DATE
COMPLETED` columns use a self-referencing `MATCH` (against `UPDATED
SUMMARY`'s own Pit ID column, not `ASUNAFU COLLAR DATA`'s), so they
return whatever value sits at THIS row's position in `ASUNAFU COLLAR
DATA`, not the value for the Pit ID actually being looked up. Checked
here because the natural-seeming idea -- "use this sheet to fill
ASUNAFU COLLAR DATA's 31 missing-ELEVATION pits" -- would otherwise
silently inject essentially random real numbers for about a third of
them. Regression-guarded so this stays caught if the source workbook
is ever regenerated or re-exported differently.
"""
import warnings
from pathlib import Path

import openpyxl

WORKBOOK = (
    Path(__file__).resolve().parent.parent / "data" / "workbooks"
    / "UPDATED_25_JULY_SUMMARY_ALLUVIAL_PROJECT_REPORT.xlsx"
)


def _load_rows(data_only: bool, sheet: str) -> list[dict]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wb = openpyxl.load_workbook(WORKBOOK, data_only=data_only)
    ws = wb[sheet]
    headers = [c.value for c in next(ws.iter_rows(min_row=1, max_row=1))]
    return [dict(zip(headers, r)) for r in ws.iter_rows(min_row=2, values_only=True) if r[0] is not None]


def test_updated_summary_rl_formula_matches_against_its_own_sheet_not_collar():
    formula_rows = _load_rows(data_only=False, sheet="UPDATED SUMMARY")
    rl_formula = str(formula_rows[0]["RL"])
    assert "'ASUNAFU COLLAR DATA'" in rl_formula  # it DOES read FROM Collar Data's column...
    assert "MATCH(A2, 'UPDATED SUMMARY'!" in rl_formula  # ...but matches against the WRONG sheet's Pit ID column
    assert "MATCH(A2, 'ASUNAFU COLLAR DATA'!" not in rl_formula


def test_updated_summary_rl_equals_collars_value_at_the_wrong_row_position():
    """Exhaustive, not a sample: every checkable row's RL equals ASUNAFU
    COLLAR DATA's ELEVATION at the row position this pit happens to
    occupy within UPDATED SUMMARY's OWN listing -- not the position (or
    value) belonging to its actual Pit ID."""
    collar_rows = _load_rows(data_only=True, sheet="ASUNAFU COLLAR DATA")
    collar_position_of = {r["PITID"]: i for i, r in enumerate(collar_rows)}
    collar_elevation_at_position = [r["ELEVATION"] for r in collar_rows]

    summary_rows = _load_rows(data_only=True, sheet="UPDATED SUMMARY")
    checked = 0
    for position, row in enumerate(summary_rows):
        pit_id = row["PITID"]
        if pit_id not in collar_position_of or position >= len(collar_elevation_at_position):
            continue
        checked += 1
        # Excel's INDEX returns 0 (not an error) when the referenced cell is
        # blank, so a blank ELEVATION at that wrong position reads as 0 here.
        predicted_by_bug = collar_elevation_at_position[position]
        if predicted_by_bug is None:
            predicted_by_bug = 0
        assert row["RL"] == predicted_by_bug
    assert checked >= 100  # most of the 145 real rows are checkable this way


def test_updated_summary_rl_disagrees_with_collars_real_value_for_as012():
    """AS012 sits at position 2 in UPDATED SUMMARY but position 3 in
    ASUNAFU COLLAR DATA (AS011 and AS012 are swapped between the two
    sheets) -- so UPDATED SUMMARY!RL for AS012 is actually AS011's real
    elevation (139), not AS012's own (128)."""
    collar_rows = _load_rows(data_only=True, sheet="ASUNAFU COLLAR DATA")
    collar_by_pit = {r["PITID"]: r for r in collar_rows}
    summary_rows = _load_rows(data_only=True, sheet="UPDATED SUMMARY")
    summary_by_pit = {r["PITID"]: r for r in summary_rows}

    assert collar_by_pit["AS012"]["ELEVATION"] == 128
    assert collar_by_pit["AS011"]["ELEVATION"] == 139
    assert summary_by_pit["AS012"]["RL"] == 139  # the bug's value, not AS012's real 128
    assert summary_by_pit["AS012"]["RL"] != collar_by_pit["AS012"]["ELEVATION"]


def test_pit_summary_never_reads_this_broken_lookup_it_reads_the_real_pit_header():
    """core/pit_summary.py's own EASTING/NORTHING/RL always come from
    the real captured PitHeader, never from a worksheet-style
    position-based lookup -- confirmed by construction, not assumed."""
    import inspect

    from core import pit_summary

    source = inspect.getsource(pit_summary)
    assert "pit.easting" in source
    assert "pit.northing" in source
    assert "pit.rl" in source
    assert "MATCH(" not in source and "INDEX(" not in source  # no worksheet-style position lookup, ever
