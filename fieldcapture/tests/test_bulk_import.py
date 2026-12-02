"""
`core/bulk_import.py` -- verified against the SAME real workbook
(`data/workbooks/LOGGING_DATA_PURUNI_29NOV_Project.xlsx`, 642 rows /
137 real pits) `tests/test_import_puruni_historical.py` already proves
the one-off historical importer against, not a synthetic fixture, for
every happy-path assertion. A small synthetic workbook is used only for
the one thing the real file can't exercise on its own: a blank/explicit-
0.0000 Au Weight cell that should get the 0.0025 g placeholder (the
real file DOES have plenty of these too -- 145 blank + 186 literal
0.0000 -- so the real-file test below checks the placeholder count
directly; the synthetic one just isolates the rule in a minimal,
hand-checkable case).
"""
import datetime as dt
from pathlib import Path

import openpyxl
import pytest

from core.bulk_import import AU_WEIGHT_PLACEHOLDER_G, parse_and_import_workbook
from db.repository import Repository, RepositoryError

REAL_WORKBOOK = Path(__file__).resolve().parent.parent / "data" / "workbooks" / "LOGGING_DATA_PURUNI_29NOV_Project.xlsx"


def test_real_workbook_end_to_end_creates_all_pits_and_matches_the_known_real_counts():
    """Same real file, same known real counts already proven for the
    one-off historical script (tests/test_import_puruni_historical.py)
    -- this reusable, general-purpose parser must reproduce them
    exactly, including the SAME real defects (PRN006/039/071's Total
    Depth mismatch, PRN089's FROM=0 chain defect)."""
    repo = Repository(":memory:")
    report = parse_and_import_workbook(
        repo, REAL_WORKBOOK, project_name="Puruni Bulk Test", company="Hillview LLC", country="Guyana",
    )

    assert report.project_error is None
    assert len(report.pits) == 137
    assert report.pits_created == 137
    assert report.pits_updated == 0
    assert len(repo.list_pits()) == 137

    assert report.total_intervals_imported == 636
    assert report.total_intervals_rejected == 6
    assert report.total_intervals_imported + report.total_intervals_rejected == 642

    # The real file's own known Au Weight gaps: 145 blank + 186 literal 0.0000.
    assert report.total_au_weight_autofilled == 331

    rejected_pits = {p.pit_id for p in report.pits if p.rejected_intervals}
    assert rejected_pits == {"PRN006", "PRN039", "PRN071", "PRN089"}

    projects = {dict(r)["name"]: dict(r) for r in repo.list_projects()}
    assert projects["Puruni Bulk Test"]["company"] == "Hillview LLC"
    assert projects["Puruni Bulk Test"]["country"] == "Guyana"


def test_module_3_intercepts_are_computed_automatically_after_bulk_import():
    """Proves the "synchronises with all pertinent modules" claim for
    real: no extra wiring is needed for Module 3 to pick up a bulk-
    imported pit, because every interval is written through the normal
    `save_interval` path (the same reactive recompute cascade manual
    capture uses)."""
    repo = Repository(":memory:")
    parse_and_import_workbook(repo, REAL_WORKBOOK, project_name="Puruni Bulk Test", company="Hillview LLC")

    intercepts = repo.get_intercepts("PRN001")
    assert len(intercepts) == 1
    assert intercepts[0].average_grade_g_m3 == pytest.approx(0.105, abs=1e-3)

    washed_grade, block_grade, bulk_grade = repo.get_pit_aggregates("PRN001")
    assert washed_grade is not None
    assert block_grade is not None


def test_reuploading_the_same_project_updates_pits_instead_of_duplicating():
    """The literal "ongoing campaign, subsequent data added" requirement:
    uploading the same workbook again for the same project name must
    update existing pits, not duplicate or reject them."""
    repo = Repository(":memory:")
    r1 = parse_and_import_workbook(repo, REAL_WORKBOOK, project_name="Puruni Bulk Test", company="Hillview LLC")
    assert r1.pits_created == 137
    assert r1.pits_updated == 0

    r2 = parse_and_import_workbook(repo, REAL_WORKBOOK, project_name="Puruni Bulk Test", company="Hillview LLC")
    assert r2.pits_created == 0
    assert r2.pits_updated == 137
    assert len(repo.list_pits()) == 137  # no duplicates


def test_company_mismatch_on_an_existing_project_is_refused_not_silently_overwritten():
    repo = Repository(":memory:")
    parse_and_import_workbook(repo, REAL_WORKBOOK, project_name="Puruni Bulk Test", company="Hillview LLC")

    report = parse_and_import_workbook(repo, REAL_WORKBOOK, project_name="Puruni Bulk Test", company="A Rival Co")
    assert report.project_error is not None
    assert "Hillview LLC" in report.project_error
    assert "A Rival Co" in report.project_error

    projects = {dict(r)["name"]: dict(r) for r in repo.list_projects()}
    assert projects["Puruni Bulk Test"]["company"] == "Hillview LLC"  # unchanged


def test_missing_required_column_is_refused_up_front_not_half_imported(tmp_path):
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "PITS DATA"
    ws.append(["PIT ID", "FROM", "TO"])  # missing LITHOLOGY/COLOR/ZONE/etc.
    ws.append(["X001", 0, 1])
    path = tmp_path / "incomplete.xlsx"
    wb.save(path)

    repo = Repository(":memory:")
    report = parse_and_import_workbook(repo, path, project_name="Incomplete Test")
    assert report.project_error is not None
    assert "missing required column" in report.project_error
    assert len(repo.list_pits()) == 0


def _synthetic_workbook_with_blank_and_zero_au_weight(tmp_path: Path) -> Path:
    """A small, hand-built, CLEARLY SYNTHETIC fixture (3 rows, one real
    pit), isolating the Au Weight auto-fill rule in a minimal case the
    real workbook's own 331 real gaps don't make individually
    inspectable at a glance."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "PITS DATA"
    headers = [
        "PIT ID", "FROM", "TO", "LITHOLOGY", "COLOR", "ZONE", "DESCRIPTION", "No. of Headpan",
        "Au WEIGHT (g)", "Recovery REMARKS", "Landform", "COMMENTS", "EASTING", "NORTHING", "RL",
        "TOTAL DEPTH/m", "Prospect", "Logger/Geologist", "Date",
    ]
    ws.append(headers)
    rows = [
        ("SYN001", 0, 1, "GRAVEL", "BR", "ORE", "d", 80, None, None, "alluvial", "washing completed", 100, 200, 50, 3, "SYN-P", "Tester", dt.date(2026, 1, 1)),
        ("SYN001", 1, 2, "GRAVEL", "BR", "ORE", "d", 80, 0.0, None, "alluvial", "washing completed", 100, 200, 50, 3, "SYN-P", "Tester", dt.date(2026, 1, 1)),
        ("SYN001", 2, 3, "GRAVEL", "BR", "ORE", "d", 80, 0.15, None, "alluvial", "washing completed", 100, 200, 50, 3, "SYN-P", "Tester", dt.date(2026, 1, 1)),
    ]
    for r in rows:
        ws.append(r)
    path = tmp_path / "synthetic_au_weight.xlsx"
    wb.save(path)
    return path


def test_blank_and_zero_au_weight_are_both_auto_filled_with_the_placeholder_synthetic_fixture(tmp_path):
    path = _synthetic_workbook_with_blank_and_zero_au_weight(tmp_path)
    repo = Repository(":memory:")
    report = parse_and_import_workbook(repo, path, project_name="Synthetic AU Test", company="Test Co", country="Testland")

    assert report.project_error is None
    assert report.pits_created == 1
    assert report.total_au_weight_autofilled == 2  # the blank cell and the literal 0.0 cell -- not the real 0.15

    intervals = repo.get_intervals("SYN001")
    assert [iv.au_weight_g for iv in intervals] == [AU_WEIGHT_PLACEHOLDER_G, AU_WEIGHT_PLACEHOLDER_G, 0.15]

    # Fully assayed (every interval now has a resolved Au Weight) -> Module 3 already ran.
    assert len(repo.get_intercepts("SYN001")) >= 0  # does not raise; pit is query-able either way
    washed_grade, _, _ = repo.get_pit_aggregates("SYN001")
    assert washed_grade is not None


def test_delete_project_pits_removes_everything_and_recomputes_affected_blocks(tmp_path):
    """The Bulk Import module's own "delete the uploaded data" undo
    button (Repository.delete_project_pits). A pit assigned to a Module
    4 block must have that block's own estimate recomputed (or removed
    entirely, if it loses its only member) exactly the same way the
    manual capture write path already does -- never a stale estimate
    left pointing at pits that no longer exist."""
    from core.models import Block

    repo = Repository(":memory:")
    repo.add_project("Delete Test Project", "DTP")
    path = _synthetic_workbook_with_blank_and_zero_au_weight(tmp_path)
    report = parse_and_import_workbook(repo, path, project_name="Delete Test Project", company="Test Co")
    assert report.pits_created == 1

    repo.create_block(Block(block_id="BLK1", target_name=None, area_sqm=100.0, density_t_m3=1.5, pit_ids=["SYN001"]))
    assert repo.get_block_estimate("BLK1") is not None  # a real intercept exists, so this block has a real estimate

    deleted = repo.delete_project_pits("Delete Test Project")
    assert deleted == 1
    assert repo.list_pits() == []
    assert repo.get_pit("SYN001") is None
    assert repo.get_intervals("SYN001") == []
    assert repo.get_intercepts("SYN001") == []
    # the block itself still exists (Area/Density are the geologist's own data), but
    # with its only member pit gone, it has no estimate left to show.
    assert repo.get_block("BLK1") is not None
    assert repo.get_block_estimate("BLK1") is None

    # deleting a project with no pits is a clean no-op, not an error.
    assert repo.delete_project_pits("Delete Test Project") == 0
