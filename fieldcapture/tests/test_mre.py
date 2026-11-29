import pytest

from core.mre import compute_block_estimate
from core.models import Block, SignificantIntercept

# Real BLOCK 1A data from subs_A-MRE_15July2026.xlsx!raw_Sub Block Grades
# (PRN031-PRN041) and !raw_Sub Block Resources (Area, Density).
_BLOCK_1A_INTERCEPTS = {
    "PRN031": [SignificantIntercept("PRN031", 0.1, 2.4, 2.3, 0.09)],
    "PRN032": [SignificantIntercept("PRN032", 0.1, 2.0, 1.9, 0.11)],
    "PRN034": [SignificantIntercept("PRN034", 0.0, 0.5, 0.5, 0.12)],
    "PRN035": [SignificantIntercept("PRN035", 0.0, 0.7, 0.7, 0.12)],
    "PRN037": [SignificantIntercept("PRN037", 0.0, 1.4, 1.4, 0.09)],
    "PRN038": [SignificantIntercept("PRN038", 0.0, 0.5, 0.5, 0.135)],
    "PRN039": [SignificantIntercept("PRN039", 0.0, 3.4, 3.4, 0.21)],
    "PRN041": [SignificantIntercept("PRN041", 0.0, 2.0, 2.0, 0.11)],
}


def test_block_1a_grade_and_thickness_match_the_real_workbook():
    block = Block(
        block_id="1A", target_name="BLOCK 1A", area_sqm=20299.57, density_t_m3=1.5,
        pit_ids=list(_BLOCK_1A_INTERCEPTS),
    )
    estimate = compute_block_estimate(block, _BLOCK_1A_INTERCEPTS)

    # Verified against raw_Sub Block Grades!E10 / G10's own formulas.
    assert estimate.average_grade_g_m3 == pytest.approx(0.13287401574803148)
    assert estimate.average_thickness_m == pytest.approx(1.5875)
    assert estimate.volume_m3 == pytest.approx(32225.567375)
    assert estimate.tonnage_t == pytest.approx(48338.3510625)

    # Dimensionally correct resource figure (Volume * Grade / troy oz) --
    # close to, but not identical to, either source sheet's own number,
    # since both source sheets have a documented defect (docs/DATA_ISSUES.md
    # #2 and #6) that this engine deliberately does not reproduce.
    assert estimate.resource_oz == pytest.approx(137.66758534451043)
    assert estimate.recoverable_90pct_oz == pytest.approx(123.90082681005939)
    assert estimate.recoverable_90pct_oz == pytest.approx(estimate.resource_oz * 0.9)


def test_block_with_no_qualifying_pit_intercepts_returns_none():
    block = Block(block_id="EMPTY", target_name=None, area_sqm=1000, density_t_m3=1.5, pit_ids=["PRN999"])
    assert compute_block_estimate(block, {}) is None


def test_block_resource_is_not_the_source_workbooks_tonnage_based_bug():
    """Guards against regressing onto `raw_Sub Block Resources`'s own
    units-mismatch formula (`TONNAGE * GRADE / troy_oz`, which inflates
    the result by roughly the density factor -- docs/DATA_ISSUES.md #6)."""
    block = Block(
        block_id="1A", target_name="BLOCK 1A", area_sqm=20299.57, density_t_m3=1.5,
        pit_ids=list(_BLOCK_1A_INTERCEPTS),
    )
    estimate = compute_block_estimate(block, _BLOCK_1A_INTERCEPTS)
    buggy_tonnage_based = (estimate.tonnage_t * estimate.average_grade_g_m3) / 31.1034768
    assert estimate.resource_oz != pytest.approx(buggy_tonnage_based)
    assert estimate.resource_oz < buggy_tonnage_based
