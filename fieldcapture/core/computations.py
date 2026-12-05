"""
Module 1 -- the verified computation engine.

Every formula here was read directly off `LOGGING_DATA_PURUNI_29NOV_
Project.xlsx!PITS DATA` with `openpyxl.load_workbook(..., data_only=False)`
-- not guessed from the column labels -- and checked bit-for-bit against
the workbook's own cached values (see `tests/test_computations.py`, which
replays real rows from that file). No arithmetic belongs in the UI: every
number the geologist sees comes from a function in this module.
"""
from __future__ import annotations

from dataclasses import dataclass

from core.models import IntervalComputed, IntervalInput, PitAggregates

# ---------------------------------------------------------------------------
# Tunable constants -- all four are the workbook's own literals, not
# invented. Named here, used everywhere, so a correction is one edit away
# instead of a grep for magic numbers.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PitConstants:
    headpans_per_box_divisor: float = 8.0  # Box Volume = (headpans * box_volume_per_headpan) / this
    box_volume_per_headpan_m3: float = 0.1  # the "0.1" in (K*0.1)/8
    bank_vol_swell_factor: float = 1.2  # Calc. Bank Vol = Box Volume / this
    bulk_density_t_m3: float = 1.8  # Bulk Block Grade = Pit Block Grade / this


DEFAULT_CONSTANTS = PitConstants()


def compute_interval(
    interval: IntervalInput, constants: PitConstants = DEFAULT_CONSTANTS
) -> IntervalComputed:
    """Row-wise derived columns. `None` propagates exactly as a blank
    Excel cell did: no headpan count -> no Box Volume -> no downstream
    gold-weight-dependent figures for that row."""
    thickness_m = interval.to_m - interval.from_m
    horizon_m = thickness_m  # =C-B again, same formula, same value
    theoretical_bank_vol_m3 = 1.0 * 1.0 * horizon_m

    box_volume_m3: float | None = None
    calc_bank_vol_m3: float | None = None
    if interval.headpan_count is not None:
        box_volume_m3 = (
            interval.headpan_count * constants.box_volume_per_headpan_m3
        ) / constants.headpans_per_box_divisor
        calc_bank_vol_m3 = box_volume_m3 / constants.bank_vol_swell_factor

    block_au_calc_g: float | None = None
    washed_sect_grade_g_m3: float | None = None
    section_grade_adj_g_m3: float | None = None
    if interval.au_weight_g is not None and box_volume_m3 is not None and calc_bank_vol_m3:
        block_au_calc_g = (theoretical_bank_vol_m3 / calc_bank_vol_m3) * interval.au_weight_g
        washed_sect_grade_g_m3 = interval.au_weight_g / box_volume_m3
        if theoretical_bank_vol_m3:
            section_grade_adj_g_m3 = block_au_calc_g / theoretical_bank_vol_m3

    return IntervalComputed(
        thickness_m=thickness_m,
        sample_type=interval.lithology,
        horizon_m=horizon_m,
        box_volume_m3=box_volume_m3,
        calc_bank_vol_m3=calc_bank_vol_m3,
        theoretical_bank_vol_m3=theoretical_bank_vol_m3,
        block_au_calc_g=block_au_calc_g,
        washed_sect_grade_g_m3=washed_sect_grade_g_m3,
        section_grade_adj_g_m3=section_grade_adj_g_m3,
    )


def compute_pit_aggregates(
    intervals: list[IntervalInput], computed: list[IntervalComputed]
) -> PitAggregates:
    """Pit-level grades: `=(sum Au)/(sum BoxVol)`, `=AVERAGE(SectionGradeAdj)`,
    `=PitBlockGrade/1.8` -- all over the *sampled* intervals only (those with
    a Box Volume and an Au Weight), exactly as Excel's `AVERAGE`/`SUM`
    silently skip blank cells for the un-sampled (overburden/soil) rows.
    """
    sampled = [
        (iv, c)
        for iv, c in zip(intervals, computed)
        if c.box_volume_m3 is not None and iv.au_weight_g is not None
    ]
    if not sampled:
        return PitAggregates(None, None, None)

    sum_au = sum(iv.au_weight_g for iv, _ in sampled)
    sum_box_vol = sum(c.box_volume_m3 for _, c in sampled)
    pit_washed_grade_g_m3 = sum_au / sum_box_vol if sum_box_vol else None

    section_grades = [c.section_grade_adj_g_m3 for _, c in sampled if c.section_grade_adj_g_m3 is not None]
    pit_block_grade_g_m3 = sum(section_grades) / len(section_grades) if section_grades else None

    bulk_block_grade_g_t = (
        pit_block_grade_g_m3 / DEFAULT_CONSTANTS.bulk_density_t_m3
        if pit_block_grade_g_m3 is not None
        else None
    )

    return PitAggregates(
        pit_washed_grade_g_m3=pit_washed_grade_g_m3,
        pit_block_grade_g_m3=pit_block_grade_g_m3,
        bulk_block_grade_g_t=bulk_block_grade_g_t,
    )


def compute_secondary_grade_g_m3(weight_g: float | None, box_volume_m3: float | None) -> float | None:
    """Feature 1 -- a secondary analyte's (Ag, base metals, ...) own
    interval-level grade, from the geologist's OWN logged weight for
    that analyte and the SAME `box_volume_m3` this interval's own
    `compute_interval` already produced -- never recomputed
    independently, so a secondary grade can never silently use a
    different volume than Au's own for the identical physical sample.

    Deliberately the plain `weight / box_volume` formula (matching
    `IntervalComputed.washed_sect_grade_g_m3`), not the bank-volume-
    swell-adjusted `section_grade_adj_g_m3` -- this is also the exact
    formula `core/intercepts.py` itself volume-weights into a pit's own
    reported `average_grade_g_m3` for Au, so a secondary analyte is
    computed the same way Au already is at the point it enters a
    significant intercept."""
    if weight_g is None or box_volume_m3 is None or not box_volume_m3:
        return None
    return weight_g / box_volume_m3


def is_fully_assayed(intervals: list[IntervalInput]) -> bool:
    """True once every interval in the pit has an Au Weight resolved
    (0.0000 counts as resolved; `None` does not) -- the trigger condition
    for Module 3 to run automatically."""
    return len(intervals) > 0 and all(iv.au_weight_g is not None for iv in intervals)
