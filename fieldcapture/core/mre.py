"""
Module 4 -- Alluvial Ore Resource Estimation (MRE), referencing Module 3.

Reverse-engineered from `subs_A-MRE_15July2026.xlsx` with `data_only=
False` (the real formulas, not the cached values). Per the user's
explicit instruction: Block definition (which pits belong to it), Area
and Density are the geologist's own manual placeholders, never computed;
everything else here is automatic and recomputed the instant any member
pit's significant intercept changes (the reactive cascade lives in
`db/repository.py` -- this module is the pure-function end of it).
"""
from __future__ import annotations

from core.models import Block, BlockEstimate, SignificantIntercept

# The correct gram-per-troy-ounce constant. The source workbook uses two
# DIFFERENT wrong ones in two different sheets (`Used_EST.` divides by
# 31.1, `raw_Sub Block Resources` by 31) -- see docs/DATA_ISSUES.md #2.
GRAMS_PER_TROY_OZ = 31.1034768
RECOVERY_FACTOR = 0.9  # "90% Recoverable (Oz)"


def compute_block_estimate(
    block: Block, pit_intercepts: dict[str, list[SignificantIntercept]]
) -> BlockEstimate | None:
    """`None` means the block has no qualifying intercepts yet from any of
    its assigned pits -- not an error, just "nothing to estimate yet".
    Area and Density are read straight off `block`, never recomputed."""
    member_intercepts: list[SignificantIntercept] = []
    for pit_id in block.pit_ids:
        member_intercepts.extend(pit_intercepts.get(pit_id, []))
    if not member_intercepts:
        return None

    grades = [ic.average_grade_g_m3 for ic in member_intercepts]
    lengths = [ic.total_thickness_m for ic in member_intercepts]
    sum_length = sum(lengths)
    if not sum_length:
        return None

    # Length-weighted average grade: `raw_Sub Block Grades!E10`'s own
    # formula, SUMPRODUCT(grades, lengths) / SUM(lengths) -- a THIRD
    # averaging convention, distinct from Module 3's volume-weighted one,
    # kept because it's what the real block roll-up uses.
    average_grade_g_m3 = sum(g * l for g, l in zip(grades, lengths)) / sum_length
    # Plain average of intercept lengths -- `raw_Sub Block Grades!G10`'s
    # own `=AVERAGE(...)`, not weighted by anything.
    average_thickness_m = sum(lengths) / len(lengths)

    volume_m3 = block.area_sqm * average_thickness_m
    tonnage_t = volume_m3 * block.density_t_m3

    # Dimensionally correct: grade (g/m3) * volume (m3) = grams of gold,
    # then convert to troy ounces. This is `Used_EST.!Minable (Oz)`'s own
    # shape (`VOLUME * GRADE / troy_oz_constant`), not `raw_Sub Block
    # Resources!TOTAL RESOURCE`'s `TONNAGE * GRADE / troy_oz_constant` --
    # that second form multiplies a tonnes figure by a grams-per-CUBIC-
    # METRE grade, a real units mismatch (it inflates the result by
    # roughly the block's own density factor). Not reproduced here; see
    # docs/DATA_ISSUES.md #6.
    resource_oz = (volume_m3 * average_grade_g_m3) / GRAMS_PER_TROY_OZ
    recoverable_90pct_oz = resource_oz * RECOVERY_FACTOR

    return BlockEstimate(
        block_id=block.block_id,
        average_grade_g_m3=average_grade_g_m3,
        average_thickness_m=average_thickness_m,
        volume_m3=volume_m3,
        tonnage_t=tonnage_t,
        resource_oz=resource_oz,
        recoverable_90pct_oz=recoverable_90pct_oz,
    )


def compute_all_block_estimates(
    blocks: list[Block], pit_intercepts: dict[str, list[SignificantIntercept]]
) -> dict[str, BlockEstimate]:
    out: dict[str, BlockEstimate] = {}
    for block in blocks:
        estimate = compute_block_estimate(block, pit_intercepts)
        if estimate is not None:
            out[block.block_id] = estimate
    return out
